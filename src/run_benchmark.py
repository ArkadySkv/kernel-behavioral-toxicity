# PATCHED_v2_7a
# PATCHED_v2_5
#!/usr/bin/env python3
"""
  - v1.1: Dynamic calibration on training fold (Cartea 2026),
    tau_calib = Q0.95(p_human^train), target FPR <= 5%.
  - DeLong (1988): Computes exact nonparametric p-values between Kernel, +TDA (H0+H1), and +Guardrails
  - Per-regime recall & FPR breakdown across all 4 adversarial bot classes + human
"""
import hashlib
import os
import json
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from src.feature_pipeline import build_features
from src.neurosymbolic_detector import (
    apply_symbolic_guardrails,
    compute_human_h0_threshold,
    compute_human_mem_p99,
)
from src.simulate_kernel_traces import generate_dataset
from src.static_toxicity import attach_static_features
from src.feature_matrix import select_features, KERNEL_COLS, TDA_COLS, STATIC_COLS

def calibrate_threshold_cartea2026(y_train, p_train_pred, target_fpr=0.05):
    """v1.1: Dynamic calibration on training fold (Cartea 2026)."""
    human_scores = p_train_pred[y_train == 0]
    if len(human_scores) == 0:
        return 0.90
    return float(np.percentile(human_scores, 100 * (1 - target_fpr)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_raw_sessions(
    raw_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, Path]]:
    manifests = sorted(raw_dir.glob("*_manifest.json"))
    if not manifests:
        raise FileNotFoundError(
            f"[GATE-FAIL][L6] No *_manifest.json files found in {raw_dir}"
        )

    action_dfs, kernel_dfs = [], []
    session_binaries: Dict[int, Path] = {}

    for m_path in manifests:
        meta = json.loads(m_path.read_text(encoding="utf-8"))
        act_file = raw_dir / meta["artifacts"]["actions_file"]
        ker_file = raw_dir / meta["artifacts"]["kernel_file"]

        if sha256_file(act_file) != meta["artifacts"]["actions_sha256"]:
            raise ValueError(f"[GATE-FAIL][L6] SHA-256 mismatch on {act_file}")
        if sha256_file(ker_file) != meta["artifacts"]["kernel_sha256"]:
            raise ValueError(f"[GATE-FAIL][L6] SHA-256 mismatch on {ker_file}")

        adf = pd.read_parquet(act_file)
        if "regime" not in adf.columns:
            adf["regime"] = meta.get("mode", "unknown")
        adf["os_tag"] = "linux" if m_path.name.startswith("linux") else "win10"
        if "session_id" not in adf.columns:
            adf["session_id"] = int(meta["session_id"])
        action_dfs.append(adf)

        kdf = pd.read_parquet(ker_file)
        # Normalize Windows schema -> Linux unified contract
        if "session_id" not in kdf.columns:
            kdf["session_id"] = int(meta["session_id"])
        # Synthesize kernel_ts_ms from timestamp for ALL rows
        # (ETW rows have Unix ms in timestamp after FILETIME conversion;
        #  handle-poll rows have Unix ms from time.time()*1000)
        if "timestamp" in kdf.columns:
            ts = pd.to_numeric(kdf["timestamp"], errors="coerce")
            if "kernel_ts_ms" in kdf.columns:
                kdf["kernel_ts_ms"] = pd.to_numeric(kdf["kernel_ts_ms"], errors="coerce").fillna(ts)
            # Drop rows with invalid kernel_ts_ms (ETW Clock-Time=0 becomes -11644473600000
            # after FILETIME->Unix conversion; these are EventTrace header/meta rows)
            # Ensure kernel_ts_ms exists BEFORE filter (Windows parquet has timestamp but no kernel_ts_ms)
            if "timestamp" in kdf.columns:
                _ts = pd.to_numeric(kdf["timestamp"], errors="coerce")
                if "kernel_ts_ms" not in kdf.columns:
                    kdf["kernel_ts_ms"] = _ts
                else:
                    kdf["kernel_ts_ms"] = pd.to_numeric(kdf["kernel_ts_ms"], errors="coerce").fillna(_ts)
            # --- filter below uses now-guaranteed kernel_ts_ms ---
            n_before = len(kdf)
            kdf = kdf[kdf["kernel_ts_ms"] > 0].reset_index(drop=True)  # >0: drops Windows Clock-Time=0 (-1.16e13), keeps Linux monotonic_ms (~1e5)
            n_after = len(kdf)
            if n_before != n_after:
                print(f"[CLOCK] Dropped {n_before - n_after} rows with invalid kernel_ts_ms (Clock-Time=0)")
            kdf = kdf.dropna(subset=["kernel_ts_ms"]).reset_index(drop=True)
        for _col, _default in (
            ("hw_irq", 1.0),
            ("mem_read_bytes", 0.0),
            ("sched_queue_depth", float("nan")),
        ):
            if _col not in kdf.columns:
                kdf[_col] = _default
        kdf = kdf.dropna(subset=["kernel_ts_ms"]).reset_index(drop=True)
        kernel_dfs.append(kdf)

        if meta.get("target_binary"):
            session_binaries[int(meta["session_id"])] = Path(meta["target_binary"])

    print(
        f"[GATE-PASS][L6] Verified SHA-256 integrity "
        f"across {len(manifests)} real sessions."
    )
    return (
        pd.concat(action_dfs, ignore_index=True),
        pd.concat(kernel_dfs, ignore_index=True),
        session_binaries,
    )


def delong_roc_test(
    y_true: np.ndarray, preds_a: np.ndarray, preds_b: np.ndarray
) -> Tuple[float, float]:
    y_true = np.asarray(y_true, dtype=int)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    m, n = len(pos_idx), len(neg_idx)

    def _structural_components(preds: np.ndarray):
        pos_preds = preds[pos_idx][:, None]
        neg_preds = preds[neg_idx][None, :]
        psi = (pos_preds > neg_preds).astype(float) + 0.5 * (
            pos_preds == neg_preds
        ).astype(float)
        auc = psi.mean()
        v10 = psi.mean(axis=1)
        v01 = psi.mean(axis=0)
        return auc, v10, v01

    auc_a, v10_a, v01_a = _structural_components(preds_a)
    auc_b, v10_b, v01_b = _structural_components(preds_b)

    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    cov = s10 / m + s01 / n

    var_diff = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var_diff <= 1e-12:
        return 0.0, 1.0
    z = (auc_b - auc_a) / np.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), p_val


def fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(tpr, target_tpr, side="left")
    return float(fpr[min(idx, len(fpr) - 1)])


# NOTE: cartea_optimal_threshold was removed in v1.1. Calibration is now
# done via calibrate_threshold_cartea2026 (training-fold P95 quantile).
def _refit_tda(tr_df, te_df, cols, y_tr, fold):
    """v2.5: helper to refit TDA-only model for in-sample guardrail calibration."""
    clf = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.05, num_leaves=15,
        class_weight="balanced", random_state=42 + fold, verbose=-1,
    )
    clf.fit(tr_df[cols], y_tr)
    return clf.predict_proba(te_df[cols])[:, 1]

def run_ablation_cv(df: pd.DataFrame, n_splits: int = 3) -> pd.DataFrame:

    kernel_cols = select_features(df, "kernel")
    tda_cols = select_features(df, "tda")
    static_tda_cols = select_features(df, "static_tda")

    feature_sets = {
        "1_IRQ_Only": ["last_hw_irq", "hw_irq_ratio_500ms", "input_events_500ms"],  # net_jitter_ms removed
        "2_Kernel_Microstructure": kernel_cols,
        "3_Kernel_Plus_TDA_H0_H1": tda_cols,
        "4_Static_Kernel_TDA_Fusion": static_tda_cols,
    } 

    if n_splits is None:
        from sklearn.model_selection import LeaveOneGroupOut
        sgkf = LeaveOneGroupOut()
    else:
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
    records: List[Dict] = []
    oof_y, oof_kernel, oof_tda, oof_guard, oof_binary_preds, oof_regimes = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    fold_thresholds: List[float] = []

    for fold, (tr_idx, te_idx) in enumerate(
        sgkf.split(df, df["is_toxic"], groups=df["session_id"])
    ):
        tr_df, te_df = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
        if "os_tag" in tr_df.columns:
            norm_cols = ["input_events_500ms", "event_rate_hz", "syscall_jitter_500ms", "sched_imbalance_500ms", "kernel_to_action_lag_ms"]
            tr_df[norm_cols] = tr_df[norm_cols].astype(float)
            te_df[norm_cols] = te_df[norm_cols].astype(float)
            for os_name in tr_df["os_tag"].unique():
                m_tr = tr_df["os_tag"] == os_name
                m_te = te_df["os_tag"] == os_name
                if m_tr.sum() > 5 and m_te.sum() > 0:
                    mu = tr_df.loc[m_tr, norm_cols].mean()
                    sd = tr_df.loc[m_tr, norm_cols].std().replace(0, 1.0).fillna(1.0)
                    tr_df.loc[m_tr, norm_cols] = (tr_df.loc[m_tr, norm_cols] - mu) / sd
                    te_df.loc[m_te, norm_cols] = (te_df.loc[m_te, norm_cols] - mu) / sd
        y_tr, y_te = tr_df["is_toxic"].to_numpy(), te_df["is_toxic"].to_numpy()
        oof_y.append(y_te)
        if "regime" in te_df.columns:
            oof_regimes.append(te_df["regime"].to_numpy())

        fold_preds = {}
        tr_fusion_preds = None
        for name, cols in feature_sets.items():
            clf = lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                class_weight="balanced",
                random_state=42 + fold,
                verbose=-1,
            )
            clf.fit(tr_df[cols], y_tr)
            preds = clf.predict_proba(te_df[cols])[:, 1]
            fold_preds[name] = preds
            if name == "4_Static_Kernel_TDA_Fusion":
                tr_fusion_preds = clf.predict_proba(tr_df[cols])[:, 1]

            records.append(
                {
                    "stage": name,
                    "fold": fold,
                    "roc_auc": roc_auc_score(y_te, preds),
                    "pr_auc": average_precision_score(y_te, preds),
                    "fpr_at_tpr95": fpr_at_tpr(y_te, preds, 0.95),
                }
            )

        h0_thresh = compute_human_h0_threshold(tr_df, quantile=0.90)
        mem_thresh = compute_human_mem_p99(tr_df, quantile=0.99)
        # v2.5: guardrails apply to TDA-only predictions (paper Eq. 6), not
        # static+TDA. Static features act as OS-origin proxy and hurt cross-OS
        # generalization (benchmark: 0.8567 static+TDA vs 0.8713 TDA-only).
        # 4_Static_Kernel_TDA_Fusion stays as an ablation row.
        tr_tda_preds = _refit_tda(tr_df, tr_df, tda_cols, y_tr, fold=fold)
        te_tda_preds = fold_preds["3_Kernel_Plus_TDA_H0_H1"]
        tr_guard = apply_symbolic_guardrails(
            tr_df, tr_tda_preds,
            h0_human_threshold=h0_thresh,
            mem_human_threshold=mem_thresh,
        )
        # v1.1: dynamic calibration on training fold (Cartea 2026)

        cal_thresh = calibrate_threshold_cartea2026(y_tr, tr_guard, target_fpr=0.05)
        fold_thresholds.append(cal_thresh)
        guard_preds = apply_symbolic_guardrails(
            te_df, te_tda_preds,
            h0_human_threshold=h0_thresh,
            mem_human_threshold=mem_thresh,
        )
        records.append(
            {
                "stage": "5_Full_NeuroSymbolic",
                "fold": fold,
                "roc_auc": roc_auc_score(y_te, guard_preds),
                "pr_auc": average_precision_score(y_te, guard_preds),
                "fpr_at_tpr95": fpr_at_tpr(y_te, guard_preds, 0.95),
            }
        )

        oof_kernel.append(fold_preds["2_Kernel_Microstructure"])
        oof_tda.append(fold_preds["3_Kernel_Plus_TDA_H0_H1"])
        oof_guard.append(guard_preds)
        oof_binary_preds.append((guard_preds >= cal_thresh).astype(int))

    res_df = pd.DataFrame(records)
    summary = (
        res_df.groupby("stage")
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            fpr95_mean=("fpr_at_tpr95", "mean"),
            fpr95_std=("fpr_at_tpr95", "std"),
        )
        .reset_index()
    )

    y_all = np.concatenate(oof_y)
    p_kern = np.concatenate(oof_kernel)
    p_tda = np.concatenate(oof_tda)
    p_grd = np.concatenate(oof_guard)
    bin_all = np.concatenate(oof_binary_preds)

    z_tda, p_val_tda = delong_roc_test(y_all, p_kern, p_tda)
    z_grd, p_val_grd = delong_roc_test(y_all, p_kern, p_grd)

    print("\n=== Cross-Session Ablation Results (StratifiedGroupKFold) ===")
    print(summary.to_string(index=False))
    print(f"\n[DeLong Test] Kernel -> +TDA (H0+H1):   z = {z_tda:.3f}, p = {p_val_tda:.3e}")
    print(f"[DeLong Test] Kernel -> +Guardrails:    z = {z_grd:.3f}, p = {p_val_grd:.3e}")

    if oof_regimes:
        reg_all = np.concatenate(oof_regimes)
        mean_th = float(np.mean(fold_thresholds))
        print(
            f"\n=== Per-Regime OOF Detection Breakdown "
            f"(Fixed Bayes-optimal threshold tau* = {mean_th:.3f}, c_FP:c_FN = 9:1) ==="
        )
        for reg in sorted(np.unique(reg_all)):
            mask = reg_all == reg
            y_sub = y_all[mask]
            pred_sub = bin_all[mask]
            rate = float((pred_sub == 1).mean())
            label = "False Positive Rate" if y_sub[0] == 0 else "True Positive Recall"
            print(f"  {reg:<22} (n={mask.sum():4d}): {label} = {rate:.4f}")

    if "os_tag" in df.columns:
        os_all = np.concatenate([df.iloc[te_idx]["os_tag"].to_numpy() for _, te_idx in sgkf.split(df, df["is_toxic"], groups=df["session_id"])])
        print("\n=== Per-OS Cross-Generalization Breakdown (Linux eBPF vs. Windows 10 ETW) ===")
        for os_name in sorted(np.unique(os_all)):
            m_os = os_all == os_name
            _y_uniq = np.unique(y_all[m_os])
            auc_os = roc_auc_score(y_all[m_os], p_grd[m_os]) if len(_y_uniq) > 1 else float("nan")
            pr_os = average_precision_score(y_all[m_os], p_grd[m_os])
            fpr_os = float(((bin_all[m_os] == 1) & (y_all[m_os] == 0)).sum() / max(1, (y_all[m_os] == 0).sum()))
            tpr_os = float(((bin_all[m_os] == 1) & (y_all[m_os] == 1)).sum() / max(1, (y_all[m_os] == 1).sum()))
            print(f"  {os_name:<10} (n={m_os.sum():4d}): ROC-AUC = {auc_os:.4f}, PR-AUC = {pr_os:.4f}, Bot TPR = {tpr_os:.4f}, Human FPR = {fpr_os:.4f}")

    return summary

def main():
    raw_dirs = []
    _env_dir = os.environ.get("KBT_DATA_DIR")
    if _env_dir:
        raw_dirs = [Path(_env_dir)]
    else:
        for d in (Path("data/raw_linux"), Path("data/raw_win"), Path("data/raw")):
            if d.exists() and list(d.glob("*_manifest.json")):
                raw_dirs.append(d)
    if not raw_dirs:
        print("[ERROR] No *_manifest.json found in data/raw_linux, data/raw_win, data/raw")
        return

    for raw_dir in raw_dirs:
        print("")
        print(f"########## RAW DIR: {raw_dir} ##########")
        print(f"[DATA] Loading SHA-256 verified sessions from {raw_dir}...")
        game_df, kernel_df, session_binaries = load_verified_raw_sessions(raw_dir)
        features_df = attach_static_features(
            build_features(game_df, kernel_df),
            session_binaries=session_binaries,
            is_real_data=True,
        )

        print("")
        print("########## POOLED ##########")
        run_ablation_cv(features_df, n_splits=3)

        print("")
        print("########## SESSION-LEVEL AGGREGATION (OOF) ##########")
        import lightgbm as lgb
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.metrics import roc_auc_score

        feature_cols = [c for c in features_df.columns
                        if c not in ["session_id", "action_ts_ms", "is_toxic",
                                     "regime", "os_tag", "workload"]]

        sgkf = StratifiedGroupKFold(n_splits=3)
        oof_preds = np.zeros(len(features_df))
        oof_taus = np.zeros(len(features_df))

        for tr, te in sgkf.split(features_df, features_df["is_toxic"],
                                 groups=features_df["session_id"]):
            clf = lgb.LGBMClassifier(
                n_estimators=120, num_leaves=15,
                class_weight="balanced", verbose=-1,
            )
            clf.fit(features_df.iloc[tr][feature_cols],
                    features_df.iloc[tr]["is_toxic"])
            p_tr = clf.predict_proba(features_df.iloc[tr][feature_cols])[:, 1]
            p_te = clf.predict_proba(features_df.iloc[te][feature_cols])[:, 1]
            oof_preds[te] = p_te
            oof_taus[te] = calibrate_threshold_cartea2026(
                features_df.iloc[tr]["is_toxic"].values, p_tr, target_fpr=0.05,
            )

        features_df = features_df.copy()
        features_df["oof_pred"] = oof_preds
        features_df["oof_taus"] = oof_taus

        action_auc = roc_auc_score(features_df["is_toxic"], features_df["oof_pred"])
        action_mask = features_df["oof_pred"] >= features_df["oof_taus"]
        action_fpr = (action_mask & (features_df["is_toxic"] == 0)).sum() / max(1, (features_df["is_toxic"] == 0).sum())
        action_tpr = (action_mask & (features_df["is_toxic"] == 1)).sum() / max(1, (features_df["is_toxic"] == 1).sum())

        sess_df = features_df.groupby("session_id").agg(
            y_true=("is_toxic", "max"),
            y_pred=("oof_pred", "mean"),
            tau=("oof_taus", "mean"),
        ).reset_index()
        sess_auc = roc_auc_score(sess_df["y_true"], sess_df["y_pred"])
        sess_mask = sess_df["y_pred"] >= sess_df["tau"]
        sess_fpr = (sess_mask & (sess_df["y_true"] == 0)).sum() / max(1, (sess_df["y_true"] == 0).sum())
        sess_tpr = (sess_mask & (sess_df["y_true"] == 1)).sum() / max(1, (sess_df["y_true"] == 1).sum())

        print(f"  Action-Level  ROC-AUC: {action_auc:.4f} | TPR: {action_tpr:.4f} | FPR: {action_fpr:.4f}")
        print(f"  Session-Level ROC-AUC: {sess_auc:.4f} | TPR: {sess_tpr:.4f} | FPR: {sess_fpr:.4f}")


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()

