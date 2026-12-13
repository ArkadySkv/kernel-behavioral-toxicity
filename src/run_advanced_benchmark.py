"""
src/run_advanced_benchmark.py — Paper 2 ablation: Euclidean TDA vs Fisher-Rao vs Path Sig.

Standalone. Does NOT modify run_benchmark.py.
Usage:
    OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_advanced_benchmark.py \
        > docs/bench_advanced.log 2>&1
"""

import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.feature_pipeline import build_features
from src.static_toxicity import attach_static_features
from src.feature_matrix import select_features
from src.advanced_topology import (
    compute_fisher_rao_features,
    compute_path_signature_features,
    compute_laplacian_features,
)

from src.run_benchmark import load_verified_raw_sessions, delong_roc_test

K_WIN = 6


def _build_windows(X, k=K_WIN):
    """(n, d) -> (n-k+1, k, d) sliding windows."""
    if len(X) < k:
        return np.zeros((0, k, X.shape[1]))
    return np.stack([X[i:i + k] for i in range(len(X) - k + 1)])


def _pad_left(arr, n):
    """Left-pad with edge value to length n (causal convention, same as v1.2)."""
    if len(arr) == 0:
        return np.zeros(n)
    return np.pad(np.asarray(arr, dtype=float), (n - len(arr), 0), mode="edge")

def _add_advanced_features(tr_df, te_df, tda_cols, y_tr):
    """
    Add Fisher-Rao, Path Signature, Laplacian, ZigZag features to tr_df/te_df.
    Reference distribution = human windows on training fold only (no leakage).
    Collects new columns in dicts and concatenates once (avoids PerformanceWarning).
    """
    tr_df = tr_df.copy()
    te_df = te_df.copy()

    X_tr = tr_df[tda_cols].fillna(0).to_numpy()
    X_te = te_df[tda_cols].fillna(0).to_numpy()
    y_tr_arr = np.asarray(y_tr)

    # Reference = concatenated human windows on train fold
    human_mask = y_tr_arr == 0
    if human_mask.sum() >= K_WIN:
        X_human = X_tr[human_mask]
        human_windows = _build_windows(X_human, k=K_WIN)
        X_ref = human_windows.reshape(-1, len(tda_cols)) if len(human_windows) > 0 else X_tr
    else:
        X_ref = X_tr

    tr_windows = _build_windows(X_tr, k=K_WIN)
    te_windows = _build_windows(X_te, k=K_WIN)

    tr_new = {}
    te_new = {}

    # --- Fisher-Rao (symmetric KL only, Amari §3.4) ---
    if len(tr_windows) > 0:
        v = compute_fisher_rao_features(X_ref, tr_windows)
        tr_new["fr_symmetric_kl"] = _pad_left(v, len(X_tr))
    else:
        tr_new["fr_symmetric_kl"] = np.zeros(len(X_tr))
    if len(te_windows) > 0:
        v = compute_fisher_rao_features(X_ref, te_windows)
        te_new["fr_symmetric_kl"] = _pad_left(v, len(X_te))
    else:
        te_new["fr_symmetric_kl"] = np.zeros(len(X_te))
    
    if len(tr_windows) > 0:
        tr_ps = compute_path_signature_features(tr_windows, augment_time=True)
        for j in range(tr_ps.shape[1]):
            tr_new[f"psig_{j}"] = _pad_left(tr_ps[:, j], len(X_tr))
    if len(te_windows) > 0:
        te_ps = compute_path_signature_features(te_windows, augment_time=True)
        for j in range(te_ps.shape[1]):
            te_new[f"psig_{j}"] = _pad_left(te_ps[:, j], len(X_te))

    if len(tr_windows) > 0:
        tr_lap = compute_laplacian_features(tr_windows, n_eigenvalues=3)
        for j in range(tr_lap.shape[1]):
            tr_new[f"lap_eig_{j}"] = _pad_left(tr_lap[:, j], len(X_tr))
    if len(te_windows) > 0:
        te_lap = compute_laplacian_features(te_windows, n_eigenvalues=3)
        for j in range(te_lap.shape[1]):
            te_new[f"lap_eig_{j}"] = _pad_left(te_lap[:, j], len(X_te))

    # --- ZigZag persistence (Carlsson & de Silva CH2-3) — only if gudhi available ---
    try:
        from src.zigzag_persistence import compute_zigzag_features
        _HAS_ZIGZAG = True
    except ImportError:
        _HAS_ZIGZAG = False

    if _HAS_ZIGZAG:
        if len(tr_windows) > 0:
            tr_zz = compute_zigzag_features(tr_windows, n_intervals=2)
            for j in range(tr_zz.shape[1]):
                tr_new[f"zigzag_{j}"] = _pad_left(tr_zz[:, j], len(X_tr))
        if len(te_windows) > 0:
            te_zz = compute_zigzag_features(te_windows, n_intervals=2)
            for j in range(te_zz.shape[1]):
                te_new[f"zigzag_{j}"] = _pad_left(te_zz[:, j], len(X_te))

    if tr_new:
        tr_df = pd.concat([tr_df, pd.DataFrame(tr_new, index=tr_df.index)], axis=1)
    if te_new:
        te_df = pd.concat([te_df, pd.DataFrame(te_new, index=te_df.index)], axis=1)
    return tr_df, te_df

def run_advanced_ablation(df, n_splits=3):
    kernel_cols = select_features(df, "kernel")
    tda_cols = select_features(df, "tda")

    feature_sets = {
        "3_Kernel_Plus_TDA_H0_H1": tda_cols,
        # Advanced sets are added after tda_cols exist in df
    }
    advanced_sets = {
        "3b_Plus_FisherRao": ["fr_symmetric_kl", "fr_bhattacharyya"],
        "3c_Plus_PathSig": None,  # filled dynamically
        "3d_Plus_Laplacian": ["lap_eig_0", "lap_eig_1", "lap_eig_2"],
        "3e_Full_Advanced": None,  # filled dynamically
    }

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    records = []

    for fold, (tr_idx, te_idx) in enumerate(
        sgkf.split(df, df["is_toxic"], groups=df["session_id"])
    ):
        tr_df = df.iloc[tr_idx].copy()
        te_df = df.iloc[te_idx].copy()
        y_tr = tr_df["is_toxic"].to_numpy()
        y_te = te_df["is_toxic"].to_numpy()

        tr_df, te_df = _add_advanced_features(tr_df, te_df, tda_cols, y_tr)

        # Build dynamic feature sets
        ps_cols = [c for c in tr_df.columns if c.startswith("psig_")]
        lap_cols = [c for c in tr_df.columns if c.startswith("lap_eig_")]
        fr_cols = ["fr_symmetric_kl"]

        cur_sets = {
            "3_Kernel_Plus_TDA_H0_H1": tda_cols,
            "3b_Plus_FisherRao": tda_cols + fr_cols,
            "3c_Plus_PathSig": tda_cols + ps_cols,
            "3d_Plus_Laplacian": tda_cols + lap_cols,
            "3e_Full_Advanced": tda_cols + fr_cols + ps_cols + lap_cols,
        }

        for name, cols in cur_sets.items():
            cols = [c for c in cols if c in tr_df.columns]
            if not cols:
                print(f"  [SKIP] fold {fold} {name}: no columns")
                continue

            clf = lgb.LGBMClassifier(
                n_estimators=120, num_leaves=15,
                class_weight="balanced", random_state=42 + fold, verbose=-1,
            )
            clf.fit(tr_df[cols].fillna(0), y_tr)
            preds = clf.predict_proba(te_df[cols].fillna(0))[:, 1]

            try:
                auc = roc_auc_score(y_te, preds)
            except ValueError:
                auc = float("nan")

            records.append({
                "stage": name, "fold": fold, "roc_auc": auc,
                "preds": preds, "y_te": y_te,
            })

    # Summary
    clean = [{k: v for k, v in r.items() if k not in ("preds", "y_te")} for r in records]
    summary = (
        pd.DataFrame(clean)
        .groupby("stage")
        .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"))
        .reset_index()
    )

    print("\n=== Advanced Feature Ablation ===")
    print(summary.to_string(index=False))

    # DeLong vs baseline
    print("\n=== DeLong tests vs 3_Kernel_Plus_TDA_H0_H1 ===")
    baseline = {r["fold"]: (r["preds"], r["y_te"]) for r in records if r["stage"] == "3_Kernel_Plus_TDA_H0_H1"}
    for stage in cur_sets:
        if stage == "3_Kernel_Plus_TDA_H0_H1":
            continue
        stage_preds = {r["fold"]: (r["preds"], r["y_te"]) for r in records if r["stage"] == stage}
        common = sorted(set(baseline) & set(stage_preds))
        if not common:
            continue
        y_all, p_b, p_a = [], [], []
        for f in common:
            pb, y = baseline[f]
            pa, _ = stage_preds[f]
            y_all.append(y); p_b.append(pb); p_a.append(pa)
        y_all = np.concatenate(y_all)
        p_b = np.concatenate(p_b)
        p_a = np.concatenate(p_a)
        z, p = delong_roc_test(y_all, p_b, p_a)
        mark = "X" if p < 0.05 else " "
        print(f"  {mark} {stage:30s}: z = {z:7.3f}, p = {p:.3e}")

    return summary


def main():
    raw_dirs = []
    for d in (Path("data/raw_linux"), Path("data/raw_win")):
        if d.exists() and list(d.glob("*_manifest.json")):
            raw_dirs.append(d)
    if not raw_dirs:
        print("[ERROR] No data found")
        return

    for raw_dir in raw_dirs:
        print(f"\n########## RAW DIR: {raw_dir} ##########")
        game_df, kernel_df, session_binaries = load_verified_raw_sessions(raw_dir)
        features_df = attach_static_features(
            build_features(game_df, kernel_df),
            session_binaries=session_binaries,
            is_real_data=True,
        )
        run_advanced_ablation(features_df, n_splits=3)


if __name__ == "__main__":
    main()
