# PATCHED_v2_7a
# PATCHED_v2_5
import time
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score


FEATURE_COLS = [
    "net_jitter_ms",
    "last_hw_irq",
    "hw_irq_ratio_500ms",
    "mem_read_vol_500ms",
    "syscall_jitter_500ms",
    "sched_imbalance_500ms",
    "event_rate_hz",
    "kernel_to_action_lag_ms",
    "tda_h0_persistence",
    "tda_h1_loop_persistence",
]

def compute_human_h0_threshold(train_df: pd.DataFrame, quantile: float = 0.90) -> float:
    """
    v2.3: use 90th percentile of human H0, not median.
    Median guarantees 50% of humans exceed it — a systematic FP source.
    """
    human_rows = train_df[train_df["is_toxic"] == 0]
    if human_rows.empty or "tda_h0_persistence" not in human_rows.columns:
        return 1.5
    return float(human_rows["tda_h0_persistence"].quantile(quantile))


def compute_human_mem_p99(train_df: pd.DataFrame, quantile: float = 0.99) -> float:
    """v2.3: 99th percentile of human mem_read_vol_500ms — used as bot threshold."""
    human_rows = train_df[train_df["is_toxic"] == 0]
    if human_rows.empty or "mem_read_vol_500ms" not in human_rows.columns:
        return 1000.0
    return float(human_rows["mem_read_vol_500ms"].quantile(quantile))


def apply_symbolic_guardrails(
    df: pd.DataFrame,
    raw_probs: np.ndarray,
    h0_human_threshold: float = 1.5,
    mem_human_threshold: float = 1000.0,
) -> np.ndarray:
    """
    Neuro-Symbolic Guardrails v2.3 (FINAL — corrects v2.2 catastrophic FPR).

    v2.2 regressions fixed:
      * hard_violation: removed `mem_read_vol > 0` (fires on ALL humans —
        legitimate memory reads are not a bot signature). Now uses
        `mem_read_vol > mem_human_threshold` (99th percentile of humans)
        as a genuine anomaly signal.
      * tda_violation: added `input_events_500ms > 0` to exclude rows
        where COALESCE-defaults create a false stealth-bot signature
        (sparse human actions with no kernel events in the window).
      * h0_human_threshold now 90th percentile (was median → 50% FP).
      * Both boost values kept at 0.95 (above tau*=0.90).
    """
    required = [
        "hw_irq_ratio_500ms", "mem_read_vol_500ms",
        "tda_h0_persistence", "input_events_500ms",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"[guardrails v2.3] missing columns: {missing}")

    adjusted = raw_probs.copy()

    # v2.5: require input_events_500ms >= 3 before trusting IRQ ratio.
    # Under compute load, sched_queue_depth is high → few input events per
    # 500ms window → hw_irq_ratio is unreliable (denominator near 0) and
    # routinely < 0.80 for legitimate humans. Without this gate, Linux
    # AUC inverts to 0.198 (FPR 96%) on real data.
    # v2.7b: IRQ-only hard violation.
    #
    # mem_read_vol is EXCLUDED because:
    #   * Under 13h ML training, legitimate python3 processes fire
    #     input_pass_values and are marked synthetic by the comm-prefix
    #     heuristic (pyt*), causing hw_irq_ratio < 0.80 on humans
    #     (session 101: median ratio 0.856). See load_audit.md.
    #   * The correct fix is PID-targeted HID collection, deferred
    #     to production deployment / Paper 2.
    #
    # For the current paper, we apply only the IRQ rule (unambiguous when
    # HID collection is clean) and report per-cohort metrics to show
    # the load penalty explicitly.
    hard_violation = (
        (df["hw_irq_ratio_500ms"] < 0.80)
        & (df["input_events_500ms"] >= 3)
    )


    # v3.1: Stricter TDA rule to avoid false positives on real humans.
    # Only trigger if topology is highly anomalous (e.g., bot-like loop)
    # and there is a dense cluster of input events.
    tda_violation = (
        (df["hw_irq_ratio_500ms"] >= 0.99)
        & (df["mem_read_vol_500ms"] == 0.0)
        & (df["input_events_500ms"] >= 5)  # Require density
        & (df["tda_h0_persistence"] > h0_human_threshold * 1.5) # 1.5x threshold
    )

    adjusted = np.where(hard_violation, np.maximum(adjusted, 0.95), adjusted)
    adjusted = np.where(tda_violation,  np.maximum(adjusted, 0.95), adjusted)
    return adjusted

def train_and_evaluate(df: pd.DataFrame, filter_threshold: float = 0.60) -> dict:
    unique_sessions = df["session_id"].unique()
    split_idx = int(len(unique_sessions) * 0.8)
    train_sessions = set(unique_sessions[:split_idx])

    train_df = df[df["session_id"].isin(train_sessions)]
    test_df = df[~df["session_id"].isin(train_sessions)].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df["is_toxic"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["is_toxic"]
    h0_thresh = compute_human_h0_threshold(train_df)

    model = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    t0 = time.perf_counter()
    raw_preds = model.predict_proba(X_test)[:, 1]
    final_preds = apply_symbolic_guardrails(test_df, raw_preds, h0_human_threshold=h0_thresh)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    us_per_event = (elapsed_ms * 1000.0) / len(X_test)

    auc = roc_auc_score(y_test, final_preds)
    binary_preds = (final_preds >= 0.5).astype(int)
    prec = precision_score(y_test, binary_preds, zero_division=0)
    rec = recall_score(y_test, binary_preds, zero_division=0)

    kept_mask = final_preds <= filter_threshold
    base_toxicity = y_test.mean()
    filtered_toxicity = y_test[kept_mask].mean() if kept_mask.sum() > 0 else 0.0
    removed_share = 1.0 - kept_mask.mean()

    return {
        "oos_auc_roc": round(float(auc), 4),
        "precision_at_05": round(float(prec), 4),
        "recall_at_05": round(float(rec), 4),
        "base_toxicity_rate": round(float(base_toxicity), 4),
        "filtered_toxicity_rate": round(float(filtered_toxicity), 4),
        "removed_actions_share": round(float(removed_share), 4),
        "latency_us_per_action": round(float(us_per_event), 2),
    }
