"""
FeatureMatrix — single source of truth for feature set composition.
Ensures the paper's TDA-only and code's static+TDA are both first-class.
"""
from typing import List, Optional
import pandas as pd

KERNEL_COLS: List[str] = [
    "net_jitter_ms", "last_hw_irq", "hw_irq_ratio_500ms",
    "input_events_500ms", "mem_read_vol_500ms", "mem_syscall_cnt_500ms",
    "syscall_jitter_500ms", "sched_imbalance_500ms", "event_rate_hz",
    "kernel_to_action_lag_ms",
]

TDA_COLS: List[str] = KERNEL_COLS + ["tda_h0_persistence", "tda_h1_loop_persistence"]

STATIC_COLS: List[str] = [
    "binary_entropy", "suspicious_api_hits",
    "preload_hook_detected", "static_risk_score",
]


def _present(df: pd.DataFrame, cols: List[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def select_features(df: pd.DataFrame, mode: str) -> List[str]:
    """
    mode ∈ {"kernel", "tda", "static_tda"}.
    Raises if required columns are missing — no silent fallback.
    """
    if mode == "kernel":
        cols = KERNEL_COLS
    elif mode == "tda":
        cols = TDA_COLS
    elif mode == "static_tda":
        cols = TDA_COLS + STATIC_COLS
    else:
        raise ValueError(f"Unknown feature mode: {mode}")

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"[FeatureMatrix] mode='{mode}' requires missing columns: {missing}. "
            f"Did you forget attach_static_features() / build_features()?"
        )
    return cols


def verify_consistency(df: pd.DataFrame, mode: str = "static_tda") -> dict:
    """Sanity check: report column presence, NaN rate, and class balance."""
    cols = select_features(df, mode)
    nan_counts = df[cols].isna().sum()
    return {
        "mode": mode,
        "n_columns": len(cols),
        "columns": cols,
        "nan_total": int(nan_counts.sum()),
        "nan_by_col": nan_counts[nan_counts > 0].to_dict(),
        "n_rows": int(len(df)),
        "bot_share": float(df["is_toxic"].mean()) if "is_toxic" in df.columns else None,
    }
