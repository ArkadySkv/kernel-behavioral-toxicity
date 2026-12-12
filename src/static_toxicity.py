"""
src/static_toxicity.py — static binary audit for KBM-TDA.

v1.2 fix (2026-12-12):
- re.search теперь работает с bytes-паттернами (raw — bytes).
- audit_binary_file безопасно обрабатывает пустые файлы и PermissionError.
- attach_static_features пропускает сессии, у которых target_binary не существует,
  и заполняет нулями (вместо того, чтобы падать).
"""
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Suspicious symbols для .so/.dll, которые обычно означают hook/inject
SUSPICIOUS_SYMBOLS: List[str] = [
    "ptrace", "dlopen", "dlsym", "process_vm_readv", "process_vm_writev",
    "mmap", "mprotect", "frida", "zygisk", "Xposed", "substrate",
    "inject", "hook", "readmem", "writemem", "NtReadVirtualMemory",
]

_SUSPICIOUS_SYMBOLS_B = [s.encode("ascii", errors="ignore") for s in SUSPICIOUS_SYMBOLS]


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probs = counts[counts > 0] / len(data)
    return float(-np.sum(probs * np.log2(probs)))


def audit_binary_file(binary_path: Path) -> Dict[str, float]:
    default = {
        "binary_entropy": 6.0,
        "suspicious_api_hits": 0.0,
        "preload_hook_detected": 0.0,
        "static_risk_score": 0.05,
    }
    try:
        if not binary_path.exists() or not binary_path.is_file():
            return default
        raw = binary_path.read_bytes()[:2 * 1024 * 1024]
    except (PermissionError, OSError):
        return default

    if not raw:
        return default

    entropy = shannon_entropy(raw)

    # re.search: pattern — bytes, string — bytes
    hits = sum(
        1 for pat in _SUSPICIOUS_SYMBOLS_B
        if re.search(re.escape(pat), raw, re.IGNORECASE)
    )

    lower = raw.lower()
    hook_flag = float(
        bool(os.environ.get("LD_PRELOAD"))
        or (b"frida" in lower)
        or (b"zygisk" in lower)
    )

    entropy_excess = max(0.0, (entropy - 6.8) / 1.2)
    raw_logit = -2.8 + 0.85 * hits + 1.4 * entropy_excess + 2.5 * hook_flag
    risk_score = 1.0 / (1.0 + math.exp(-raw_logit))

    return {
        "binary_entropy": round(float(entropy), 4),
        "suspicious_api_hits": float(hits),
        "preload_hook_detected": hook_flag,
        "static_risk_score": round(float(risk_score), 4),
    }


def attach_static_features(
    synced_df: pd.DataFrame,
    session_binaries: Optional[Dict[int, Path]] = None,
    is_real_data: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    session_binaries = session_binaries or {}
    records: List[Dict] = []

    default_feats = {
        "binary_entropy": 6.0,
        "suspicious_api_hits": 0.0,
        "preload_hook_detected": 0.0,
        "static_risk_score": 0.05,
    }

    for sid, grp in synced_df.groupby("session_id"):
        sid_int = int(sid)
        path = session_binaries.get(sid_int)
        if path is not None and Path(path).exists():
            feats = audit_binary_file(Path(path))
        elif is_real_data:
            feats = dict(default_feats)
        else:
            feats = {
                "binary_entropy": float(rng.normal(6.5, 0.3)),
                "suspicious_api_hits": float(rng.integers(0, 3)),
                "preload_hook_detected": float(rng.integers(0, 2)),
                "static_risk_score": float(rng.uniform(0.0, 0.3)),
            }

        records.append({
            "session_id": sid_int,
            **feats,
        })

    feats_df = pd.DataFrame(records)
    if feats_df.empty:
        for c in default_feats:
            if c not in synced_df.columns:
                synced_df[c] = 0.0
        return synced_df

    merged = synced_df.merge(feats_df, on="session_id", how="left")
    for c in default_feats:
        merged[c] = merged[c].fillna(0.0)
    return merged
