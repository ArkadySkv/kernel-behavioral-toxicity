"""
src/zigzag_persistence.py — ZigZag persistence via FastZigzag (fzz, ESA 2022).

Formula provenance:
- Dey & Hou (2022), "Fast Computation of Zigzag Persistence", ESA 2022.
- Carlsson & de Silva (2010), "Zigzag Persistence", FoCM 10(4), sec. 2-3.

Known binding layout on this machine: 'fzz' is a pybind11 extension module
whose class is the nested attribute fzz.fzz (class named 'fzz' with method
compute_zigzag(filtration)); filtration is [('i', [j]) / ('d', [j]), ...],
bars are (birth_step, death_step, dim) with 0-based step indices.
"""

import importlib
import numpy as np

_FZZ_STATE = {"cls": None, "err": None, "loaded": False}


def _extract_cls(obj):
    """Extract the binding class from a module or a nested attribute."""
    if isinstance(obj, type):
        return obj
    if obj is None:
        return None
    for name in ("fzz", "FastZigzag", "pyfzz", "FastZigZag"):
        cand = getattr(obj, name, None)
        if isinstance(cand, type):
            return cand
    return None


def _load_fzz_class():
    """Resolve the FastZigzag binding without assuming a module layout."""
    if _FZZ_STATE["loaded"]:
        return _FZZ_STATE["cls"]
    _FZZ_STATE["loaded"] = True
    attempts = []

    # 1) top-level 'fzz' extension module; class lives in attribute fzz.fzz
    try:
        mod = importlib.import_module("fzz")
        cls = _extract_cls(mod) or _extract_cls(getattr(mod, "fzz", None))
        if cls is not None:
            _FZZ_STATE["cls"] = cls
            return cls
        attempts.append(
            f"fzz: no class in dir="
            f"{[a for a in dir(mod) if not a.startswith('_')]}"
        )
    except Exception as exc:
        attempts.append(f"fzz: {exc}")

    # 2) alternative binding names (pyfzz from fzz_clean, fzzpy, ...)
    for modname in ("pyfzz", "fzzpy"):
        try:
            mod = importlib.import_module(modname)
            cls = _extract_cls(mod) or _extract_cls(getattr(mod, modname, None))
            if cls is not None:
                _FZZ_STATE["cls"] = cls
                return cls
            attempts.append(f"{modname}: no class")
        except Exception as exc:
            attempts.append(f"{modname}: {exc}")

    _FZZ_STATE["err"] = "; ".join(attempts)
    return None


def _compute_bars(cls, filtration):
    """Call the binding, tolerating ctor-arg / method-name variations."""
    methods = ("compute_zigzag", "compute_zigzag_barcodes")
    try:
        inst = cls()
    except TypeError:
        inst = cls(filtration)
        for attr in methods:
            fn = getattr(inst, attr, None)
            if callable(fn):
                return fn()
        raise RuntimeError(
            "binding exposes no compute method; dir="
            f"{[a for a in dir(inst) if not a.startswith('_')]}"
        )
    for attr in methods:
        fn = getattr(inst, attr, None)
        if callable(fn):
            return fn(filtration)
    raise RuntimeError(
        "binding exposes no compute method; dir="
        f"{[a for a in dir(inst) if not a.startswith('_')]}"
    )


def _normalize_bars(bars):
    """Return [(birth_idx, death_idx, dim), ...] regardless of tuple order."""
    if not bars:
        return []

    def as_A(x):   # documented order (b, d, p)
        return (int(x[0]), int(x[1]), int(x[2]))

    def as_B(x):   # alternative order (p, b, d)
        return (int(x[1]), int(x[2]), int(x[0]))

    ok_A = all(as_A(b)[0] <= as_A(b)[1] and as_A(b)[2] <= 2 for b in bars)
    ok_B = all(as_B(b)[0] <= as_B(b)[1] and as_B(b)[2] <= 2 for b in bars)
    fmt = as_A if ok_A else (as_B if ok_B else as_A)
    return [fmt(b) for b in bars]


def _window_events(window, ts, eps):
    """Build a valid simplex-wise zigzag filtration for one sliding window.

    Vertices/edges/triangles are born at the max of their members' normalised
    timestamps and all die at the window end (t = 1.0).  Sorting guarantees:
      - at the same timestamp, insertions go low-dim -> high-dim (faces first),
      - deletions go high-dim -> low-dim (cofaces first),
    which is what fzz requires ("boundary must be active before insertion";
    symmetrically, cofaces must be gone before a face is removed).
    """
    k = window.shape[0]
    ts = np.asarray(ts, dtype=float)
    ts_min, ts_max = float(ts.min()), float(ts.max())
    span = ts_max - ts_min
    # Scale births into [0, 1 - 1e-6] so that even the newest point of the
    # window is inserted (its birth is strictly below the death time 1.0).
    t = np.zeros(k) if span < 1e-6 else (ts - ts_min) / span * (1.0 - 1e-6)

    diff = window[:, None, :] - window[None, :, :]
    D = np.linalg.norm(diff, axis=-1)

    events = []

    def add(birth, death, dim, simplex):
        if birth < death - 1e-12:
            events.append((birth, 0, dim, simplex))
            events.append((death, 1, dim, simplex))

    for j in range(k):
        add(float(t[j]), 1.0, 0, (j,))

    for j in range(k):
        for l in range(j + 1, k):
            if D[j, l] < eps:
                add(float(max(t[j], t[l])), 1.0, 1, (j, l))

    for j in range(k):
        for l in range(j + 1, k):
            if D[j, l] >= eps:
                continue
            for m in range(l + 1, k):
                if D[l, m] < eps and D[j, m] < eps:
                    add(float(max(t[j], t[l], t[m])), 1.0, 2, (j, l, m))

    if not events:
        return [], []

    # insertions: dim ascending; deletions: dim descending
    events.sort(key=lambda ev: (ev[0], ev[1],
                                ev[2] if ev[1] == 0 else -ev[2],
                                ev[3]))
    filtration = [(("i" if ev[1] == 0 else "d"), list(ev[3])) for ev in events]
    step_times = [ev[0] for ev in events]
    return filtration, step_times


def compute_zigzag_features(X_windows, ts_windows, n_intervals=2, eps=2.0):
    """
    ZigZag persistence features on sliding-window point clouds.

    Args:
        X_windows: (n_windows, k, d) sliding windows of features.
        ts_windows: (n_windows, k) sliding windows of timestamps (action_ts_ms).
        n_intervals: number of top dims to summarise (H0 always, H1 if >= 2).
        eps: Rips threshold on raw feature distances. Pass None for an adaptive
             per-window threshold 1.5 * median of positive pairwise distances
             (recommended for unnormalised features).

    Returns:
        (n_windows, 2 * max(1, n_intervals)):
            [h0_count, h0_mean_len, h1_count, h1_mean_len, ...]
        Zeros if fzz is not importable.
    """
    n_windows = X_windows.shape[0]
    ncol = 2 * max(1, int(n_intervals))
    feats = np.zeros((n_windows, ncol))

    cls = _load_fzz_class()
    if cls is None:
        print("[ZIGZAG] fzz binding not importable; returning zeros. Detail:",
              _FZZ_STATE["err"])
        return feats

    for i in range(n_windows):
        try:
            window = np.asarray(X_windows[i], dtype=float)
            _eps = eps
            if _eps is None:
                diff = window[:, None, :] - window[None, :, :]
                D = np.linalg.norm(diff, axis=-1)
                pos = D[D > 0]
                _eps = 1.5 * float(np.median(pos)) if pos.size else 1.0
            filtration, step_times = _window_events(window, ts_windows[i], _eps)
            if not filtration:
                continue
            bars = _normalize_bars(_compute_bars(cls, filtration))
            m = len(step_times)
            h0_lens, h1_lens = [], []
            for b_idx, d_idx, dim in bars:
                b_idx = max(0, min(b_idx, m - 1))
                d_idx = max(0, min(d_idx, m - 1))
                length = max(0.0, float(step_times[d_idx] - step_times[b_idx]))
                if dim == 0:
                    h0_lens.append(length)
                elif dim == 1 and n_intervals > 1:
                    h1_lens.append(length)
            feats[i, 0] = len(h0_lens)
            feats[i, 1] = float(np.mean(h0_lens)) if h0_lens else 0.0
            if n_intervals > 1:
                feats[i, 2] = len(h1_lens)
                feats[i, 3] = float(np.mean(h1_lens)) if h1_lens else 0.0
        except Exception as exc:
            print(f"[ZIGZAG] window {i} failed: {exc}")
    return feats
