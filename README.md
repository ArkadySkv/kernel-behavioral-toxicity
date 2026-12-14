# Kernel-Level Behavioral Microstructure & Neuro-Symbolic TDA

[![DOI](https://zenodo.org)](https://zenodo.org)
[![DOI](https://zenodo.org)](https://zenodo.org)
[![DOI](https://zenodo.org)](https://zenodo.org)
[![License: MIT + CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2B%20CC--BY--4.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)
[![Rust ABI](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](rust/telemetry_schema.rs)

Cross-kernel behavioral anomaly framework (Linux `eBPF` + Windows `ETW`) for real-time bot detection. Three papers, one repository.

---

## Three Papers (Zenodo DOIs)

### Paper 1 — Baseline: Euclidean TDA + LightGBM
**DOI:** [10.5281/zenodo.25082033](https://zenodo.org/records/25082033) (v2, 2026-12-12)

- **Method:** Causal `ASOF JOIN` (Δ=500ms), Euclidean $H_0/H_1$ TDA, neuro-symbolic guardrails, dynamic calibration (Cartea 2026).
- **Results (N=60 Linux + 60 Windows):** Linux session AUC **0.9160** (TPR 100%), Windows **0.7117** (TPR 78.95%).
- **Key contribution:** Cross-kernel telemetry → session-level TDA → real-time bot detection.

### Paper 2 — Advanced Features: Fisher-Rao + Path Signatures
**DOI:** [10.5281/zenodo.25145151](https://zenodo.org/records/25145151) (v2, 2026-12-13)

- **Method:** Fisher-Rao (Amari §3.4), time-augmented Path Signatures (Chevyrev §2–4), Persistent Laplacian (Memoli §2–3), Mahalanobis (rejected).
- **Results (N=60+60):** Fisher-Rao Linux **0.8677** (+0.045, session-level p=0.32, n.s.), PathSig Windows **0.7172** (+0.045, p=0.10, n.s.), Laplacian Linux **0.8129** (−0.009, p=0.69, worse).
- **Key contribution:** Honest negative result — effect sizes are real, sample too small for significance.

### Paper 3 — ZigZag Persistence via FastZigzag
<<<<<<< HEAD
**DOI:** [10.5281/zenodo.25184426](https://zenodo.org/records/25184426) (v1, 2026-12-14)
=======
**DOI:** [10.5281/zenodo.25184426](https://zenodo.org/records/25177879) (v1.0, 2026-12-14)
>>>>>>> 499ca49 (docs: fix MathJax in README, sync Paper 3 DOI, and add interactive notebooks)

- **Method:** ZigZag persistence (Carlsson & de Silva 2010) on sliding-window point clouds, implemented via **FastZigzag** (`fzz`, Dey & Hou 2022, up to 873× faster than Dionysus 2).
- **Results:**
  - **Linux (N=200):** AUC **0.9650** (+0.069, session-level DeLong $z=2.28$, $p=0.023$).
  - **Windows (N=60):** AUC **0.8130** (+0.141, $z=3.80$, $p=1.4\times10^{-4}$).
  - **Event-rate control:** 0.8683 (Linux), 0.6097 (Windows) — proves topology, not tempo.
- **Key contribution:** ZigZag is the strongest single feature across OSes, narrowing the cross-OS gap from 0.22 to 0.15.

---

## Formula-to-Code Traceability

| Component | Paper | Code |
|---|---|---|
| Causal stream sync ( $\tau^* = \max\lbrace \tau_j \le t_i \rbrace$ ) | P1 | `src/feature_pipeline.py` (ASOF JOIN) |
| IRQ Ratio | P1 | `src/feature_pipeline.py` |
| Euclidean $H_0/H_1$ MST | P1 | `src/feature_pipeline.py` |
| Fisher-Rao (symmetric KL) | P2 | `src/advanced_topology.py` (Amari §3.4) |
| Path Signatures (level-2, time-aug) | P2 | `src/advanced_topology.py` (Chevyrev §2–4) |
| Persistent Laplacian | P2 | `src/advanced_topology.py` (Memoli §2–3) |
| ZigZag (FastZigzag) | P3 | `src/zigzag_persistence.py` (Dey & Hou 2022) |
| Session-level DeLong | P2, P3 | `src/run_advanced_benchmark.py` |

---

## Interactive Notebooks

- `notebooks/01_paper1_asof_euclidean_tda.ipynb` — Causal ASOF JOIN, Euclidean $H_0/H_1$ MST & LightGBM baseline (`Paper 1`).
- `notebooks/02_paper2_fisher_rao_path_signatures.ipynb` — Fisher-Rao, Path Signatures & Persistent Laplacian power audit (`Paper 2`).
- `notebooks/03_paper3_fastzigzag_cross_os.ipynb` — FastZigzag (`fzz`) barcodes, DeLong tests & event-rate controls (`Paper 3`).

## Quickstart

```bash
# 1. Build Rust C-ABI + symbolic invariants
cd rust && cargo test && cd ..

# 2. Paper 1 benchmark (Paper 1, baseline)
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_benchmark.py

# 3. Paper 2 benchmark (Fisher-Rao, PathSig, Laplacian)
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_advanced_benchmark.py

# 4. Paper 3 benchmark (ZigZag via fzz)
# First build fzz (see paper3/README.md)
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_advanced_benchmark.py
