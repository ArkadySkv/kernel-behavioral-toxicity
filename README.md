cat > README.md << 'MDEOF'
# Kernel-Level Behavioral Microstructure & Neuro-Symbolic TDA

[![Paper 1](https://img.shields.io/badge/Paper1-10.5281%2Fzenodo.25112177-blue)](https://zenodo.org/records/25112177)
[![Paper 2](https://img.shields.io/badge/Paper2-10.5281%2Fzenodo.25177879-blue)](https://zenodo.org/records/25177879)
[![Paper 3](https://img.shields.io/badge/Paper3-10.5281%2Fzenodo.25184426-blue)](https://zenodo.org/records/25184426)
[![Paper 4](https://img.shields.io/badge/Paper4-10.5281%2Fzenodo.25665588-blue)](https://zenodo.org/records/25665588)
[![Paper 5](https://img.shields.io/badge/Paper5-10.5281%2Fzenodo.25665589-blue)](https://zenodo.org/records/25665589)
[![License](https://img.shields.io/badge/License-MIT%20%2B%20CC--BY--4.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Rust 1.75+](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](https://www.rust-lang.org/)

Cross-kernel behavioral anomaly framework (Linux `eBPF` + Windows `ETW`) for real-time bot detection. Five papers, one repository.

## Five Papers (Zenodo DOIs)

### Paper 1 — Baseline: Euclidean TDA + LightGBM
**DOI:** [10.5281/zenodo.25112177](https://zenodo.org/records/25112177)  
**Method:** Causal `ASOF JOIN` (Δ=500ms), Euclidean $H_0/H_1$ TDA, neuro-symbolic guardrails, asymmetric Bayes gating.  
**Results** (N=60 Linux + 60 Windows): Linux session AUC 0.9160 (TPR 100%), Windows 0.7117 (TPR 78.95%).  
**Key contribution:** Cross-kernel telemetry → session-level TDA → real-time bot detection.

### Paper 2 — Advanced Features: Fisher-Rao + Path Signatures
**DOI:** [10.5281/zenodo.25177879](https://zenodo.org/records/25177879)  
**Method:** Fisher-Rao (Amari §3.4), time-augmented Path Signatures (Chevyrev §2–4), Persistent Laplacian (Memoli §2–3), Mahalanobis (rejected).  
**Results** (N=60+60): Fisher-Rao Linux 0.8677 (p=0.32, n.s.), PathSig Windows 0.7172 (p=0.10, n.s.), Laplacian Linux 0.8129 (−0.009, worse).  
**Key contribution:** Honest negative result — effect sizes are real, sample too small for significance.

### Paper 3 — ZigZag Persistence via FastZigzag
**DOI:** [10.5281/zenodo.25184426](https://zenodo.org/records/25184426)  
**Method:** ZigZag persistence (Carlsson & de Silva 2010) on sliding-window point clouds, implemented via FastZigzag (`fzz`, Dey & Zhou 2022, SoCG, up to 873× faster than Dionysus 2).  
**Results:**
- Linux (N=200): AUC 0.9650 (+0.069, session-level DeLong $z=2.28$, $p=0.023$).
- Windows (N=60): AUC 0.8130 (+0.141, $z=3.80$, $p=1.4\times10^{-4}$).
- Event-rate control: 0.8683 (Linux), 0.6097 (Windows) — proves topology, not tempo.  
**Key contribution:** ZigZag is the strongest single feature across OSes, narrowing the cross-OS gap from 0.22 to 0.15.

### Paper 4 — Copula-Nuisance Invariance (Cross-OS)
**DOI:** [10.5281/zenodo.25665588](https://zenodo.org/records/25665588)  
**Method:** Nuisance-group formalism $\mathcal{G}$ = {monotone clock maps} × {affine rescalings} × {sparse bursts}; Gaussian copula transform (Sklar 1959); kernel-side MAD censoring; blind $K$-shot calibration; per-OS provenance firewall.  
**Results** (265 Linux + 249 Windows SHA-256-verified sessions):
- **Negative:** seven post-hoc harmonizers cap at AUC ≈ 0.70 cross-OS (gap is joint/contamination structure, not location-scale).
- **Positive:** action-stream invariants transfer at AUC 1.0000 (FPR 0.022–0.131) without alignment.
- **Asymmetry:** $K^\ast=8$ human sessions close Windows→Linux (FPR 0.098); Linux→Windows stays FPR 0.222 at $K=32$ (CFS vs. registry-burst scheduler architecture).
- **Scale** (synthetic, labeled): 10M sessions × 10 platforms — 239,901 sessions/s, 192 B/session, cross-platform AUC ≥ 0.9999.
- **Permutation control** 0.5695 closes the leakage audit.  
**Key contribution:** invariance-by-construction beats post-hoc harmonization; onboarding a new platform = $K^\ast$ benign traces + a manifest clock-spec entry, no retraining.

### Paper 5 — Runtime-Invariant Behavioral Detection (Browser Telemetry)
**DOI:** [10.5281/zenodo.25665589](https://zenodo.org/records/25665589)  
**Method:** Nuisance-group formalism ported to browser runtimes (V8/SpiderMonkey); L0 MAD censoring on log inter-event intervals; L1 scale-free/rank invariants; L2 Gaussian copula transform; L3 provenance cascade; **measurement-channel audit** (Proposition 1: rank-entropy is deterministic function of event count); Sentinel plugin framework.  
**Results** (2,143 SHA-256-verified traces across 5 corpora):
- **Binary detection (honest):** AUC 0.993 (grouped CV, all 30-dim) → 0.921 (grouped CV, clean 26-dim after clock removal, Δ = −0.072).
- **Cross-runtime transfer:** V8→SpiderMonkey AUC 0.830 (small corpus); 0.502 (chance, $p=0.461$, $n_{SM}=463$); 0.872 (with target-side $K$-shot + CORAL calibration).
- **Clock-leakage audit:** multiclass macro-F1 collapses from 0.885 to 0.475 ($\Delta = +0.410$) after removing pseudo-entropy features ($H_{\mathrm{rank}}$, $call\_H$) and clock features ($ts\_mean$, $ts\_std$); clock-only features alone reach AUC 0.999 — quantifying exactly which claims survive honest evaluation.
- **Sentinel framework:** 6/6 validation scenarios, zero FP/FN on defined signatures (CWE-94, CWE-79, CWE-400, CWE-1321).
- **Per-class F1** (clean 26-dim, variant-grouped CV): CWE-400: 0.902, CWE-79: 0.720, CWE-1321: 0.433, CWE-94: 0.233.  
**Key contribution:** measurement-channel audit quantifies exactly which claims survive honest evaluation; first runtime-agnostic behavioral detector for JavaScript with honest limitations disclosed.

## Formula-to-Code Traceability

| Component | Paper | Code |
|-----------|-------|------|
| Causal stream sync (ASOF JOIN, Δ=500ms) | P1 | `src/feature_pipeline.py` |
| IRQ ratio, sched queue depth | P1 | `src/feature_pipeline.py` |
| Euclidean $H_0/H_1$ MST | P1 | `src/feature_pipeline.py` |
| Fisher-Rao (symmetric KL) | P2 | `src/advanced_topology.py` |
| Path Signatures (level-2, time-aug) | P2 | `src/advanced_topology.py` |
| Persistent Laplacian | P2 | `src/advanced_topology.py` |
| ZigZag (FastZigzag) | P3 | `src/zigzag_persistence.py` |
| Session-level DeLong | P2, P3 | `src/run_advanced_benchmark.py` |
| MAD censoring (kernel-side L0) | P4 | `paper4/block90.py` |
| Rank/scale-free invariants (L1) | P4 | `paper4/block90.py` |
| Gaussian copula + K-shot + guard | P4 | `paper4/kshot.py`, `paper4/bidirectional_calib.py` |
| 10M streaming design test | P4 | `paper4/ten_million_streaming.py` |
| Runtime nuisance group (GC/JIT/DOM) | P5 | `paper5/d4_unified_cross_runtime.py` |
| MAD censoring on log intervals (L0) | P5 | `paper5/d12_clock_invariant_evaluation.py` |
| Copula transform + GroupKFold | P5 | `paper5/d11_rigorous_evaluation.py` |
| Sentinel plugin framework | P5 | `paper5/d20_final_validated.py` |
| Clock-leakage audit (Proposition 1) | P5 | `paper5/d12_clock_invariant_evaluation.py` |

## Interactive Notebooks

- `notebooks/01_paper1_asof_euclidean_tda.ipynb` — Causal ASOF JOIN, Euclidean $H_0/H_1$ MST & LightGBM baseline (Paper 1).
- `notebooks/02_paper2_fisher_rao_path_signatures.ipynb` — Fisher-Rao, Path Signatures & Persistent Laplacian power audit (Paper 2).
- `notebooks/03_paper3_fastzigzag_cross_os.ipynb` — FastZigzag (`fzz`) barcodes, DeLong tests & event-rate controls (Paper 3).
- `notebooks/04_paper4_copula_invariance.ipynb` — kernel-side L0, rank invariance check, copula + K-shot curve, permutation control (Paper 4).
- `notebooks/05_paper5_e2e_real_data_demo.ipynb` — real-data walkthrough: load 604 CDP traces, copula transform, binary/multiclass CV, Sentinel demo (Paper 5).

## Quickstart

```bash
# 1. Build Rust C-ABI + symbolic invariants
cd rust && cargo test && cd ..

# 2. Paper 1 benchmark (baseline)
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_benchmark.py

# 3. Paper 3 benchmark (ZigZag via fzz — build fzz first, see paper3/README.md)
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_advanced_benchmark.py

# 4. Paper 4 (kernel-side L0, K-shot, 10M design test, figures)
python3 paper4/block90.py
python3 paper4/kshot.py
python3 paper4/ten_million_streaming.py
python3 paper4/fix_figures.py

# 5. Paper 5 (browser runtime, clock-leakage audit, Sentinel)
python3 paper5/recon.py                    # provenance audit (read-only)
python3 paper5/finalize_prose.py           # regenerate fig5 from archive
python3 paper5/d20_final_validated.py      # Sentinel demo (6/6, zero FP/FN)
python3 paper5/d12_clock_invariant_evaluation.py  # clock-leakage audit
jupyter notebook notebooks/05_paper5_e2e_real_data_demo.ipynb
