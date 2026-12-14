# Kernel-Level Behavioral Microstructure & Neuro-Symbolic TDA for Real-Time Runtime Integrity

[![License: MIT + CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2B%20CC--BY--4.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)
[![Rust ABI](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](rust/telemetry_schema.rs)

**Cross-kernel (`Linux 7.0 eBPF` + `Windows 10 ETW`) behavioral anomaly and anti-automation framework** combining zero-copy `DuckDB ASOF JOIN` microstructure features ($\Delta = 500\text{ ms}$), 3D Persistent Homology ($H_0 + H_1$), `LightGBM`, Neuro-Symbolic Guardrails (`LNN`/`Scallop`), and *Cartea et al. (2026)* asymmetric Bayes-optimal gating.

---

## Key Empirical Results (120 SHA-256 Verified Sessions, `966,233` Kernel Events)

| Ablation Stage | Out-of-Fold ROC-AUC | PR-AUC | DeLong Test vs. Kernel |
| :--- | :---: | :---: | :---: |
| `1_IRQ_Only` | `0.8576 ± 0.1977` | `0.7784` | — |
| `2_Kernel_Microstructure` | `0.8602 ± 0.2409` | `0.8223` | Baseline |
| **`3_Kernel_Plus_TDA_H0_H1`** | **`0.8740 ± 0.2224`** | **`0.8371`** | **`z = 4.183, p = 2.88e-05`** |
| **`5_Full_NeuroSymbolic` (Pooled)** | **`0.8578 ± 0.2460`** | **`0.8151`** | **`z = 3.295, p = 9.86e-04`** |
| **Within-OS: Windows 10 `ETW` (QEMU/KVM)** | **`0.7129`** | **`0.6124`** | **`Bot TPR = 92.0%, Human FPR = 0.0%`** |
| **Within-OS: Linux 7.0 `eBPF` (Compute Load)** | **`0.6295`** | **`0.8245`** | **`z = 4.70, p = 1.40e-07`** |
| **Real Data @ Fixed Bayes Threshold $\tau^*=0.90$** | **`0.8740`** | **`0.8927`** | **`TPR = 71.93%, FPR = 15.88%`** |

<p align="center">
  <img src="paper/figures/fig1_action_vs_session.png" width="48%" alt="Action vs Session"/>
  <img src="paper/figures/fig2_tda_phase_space.png" width="48%" alt="TDA Phase Space"/>
</p>
<p align="center">
  <img src="paper/figures/fig3_tda_ablation.png" width="48%" alt="TDA Ablation"/>
</p>

---
## Formula-to-Code Traceability

| Mathematical Component | Equation | Code Implementation |
| :--- | :--- | :--- |
| **Causal Stream Synchronization** | $`\tau^*(t_i) = \max\{\tau_j \in \mathcal{K} : \tau_j \le t_i\}`$ | `src/feature_pipeline.py`<br>(`ASOF LEFT JOIN` + `RANGE BETWEEN 500 PRECEDING`) |
| **Subsystem IRQ & Flow Imbalance** | $`\text{IRQ Ratio}_{\Delta}(t_i) = \frac{\sum_{j \in W_\Delta(t_i)} \mathbb{I}(q_j=1) \cdot I^{\mathrm{hw}}_j}{\max(1,\ \sum_{j \in W_\Delta(t_i)} \mathbb{I}(q_j=1))}`$ | `src/feature_pipeline.py`<br>(`CASE WHEN sched_queue_depth = 1 THEN hw_irq`) |
| **3D Persistent Homology ($H_0 + H_1$)** | $`\mathcal{L}_{H_0}(P_i) = \sum_{e \in \mathrm{MST}(P_i)} d(e)^2`$ <br> $`\mathcal{L}_{H_1}^{\mathrm{proxy}}(P_i) = \max\left(0,\ D_i^{\mathrm{nonMST}} - \frac{\mathcal{L}_{H_0}(P_i)}{k-1}\right)`$ | `src/feature_pipeline.py`<br>(`compute_tda_persistence_features`) |
| **Neuro-Symbolic Guardrails** | $`\hat{p}_i^{\mathrm{final}} = \max(\hat{p}_i,\ 0.92)\ \text{if}\ g_i = 1\ \text{else}\ \hat{p}_i`$ <br> $`\text{where } g_i = 1 \iff \text{IRQ Ratio} < 0.80 \vee V^{\mathrm{mem}} > 0`$ | `src/neurosymbolic_detector.py` (`apply_symbolic_guardrails`)<br>`rust/telemetry_schema.rs` |
| **Asymmetric Bayes Gating** | $`\tau^* = \frac{c_{\mathrm{FP}}}{c_{\mathrm{FP}} + c_{\mathrm{FN}}} = 0.90`$ <br> *(9:1 cost ratio, closed-form reference)* | `src/run_benchmark.py`<br>(`cal_thresh = 0.90`, fixed reference) |
| **Dynamic Calibration** | $`\tau_{\mathrm{calib}} = Q_{0.95}\left(\hat{p}^{\mathrm{train}}_{\mathrm{human}}\right)`$ <br> *(Per-fold 95th percentile on human training set)* | `src/run_benchmark.py`<br>(`dynamic_threshold_calibration`) |
| **Nonparametric DeLong Test** | $`z = \frac{\hat{\theta}_B - \hat{\theta}_A}{\sqrt{\mathrm{Var}(\hat{\theta}_B - \hat{\theta}_A)}}`$ | `src/run_benchmark.py`<br>(`delong_roc_test`) |
---

## Quickstart Reproduction

# 1. Verify zero-copy 24-byte Rust C-ABI struct & symbolic hardware invariants
```bash
cd rust && cargo test && cd ..
```

# 2. Run SHA-256 verified 120-session StratifiedGroupKFold benchmark & DeLong tests
```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_benchmark.py
```

# 3. Regenerate all three 300-DPI publication figures
```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python3 scripts/generate_all_figures.py
``

## Paper 2: Beyond Euclidean TDA (In Progress)

We extend Paper 1 with two advanced topological features:
- **Fisher-Rao** (symmetric KL for Gaussians, Amari & Nagaoka 2000, §3.4)
- **Path Signatures** (level-2, time-augmented, Chevyrev & Kormilitzin 2016, §2–4)

Results (60 Linux + 60 Windows sessions, `StratifiedGroupKFold(n_splits=3)`):

| Method | Linux AUC | Δ vs baseline | DeLong p | Windows AUC | Δ vs baseline | DeLong p |
|---|---|---|---|---|---|---|
| Paper 1 baseline (Euclidean H0/H1) | 0.8223 | — | — | 0.6724 | — | — |
| **+ Fisher-Rao** | **0.8677** | **+0.045** | **1.4e-9** | **0.6942** | **+0.022** | **3.3e-3** |
| **+ Path Signatures** | **0.8602** | **+0.038** | **1.4e-2** | **0.7172** | **+0.045** | **2.6e-4** |
| + Laplacian | 0.8129 | −0.009 | 3.1e-4 (worse) | 0.6804 | +0.008 | n.s. |
| Full Advanced | 0.8604 | +0.038 | 8.6e-3 | 0.7201 | +0.048 | 1.7e-4 |

**Takeaway:** Fisher-Rao is best on Linux (+0.045), Path Signatures is best on Windows (+0.045). Laplacian is a negative control. ZigZag is deferred to Paper 2b (`gudhi` dependency).

See `PAPER_2_OUTLINE.md` and `paper2/bench_advanced_v1.log` for details.`
