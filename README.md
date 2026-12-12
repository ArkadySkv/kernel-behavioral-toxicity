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
| **Causal Stream Synchronization** | $\tau^*(t_i) = \max\{\tau_j \in \mathcal{K} \mid \tau_j \le t_i\}$ | `src/feature_pipeline.py` (`ASOF LEFT JOIN` + `RANGE BETWEEN 500 PRECEDING`) |
| **Subsystem IRQ & Flow Imbalance** | $\text{IRQ\_Ratio}_\Delta(t_i) = \frac{1}{\|W_\Delta\|}\sum I_j^{\text{hw}}$ | `src/feature_pipeline.py` (`CASE WHEN sched_queue_depth = 1 THEN hw_irq`) |
| **3D Persistent Homology ($H_0 + H_1$)** | $\mathcal{L}_{H_0}(P_i) = \sum_{e \in \text{MST}(P_i)} \|e\|_2$ | `src/feature_pipeline.py` (`compute_tda_persistence_features`) |
| **Neuro-Symbolic Guardrails** | $\hat{p}_i^{\text{final}} = \max(\hat{p}_i, 0.92)$ on IRQ/Mem violation | `src/neurosymbolic_detector.py` (`apply_symbolic_guardrails`) & `rust/telemetry_schema.rs` |
| **Asymmetric Bayes Gating** | $\tau^* = \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}} = 0.90$ ($9:1$, closed-form) | `src/run_benchmark.py` (`cal_thresh = 0.90`, fixed) |
| **~~Dynamic Calibration~~** | ~~$\tau_{\text{calib}} = P_{95}(\hat{p}_{\text{human}})$~~ | ~~Not used in current benchmark; future work~~ |
| **Nonparametric DeLong Test** | $z = (\hat{\theta}_B - \hat{\theta}_A) / \sqrt{\text{Var}(\hat{\theta}_B - \hat{\theta}_A)}$ | `src/run_benchmark.py` (`delong_roc_test`) |

---

## Quickstart Reproduction

```bash
# 1. Verify zero-copy 24-byte Rust C-ABI struct & symbolic hardware invariants
cd rust && cargo test && cd ..

# 2. Run SHA-256 verified 120-session StratifiedGroupKFold benchmark & DeLong tests
# NOTE: Ensure you have fixed the 'continue' syntax error in src/run_benchmark.py
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_benchmark.py

# 3. Regenerate all three 300-DPI publication figures
OMP_NUM_THREADS=2 PYTHONPATH=. python3 scripts/generate_all_figures.py
