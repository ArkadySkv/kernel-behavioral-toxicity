# AUDIT.md — Zenodo v1.1 (Dynamic Calibration Correction)

**Date:** 2026-12-12
**Version:** 1.1
**Supersedes:** v1.0 (DOI: 10.5281/zenodo.25082033)
**Author:** Arkadii O. Skvortsov

---

## 1. Summary

Version 1.0 reported a real-world bot recall of 71.93% at 15.88% FPR under a fixed
Bayes-optimal threshold τ* = 0.90 (Cartea 2026, c_FP:c_FN = 9:1). During
post-publication review we discovered that the dynamic-calibration function was
**defined but never invoked** inside `run_ablation_cv`; the function was
hard-coded to `cal_thresh = 0.90`.

Version 1.1 corrects this bug and reports **honest, per-OS** numbers.

## 2. What changed

| Component | v1.0 | v1.1 |
|---|---|---|
| Threshold | Fixed `τ* = 0.90` | `τ_calib = Q₀.₉₅(p_human^train)` per fold |
| Calibration | not invoked | invoked in `run_ablation_cv` and `main()` |
| Reporting | single pooled number | per-OS (Linux eBPF, Windows ETW) |
| `main()` | `data/raw` only | `data/raw_linux` + `data/raw_win` |
| `oof_taus` | absent | written into `features_df` |

## 3. Reproduction

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python3 src/run_benchmark.py \
    > docs/bench_calib.log 2>&1
grep -A4 "SESSION-LEVEL AGGREGATION" docs/bench_calib.log
