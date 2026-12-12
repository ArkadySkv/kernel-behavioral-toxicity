# Architectural & Empirical Decisions Log (`LESSONS.md` Audit)

## 1. Multi-Session Distribution Spread (`L1`)
- **Decision:** Evaluated across **20 distinct SHA-256 verified sessions** (`10` Linux 7.0 `eBPF` sessions + `10` Windows 10 Build 19045 `ETW` sessions; kernel events and action counts auto-regenerated post-`v3.0.0-paper1`) using `StratifiedGroupKFold(n_splits=3)` grouped strictly by `session_id`, reporting `mean ± std` rather than single-split point estimates.

## 2. Label Provenance & Monotonic Alignment (`L2`, `L3`)
- **Decision:** Unified Linux (`eBPF`) and Windows (`ETW`) collection inside `collector/record_session.py` (`v3.0.0-paper1`), aligning streams via `time.perf_counter_ns()` (`CLOCK_MONOTONIC` / `QPC`) and stamping every session with Git commit hash, kernel release, SHA-256 manifest (`data/raw/*_manifest.json`), and a normalized `workload_semantic` field (`system_calm` / `system_stress` / `nlp_build_stress`) that decouples raw workload names from physical semantics.

## 3. Loud Failures & Telemetry Drop Counters (`L4`, `L6`, `L7`)
- **Decision:** Enforced zero silent overwrites (`--force` required), `eBPF` perf-buffer drop counters (`lost_cb`, `Lost=0` across all sessions), empty-stream aborts (`L7`), and automated SHA-256 verification (`load_verified_raw_sessions`) prior to DuckDB ingestion.

## 4. Subsystem Decoupling & Asymmetric Bayes Gating (`L8`, `L9`)
- **Decision:** Decoupled HID/`evdev` input ratios (`sched_queue_depth == 1`) from high-frequency `sched_switch` context switches in `src/feature_pipeline.py`, and replaced symmetric `0.50` cutoffs with *Cartea et al. (2023, Sec. 3)* asymmetric cost-optimal gating ($\tau^* = \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}} = 0.90$, $c_{\text{FP}} : c_{\text{FN}} = 9 : 1$) fitted strictly on training folds.

## 5. Windows Kernel ETW Scope (`M2`, `M5` — v3.0.0-paper1)
- **Decision:** Restored `Microsoft-Windows-Win32k` ETW provider and mapped cross-process `ReadProcessMemory` to a live victim process (`notepad.exe` / `calc.exe` / `mspaint.exe`) inside `_emit_mem_read_pulse`. **Rationale:** Without these two data-quality fixes, Windows kernel ETW yields `hw_irq = 1` and `mem_read_bytes = 0` universally, collapsing any discriminative signal to pure background-process volume bias. Both fixes fall under Paper 1 *data quality*, not Paper 2 *novel mathematics* (path signatures, time-augmentation, persistent Laplacians remain Paper 2).

## 6. Leakage Audit & Feature Hygiene (`M6`, `L10`, `L11` — v3.0.0-paper1)
- **Decision:** Removed `net_jitter_ms` from the `1_IRQ_Only` ablation stage in `src/run_benchmark.py` — this action-stream feature inflated Windows-only ROC-AUC to `0.999` via trivial class separation, not kernel signal. Replaced absolute `event_burst_500ms` counts with rate-based `event_rate_hz` (events/sec) to eliminate a ~45× volume bias between human desktop and idle-bot sessions.
- **Pooling gate (`C3`):** When `len(os_tags) > 1`, the benchmark skips cross-OS pooling — per-OS cohort results (`LINUX_CALM`, `LINUX_STRESS`, `WINDOWS_CALM`, `WINDOWS_STRESS`) are reported independently to avoid OS-specific feature leakage (`hw_irq` semantics differ by design).

## 7. Scope Discipline (`M1`, `M4`)
- **Decision:** Parked `Sym3D` (`ELF`/`PE`/`Mach-O` 3D symbolic execution) strictly in `docs/` until Paper 1 (`kernel-behavioral-toxicity`) is submitted. Explicitly separated bare-metal Linux compute-load vs. desktop workloads and QEMU/KVM Windows 10 guest workloads in Section 4.
