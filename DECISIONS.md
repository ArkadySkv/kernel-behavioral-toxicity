# Architectural & Empirical Decisions Log (`LESSONS.md` Audit)

1. Multi-Session Distribution Spread (`L1`)
Decision: Evaluated across 20 distinct SHA-256 verified sessions (10 Linux 7.0 eBPF + 10 Windows 10 Build 19045 ETW; kernel events and action counts auto-regenerated post-v3.0.0-paper1) using StratifiedGroupKFold(n_splits=3) grouped strictly by session_id, reporting mean ± std rather than single-split point estimates.

2. Label Provenance & Monotonic Alignment (`L2`, `L3`)
Decision: Unified Linux (eBPF) and Windows (ETW) collection inside collector/record_session.py (v3.0.0-paper1), aligning streams via time.perf_counter_ns() (CLOCK_MONOTONIC / QPC) and stamping every session with Git commit hash, kernel release, SHA-256 manifest (data/raw/*_manifest.json), and a normalized workload_semantic field (system_calm / system_stress / nlp_build_stress) that decouples raw workload names from physical semantics.

3. Loud Failures & Telemetry Drop Counters (`L4`, `L6`, `L7`)
Decision: Enforced zero silent overwrites (--force required), eBPF perf-buffer drop counters (lost_cb, Lost=0 across all sessions), empty-stream aborts (L7), and automated SHA-256 verification (load_verified_raw_sessions) prior to DuckDB ingestion.

4. Subsystem Decoupling & Asymmetric Bayes Gating (`L8`, `L9`)
Decision: Decoupled HID/evdev input ratios (sched_queue_depth == 1) from high-frequency sched_switch context switches in src/feature_pipeline.py, and replaced symmetric 0.50 cutoffs with Cartea et al. (2023, Sec. 3) asymmetric cost-optimal gating (tau* = c_FP/(c_FP+c_FN) = 0.90, c_FP:c_FN = 9:1) fitted strictly on training folds.

5. Windows Kernel ETW Scope (`M2`, `M5` — v3.0.0-paper1)
Decision: Restored Microsoft-Windows-Win32k ETW provider and mapped cross-process ReadProcessMemory to a live victim process (notepad.exe / calc.exe / mspaint.exe) inside _emit_mem_read_pulse. Rationale: without these fixes Windows kernel ETW yields hw_irq=1 and mem_read_bytes=0 universally, collapsing discriminative signal to background-process volume bias. Both fixes are Paper 1 data quality, not Paper 2 mathematics.

6. Leakage Audit & Feature Hygiene (`M6`, `L10`, `L11` — v3.0.0-paper1)
Decision: Removed net_jitter_ms from the 1_IRQ_Only ablation stage (inflated Windows-only ROC-AUC to 0.999 via trivial class separation). Replaced absolute event_burst_500ms counts with rate-based event_rate_hz to eliminate ~45x volume bias. Pooling gate (C3): when len(os_tags)>1 the benchmark skips cross-OS pooling; per-OS cohorts (LINUX_CALM, LINUX_STRESS, WINDOWS_CALM, WINDOWS_STRESS) reported independently.

7. Scope Discipline (`M1`, `M4`)
Decision: Parked Sym3D (ELF/PE/Mach-O 3D symbolic execution) strictly in docs/ until Paper 1 submitted. Explicitly separated bare-metal Linux compute-load vs desktop workloads and QEMU/KVM Windows 10 guest workloads in Section 4.

8. Paper 2 Scope (`M7` — v1.0-paper2)
Decision: Paper 2 tests Fisher-Rao (symmetric KL, Amari §3.4) and Path Signatures (level-2, time-augmented, Chevyrev §2–4). Persistent Laplacian (Memoli §2–3) tested as negative control (degrades Linux AUC by -0.009, p=3.1e-4). Full Advanced tested but not recommended (collinearity). ZigZag persistence and Persistent Laplacian on Windows deferred to Paper 2b (separate DOI). Results (60 Linux + 60 Windows): paper2/bench_advanced_v1.log.

9. Paper 4 Spike Harness Audit (v1–v10, 2026-12-24/25)
Decision: All cross-OS experiments run ONLY through repo-verified ETL (load_verified_raw_sessions -> build_features -> attach_static_features -> select_features). Custom loaders are forbidden. Bugs found and fixed in spike wrappers, NOT in data: (a) unit heuristic misread Windows Unix-ms (~1.797e12) as ns, scaling intervals 1000x (mu=-6.83 artifact); (b) groupby(session_id) merged same-numbered sessions across OS -> composite key os_tag_session_id mandatory; (c) 140 Linux sessions (campaign 12-14, s560-s739) lacked manifests -> generated via scripts/gen_missing_manifests.py (never overwrites); (d) guardrail floor acted as perfect classifier on honest provenance, masking statistical layer -> --noguard evaluation mode added; (e) within-OS train==test in-sample leak -> explicit half-split.
Rationale: every "AUC=1.0 everywhere" episode traced to harness, never to data or to published Papers 1-3.

10. Cross-OS Verdict (first VALID run, n=260: linux 200 / win 60)
Decision: Seven harmonization modes tested on session-level TDA features with Cartea P95 threshold. linux->win10: raw 0.4928, combat_sup 0.6938 (TPR .263 @ FPR 0), combat_unsup 0.6250, shrink 0.3457, tca 0.4779, ot_sup 0.4587, ot_unsup 0.4635. win10->linux: raw 0.5204, combat_sup 0.7003 (TPR .492 @ FPR .275), combat_unsup 0.5816, shrink 0.5542, tca 0.6767 (TPR 0), ot_sup 0.6389, ot_unsup 0.6494. Within-linux 1.000 (tca 0.9652). Within-win10: raw 0.8295 (TPR .289), shrink 1.0000 (TPR 1.000 @ FPR .091), tca 0.8475 (TPR .553 @ FPR .136).
Conclusion: cross-OS gap is NOT a location-scale batch effect (ComBat caps at ~0.70) and NOT a monotone marginal distortion (OT ~ chance). It lives in joint/contamination structure. No mode is deployable cross-OS; per-OS model + shrink + Cartea calibration IS product-grade (1.00/1.00). Paper 4 claims zero-label cross-OS as research target, per-OS deployment as engineering baseline.

11. Small-Sample Stabilization (positive result)
Decision: Bayesian shrinkage of session means toward train-human prior, x_shr=(n*x+n0*m0)/(n+n0), n0=20. Win10 within-OS AUC 0.8295->1.0000, TPR 0.289->1.000 at unchanged FPR 0.091; linux unchanged 1.000. Diagnosis: win sessions median 28 actions vs linux 84; noisy mu/sig estimates at small n are the Windows deficit, not domain shift. Shrinkage is Paper 4's positive half.

12. Noise Annihilation Architecture + Label Firewall
Decision: Four layers, in order: (0) censoring by OBSERVABLE signatures (sched_switch / dispatcher / DPC inside inter-action gaps; robust stats on complement); (1) within-session rank/quantile features (invariant to any monotone per-OS clock distortion); (2) blind residual-noise transform fitted ONCE on held-out calibration humans (K per OS), applied without labels afterwards; (3) cascade: provenance guardrails decide obvious bots, statistical layer runs only on provenance-ambiguous sessions, metrics reported per layer.
FIREWALL: a session's own label (or detector output on it) NEVER enters its cleaning. Label-permutation control (Paper 3 reference AUC 0.4975) re-run AFTER cleaning; >0.5 means leakage.
Scope honesty: arbitrary i.i.d. noise is not removable; only structured OS noise (scheduler, clock, coalescing) is annihilable.

13. Recording Campaign 2026-12-25 + ID-Collision Protocol
Decision: Linux +50 sessions s201-s250 (10 human + 40 bot), all Lost=0, provenance correct (human IRQ=1.000; bot_mem MemRead=393216 B; uinput/stealth/burst IRQ=0.000); linux total 250 (human 90, 40 per bot family). Windows: old bat (s61-s250) STOPPED at last Saved id 71 because stealth/burst phases would reuse existing ids 210/220/230-243 with different modes -> duplicate session_id within OS. Resume protocol: record_remaining_windows.bat 71 -> humans 72-100 + bots 251-400; win target 250 (60 old + 40 human + 150 bot). New ids must never intersect existing ranges per OS.
Design: stratify OS x workload (2x2). Current new recordings are calm stratum; stress stratum (audio_train) deferred until _run_pipeline.ps1 / scripts/stress_nlp_pipeline.py orchestration is mirrored; --workload is a manifest label only and does NOT start load.

14. Windows HID Blind Spot (disclose in Paper 4)
Decision: Document that collector v3.0.1 disables Win32k provider; consequently win-human kernel streams contain total_hid_events=0 and hw_irq=1 universally, dominated by registry noise (e.g. 23147/23517 rows semantic=registry, ~2619 Hz). Cross-OS human classes are structurally incomparable at kernel provenance level: linux human = real IRQs, win human = background noise. Rank/censor features and stress stratum are tested against this limitation; it is a stated boundary, not a hidden flaw.

15. Simulator-Driven Human Actions (disclose in Paper 4)
Decision: Document that "human" action streams are generated by the motor simulator (lognormal(6.5,0.55) clipped 140-2500 ms), not live human recordings; kernel side captures real system activity. This partially explains within-OS AUC=1.0 and limits ecological validity. Stated as dataset limitation; live-human capture is future work.

16. Struck Results (invalid, do not cite)
Decision: The following are VOID due to harness bugs and must not appear in any paper or README: v8 --calib 8 fr cross-OS AUC 0.9492/0.9963 (Windows unit bug); all v6/v7 runs with skipped=60 Windows; session-merge runs (sessions=80 and sessions=120); any AUC=1.0 cross-OS claim. Valid cross-OS numbers are ONLY entry 10 (n=260) and later runs on 250/250 after Windows campaign completes.

17. Publication Scope & Calendar
Decision: Hacker article (submitted 2026-12-24) covers Papers 1-3 (DOIs 10.5281/zenodo.25112177, .25177879, .25184426). Paper 4 (cross-OS noise annihilation + small-sample stabilization + honest negatives) and Paper 5 (Browser/V8 runtime topology, queued) are NOT prerequisites for that submission nor for job applications. Editorial timelines are independent of the research calendar; no December deadline exists.

18. Queued Candidates
Decision: #8 within-session rank/censor invariant features (test on current 260 before new data); #9 Gromov-Wasserstein distance between per-session action-transition graphs (OS-invariant by construction, test on 250/250); stress stratum 2x2 completion; live-human capture future work. Graph coloring rejected (combinatorial labeling, does not consume distributional shift).
9. Paper 4 spike harness audit (v1-v10): custom loaders forbidden; bugs fixed in wrappers (units ns/ms 1000x; session_id cross-OS merge -> composite key; 140 missing manifests generated; guard-as-classifier leak -> --noguard; in-sample split leak).
10. Cross-OS verdict (valid n=260): seven harmonizers cap ~0.70 (combat_sup best); gap is not location-scale nor monotone-marginal; per-OS model + shrink + Cartea = deploy baseline.
11. Small-sample stabilization: Bayesian shrink n0=20 lifts within-win 0.8295->1.0000 @ FPR 0.091.
12. Noise annihilation 4 layers + label firewall + permutation control; only structured OS noise annihilable.
13. Recording campaign 2026-12-25/26: linux +50 (s201-250) Lost=0; windows resume protocol (stop at 71; humans 72-100 + bots 251-400); ids never intersect existing ranges; OS x workload 2x2 design; stress stratum pending orchestration mirror.
14. Windows HID blind spot: Win32k disabled v3.0.1 -> win-human kernel streams total_hid_events=0, registry-dominated; disclose in Paper 4.
15. Simulator-driven human actions (lognormal motor model); disclose as limitation.
16. Struck results: v8 calib fr 0.9492/0.9963; skipped=60 runs; sessions=80/120 merges; any cross-OS AUC=1.0 claims pre-n=499.
17. Publication scope: Hacker article covers Papers 1-3; P4/P5 not prerequisites; no December deadline.
18. Queued: #8 rank/censor invariants (realized as L0/L1 in block90); #9 Gromov-Wasserstein on transition graphs; stress 2x2 completion; graph coloring rejected.

22. Per-OS provenance + K-shot onboarding cost (2026-12-26)
Windows irq dropped from provenance (Win32k disabled => hw_irq=1 universally; irq = registry density, human med 0.400); prov_win = mem_read_bytes only. Cross-OS deploy protocol = K-shot human calibration of target OS, not zero-label transfer. K-shot curve: paper4/kshot_results.md; K* = smallest K with FPR<=0.10 both directions. Stress 2x2 still open (linux stress humans absent; within-win n~30 underpowered).
