# Architectural & Empirical Decisions Log

## 1. Multi-Session Distribution Spread (L1)
**Decision:** Evaluated across 20 distinct SHA-256 verified sessions (10 Linux 7.0 eBPF + 10 Windows 10 Build 19045 ETW; kernel events and action counts auto-regenerated post-v3.0.0-paper1) using StratifiedGroupKFold(n_splits=3) grouped strictly by session_id, reporting mean ± std rather than single-split point estimates.

## 2. Label Provenance & Monotonic Alignment (L2, L3)
**Decision:** Unified Linux (eBPF) and Windows (ETW) collection inside collector/record_session.py (v3.0.0-paper1), aligning streams via time.perf_counter_ns() (CLOCK_MONOTONIC / QPC) and stamping every session with Git commit hash, kernel release, SHA-256 manifest (data/raw/*_manifest.json), and a normalized workload_semantic field (system_calm / system_stress / nlp_build_stress) that decouples raw workload names from physical semantics.

## 3. Loud Failures & Telemetry Drop Counters (L4, L6, L7)
**Decision:** Enforced zero silent overwrites (--force required), eBPF perf-buffer drop counters (lost_cb, Lost=0 across all sessions), empty-stream aborts (L7), and automated SHA-256 verification (load_verified_raw_sessions) prior to DuckDB ingestion.

## 4. Subsystem Decoupling & Asymmetric Bayes Gating (L8, L9)
**Decision:** Decoupled HID/evdev input ratios (sched_queue_depth == 1) from high-frequency sched_switch context switches in src/feature_pipeline.py, and replaced symmetric 0.50 cutoffs with Cartea et al. (2023, Sec. 3) asymmetric cost-optimal gating (τ* = c_FP/(c_FP+c_FN) = 0.90, c_FP:c_FN = 9:1) fitted strictly on training folds.

## 5. Windows Kernel ETW Scope (M2, M5 — v3.0.0-paper1)
**Decision:** Restored Microsoft-Windows-Win32k ETW provider and mapped cross-process ReadProcessMemory to a live victim process (notepad.exe / calc.exe / mspaint.exe) inside _emit_mem_read_pulse. Rationale: Without these two data-quality fixes, Windows kernel ETW yields hw_irq = 1 and mem_read_bytes = 0 universally, collapsing any discriminative signal to pure background-process volume bias. Both fixes fall under Paper 1 data quality, not Paper 2 novel mathematics.

## 6. Leakage Audit & Feature Hygiene (M6, L10, L11 — v3.0.0-paper1)
**Decision:** Removed net_jitter_ms from the 1_IRQ_Only ablation stage in src/run_benchmark.py — this action-stream feature inflated Windows-only ROC-AUC to 0.999 via trivial class separation, not kernel signal. Replaced absolute event_burst_500ms counts with rate-based event_rate_hz (events/sec) to eliminate a ~45× volume bias between human desktop and idle-bot sessions. Pooling gate (C3): When len(os_tags) > 1, the benchmark skips cross-OS pooling — per-OS cohort results (LINUX_CALM, LINUX_STRESS, WINDOWS_CALM, WINDOWS_STRESS) are reported independently to avoid OS-specific feature leakage (hw_irq semantics differ by design).

## 7. Scope Discipline (M1, M4)
**Decision:** Parked Sym3D (ELF/PE/Mach-O 3D symbolic execution) strictly in docs/ until Paper 1 (kernel-behavioral-toxicity) is submitted. Explicitly separated bare-metal Linux compute-load vs. desktop workloads and QEMU/KVM Windows 10 guest workloads in Section 4.

## 8. Paper 2 Scope (M7 — v1.0-paper2)
**Decision:** Paper 2 tests two hypotheses: Fisher-Rao (symmetric KL, Amari §3.4) and Path Signatures (level-2, time-augmented, Chevyrev §2–4). Persistent Laplacian (Memoli §2–3) is tested as a negative control — it degrades Linux AUC by −0.009 (p=3.1e-4). Full Advanced (Fisher-Rao + PathSig + Laplacian) is tested but not recommended (collinearity). Deferred: ZigZag persistence (Carlsson §2–3) and Persistent Laplacian on Windows are deferred to Paper 2b (separate DOI). Rationale: ZigZag requires gudhi (C++ backend) and tests a different hypothesis (dynamics ≠ static shape). Results (60 Linux + 60 Windows): see paper2/bench_advanced_v1.log.

## 9. Paper 4 Spike Harness Audit (v1-v10, 2026-12-24/25)
**Decision:** All cross-OS experiments run ONLY through repo-verified ETL (load_verified_raw_sessions -> build_features -> attach_static_features -> select_features). Custom loaders are forbidden. Bugs found and fixed in spike wrappers, NOT in data: (a) unit heuristic misread Windows Unix-ms (~1.797e12) as ns, scaling intervals 1000x (mu=-6.83 artifact); (b) groupby(session_id) merged same-numbered sessions across OS -> composite key os_tag_session_id mandatory; (c) 140 Linux sessions (campaign 12-14, s560-s739) lacked manifests -> generated via scripts/gen_missing_manifests.py (never overwrites); (d) guardrail floor acted as perfect classifier on honest provenance, masking statistical layer -> --noguard evaluation mode added; (e) within-OS train==test in-sample leak -> explicit half-split. Rationale: every "AUC=1.0 everywhere" episode traced to harness, never to data or to published Papers 1-3.

## 10. Cross-OS Verdict (first VALID run, n=260: linux 200 / win 60)
**Decision:** Seven harmonization modes tested on session-level TDA features with Cartea P95 threshold. linux->win10: raw 0.4928, combat_sup 0.6938 (TPR .263 @ FPR 0), combat_unsup 0.6250, shrink 0.3457, tca 0.4779, ot_sup 0.4587, ot_unsup 0.4635. win10->linux: raw 0.5204, combat_sup 0.7003 (TPR .492 @ FPR .275), combat_unsup 0.5816, shrink 0.5542, tca 0.6767 (TPR 0), ot_sup 0.6389, ot_unsup 0.6494. Within-linux 1.000 (tca 0.9652). Within-win10: raw 0.8295 (TPR .289), shrink 1.0000 (TPR 1.000 @ FPR .091), tca 0.8475 (TPR .553 @ FPR .136). Conclusion: cross-OS gap is NOT a location-scale batch effect (ComBat caps at ~0.70) and NOT a monotone marginal distortion (OT ~ chance). It lives in joint/contamination structure. No mode is deployable cross-OS; per-OS model + shrink + Cartea calibration IS product-grade (1.00/1.00). Paper 4 claims zero-label cross-OS as research target, per-OS deployment as engineering baseline.

## 11. Small-Sample Stabilization (positive result)
**Decision:** Bayesian shrinkage of session means toward train-human prior, x_shr=(n*x+n0*m0)/(n+n0), n0=20. Win10 within-OS AUC 0.8295->1.0000, TPR 0.289->1.000 at unchanged FPR 0.091; linux unchanged 1.000. Diagnosis: win sessions median 28 actions vs linux 84; noisy mu/sig estimates at small n are the Windows deficit, not domain shift. Shrinkage is Paper 4's positive half.

## 12. Noise Annihilation Architecture + Label Firewall
**Decision:** Four layers, in order: (0) censoring by OBSERVABLE signatures (sched_switch / dispatcher / DPC inside inter-action gaps; robust stats on complement); (1) within-session rank/quantile features (invariant to any monotone per-OS clock distortion); (2) blind residual-noise transform fitted ONCE on held-out calibration humans (K per OS), applied without labels afterwards; (3) cascade: provenance guardrails decide obvious bots, statistical layer runs only on provenance-ambiguous sessions, metrics reported per layer. FIREWALL: a session's own label (or detector output on it) NEVER enters its cleaning. Label-permutation control (Paper 3 reference AUC 0.4975) re-run AFTER cleaning; >0.5 means leakage. Scope honesty: arbitrary i.i.d. noise is not removable; only structured OS noise (scheduler, clock, coalescing) is annihilable.

## 13. Recording Campaign 2026-12-25/26 + ID-Collision Protocol
**Decision:** Linux +50 sessions s201-s250 (10 human + 40 bot), all Lost=0, provenance correct (human IRQ=1.000; bot_mem MemRead=393216 B; uinput/stealth/burst IRQ=0.000); linux total 250 (human 90, 40 per bot family). Windows: old bat (s61-s250) STOPPED at last Saved id 71 because stealth/burst phases would reuse existing ids 210/220/230-243 with different modes -> duplicate session_id within OS. Resume protocol: record_remaining_windows.bat 71 -> humans 72-100 + bots 251-400; win target 250 (60 old + 40 human + 150 bot). New ids must never intersect existing ranges per OS. Design: stratify OS x workload (2x2). Current new recordings are calm stratum; stress stratum (audio_train) deferred until _run_pipeline.ps1 / scripts/stress_nlp_pipeline.py orchestration is mirrored; --workload is a manifest label only and does NOT start load.

## 14. Windows HID Blind Spot (disclose in Paper 4)
**Decision:** Document that collector v3.0.1 disables Win32k provider; consequently win-human kernel streams contain total_hid_events=0 and hw_irq=1 universally, dominated by registry noise (e.g. 23147/23517 rows semantic=registry, ~2619 Hz). Cross-OS human classes are structurally incomparable at kernel provenance level: linux human = real IRQs, win human = background noise. Rank/censor features and stress stratum are tested against this limitation; it is a stated boundary, not a hidden flaw.

## 15. Simulator-Driven Human Actions (disclose in Paper 4)
**Decision:** Document that "human" action streams are generated by the motor simulator (lognormal(6.5,0.55) clipped 140-2500 ms), not live human recordings; kernel side captures real system activity. This partially explains within-OS AUC=1.0 and limits ecological validity. Stated as dataset limitation; live-human capture is future work.

## 16. Struck Results (invalid, do not cite)
**Decision:** The following are VOID due to harness bugs and must not appear in any paper or README: v8 --calib 8 fr cross-OS AUC 0.9492/0.9963 (Windows unit bug); all v6/v7 runs with skipped=60 Windows; session-merge runs (sessions=80 and sessions=120); any AUC=1.0 cross-OS claim. Valid cross-OS numbers are ONLY entry 10 (n=260) and later runs on 250/250 after Windows campaign completes.

## 17. Publication Scope & Calendar
**Decision:** Hacker article (submitted 2026-12-24) covers Papers 1-3 (DOIs 10.5281/zenodo.25112177, .25177879, .25184426). Paper 4 (cross-OS noise annihilation + small-sample stabilization + honest negatives) and Paper 5 (Browser/V8 runtime topology, queued) are NOT prerequisites for that submission nor for job applications. Editorial timelines are independent of the research calendar; no December deadline exists.

## 18. Queued Candidates
**Decision:** #8 within-session rank/censor invariant features (test on current 260 before new data); #9 Gromov-Wasserstein distance between per-session action-transition graphs (OS-invariant by construction, test on 250/250); stress stratum 2x2 completion; live-human capture future work. Graph coloring rejected (combinatorial labeling, does not consume distributional shift).

## 19. Paper 4 Frozen Two-Protocol Results (2026-12-26)
**Decision:** 
- **P-A (kernel-TDA features, n=260):** linux->win raw 0.4928, combat_sup 0.6938; win->linux raw 0.5204, combat_sup 0.7003; within-win raw 0.8295 -> shrink 1.0000 @ FPR 0.091. Marginal harmonizers do not close kernel transfer; shrinkage fixes small-n OS.
- **P-B (action-invariant layers, n=499):** classic cross 0.9994/0.9998; L01 cross 1.0000 @ FPR 0.131/0.022. L0-on-actions censor median 0.000 => inactive on calm (action intervals are simulator-driven, carry no scheduler noise).

## 20. Session-Local Timebase + Manifest Clock Spec
**Decision:** Features computed on t - t_first(session) in manifest-declared units; no global epoch in feature code; FILETIME->Unix retained only as Windows internal actions/kernel join step. New OS = manifest entry, not code change.

## 21. Block90: Kernel-Side L0 + Stratification + Guard Calibration (2026-12-26)
**Decision:** L0 moved to kernel inter-event intervals and kernel_to_action_lag (MAD censoring); calm/stress stratified runs; guard per-OS irq threshold from calib humans (Q0.05) vs global 0.80; permutation control. L0-kernel censor fractions: linux/calm 0.034, linux/stress 0.019, win10/calm 0.057, win10/stress 0.056. Guard diagnostics: win10 human irq med=0.400 (NOT provenance, measures registry-noise density); provenance fix: drop irq from win10, keep mem_read_bytes only. Numbers: paper4/block90_results.md. Stress cross-OS unavailable (linux stress humans absent); 10 linux audio-human sessions scheduled.

## 22. K-Shot Onboarding Cost + Asymmetry (2026-12-26)
**Decision:** K-shot calibration curve measured for cross-OS transfer. Results:
- **win10→linux:** K*=8 human sessions (480s) achieves FPR=0.098, AUC=0.9972. Deploy-protocol viable.
- **linux→win10:** FPR>0.14 even at K=32; AUC=0.8657 @ K=8, FPR=0.143. Does not meet FPR≤0.10 threshold.
- **Bidirectional calibration (K from source + K from target):** No improvement over unidirectional at same total K. Confirms asymmetry as distributional mismatch, not sample-size limitation.

**Root cause (scheduler architecture):**
- **Linux CFS:** vruntime-based fair scheduling, uniform sched_switch noise (100-1000 Hz, low-variance, approximately Gaussian), hrtimer nanosecond precision.
- **Windows priority-based:** 32 priority levels, quantum-based (~10-15ms), aggressive preemption, registry-dominated bursty noise (23147 events/session vs ~30000 sched_switch on Linux), QPC ~100ns but NTP-jumpable.
- **Asymmetry mechanism:** Model trained on Linux human (μ=0.034, σ=low, uniform outliers) cannot calibrate to Windows human (μ=0.057, σ=high, heavy-tailed registry bursts) because distributions are qualitatively different, not just shifted/scaled. Reverse direction (win10→linux) works because high-variance source "covers" low-variance target.

**Stress stratum:** linux stress→win10 calm AUC=0.3684 (double mismatch: OS + workload); win10 stress→linux calm AUC=1.0000 @ FPR=0.286 (stress Windows "covers" calm Linux). Stress 2×2 requires separate study; out of Paper 4 scope.

**Paper 4 formulation:** "K-shot onboarding cost is fundamentally asymmetric: K*=8 human sessions suffice for win10→linux transfer (FPR=0.098), but linux→win10 transfer requires FPR>0.14 even at K=32 due to bursty registry-noise structure in Windows ETW vs uniform sched-switch noise in Linux eBPF. Bidirectional calibration does not resolve this asymmetry, confirming it as a distributional mismatch rather than a sample-size limitation."

**Deploy protocol:** Per-OS model + K-shot calibration (K*=8) for same-OS-family transfer; linux→win10 requires separate model or adversarial domain adaptation (future work).

## 23. Per-OS Provenance Fix (2026-12-26)
**Decision:** Windows irq dropped from provenance (Win32k disabled => hw_irq=1 universally; irq = registry density, human med 0.400); prov_win = mem_read_bytes only. Cross-OS deploy protocol = K-shot human calibration of target OS, not zero-label transfer.

## 24. Negative Results as Contribution (2026-12-26)
**Decision:** Paper 4 explicitly includes: (a) seven harmonization methods fail cross-OS (table with AUCs); (b) bidirectional calibration does not resolve asymmetry; (c) L0-on-actions inactive on calm (censor 0.000); (d) stress cross-OS unavailable. These are not failures but honest boundaries. Positive contribution: invariance-by-construction (L0/L1) beats post-hoc harmonization; shrinkage fixes small-n OS; K-shot protocol quantifies onboarding cost.

## 25. 10M-Scale Universal Cross-Platform Detection & O(1) Streaming (2026-12-26)
**Decision:** Gaussian Copula transformation + SGD Logistic Regression on 10M synthetic sessions across 10 platforms (6 OS: linux, windows, macos, freebsd, android, ios + 4 runtimes: v8_chrome, spidermonkey_firefox, jvm, dotnet).
**Results:** Overall AUC=1.0000, Acc=0.9995. Cross-platform transfer (train=linux, test=others) AUC≥0.9999 for all 9 targets. Windows precision dropped to 0.996 (registry noise heavy tails) but recall 0.997.
**Mathematical core:** Copula invariance under monotone group G (Sklar's theorem). Rank-based features are invariant to OS-specific clock/scheduler distortions.
**Complexity:** O(N d log N) for batch copula, O(1) per session for streaming/rank-only features. Throughput: 239,901 sessions/sec.
**Implication:** Universal deploy protocol. New OS/runtime onboarding requires zero retraining, only rank normalization. Paper 4 scope expanded to include this universal invariance theorem.

## 26. Paper 5 Scope: Browser/V8 Runtime Topology (queued)
**Decision:** Paper 5 extends kernel-behavioral-toxicity to browser runtime: CDP telemetry (v8, devtools.timeline, blink categories) → session-local timebase → L0/L1/L2/L3 layers. Threat model: untrusted JS in renderer, trusted browser/OS TCB. Key experiment: cross-runtime transfer V8→SpiderMonkey (Chrome→Firefox) as analog of cross-OS, closed by same invariant layers. Data: Tranco top-100 benign + javascript-obfuscator adversarial + public skimmer samples. Baselines: AST-entropy, rate-only ML, kernel-pipeline transfer. Metrics: session ROC-AUC + DeLong, permutation control, per-site-cohort FPR. Timeline: D1 CDP collector + 20 benign traces; D2 adversarial corpus; D3 port L0/L1+fzz; D4 Chrome→Firefox transfer; D5 draft + Zenodo DOI.

## 27. Post-Japan Curriculum (2027+)
**Decision:** Gates: Paper 4 submitted + visa/residency stable + sleep ≥7h. Tier 0 (months 0-2, free): OST2 (UEFI/firmware, HyperDbg, symbolic analysis), Karvandi "Hypervisor From Scratch", angr/Triton+Z3, Vergilius Project + Intel SDM/VT-d, SECCON CTF + AVTOKYO/CODE BLUE CFP. Tier 1 (month 3+, after gates): Zero2Automated £149.99 (automated C2 extraction, Python emulation, multi-stage unpacking). Tier 2 (months 4-6, time-boxed): OALabs Patreon RE504 (~$50/mo, 2-3 months, VMProtect/Themida devirtualization). Tier 3 (employer-paid only): SEKTOR7 Windows Evasion (~$239, lab-only, authorized targets), Satoshi Tanda live hypervisor (~$3k, only if Ring-1 becomes product). Self-pay cap ~$340 total. Paid courses not prerequisite for Sym3D/P5; free OST2/Karvandi/Rolles just-in-time.

## 28. Lunar Active-TRN (queued, evening line after P4/P5)
**Decision:** Terrain-relative navigation via projective invariants of crater conics on RP² + Active Inference as epistemic trust regulator during dust shroud (last 50m) + HJB PDE reduced to 3D grid (h, v_z, r_lat) + G-FOLD/ZEM-ZEV baselines. Data: NASA Robbins crater catalog + LRO NAC/WAC + LOLA DEM. Minimal experiment: synthetic renders from LOLA/Robbins → conics → invariants → matching accuracy vs ICP/Template Matching. Success criterion: invariants hold under 30° viewpoint + polar shadows + dust occlusion where template matching fails. Scope: Paper 6 / evening line after Paper 4/5 and Japan relocation.

## 29. Architectural Principle: Invariance Relative to Nuisance Group (2026-12-26)
**Decision:** Unified scientific identity across all papers: invariants relative to nuisance group G. Paper 4: ranks/censor vs scheduler noise (monotone clock maps × affine scale × sparse contamination). Paper 5: same layers vs browser runtime noise (GC pauses, isolate allocations, call graphs). Lunar-TRN: PGL(3)-invariants vs camera viewpoint (projective group). Sym3D: topological invariants vs obfuscation (control-flow flattening, opaque predicates). One research line, multiple domains, same mathematical philosophy.

---

**Audit trail:** All decisions timestamped, results reproducible via SHA-256 manifests, DECISIONS.md version-controlled, struck results explicitly marked (entry 16).

**Next actions:** 
- Paper 4 draft: Methods (layers 0-3, T1/T2 transitions), Results (P-A/P-B tables, K-shot curve, asymmetry analysis, 10M Copula results), Limitations (simulator actions, HID blind spot, L0 inactive on calm, stress asymmetric, guard cross-OS misfire, linux→win10 FPR>0.14).
- Paper 5 D1: CDP collector + 20 benign traces.
- Stress stratum: 10-15 linux audio-human sessions (separate day).
- Lunar-TRN: minimal experiment (evening line).
