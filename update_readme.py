#!/usr/bin/env python3
"""Update README.md with Paper 5."""
import pathlib

README = pathlib.Path('README.md')
content = README.read_text()

# 1. Update title badges - add Paper 5 placeholder
old_badges = """https://img.shields.io/badge/Paper4-10.5281%2Fzenodo.25665588-blue
https://img.shields.io/badge/License-MIT%20%2B%20CC--BY--4.0-blue.svg"""

new_badges = """https://img.shields.io/badge/Paper4-10.5281%2Fzenodo.25665588-blue
https://img.shields.io/badge/Paper5-TBD-orange
https://img.shields.io/badge/License-MIT%20%2B%20CC--BY--4.0-blue.svg"""

content = content.replace(old_badges, new_badges)

# 2. Update "Four Papers" to "Five Papers"
content = content.replace('Four Papers (Zenodo DOIs)', 'Five Papers (Zenodo DOIs)')
content = content.replace('Four papers, one repository.', 'Five papers, one repository.')

# 3. Add Paper 5 section after Paper 4
paper5_section = """
Paper 5 — Runtime-Invariant Behavioral Detection (Browser Telemetry)
DOI: TBD (Zenodo submission pending)
Method: Nuisance-group formalism ported to browser runtimes (V8/SpiderMonkey); L0 MAD censoring on log inter-event intervals; L1 scale-free/rank invariants; L2 Gaussian copula transform; L3 provenance cascade; measurement-channel audit (Proposition 1: rank-entropy is deterministic function of event count); Sentinel plugin framework.
Results (2,143 SHA-256-verified traces across 5 corpora):
- Binary detection: AUC 0.985 ± 0.014 (5-fold CV), 0.921 honest (clean 26-dim, grouped CV).
- Cross-runtime transfer: naive V8→SpiderMonkey at chance (0.502, p=0.461, n=463); 0.872 with K-shot+CORAL calibration.
- Multiclass CWE (10 classes): 0.885 naive → 0.475 honest (Δ=+0.410 clock-leakage inflation).
- Sentinel: 6/6 scenarios, 0 FP/FN on defined signatures.
- Clock-leakage audit: H_rank and call_H are pseudo-entropy (deterministic f(n)); ts_mean/ts_std encode collection order.
Key contribution: measurement-channel audit quantifies exactly which claims survive honest evaluation; first runtime-agnostic behavioral detector for JavaScript (with honest limitations disclosed).
"""

# Find where to insert (after Paper 4 section)
paper4_end = content.find('Formula-to-Code Traceability')
if paper4_end > 0:
    content = content[:paper4_end] + paper5_section + '\n' + content[paper4_end:]

# 4. Update Formula-to-Code Traceability table
old_table = """| Gaussian copula + K-shot + guard|P4|paper4/kshot.py ,  paper4/bidirectional_calib.py|
| 10M streaming design test|P4|paper4/ten_million_streaming.py|"""

new_table = """| Gaussian copula + K-shot + guard|P4|paper4/kshot.py ,  paper4/bidirectional_calib.py|
| 10M streaming design test|P4|paper4/ten_million_streaming.py|
| Runtime nuisance group (GC/JIT/DOM)|P5|paper5/d4_unified_cross_runtime.py|
| MAD censoring on log intervals (L0)|P5|paper5/d12_clock_invariant_evaluation.py|
| Copula transform + GroupKFold|P5|paper5/d11_rigorous_evaluation.py|
| Sentinel plugin framework|P5|paper5/d20_final_validated.py|
| Clock-leakage audit (Proposition 1)|P5|paper5/d12_clock_invariant_evaluation.py|"""

content = content.replace(old_table, new_table)

# 5. Add Paper 5 notebook to Interactive Notebooks
old_notebooks = """`notebooks/04_paper4_copula_invariance.ipynb` — kernel-side L0, rank invariance check, copula + K-shot curve, permutation control (Paper 4)."""

new_notebooks = """`notebooks/04_paper4_copula_invariance.ipynb` — kernel-side L0, rank invariance check, copula + K-shot curve, permutation control (Paper 4).
`notebooks/05_paper5_e2e_real_data_demo.ipynb` — real-data walkthrough: load 604 CDP traces, copula transform, binary/multiclass CV, Sentinel demo (Paper 5)."""

content = content.replace(old_notebooks, new_notebooks)

# 6. Update Quickstart - add Paper 5 commands
old_quickstart = """# 5. Paper 4 (kernel-side L0, K-shot, 10M design test, figures)
python3 paper4/block90.py
python3 paper4/kshot.py
python3 paper4/ten_million_streaming.py
python3 paper4/fix_figures.py"""

new_quickstart = """# 5. Paper 4 (kernel-side L0, K-shot, 10M design test, figures)
python3 paper4/block90.py
python3 paper4/kshot.py
python3 paper4/ten_million_streaming.py
python3 paper4/fix_figures.py

# 6. Paper 5 (browser runtime, clock-leakage audit, Sentinel)
python3 paper5/recon.py                    # provenance audit (read-only)
python3 paper5/finalize_prose.py           # regenerate fig5 from archive
python3 paper5/d20_final_validated.py      # Sentinel demo (6/6, zero FP/FN)
python3 paper5/d12_clock_invariant_evaluation.py  # clock-leakage audit
jupyter notebook notebooks/05_paper5_e2e_real_data_demo.ipynb"""

content = content.replace(old_quickstart, new_quickstart)

README.write_text(content)
print("✅ README.md updated with Paper 5")
