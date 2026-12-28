#!/usr/bin/env python3
"""Post-reconcile cleanup: prose consistency, captions, barriers, fig5 from archive."""
import json, re, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = pathlib.Path.cwd()
while not (R/'paper5'/'main.tex').exists(): R = R.parent
P5 = R/'paper5'; SD = R/'data'/'semantic_diversity'
tex = (P5/'main.tex').read_text(); orig = tex
log = []

def sub(pat, repl, tag, flags=re.S):
    global tex
    new, n = re.subn(pat, lambda m: repl, tex, count=1, flags=flags)
    if n: tex = new; log.append(f'OK   {tag}')
    else: log.append(f'MISS {tag}')

# 1. leftover abstract claim
sub(r'\s*---\s*to our knowledge the first runtime-agnostic behavioral detector for JavaScript\.',
    '', 'abstract: drop "first detector" claim')

# 2. transfer prose -> honest
sub(r'The \$\\approx\$0\.15 transfer gap is explained by GC strategy.*?asymmetry reported in Paper~4\.',
    'Table~\\ref{tab:transfer} reports every cross-runtime measurement we made, '
    'with corpus size and protocol. The early positive result (0.830) was obtained on a '
    'small SpiderMonkey set; on the largest unified corpus ($n_{SM}{=}463$) naive transfer '
    'is at chance (0.502, permutation $p{=}0.461$), and within-SpiderMonkey detection is '
    'itself at chance (0.511). A positive result (0.872) is recovered only with target-side '
    '$K$-shot calibration plus CORAL on a small matched set. We therefore do \\emph{not} claim '
    'runtime-agnostic transfer: the copula removes marginal shift, but the joint structure '
    'does not survive the runtime change without target-side information --- the same '
    'asymmetry Paper~4 reported for Linux$\\rightarrow$Windows.',
    'transfer prose rewritten')

# 3. threats: fix 38/604 and add SM channel item
sub(r'\(2\) \\emph\{Small CPU-profile pilot\} --- 38/604 planned; multiclass 0\.468 is a\s*lower bound pending profiled features\.',
    '(2) \\emph{Small CPU-profile pilot} --- 38 profiled traces collected; the honest '
    'multiclass number is a lower bound pending profiled features. '
    '(2b) \\emph{SpiderMonkey channel} --- the CDP-oriented extractor does not fully parse '
    'the Gecko profiler format; within-SM at chance (0.511) reflects an incomplete '
    'measurement channel, not evidence that SM behaviour is indistinguishable. '
    'A native Gecko adapter is required before any SM claim.',
    'threats: pilot + SM channel')

# 4. caption prefixes
n = len(re.findall(r'\\caption\{Figure\s*\d+:\s*', tex))
tex = re.sub(r'\\caption\{Figure\s*\d+:\s*', lambda m: '\\caption{', tex)
log.append(f'OK   stripped {n} caption prefixes')

# 5. collapse repeated FloatBarriers
tex = re.sub(r'(?:\\FloatBarrier\s*\n\s*){2,}', lambda m: '\\FloatBarrier\n', tex)
log.append('OK   collapsed FloatBarriers')

(P5/'main.tex').write_text(tex)

# 6. fig5 from ARCHIVE (three bars)
d11 = json.loads((SD/'d11_evaluation_results.json').read_text())
d12 = json.loads((SD/'d12_results.json').read_text())
a = d11['B_group_cv']['multi_f1']; b = d12['B_clean']['multi_f1']; c = d12['clock_only']['multi_f1_group']
fig, ax = plt.subplots(figsize=(8,5.5))
vals = [a, c, b]; labs = ['All 30 features', 'Clock-only subset', 'Clean 26 features']
cols = ['#e57373', '#ffb74d', '#66bb6a']
bars = ax.bar(labs, vals, color=cols, edgecolor='black', width=0.6)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.015, f'{v:.3f}', ha='center', fontweight='bold')
ax.set_ylabel('Macro-F1 (variant-grouped CV)'); ax.set_ylim(0, 1.05)
ax.set_title(f'Clock features alone reproduce the inflated score ($\\Delta$={a-b:+.3f})')
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
out = P5/'figures'/'fig5_clock_invariance.png'
out.parent.mkdir(exist_ok=True); fig.savefig(out, dpi=200); plt.close(fig)
log.append(f'OK   fig5 regenerated from archive: {a:.4f} / {c:.4f} / {b:.4f}')

# 7. what still needs a re-run
todo = [f'# Figures still NOT archive-backed',
        f'- fig1_roc.png: shows 0.985+-0.014 (unsaved notebook run). Need scores; d3_scores.npz may hold them.',
        f'- fig2_confusion.png: shows macro-F1 0.877 (unsaved). Need OOF predictions from grouped CV.',
        f'- fig3_features.png: importances from d3_features run; archive stores only top-10 lists.',
        f'- fig6_scores.png: decision scores, unsaved.',
        f'', f'fig5_clock_invariance.png IS archive-backed as of this run.']
(P5/'FIGURES_TODO.md').write_text('\n'.join(todo))
print('\n'.join(log)); print('\n[ok] main.tex + fig5 updated; FIGURES_TODO.md written')
