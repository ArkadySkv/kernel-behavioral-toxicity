#!/usr/bin/env python3
"""Reconcile main.tex with archived JSONs. Writes PROVENANCE.md."""
import json, re, pathlib
R = pathlib.Path.cwd()
while not (R/'paper5'/'main.tex').exists(): R = R.parent
P5 = R/'paper5'; SD = R/'data'/'semantic_diversity'
J = lambda p: json.loads(p.read_text())
d10,d11,d12 = J(SD/'d10_results.json'), J(SD/'d11_evaluation_results.json'), J(SD/'d12_results.json')
d3s,d4u,d4t,d4r,d4d = (J(P5/'d3_statistical_results.json'), J(P5/'d4_unified_results.json'),
                       J(P5/'d4_transfer.json'), J(P5/'d4_rigor.json'), J(P5/'d4_domain_adaptation_results.json'))
tex = (P5/'main.tex').read_text(); orig = tex

def put_table(label, body):
    global tex
    i = tex.index('\\label{'+label+'}')
    a = tex.index('\\begin{tabular}', i); b = tex.index('\\end{tabular}', a)+len('\\end{tabular}')
    tex = tex[:a] + body + tex[b:]

put_table('tab:binary', r"""\begin{tabular}{@{}lcc@{}}
\toprule
\textbf{Protocol (source)} & \textbf{AUC} & \textbf{95\% CI} \\ \midrule
Random 5-fold, all 30 (d11-A) & 0.9986 & --- \\
Grouped, all 30 (d11-B) & 0.9934 & [0.983, 0.9995] \\
Random 5-fold, clean 26 (d12-A) & 0.9316 & --- \\
Grouped, clean 26 (d12-B) & \textbf{0.9213} & [0.836, 0.970] \\
Unseen variants, clean 26 (d12-C) & 0.9388 & TPR@FPR5 $=$ 0.808 \\
\emph{Clock-only features} (d12) & \emph{0.9990} & --- \\
Cross-session, clean 26 (d12-D) & 0.3509 & --- \\
\bottomrule
\end{tabular}""")

put_table('tab:transfer', r"""\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Pipeline (source)} & \textbf{$n_{SM}$} & \textbf{AUC} & \textbf{Note} \\ \midrule
d3 statistical (early) & --- & 0.830 & small SM set \\
d4 transfer (markers) & 91 & 0.673 & FPR$=$TPR$=$1 at $\tau$ \\
d4 unified (largest) & 463 & \textbf{0.502} & $p{=}0.461$; chance \\
d4 rigor, K-shot+CORAL & 86 & 0.872 & target calibration \\
d4 domain adaptation & 100 & 0.555 & best of four \\
\bottomrule
\end{tabular}""")

put_table('tab:cwe', r"""\begin{tabular}{@{}lcc@{}}
\toprule
\textbf{Feature set (source)} & \textbf{Macro-F1} & \textbf{95\% CI} \\ \midrule
All 30 (d11-B) & 0.8847 & [0.843, 0.921] \\
Clean 26 (d12-B) & \textbf{0.4752} & [0.424, 0.521] \\
\emph{Clock-only} (d12) & \emph{0.8882} & --- \\
Leakage $\Delta$ & \textbf{+0.4095} & --- \\
\bottomrule
\end{tabular}""")

# per-class table has no archived source -> remove
i = tex.find('\\label{tab:perclass}')
if i > 0:
    a = tex.rfind('\\begin{table}', 0, i); b = tex.index('\\end{table}', i)+len('\\end{table}')
    tex = tex[:a] + '% per-class table removed: no archived per-class F1 in d11/d12\n' + tex[b:]

# abstract + body corrections
tex = tex.replace(r'while binary AUC degrades by only $0.005$ ---',
                  r'while grouped binary AUC drops from $0.993$ to $0.921$ ($-0.072$); clock features alone reach $0.999$ ---')
tex = tex.replace('$0.875$ to $0.468$ ($\\Delta = +0.407$)', '$0.885$ to $0.475$ ($\\Delta = +0.410$)')
tex = tex.replace(r'Binary separation is \emph{robust to the clock audit}: removing the four',
                  r'Binary separation is \emph{also} clock-contaminated: removing the four')
tex = tex.replace(r'artifact features costs only $0.005$ of grouped-CV AUC (0.993 $\rightarrow$ 0.921',
                  r'artifact features costs $0.072$ of grouped-CV AUC (0.993 $\rightarrow$ 0.921')
tex = tex.replace('is dominated by fold variance, not by signal loss), confirming that',
                  'and clock-only features alone reach 0.999), so the surviving')
tex = tex.replace('benign/adversarial separation lives in genuine behavioral invariants',
                  'clean-set AUC of 0.921 is the honest binary claim')
tex = tex.replace(r'Fig.~\ref{fig:cm} shows the naive confusion matrix (diagonal dominance,',
                  r'Table~\ref{tab:cwe} contrasts naive and clean sets (')
tex = tex.replace('macro-F1 $0.877$); Fig.~\\ref{fig:clock} shows the audit.',
                  'Fig.~\\ref{fig:clock} shows the audit.')
tex = tex.replace('The honest multiclass number is \\textbf{0.468}', 'The honest multiclass number is \\textbf{0.475}')
tex = tex.replace('reports 0.875 where the honest number is 0.468', 'reports 0.885 where the honest number is 0.475')
tex = tex.replace('0.875 naive,\n0.468 honest, $\\Delta{=}+0.407$', '0.885 naive,\n0.475 honest, $\\Delta{=}+0.410$')
tex = tex.replace(r'\textbf{(2)} Cross-runtime transfer V8$\rightarrow$SpiderMonkey at AUC $0.83$',
                  r'\textbf{(2)} Cross-runtime transfer V8$\rightarrow$SpiderMonkey is \emph{at chance} on the largest corpus (AUC $0.502$, $p{=}0.461$, $n_{SM}{=}463$); a positive result ($0.872$) requires target-side calibration')
tex = tex.replace(r'\item \textbf{Cross-runtime transfer} V8$\rightarrow$SpiderMonkey AUC $0.83$',
                  r'\item \textbf{Cross-runtime transfer} is at chance naively ($0.502$); $0.872$ only with K-shot+CORAL')
tex = tex.replace('cross-runtime\nV8$\\rightarrow$SpiderMonkey transfer reaches 0.83.',
                  'naive cross-runtime transfer is at chance (0.502); target calibration is required.')
tex = tex.replace('V8$\\rightarrow$SpiderMonkey transfer reaches 0.83.',
                  'naive V8$\\rightarrow$SpiderMonkey transfer is at chance (0.502).')
tex = tex.replace('Binary detection is strong and audit-robust (AUC 0.985)',
                  'Binary detection survives the audit at AUC 0.921 (clock-only: 0.999)')
# label placement
tex = tex.replace('\\section{Experimental Setup}\n', '\\section{Experimental Setup}\n\\label{sec:setup}\n', 1)
tex = tex.replace('\\end{figure}\n\\label{sec:setup}\n', '\\end{figure}\n', 1)
# figure provenance warning (invisible comment)
tex = tex.replace('\\section{Results}',
 '% TODO BEFORE SUBMISSION: fig1/fig2/fig3/fig5 came from an unsaved notebook re-run.\n'
 '% Regenerate them from the same run that produces the archived JSONs, or archive that run.\n'
 '\\section{Results}', 1)

(P5/'main.tex').write_text(tex)
rows = [
 ('binary random all-30','d11_evaluation_results.json','A_random_cv.binary_auc',d11['A_random_cv']['binary_auc']),
 ('binary grouped all-30','d11_evaluation_results.json','B_group_cv.binary_auc',d11['B_group_cv']['binary_auc']),
 ('binary grouped clean-26','d12_results.json','B_clean.binary_auc',d12['B_clean']['binary_auc']),
 ('binary clock-only','d12_results.json','clock_only.binary_auc',d12['clock_only']['binary_auc']),
 ('binary unseen clean','d12_results.json','C_clean.binary_auc',d12['C_clean']['binary_auc']),
 ('binary cross-session','d12_results.json','D_clean_binary',d12['D_clean_binary']),
 ('multi grouped all-30','d11_evaluation_results.json','B_group_cv.multi_f1',d11['B_group_cv']['multi_f1']),
 ('multi grouped clean-26','d12_results.json','B_clean.multi_f1',d12['B_clean']['multi_f1']),
 ('multi clock-only grouped','d12_results.json','clock_only.multi_f1_group',d12['clock_only']['multi_f1_group']),
 ('xruntime d3','d3_statistical_results.json','cross_runtime_auc',d3s['cross_runtime_auc']),
 ('xruntime d4 unified','d4_unified_results.json','transfer_v8_to_sm_auc',d4u['transfer_v8_to_sm_auc']),
 ('xruntime d4 unified p','d4_unified_results.json','transfer_perm_p',d4u['transfer_perm_p']),
 ('SM within d4','d4_unified_results.json','sm_internal_cv_auc',d4u['sm_internal_cv_auc']),
 ('xruntime d4 transfer','d4_transfer.json','transfer_auc',d4t['transfer_auc']),
 ('xruntime d4 rigor kshot+coral','d4_rigor.json','auc',d4r['auc']),
 ('xruntime d4 domainadapt best','d4_domain_adaptation_results.json','best_auc',d4d['best_auc']),
]
md = ['# Paper 5 provenance', '', '| quantity | file | key | value |', '|---|---|---|---|']
md += [f'| {a} | {b} | `{c}` | {v:.6f} |' for a,b,c,v in rows]
md += ['', f"clock-removal delta binary = {d11['B_group_cv']['binary_auc']-d12['B_clean']['binary_auc']:.4f}",
       f"clock-removal delta multiclass = {d11['B_group_cv']['multi_f1']-d12['B_clean']['multi_f1']:.4f}", '',
       '## No archived source (removed or pending)',
       '- binary 0.985 +- 0.014 (notebook re-run, unsaved)',
       '- SM->V8 0.811 (no result file)',
       '- confusion-matrix macro-F1 0.877 (unsaved)',
       '- per-class F1 table (d11/d12 store only top_features)',
       '- fig1/fig2/fig3/fig5: regenerate from the archived run']
(P5/'PROVENANCE.md').write_text('\n'.join(md))
print('[ok] main.tex reconciled; PROVENANCE.md written')
print('changed:', tex != orig)
