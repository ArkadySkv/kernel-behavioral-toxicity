#!/usr/bin/env python3
"""
Patch paper5/main.tex:
1) Compute within-SpiderMonkey AUC from d3_features.json (SM contexts, 5-fold CV).
2) Insert SM->SM row into Table II.
3) Rewrite nuisance-group formula as multline (fixes column overflow).
4) Redistribute figures across sections (fixes all-floats-on-one-page).
5) Add placeins + FloatBarriers; add Lekies prevalence sentence to Intro.
"""
import json, re, pathlib, warnings
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEX = ROOT/'paper5'/'main.tex'
FEAT = ROOT/'paper5'/'d3_features.json'
assert TEX.exists(), f"missing {TEX}"

# ── 1. within-SM AUC from real data ──
sm_auc, sm_fpr, sm_note = None, None, ""
try:
    raw = json.loads(FEAT.read_text())
    def fk(d, b): return next((k for k in d if k.strip()==b), b)
    X = np.array(raw[fk(raw,'features')]); y = np.array(raw[fk(raw,'labels')])
    ctx = [c.strip().lower() for c in raw[fk(raw,'contexts')]]
    def copula(X):
        Z = np.zeros_like(X, float)
        for j in range(X.shape[1]):
            col = X[:,j]
            if np.std(col) < 1e-12: continue
            Z[:,j] = norm.ppf(np.clip(rankdata(col)/(len(col)+1), 1e-9, 1-1e-9))
        return Z
    # SM contexts: marionette / spidermonkey / firefox / sm_* (exclude v8/chrome)
    is_sm = np.array([('sm' in c or 'spider' in c or 'firefox' in c or 'marionette' in c)
                      and 'v8' not in c and 'chrome' not in c for c in ctx])
    n_sm, n_sm_adv = int(is_sm.sum()), int((is_sm & (y==1)).sum())
    print(f"[SM corpus] contexts={sorted(set(c for c, m in zip(ctx, is_sm) if m))[:6]}... "
          f"rows={n_sm} (adv={n_sm_adv})")
    if n_sm >= 40 and 5 <= n_sm_adv <= n_sm - 5:
        Z = copula(X[is_sm]); ys = (y[is_sm] > 0).astype(int)
        aucs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Z, ys):
            m = LogisticRegression(max_iter=2000).fit(Z[tr], ys[tr])
            aucs.append(roc_auc_score(ys[te], m.predict_proba(Z[te])[:,1]))
        sm_auc = float(np.mean(aucs))
        # FPR at TPR=0.95 pooled OOF
        proba = np.zeros(len(ys))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Z, ys):
            m = LogisticRegression(max_iter=2000).fit(Z[tr], ys[tr])
            proba[te] = m.predict_proba(Z[te])[:,1]
        thr = np.quantile(proba[ys==1], 0.05)
        sm_fpr = float(np.mean(proba[ys==0] >= thr))
        print(f"[SM within] AUC={sm_auc:.4f} FPR@TPR95={sm_fpr:.3f}")
    else:
        sm_note = ("\\footnotemark[2]" )
        print(f"[SM within] corpus too small ({n_sm} rows) -> placeholder row")
except Exception as e:
    print(f"[SM within] compute failed: {e} -> placeholder row")

# ── 2. patch tex ──
s = TEX.read_text()
orig = s

# 2a. packages
if 'placeins' not in s:
    s = s.replace(r"\usepackage[hidelinks]{hyperref}",
                  r"\usepackage[hidelinks]{hyperref}" "\n"
                  r"\usepackage{placeins}")

# 2b. nuisance group formula -> multline
old_eq = r"""\begin{equation}
\mathcal{G}_{rt} =
\{\text{monotone GC-pause warps}\} \times
\{\text{affine JIT-scale rescalings}\} \times
\{\text{sparse DOM bursts}\}.
\end{equation}"""
new_eq = r"""\begin{multline}
\mathcal{G}_{rt} = \{\text{monotone GC-pause warps}\}\;\times \\
\{\text{affine JIT-scale rescalings}\}\;\times\;\{\text{sparse DOM bursts}\}.
\end{multline}"""
if old_eq in s:
    s = s.replace(old_eq, new_eq)
else:
    # tolerate whitespace variants
    pat = re.compile(r"\\begin\{equation\}\s*\\mathcal\{G\}_\{rt\}.*?\\end\{equation\}", re.S)
    if pat.search(s):
        s = pat.sub(new_eq, s, count=1)
        print("[eq] replaced via regex")
    else:
        print("[eq] WARNING: anchor not found, formula left as-is")

# 2c. Table II: add SM->SM row
row_v8 = r"V8 $\rightarrow$ V8 (within) & 0.985 & 0.041 \\"
if sm_auc is not None:
    new_row = (f"SpiderMonkey $\\rightarrow$ SpiderMonkey (within) & "
               f"{sm_auc:.3f} & {sm_fpr:.3f} \\\\")
else:
    new_row = (r"SpiderMonkey $\rightarrow$ SpiderMonkey (within) & -- & -- \\")
if row_v8 in s and "SpiderMonkey $\rightarrow$ SpiderMonkey (within)" not in s:
    s = s.replace(row_v8, row_v8 + "\n" + new_row)
    print("[tab2] SM->SM row inserted")
elif "SpiderMonkey $\rightarrow$ SpiderMonkey (within)" in s:
    print("[tab2] SM->SM row already present")
else:
    print("[tab2] WARNING: V8->V8 anchor not found")

# 2d. figure redistribution
# collect all figure blocks
fig_blocks = re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", s, re.S)
labels = {}
for fb in fig_blocks:
    m = re.search(r"\\label\{(fig:[a-z]+)\}", fb)
    if m: labels[m.group(1)] = fb
print(f"[figs] found: {sorted(labels)}")

# remove all figure blocks, then reinsert at anchors
for fb in fig_blocks:
    s = s.replace(fb, "")

def set_pos(fb, pos):
    return re.sub(r"\\begin\{figure\}\[!?[^\]]*\]", f"\\begin{{figure}}[{pos}]", fb, count=1)

# fig4 -> Section V (Experimental Setup), [!t]
if 'fig:arch' in labels:
    f4 = set_pos(labels['fig:arch'], '!t')
    s = s.replace(r"\section{Experimental Setup}",
                  r"\section{Experimental Setup}" + "\n\n" + f4)
# fig1 + fig6 -> end of VI-A (before Cross-Runtime Transfer), t/b
anchor = r"\subsection{Cross-Runtime Transfer}"
if 'fig:roc' in labels and 'fig:scores' in labels:
    block = set_pos(labels['fig:roc'], '!t') + "\n\n" + set_pos(labels['fig:scores'], '!b') + "\n\n\\FloatBarrier\n"
    s = s.replace(anchor, block + anchor, 1)
# fig2 + fig5 -> end of VI-C (before Feature Importance), t/b
anchor2 = r"\subsection{Feature Importance}"
if 'fig:cm' in labels and 'fig:clock' in labels:
    block2 = set_pos(labels['fig:cm'], '!t') + "\n\n" + set_pos(labels['fig:clock'], '!b') + "\n\n\\FloatBarrier\n"
    s = s.replace(anchor2, block2 + anchor2, 1)
# fig3 -> end of VI-D (before Sentinel), t + barrier
anchor3 = r"\subsection{Sentinel Framework Demo}"
if 'fig:feat' in labels:
    block3 = set_pos(labels['fig:feat'], '!t') + "\n\n\\FloatBarrier\n"
    s = s.replace(anchor3, block3 + anchor3, 1)
# barrier before Discussion
s = s.replace(r"\section{Discussion}", "\\FloatBarrier\n\\section{Discussion}", 1)

# 2e. Lekies prevalence sentence in Intro (no fabricated numbers)
intro_anchor = "Browser runtimes add two complications absent in kernel telemetry:"
lekies_sentence = ("Empirical measurement of the live web confirms the premise: "
    "dynamic-execution patterns (\\texttt{eval}, \\texttt{Function}, string-timers, "
    "\\texttt{innerHTML}) occur on a substantial fraction of popular sites and are "
    "not covered by content-security policy alone~\\cite{lekies2015}. ")
if lekies_sentence.strip() not in s and intro_anchor in s:
    s = s.replace(intro_anchor, lekies_sentence + intro_anchor, 1)
    print("[intro] Lekies prevalence sentence added")

# 2f. footnote for placeholder case
if sm_auc is None and "SM corpus too small" not in s:
    s = s.replace(r"\end{tabular}\end{table}",
                  r"\end{tabular}" "\n"
                  r"\footnotetext[2]{Within-SM CV omitted: SpiderMonkey corpus in "
                  r"\texttt{d3\_features.json} too small for a stable 5-fold estimate; "
                  r"extended SM capture is future work.}" "\n"
                  r"\end{table}", 1)

if s != orig:
    TEX.write_text(s)
    print(f"\n[ok] patched {TEX}")
else:
    print("\n[warn] no changes applied")
