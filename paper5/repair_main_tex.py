#!/usr/bin/env python3
"""
Repair paper5/main.tex after fix_main_tex.py:
1) Fix backspace-corrupted '\\begin{figure}' (re.sub replacement ate \\b).
2) Compute within-SM AUC: first from d4_*.json, else from raw SM corpora
   (CDP events OR Gecko profiler markers, format-tolerant).
3) Replace placeholder SM->SM row in Table II; drop footnote if real number found.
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
s = TEX.read_text(encoding='utf-8', errors='replace')
orig = s

# ── 1. fix backspace-eaten \begin{figure} ──
n_bs = s.count('\x08')
s = s.replace('\x08egin{figure}', '\\begin{figure}')
s = re.sub(r'(?<![\\\w])egin\{figure\}', r'\\begin{figure}', s)
s = s.replace('\x08', '')
print(f"[fix1] backspace chars removed: {n_bs}; \\begin{{figure}} count now: {s.count(chr(92)+'begin{figure}')}")

# ── 2. within-SM AUC ──
sm_auc = sm_fpr = None

# 2a. look into d4 result files
def walk(o, path=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from walk(v, f"{path}[{i}]")
    else:
        yield path, o
cands = []
for jf in ['d4_unified_results.json', 'd4_transfer.json', 'd4_domain_adaptation_results.json']:
    p = ROOT/'paper5'/jf
    if not p.exists(): continue
    try: d = json.loads(p.read_text())
    except Exception: continue
    for path, v in walk(d):
        lp = path.lower()
        if isinstance(v, (int, float)) and 0.5 < v < 1.0 and \
           (('sm' in lp or 'spider' in lp or 'firefox' in lp) and ('within' in lp or 'same' in lp or 'internal' in lp)):
            cands.append((path, float(v)))
print(f"[2a] d4 within-SM candidates: {cands[:5]}")
if cands:
    sm_auc = cands[0][1]; sm_fpr = None

# 2b. else compute from raw SM corpora
if sm_auc is None:
    def gecko_events(prof):
        st = prof.get('stringTable') or []
        evs = []
        for th in prof.get('threads', []):
            mk = th.get('markers')
            if isinstance(mk, dict) and 'data' in mk:
                for row in mk['data']:
                    ni, t = row[0], row[1]
                    d = row[2] if len(row) > 2 else {}
                    name = st[ni] if isinstance(ni, int) and ni < len(st) else str((d or {}).get('type', ni))
                    evs.append({'name': str(name), 'ts': float(t)})
            elif isinstance(mk, list):
                for m in mk:
                    evs.append({'name': str(m.get('name') or (m.get('data') or {}).get('type', '')),
                                'ts': float(m.get('startTime', m.get('time', 0)))})
        return evs

    def events_of(d):
        for k in ('events', 'traceEvents'):
            if isinstance(d.get(k), list) and d[k]: return d[k]
        if isinstance(d.get('profile'), dict): return gecko_events(d['profile'])
        if 'threads' in d: return gecko_events(d)
        if 'markers' in d: return gecko_events({'threads': [{'markers': d['markers']}]})
        return []

    def feats(evs):
        if not evs or len(evs) < 5: return None
        ts = np.array([e.get('ts', 0) for e in evs], float)
        names = [str(e.get('name', '')).lower() for e in evs]
        iv = np.diff(np.sort(ts)); iv = iv[iv > 0]
        if len(iv) < 3: return None
        n = len(evs)
        gc = sum('gc' in x for x in names)
        comp = sum(any(k in x for k in ('compile', 'ion', 'baseline', 'jit')) for x in names)
        ev = sum('eval' in x for x in names)
        dom = sum(any(k in x for k in ('dom', 'layout', 'paint', 'restyle')) for x in names)
        return [n, float(np.mean(iv)), float(np.std(iv)), float(np.percentile(iv, 95)),
                gc/n, comp/n, ev/n, dom/n, float(ts.max()-ts.min())]

    X, y = [], []
    dirs = [ROOT/'data'/'scale_sm_profiles', ROOT/'data'/'raw_sm_profiles',
            ROOT/'data'/'raw_spidermonkey_adv', ROOT/'data'/'raw_spidermonkey',
            ROOT/'data'/'firefox_marionette_traces', ROOT/'data'/'firefox_profiler_traces']
    for D in dirs:
        if not D.exists(): continue
        got = 0
        for f in sorted(D.glob('*.json')):
            fn = f.name.lower()
            lab = 0 if ('ben' in fn) else (1 if ('adv' in fn) else None)
            if lab is None: continue
            try: d = json.loads(f.read_text())
            except Exception: continue
            v = feats(events_of(d))
            if v is None: continue
            X.append(v); y.append(lab); got += 1
        print(f"   [SM] {D.name}: +{got}")
    X = np.array(X); y = np.array(y)
    print(f"[2b] SM corpus: {len(X)} rows, adv={int(y.sum())}")
    if len(X) >= 60 and 10 <= y.sum() <= len(X)-10:
        Z = np.zeros_like(X, float)
        for j in range(X.shape[1]):
            col = X[:, j]
            if np.std(col) < 1e-12: continue
            Z[:, j] = norm.ppf(np.clip(rankdata(col)/(len(col)+1), 1e-9, 1-1e-9))
        aucs, proba = [], np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Z, y):
            m = LogisticRegression(max_iter=2000).fit(Z[tr], y[tr])
            proba[te] = m.predict_proba(Z[te])[:, 1]
            aucs.append(roc_auc_score(y[te], proba[te]))
        sm_auc = float(np.mean(aucs))
        thr = np.quantile(proba[y == 1], 0.05)
        sm_fpr = float(np.mean(proba[y == 0] >= thr))
        print(f"[2b] within-SM AUC={sm_auc:.4f} FPR@TPR95={sm_fpr:.3f}")

# ── 3. patch Table II row ──
row_re = re.compile(r'(SpiderMonkey\s*\$?\\?rightarrow\$?\s*SpiderMonkey\s*\(within\)[^\n\\]*)(\\\\?)')
m = row_re.search(s)
if not m:
    m = re.search(r'[^\n]*SpiderMonkey \(within\)[^\n]*', s)
if m:
    if sm_auc is not None:
        fpr_txt = f"{sm_fpr:.3f}" if sm_fpr is not None else r"\textit{n/r}"
        new = f"SpiderMonkey $\\rightarrow$ SpiderMonkey (within) & {sm_auc:.3f} & {fpr_txt} \\\\"
        s = s[:m.start()] + new + s[m.end():]
        # drop now-unneeded footnote
        s = s.replace('\\footnotemark[2]', '')
        s = re.sub(r'\\footnotetext\[2\]\{.*?\}', '', s, flags=re.S)
        print(f"[fix3] SM->SM row set to AUC={sm_auc:.3f}")
    else:
        new = r"SpiderMonkey $\rightarrow$ SpiderMonkey (within) & \textit{n/a}\footnotemark[2] & \textit{n/a} \\"
        s = s[:m.start()] + new + s[m.end():]
        print("[fix3] SM->SM left as n/a with footnote (corpus insufficient)")
else:
    print("[fix3] WARNING: SM->SM row anchor not found")

if s != orig:
    TEX.write_text(s, encoding='utf-8')
    print(f"\n[ok] repaired {TEX}")
else:
    print("\n[warn] no changes")
print("Recompile: cd paper5 && pdflatex main.tex && pdflatex main.tex")
