#!/usr/bin/env python3
"""Context ablation: 3 experiments, same feats+copula+CV."""
import json, pathlib, numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

CALL = {'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}

def load(d, lab):
    out = []
    p = pathlib.Path(d)
    if not p.exists(): return out
    for f in sorted(p.glob('*.json')):
        s = json.loads(f.read_text())
        if s.get('events'):
            s['label'] = lab; out.append(s)
    return out

def stats(a):
    a = np.asarray(a, float)
    if len(a) < 2: return [0.0]*8
    m = float(a.mean()); sd = float(a.std())+1e-9
    q = np.percentile(a, [10,50,75,90]); r = rankdata(a)/len(a)
    ac = float(np.corrcoef(a[:-1], a[1:])[0,1]) if len(a) > 2 else 0.0
    return [sd/(abs(m)+1e-9), float((( (a-m)/sd )**3).mean()), float((( (a-m)/sd )**4).mean()),
            ac, float(-(r*np.log2(r+1e-9)).sum()), float(q[3]/(q[1]+1e-9)),
            float(q[2]/(q[1]+1e-9)), float(q[1]/(q[0]+1e-9))]

def feats(s):
    ev = sorted(s['events'], key=lambda e: e.get('ts', 0))
    ts = np.array([e.get('tau', 0.0) for e in ev], float)
    gc = [e for e in ev if 'GC' in e.get('name','')]
    call = [e for e in ev if e.get('name','') in CALL]
    ct = sorted(e['ts'] for e in call); gt = sorted(e['ts'] for e in gc)
    cens = 0.0
    if len(ct) >= 2:
        cens = sum(1 for i in range(len(ct)-1) if any(ct[i] < g <= ct[i+1] for g in gt))/(len(ct)-1)
    iv = np.diff(ts); iv = iv[iv > 0]
    li = np.log1p(iv) if len(iv) else np.array([0.0])
    med = float(np.median(li)); mad = 1.4826*float(np.median(np.abs(li-med)))
    ci = li[np.abs(li-med) <= 3*mad] if len(li) else li
    k = stats(ci)
    c2 = np.diff(np.array(ct, float)) if len(ct) > 1 else np.array([0.0])
    c2 = c2[c2 > 0] if len(c2) else np.array([0.0])
    kc = stats(c2)
    dur = float(s.get('duration_s', 6) or 6)
    tail = [cens, len(gc)/(len(ev)+1e-9), float(len(ev)), float(len(gc)), float(len(call)),
            float(ts.mean()) if len(ts) else 0.0, float(ts.std()) if len(ts) else 0.0,
            float(np.median(iv)) if len(iv) else 0.0, float(np.percentile(iv,95)) if len(iv) else 0.0,
            float(sum(1 for e in ev if e.get('name')=='EvaluateScript')),
            float(sum(1 for e in ev if e.get('name')=='CompileScript')),
            float(len(ev)/max(dur,1.0)), dur, float(hash(s['session_id']) % 1000)/1000.0]
    v = [float(x) for x in (k+kc+tail)]
    v = (v+[0.0]*30)[:30]
    return np.nan_to_num(np.array(v))

def copula(X):
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        Z[:, j] = norm.ppf(np.clip(rankdata(X[:, j])/(len(X)+1), 1e-9, 1-1e-9))
    return Z

def cv_auc(tr, te):
    Z = copula(np.vstack([feats(s) for s in tr+te]))
    y = np.array([s['label'] for s in tr+te])
    a = []
    for i1, i2 in StratifiedKFold(5, shuffle=True, random_state=42).split(Z, y):
        m = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42).fit(Z[i1], y[i1])
        a.append(roc_auc_score(y[i2], m.predict_proba(Z[i2])[:,1]))
    return float(np.mean(a)), float(np.std(a))

ben_real  = load('data/raw_v8', 0)
ben_blank = load('data/raw_v8_aboutblank', 0)
adv_blank = (load('data/raw_v8_adversarial',1) + load('data/raw_v8_advanced',1) + load('data/raw_v8_cve',1))
adv_real  = load('data/raw_v8_adv_realpage', 1)

rows = []
if ben_real and adv_blank:
    rows.append(('E1 context-confounded: benign@site vs adv@blank', cv_auc(ben_real, adv_blank)))
if ben_blank and adv_blank:
    rows.append(('E2 control (idle ctx):      benign@blank vs adv@blank', cv_auc(ben_blank, adv_blank)))
if ben_real and adv_real:
    rows.append(('E3 matched context:         benign@site vs adv@site+payload', cv_auc(ben_real, adv_real)))

print('\n=== CONTEXT ABLATION ===')
for name, (m, s) in rows:
    print(f'{name}: AUC={m:.4f} +/- {s:.4f}')
pathlib.Path('paper5/d3b_ablation.json').write_text(
    json.dumps({n: {'auc': m, 'std': s} for n, (m, s) in rows}, indent=2))
print('saved paper5/d3b_ablation.json')
