#!/usr/bin/env python3
"""Paper 5 D3 FINAL: binary detection + per-CWE-class AUC + multi-class macro-F1.
Fixed: feats() always returns exactly 30 floats; empty traces skipped."""
import json, pathlib, numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt

DIRS = [
    (pathlib.Path("data/raw_v8"), 0, 'benign'),
    (pathlib.Path("data/raw_v8_adversarial"), 1, 'basic'),
    (pathlib.Path("data/raw_v8_advanced"), 1, 'advanced'),
    (pathlib.Path("data/raw_v8_cve"), 1, 'cve'),
]
CALL = {'FunctionCall', 'EventDispatch', 'TimerFire',
        'EvaluateScript', 'CompileScript', 'RequestAnimationFrame'}

traces, skipped = [], 0
for d, lab, grp in DIRS:
    if not d.exists():
        continue
    for f in sorted(d.glob("*.json")):
        s = json.loads(f.read_text())
        if not s.get('events'):
            skipped += 1
            continue
        s['label'] = lab
        s['group'] = grp
        s['cwe'] = s.get('manifest', {}).get('cwe', 'none')
        traces.append(s)
print(f"Loaded {len(traces)} traces (skipped {skipped} empty): "
      f"benign={sum(t['label']==0 for t in traces)}, "
      f"adv={sum(t['label']==1 for t in traces)}")

def stats(a):
    a = np.asarray(a, dtype=float)
    if len(a) < 2:
        return [0.0] * 8
    m = float(np.mean(a)); sd = float(np.std(a)) + 1e-9
    q = np.percentile(a, [10, 50, 75, 90])
    r = rankdata(a) / len(a)
    ac = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if len(a) > 2 else 0.0
    return [sd / (abs(m) + 1e-9),
            float(np.mean(((a - m) / sd) ** 3)),
            float(np.mean(((a - m) / sd) ** 4)),
            ac,
            float(-np.sum(r * np.log2(r + 1e-9))),
            float(q[3] / (q[1] + 1e-9)),
            float(q[2] / (q[1] + 1e-9)),
            float(q[1] / (q[0] + 1e-9))]

def feats(s):
    ev = sorted(s.get('events', []), key=lambda e: e.get('ts', 0))
    ts = np.array([e.get('tau', 0.0) for e in ev], dtype=float)
    gc = [e for e in ev if 'GC' in e.get('name', '')]
    call = [e for e in ev if e.get('name', '') in CALL]
    ct = sorted(e['ts'] for e in call); gt = sorted(e['ts'] for e in gc)
    cens = 0.0
    if len(ct) >= 2:
        c = sum(1 for i in range(len(ct) - 1) if any(ct[i] < g <= ct[i + 1] for g in gt))
        cens = c / (len(ct) - 1)
    iv = np.diff(ts); iv = iv[iv > 0]
    li = np.log1p(iv) if len(iv) else np.array([0.0])
    med = float(np.median(li))
    mad = 1.4826 * float(np.median(np.abs(li - med)))
    ci = li[np.abs(li - med) <= 3 * mad] if len(li) else li
    k = stats(ci)
    ci2 = np.diff(np.array(ct, dtype=float)) if len(ct) > 1 else np.array([0.0])
    ci2 = ci2[ci2 > 0] if len(ci2) else np.array([0.0])
    kc = stats(ci2)
    dur = float(s.get('duration_s', 0) or 0)
    tail = [cens,
            len(gc) / (len(ev) + 1e-9),
            float(len(ev)), float(len(gc)), float(len(call)),
            float(np.mean(ts)) if len(ts) else 0.0,
            float(np.std(ts)) if len(ts) else 0.0,
            float(np.median(iv)) if len(iv) else 0.0,
            float(np.percentile(iv, 95)) if len(iv) else 0.0,
            float(sum(1 for e in ev if e.get('name') == 'EvaluateScript')),
            float(sum(1 for e in ev if e.get('name') == 'CompileScript')),
            float(len(ev) / max(dur, 1.0)),
            dur,
            float(hash(s['session_id']) % 1000) / 1000.0]
    v = [float(x) for x in (k + kc + tail)]
    v = (v + [0.0] * 30)[:30]
    return np.nan_to_num(np.array(v), nan=0.0, posinf=0.0, neginf=0.0)

X = np.array([feats(t) for t in traces])
y = np.array([t['label'] for t in traces])
cwe = np.array([t['cwe'] for t in traces])
assert X.shape[1] == 30, X.shape
print(f"Feature matrix: {X.shape}")

def copula(X):
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        Z[:, j] = norm.ppf(np.clip(rankdata(X[:, j]) / (len(X) + 1), 1e-9, 1 - 1e-9))
    return Z

Z = copula(X)

# --- binary CV ---
aucs = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Z, y):
    m = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4,
                      random_state=42).fit(Z[tr], y[tr])
    aucs.append(roc_auc_score(y[te], m.predict_proba(Z[te])[:, 1]))
print(f"\nBINARY CV AUC: {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")

# --- per-CWE one-vs-rest AUC ---
print("\nPER-CWE-CLASS AUC (one-vs-rest vs benign):")
rows = []
for cls in sorted(set(cwe)):
    if cls == 'none':
        continue
    pos = (cwe == cls)
    mask = pos | (y == 0)
    lb = pos[mask].astype(int)
    if lb.sum() < 2 or (1 - lb).sum() < 2:
        continue
    m = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4,
                      random_state=42).fit(Z[mask], lb)
    a = roc_auc_score(lb, m.predict_proba(Z[mask])[:, 1])
    rows.append((cls, int(lb.sum()), a))
    print(f"  {cls:10s} n={int(lb.sum()):3d}  AUC={a:.4f}")

# --- multi-class macro-F1 on CWE traces only ---
cm = cwe != 'none'
Zc, cc = Z[cm], cwe[cm]
le = sorted(set(cc))
ym = np.array([le.index(c) for c in cc])
mf1 = float('nan')
if len(le) >= 2 and np.bincount(ym).min() >= 2:
    nsp = min(3, int(np.bincount(ym).min()))
    preds = np.zeros_like(ym)
    for tr, te in StratifiedKFold(nsp, shuffle=True, random_state=42).split(Zc, ym):
        m = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4,
                          random_state=42).fit(Zc[tr], ym[tr])
        preds[te] = m.predict(Zc[te])
    mf1 = f1_score(ym, preds, average='macro')
    print(f"\nMULTI-CLASS CWE macro-F1 ({nsp}-fold CV, cve traces only): {mf1:.4f}")
    print(classification_report(ym, preds, target_names=le, digits=3, zero_division=0))

# --- plot ---
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
if rows:
    ax[0].bar([r[0] for r in rows], [r[2] for r in rows], color='steelblue')
    ax[0].set_ylim(0.5, 1.0)
    ax[0].set_title('Per-CWE-class AUC (one-vs-rest)')
    ax[0].tick_params(axis='x', rotation=45)
ax[1].hist(Z[y == 0][:, 0], bins=15, alpha=0.5, label='benign')
ax[1].hist(Z[y == 1][:, 0], bins=15, alpha=0.5, label='adversarial')
ax[1].set_title('Copula dim-0 separation')
ax[1].legend()
plt.tight_layout()
plt.savefig('paper5/fig_d3_final.png', dpi=150)

out = {'binary_cv_auc': [float(np.mean(aucs)), float(np.std(aucs))],
       'per_cwe_auc': {c: float(a) for c, n, a in rows},
       'multiclass_macro_f1': None if np.isnan(mf1) else float(mf1),
       'n_traces': int(len(traces)), 'n_skipped_empty': int(skipped),
       'n_cwe_classes': int(len(rows))}
pathlib.Path('paper5/d3_final_results.json').write_text(json.dumps(out, indent=2))
print("\nSaved: paper5/d3_final_results.json, paper5/fig_d3_final.png")
