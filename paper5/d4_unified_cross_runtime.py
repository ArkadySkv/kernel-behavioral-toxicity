#!/usr/bin/env python3
"""
Paper 5 D4: Unified Cross-Runtime Analysis (V8 + SpiderMonkey)
Читает V8 из scale_v8 + scale_massive (уже нормализованы)
Конвертирует SM из scale_sm_profiles (gecko format → events)
"""
import json, pathlib, numpy as np, re, collections
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*invalid value encountered in divide.*')
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

# ============ 1. LOAD V8 (уже нормализованы, есть ключ 'events') ============
print("=" * 80)
print("Paper 5 D4: Unified Cross-Runtime Analysis (V8 + SpiderMonkey)")
print("=" * 80)

v8_benign, v8_adv = [], []
for d, lab_list in [('data/raw_v8', v8_benign), ('data/scale_v8', v8_benign)]:
    p = pathlib.Path(d)
    if not p.exists(): continue
    for f in sorted(p.glob('*.json')):
        s = json.loads(f.read_text())
        if s.get('events'):
            # parse label from filename
            if 'benign' in f.stem or 'ben_' in f.stem:
                s['label'] = 0
                v8_benign.append(s)
            elif 'adv' in f.stem or 'cve' in f.stem:
                s['label'] = 1
                v8_adv.append(s)

for d in ['data/raw_v8_adversarial', 'data/raw_v8_advanced', 'data/raw_v8_cve']:
    p = pathlib.Path(d)
    if not p.exists(): continue
    for f in sorted(p.glob('*.json')):
        s = json.loads(f.read_text())
        if s.get('events'):
            s['label'] = 1
            v8_adv.append(s)

print(f"[V8] Loaded: {len(v8_benign)} benign, {len(v8_adv)} adversarial")

# ============ 2. LOAD SM (gecko format → events conversion) ============
NAME_MAP = [('GCMajor','GCMajor'),('GCMinor','GCMinor'),('GCSlice','GCSlice'),
            ('CycleCollect','CycleCollection'),('DOMEvent','EventDispatch'),
            ('TimerFire','TimerFire'),('setTimeout','TimerFire'),
            ('Interpreter','FunctionCall'),('Baseline','FunctionCall'),
            ('Ion','FunctionCall'),('Wasm','FunctionCall'),
            ('Reflow','Layout'),('Styles','Layout'),('Paint','Paint'),
            ('JS::Run','FunctionCall'), ('MinorGC','GCMinor'), ('MajorGC','GCMajor')]

def sm_gecko_to_events(P):
    """Convert gecko profile JSON to normalized events list."""
    events = []
    for th in P.get('threads', []):
        st = th.get('stringTable') or P.get('meta', {}).get('stringTable') or []
        mk = th.get('markers')
        # Schema-based markers
        if isinstance(mk, dict) and 'schema' in mk:
            sch = mk['schema']
            iN = sch.get('name')
            iT = sch.get('startTime', sch.get('time'))
            iE = sch.get('endTime')
            if iN is None or iT is None: continue
            for row in mk.get('data', []):
                if iT >= len(row): continue
                nm = row[iN]
                nm = st[nm] if isinstance(nm, int) and nm < len(st) else str(nm)
                ts = row[iT]
                if ts is None: continue
                te = row[iE] if (iE is not None and iE < len(row)) else None
                dur = (te - ts) if te else 0.0
                events.append((float(ts) * 1000, float(dur) * 1000, nm))
        # List-based markers
        elif isinstance(mk, list):
            for m in mk:
                ts = m.get('startTime', m.get('time'))
                if ts is None: continue
                te = m.get('endTime')
                dur = (te - ts) if te else 0.0
                events.append((float(ts) * 1000, float(dur) * 1000, m.get('name', '')))
        # Samples (fallback)
        sm = th.get('samples')
        if isinstance(sm, dict) and 'schema' in sm:
            iT = sm['schema'].get('time')
            if iT is not None:
                for row in sm.get('data', []):
                    if iT < len(row) and row[iT] is not None:
                        events.append((float(row[iT]) * 1000, 0.0, 'Sample'))
    
    # Map to normalized events
    mapped = []
    for ts, dur, name in events:
        our = next((o for sub, o in NAME_MAP if sub in name), None)
        if our is None and name == 'Sample':
            our = 'FunctionCall'
        if our:
            mapped.append({'ts': int(ts), 'dur': int(dur), 'name': our, 'tau': ts / 1000.0})
    return mapped

sm_benign, sm_adv = [], []
sm_dir = pathlib.Path('data/scale_sm_profiles')
if sm_dir.exists():
    for f in sorted(sm_dir.glob('*.json')):
        try:
            P = json.loads(f.read_text())
        except Exception:
            continue
        events = sm_gecko_to_events(P)
        if len(events) < 10:
            continue
        s = {'events': events, 'session_id': f.stem}
        if 'benign' in f.stem or 'ben_' in f.stem:
            s['label'] = 0
            sm_benign.append(s)
        elif 'adv' in f.stem:
            s['label'] = 1
            sm_adv.append(s)

# Also check raw_sm_profiles (earlier collection)
sm_dir2 = pathlib.Path('data/raw_sm_profiles')
if sm_dir2.exists():
    for f in sorted(sm_dir2.glob('*.json')):
        try:
            P = json.loads(f.read_text())
        except Exception:
            continue
        events = sm_gecko_to_events(P)
        if len(events) < 10:
            continue
        s = {'events': events, 'session_id': f.stem}
        if f.stem.startswith('sm_benign') or f.stem.startswith('pair_benign'):
            s['label'] = 0
            sm_benign.append(s)
        elif f.stem.startswith('sm_adv') or f.stem.startswith('pair_adv'):
            s['label'] = 1
            sm_adv.append(s)

print(f"[SM] Loaded: {len(sm_benign)} benign, {len(sm_adv)} adversarial")

# SM diagnostics: count markers by kind in first file
if sm_dir.exists():
    sample_files = sorted(sm_dir.glob('*.json'))[:1]
    if sample_files:
        P = json.loads(sample_files[0].read_text())
        c = collections.Counter()
        for th in P.get('threads', []):
            st = th.get('stringTable') or []
            mk = th.get('markers')
            if isinstance(mk, dict) and 'schema' in mk:
                iN = mk['schema'].get('name')
                for row in mk.get('data', []):
                    if iN is not None and iN < len(row):
                        nm = row[iN]
                        nm = st[nm] if isinstance(nm, int) and nm < len(st) else str(nm)
                        c[nm] += 1
        print(f"[SM] Marker kinds in sample: {c.most_common(8)}")

# ============ 3. FEATURE EXTRACTION (30-dim runtime-agnostic) ============
CALL = {'FunctionCall', 'EventDispatch', 'TimerFire', 'EvaluateScript', 
        'CompileScript', 'RequestAnimationFrame'}

def stats(a):
    a = np.asarray(a, float)
    if len(a) < 2: return [0.0] * 8
    m = float(a.mean()); sd = float(a.std()) + 1e-9
    q = np.percentile(a, [10, 50, 75, 90])
    r = rankdata(a) / len(a)
    ac = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if len(a) > 2 else 0.0
    return [sd / (abs(m) + 1e-9), float((((a - m) / sd) ** 3).mean()),
            float((((a - m) / sd) ** 4).mean()), ac,
            float(-(r * np.log2(r + 1e-9)).sum()), float(q[3] / (q[1] + 1e-9)),
            float(q[2] / (q[1] + 1e-9)), float(q[1] / (q[0] + 1e-9))]

def feats(session):
    ev = session.get('events', [])
    if not ev: return np.zeros(30)
    ev = sorted(ev, key=lambda e: e.get('ts', 0))
    ts = np.array([e.get('tau', 0.0) for e in ev], float)
    gc = [e for e in ev if 'GC' in e.get('name', '')]
    call = [e for e in ev if e.get('name', '') in CALL]
    ct = sorted(e.get('ts', 0) for e in call)
    gt = sorted(e.get('ts', 0) for e in gc)
    cens = sum(1 for i in range(len(ct) - 1) 
               if any(ct[i] < g <= ct[i + 1] for g in gt)) / (len(ct) - 1) if len(ct) >= 2 else 0.0
    iv = np.diff(ts); iv = iv[iv > 0]
    li = np.log1p(iv) if len(iv) else np.array([0.0])
    med = float(np.median(li)); mad = 1.4826 * float(np.median(np.abs(li - med)))
    ci = li[np.abs(li - med) <= 3 * mad] if len(li) else li
    k = stats(ci)
    c2 = np.diff(np.array(ct, float)) if len(ct) > 1 else np.array([0.0])
    c2 = c2[c2 > 0] if len(c2) else np.array([0.0])
    kc = stats(c2)
    tail = [cens, len(gc) / (len(ev) + 1e-9), float(len(ev)), float(len(gc)), float(len(call)),
            float(ts.mean()) if len(ts) else 0.0, float(ts.std()) if len(ts) else 0.0,
            float(np.median(iv)) if len(iv) else 0.0,
            float(np.percentile(iv, 95)) if len(iv) else 0.0,
            float(sum(1 for e in ev if e.get('name') == 'EvaluateScript')),
            float(sum(1 for e in ev if e.get('name') == 'CompileScript')),
            float(len(ev) / 35.0), 35.0, 0.0]
    v = [float(x) for x in (k + kc + tail)]
    return np.nan_to_num(np.array((v + [0.0] * 30)[:30]))

# Build feature matrices
all_v8 = v8_benign + v8_adv
all_sm = sm_benign + sm_adv

if len(all_v8) == 0 or len(all_sm) == 0:
    raise SystemExit(f"Need both V8 and SM data. Got V8={len(all_v8)}, SM={len(all_sm)}")

X_v8 = np.array([feats(s) for s in all_v8])
y_v8 = np.array([s['label'] for s in all_v8])
X_sm = np.array([feats(s) for s in all_sm])
y_sm = np.array([s['label'] for s in all_sm])

print(f"\n[Features] V8: {X_v8.shape}, SM: {X_sm.shape}")
print(f"  V8 labels: {np.bincount(y_v8, minlength=2)} [benign, adv]")
print(f"  SM labels: {np.bincount(y_sm, minlength=2)} [benign, adv]")

# ============ 4. WITHIN-RUNTIME COPULA (separate) ============
def copula_fit_transform(X):
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        ranks = rankdata(X[:, j]) / (len(X) + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
    return Z

Z_v8 = copula_fit_transform(X_v8)
Z_sm = copula_fit_transform(X_sm)

# ============ 5. V8 INTERNAL CV ============
print("\n" + "=" * 80)
print("V8 INTERNAL (5-fold CV)")
print("=" * 80)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
v8_aucs = []
for fold, (tr, te) in enumerate(skf.split(Z_v8, y_v8)):
    clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
    clf.fit(Z_v8[tr], y_v8[tr])
    sc = clf.predict_proba(Z_v8[te])[:, 1]
    auc = roc_auc_score(y_v8[te], sc)
    v8_aucs.append(auc)
    print(f"  Fold {fold+1}: AUC={auc:.4f}")
print(f"  Mean: {np.mean(v8_aucs):.4f} +/- {np.std(v8_aucs):.4f}")

# ============ 6. SM INTERNAL CV ============
print("\n" + "=" * 80)
print("SM INTERNAL (5-fold CV)")
print("=" * 80)

if len(np.unique(y_sm)) < 2:
    print("  SKIP: only one class in SM data")
    sm_cv_auc = 0.0
else:
    sm_aucs = []
    for fold, (tr, te) in enumerate(skf.split(Z_sm, y_sm)):
        clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
        clf.fit(Z_sm[tr], y_sm[tr])
        sc = clf.predict_proba(Z_sm[te])[:, 1]
        auc = roc_auc_score(y_sm[te], sc)
        sm_aucs.append(auc)
        print(f"  Fold {fold+1}: AUC={auc:.4f}")
    sm_cv_auc = np.mean(sm_aucs)
    print(f"  Mean: {sm_cv_auc:.4f} +/- {np.std(sm_aucs):.4f}")

# ============ 7. CROSS-RUNTIME TRANSFER: V8 → SM ============
print("\n" + "=" * 80)
print("CROSS-RUNTIME TRANSFER: V8 → SpiderMonkey")
print("=" * 80)

# Method A: copula fit on combined (V8+SM) — domain alignment
X_combined = np.vstack([X_v8, X_sm])
Z_combined = copula_fit_transform(X_combined)
Z_v8_comb = Z_combined[:len(X_v8)]
Z_sm_comb = Z_combined[len(X_v8):]

clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
clf.fit(Z_v8_comb, y_v8)
sm_scores = clf.predict_proba(Z_sm_comb)[:, 1]

if len(np.unique(y_sm)) >= 2:
    transfer_auc = roc_auc_score(y_sm, sm_scores)
    
    # Bootstrap CI
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_sm), len(y_sm))
        if len(np.unique(y_sm[idx])) < 2: continue
        boot.append(roc_auc_score(y_sm[idx], sm_scores[idx]))
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    
    # Permutation test
    perm = []
    for _ in range(1000):
        perm.append(roc_auc_score(np.random.permutation(y_sm), sm_scores))
    p_val = np.mean([a >= transfer_auc for a in perm])
    
    # ROC points
    fpr, tpr, thr = roc_curve(y_sm, sm_scores)
    j_scores = tpr - fpr
    opt_idx = np.argmax(j_scores)
    tau = thr[opt_idx]
    tpr_opt = tpr[opt_idx]
    fpr_opt = fpr[opt_idx]
    
    print(f"  Transfer AUC: {transfer_auc:.4f} (95% CI: [{ci_lo:.4f}, {ci_hi:.4f}])")
    print(f"  Permutation p-value: {p_val:.6f}")
    print(f"  Optimal threshold: {tau:.4f}")
    print(f"  TPR @ optimal: {tpr_opt:.4f}")
    print(f"  FPR @ optimal: {fpr_opt:.4f}")
    
    # Score distributions
    print(f"\n  SM benign scores: mean={sm_scores[y_sm==0].mean():.4f}, "
          f"std={sm_scores[y_sm==0].std():.4f}")
    print(f"  SM adv scores:    mean={sm_scores[y_sm==1].mean():.4f}, "
          f"std={sm_scores[y_sm==1].std():.4f}")
else:
    transfer_auc = 0.0
    print("  SKIP: only one class in SM")

# ============ 8. SAVE RESULTS ============
results = {
    'v8_internal_cv_auc': float(np.mean(v8_aucs)),
    'v8_internal_cv_std': float(np.std(v8_aucs)),
    'sm_internal_cv_auc': float(sm_cv_auc) if len(np.unique(y_sm)) >= 2 else None,
    'transfer_v8_to_sm_auc': float(transfer_auc) if len(np.unique(y_sm)) >= 2 else None,
    'transfer_ci_95': [float(ci_lo), float(ci_hi)] if len(np.unique(y_sm)) >= 2 else None,
    'transfer_perm_p': float(p_val) if len(np.unique(y_sm)) >= 2 else None,
    'n_v8': len(all_v8),
    'n_sm': len(all_sm),
}
pathlib.Path('paper5/d4_unified_results.json').write_text(json.dumps(results, indent=2))
print(f"\n✓ Saved: paper5/d4_unified_results.json")
