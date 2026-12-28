#!/usr/bin/env python3
"""
Paper 5 D11: Rigorous evaluation of D10 semantic-diversity dataset.
Protocols:
  A) Random 5-fold CV (reproduce D10 number, train-only copula)
  B) GroupKFold by payload variant (honest generalization)
  C) Held-out variants: train v00-14, test v15-19 (unseen implementations)
  D) Cross-session probe: train D10 -> test old scale_massive traces
Plus: bootstrap CI (group-level), permutation tests, confusion matrix,
feature importance, leakage delta report.
"""
import json, re, pathlib, warnings
import numpy as np
from collections import Counter
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import (roc_auc_score, f1_score, classification_report,
                             confusion_matrix, roc_curve)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

TRACES = pathlib.Path("data/semantic_diversity/traces")
OUT = pathlib.Path("data/semantic_diversity")
RNG = np.random.default_rng(42)

# ──────────────────────────────────────────────────────────────
# Feature extractor — IDENTICAL to D10 (30-dim, last 2 placeholders)
# ──────────────────────────────────────────────────────────────
CALL = {'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}

def extract_features(events):
    if not events or len(events) < 5:
        return np.zeros(30)
    events = sorted(events, key=lambda e: e.get('ts', 0))
    ts = np.array([e.get('ts', 0) for e in events], float)
    gc = [e for e in events if 'GC' in e.get('name','')]
    call = [e for e in events if e.get('name','') in CALL]
    ct = sorted(e.get('ts',0) for e in call)
    gt = sorted(e.get('ts',0) for e in gc)
    censor = 0.0
    if len(ct) >= 2:
        c = sum(1 for i in range(len(ct)-1) if any(ct[i] < g <= ct[i+1] for g in gt))
        censor = c/(len(ct)-1)
    iv = np.diff(ts); iv = iv[iv>0]
    li = np.log1p(iv) if len(iv) else np.array([0.0])
    med = float(np.median(li)) if len(li) else 0.0
    mad = 1.4826*float(np.median(np.abs(li-med))) if len(li) else 0.0
    ci = li[np.abs(li-med) <= 3*mad] if len(li) else li
    def block(a):
        if len(a) < 2: return [0.0]*5 + [1.0]*3
        m=float(a.mean()); s=float(a.std())+1e-9
        cv=s/(abs(m)+1e-9)
        sk=float(np.mean(((a-m)/s)**3)); ku=float(np.mean(((a-m)/s)**4))
        ac=float(np.corrcoef(a[:-1],a[1:])[0,1]) if len(a)>2 else 0.0
        if not np.isfinite(ac): ac=0.0
        r=rankdata(a)/len(a); H=float(-(r*np.log2(r+1e-9)).sum())
        q=np.percentile(a,[10,50,75,90])
        return [cv,sk,ku,ac,H,float(q[3]/(q[1]+1e-9)),float(q[2]/(q[1]+1e-9)),float(q[1]/(q[0]+1e-9))]
    k = block(ci)
    c2 = np.diff(np.array(ct,float)) if len(ct)>1 else np.array([0.0])
    c2 = c2[c2>0] if len(c2) else np.array([0.0])
    kc = block(c2)
    return np.nan_to_num(np.array([
        med, mad, censor, *k, *kc,
        len(gc)/(len(events)+1e-9),
        float(sum(1 for e in events if 'Compile' in e.get('name','') or 'Evaluate' in e.get('name',''))),
        float(len(events)), float(len(gc)), float(len(call)),
        float(ts.mean()), float(ts.std()),
        float(np.median(iv)) if len(iv) else 0.0,
        float(np.percentile(iv,95)) if len(iv) else 0.0,
        0.0, 0.0]))

FEAT_NAMES = ['interval_med','interval_mad','censor_frac','cv','skew','kurt','autocorr','H_rank',
    'q90_q50','q75_q50','q50_q10','call_cv','call_skew','call_kurt','call_autocorr','call_H',
    'call_q90_q50','call_q75_q50','call_q50_q10','irq_ratio','mem_read','n_events','n_gc','n_call',
    'ts_mean','ts_std','interval_med2','interval_p95','pad1','pad2']

# ──────────────────────────────────────────────────────────────
# Train-only Gaussian copula (fixes transductive leakage)
# ──────────────────────────────────────────────────────────────
class TrainCopula:
    def fit(self, X):
        self.cols_ = [np.sort(X[:,j]) for j in range(X.shape[1])]
        self.n_ = len(X)
        return self
    def transform(self, X):
        Z = np.zeros_like(X, dtype=float)
        n = self.n_
        for j, s in enumerate(self.cols_):
            if s[0] == s[-1]: continue
            lo = np.searchsorted(s, X[:,j], side='left')
            hi = np.searchsorted(s, X[:,j], side='right')
            u = (lo+hi)/2.0/n
            Z[:,j] = norm.ppf(np.clip(u, 0.5/n, 1-0.5/n))
        return Z

# ──────────────────────────────────────────────────────────────
# 1. Load D10 traces + metadata (group = payload variant)
# ──────────────────────────────────────────────────────────────
print("="*80); print("D11: RIGOROUS EVALUATION OF D10"); print("="*80)
Xs, ys, groups, cwes, variants, stems = [], [], [], [], [], []
n_zero = 0
for f in sorted(TRACES.glob("*.json")):
    stem = f.stem
    m = re.match(r'adv_CWE-(\d+)_(\d+)_(\d+)$', stem)
    if m:
        cwe = f"CWE-{m.group(1)}"; var = int(m.group(2))
        label = 1; group = f"{cwe}_v{var:02d}"
    elif stem.startswith("benign_"):
        i = int(stem.split('_')[1]); var = i % 20
        cwe = "benign"; label = 0; group = f"ben_v{var:02d}"
    else:
        continue
    try:
        ev = json.loads(f.read_text()).get('events', [])
    except Exception:
        continue
    x = extract_features(ev)
    if np.count_nonzero(x) < 5:
        n_zero += 1; continue
    Xs.append(x); ys.append(label); groups.append(group)
    cwes.append(cwe); variants.append(var); stems.append(stem)

X = np.array(Xs); y = np.array(ys)
groups = np.array(groups); cwes = np.array(cwes); variants = np.array(variants)
# drop constant columns (placeholders)
keep = np.where(X.std(axis=0) > 1e-12)[0]
X = X[:, keep]
feat_names = [FEAT_NAMES[i] for i in keep]

print(f"\nLoaded {len(X)} valid traces ({n_zero} zero-filtered), {X.shape[1]} active features")
print(f"Benign: {(y==0).sum()}  Adversarial: {(y==1).sum()}")
print(f"Unique payload-variant groups: {len(set(groups))}")
print("Class counts:", dict(Counter(cwes[y==1])))

# ──────────────────────────────────────────────────────────────
# Evaluation helpers (OOF pooling)
# ──────────────────────────────────────────────────────────────
def run_cv(splits, X, y, task, classes=None):
    """task='binary' -> LogReg + AUC; task='multi' -> RF + macro-F1/AUC. Returns OOF."""
    n = len(y)
    oof_score = np.zeros(n)
    oof_pred = np.zeros(n, dtype=int)
    oof_proba = np.zeros((n, len(classes))) if task=='multi' else None
    fold_metrics = []
    for tr, te in splits:
        cop = TrainCopula().fit(X[tr])
        Ztr, Zte = cop.transform(X[tr]), cop.transform(X[te])
        if task == 'binary':
            clf = LogisticRegression(max_iter=2000, random_state=42)
            clf.fit(Ztr, y[tr])
            s = clf.predict_proba(Zte)[:,1]
            oof_score[te] = s; oof_pred[te] = (s>=0.5).astype(int)
            if len(np.unique(y[te]))>1:
                fold_metrics.append(roc_auc_score(y[te], s))
        else:
            clf = RandomForestClassifier(n_estimators=300, max_depth=15,
                                         random_state=42, n_jobs=-1)
            clf.fit(Ztr, y[tr])
            p = clf.predict_proba(Zte)
            pred = clf.classes_[np.argmax(p, axis=1)]
            oof_pred[te] = pred
            for k, c in enumerate(clf.classes_):
                oof_proba[te, (int(c) if isinstance(c, (int, np.integer)) else classes.index(c))] = p[:,k]
            fold_metrics.append(f1_score(y[te], pred, average='macro'))
    return oof_score, oof_pred, oof_proba, fold_metrics

def group_bootstrap(y, score, groups, metric, B=1000):
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups==g)[0] for g in ug}
    vals = []
    for _ in range(B):
        pick = RNG.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        if len(np.unique(y[idx])) < 2: continue
        vals.append(metric(y[idx], score[idx]))
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)

def perm_test(y, score, metric, B=1000):
    obs = metric(y, score)
    cnt = 0
    for _ in range(B):
        if metric(RNG.permutation(y), score) >= obs: cnt += 1
    return (cnt+1)/(B+1)

auc = lambda yy, ss: roc_auc_score(yy, ss)
mf1 = lambda yy, pp: f1_score(yy, pp, average='macro')

results = {}

# ──────────────────────────────────────────────────────────────
# 2. PROTOCOL A: random 5-fold (reproduce, train-only copula)
# ──────────────────────────────────────────────────────────────
print("\n" + "="*80); print("PROTOCOL A: Random 5-fold CV (train-only copula)"); print("="*80)
skf = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
sA, pA, _, fA = run_cv(skf, X, y, 'binary')
print(f"Binary AUC (OOF): {roc_auc_score(y, sA):.4f}   folds: {np.round(fA,4)}")

adv = y==1
Xa, ya_str = X[adv], cwes[adv]
classes = sorted(set(ya_str)); ya = np.array([classes.index(c) for c in ya_str])
ga = groups[adv]
skfa = list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xa, ya))
_, pA_m, prA_m, fA_m = run_cv(skfa, Xa, ya, 'multi', classes)
print(f"Multiclass macro-F1 (OOF): {mf1(ya, pA_m):.4f}   folds: {np.round(fA_m,4)}")
print(f"Multiclass macro-AUC (OOF): {roc_auc_score(ya, prA_m, multi_class='ovr', average='macro'):.4f}")
results['A_random_cv'] = {'binary_auc': float(roc_auc_score(y,sA)),
                          'multi_f1': float(mf1(ya,pA_m))}

# ──────────────────────────────────────────────────────────────
# 3. PROTOCOL B: GroupKFold by payload variant  ← HEADLINE NUMBER
# ──────────────────────────────────────────────────────────────
print("\n" + "="*80); print("PROTOCOL B: GroupKFold by payload VARIANT (honest)"); print("="*80)
gkf = list(GroupKFold(5).split(X, y, groups))
sB, pB, _, fB = run_cv(gkf, X, y, 'binary')
aucB = roc_auc_score(y, sB)
ciB = group_bootstrap(y, sB, groups, auc)
pvalB = perm_test(y, sB, auc)
print(f"Binary AUC (OOF): {aucB:.4f}  95% CI [{ciB[0]:.4f}, {ciB[1]:.4f}]  perm p={pvalB:.4f}")

gkfa = list(GroupKFold(5).split(Xa, ya, ga))
_, pB_m, prB_m, fB_m = run_cv(gkfa, Xa, ya, 'multi', classes)
f1B = mf1(ya, pB_m)
aucB_m = roc_auc_score(ya, prB_m, multi_class='ovr', average='macro')
ciB_m = group_bootstrap(ya, pB_m, ga, mf1)
pvalB_m = perm_test(ya, pB_m, mf1)
print(f"Multiclass macro-F1 (OOF): {f1B:.4f}  95% CI [{ciB_m[0]:.4f}, {ciB_m[1]:.4f}]  perm p={pvalB_m:.4f}")
print(f"Multiclass macro-AUC (OOF): {aucB_m:.4f}")
print("\nPer-class report (Protocol B, OOF):")
print(classification_report(ya, pB_m, target_names=classes, digits=3))
results['B_group_cv'] = {'binary_auc': float(aucB), 'binary_ci': list(map(float,ciB)),
    'binary_perm_p': float(pvalB), 'multi_f1': float(f1B), 'multi_f1_ci': list(map(float,ciB_m)),
    'multi_perm_p': float(pvalB_m), 'multi_auc': float(aucB_m)}

# ──────────────────────────────────────────────────────────────
# 4. PROTOCOL C: held-out variants (train v00-14, test v15-19)
# ──────────────────────────────────────────────────────────────
print("\n" + "="*80); print("PROTOCOL C: UNSEEN VARIANTS (train v00-14 → test v15-19)"); print("="*80)
tr = variants <= 14; te = variants >= 15
cop = TrainCopula().fit(X[tr]); Ztr, Zte = cop.transform(X[tr]), cop.transform(X[te])
clf = LogisticRegression(max_iter=2000, random_state=42).fit(Ztr, y[tr])
sC = clf.predict_proba(Zte)[:,1]
aucC = roc_auc_score(y[te], sC)
ciC = group_bootstrap(y[te], sC, groups[te], auc)
pvalC = perm_test(y[te], sC, auc)
fpr, tpr, thr = roc_curve(y[te], sC)
tpr5 = tpr[np.where(fpr<=0.05)[0][-1]]
print(f"Binary AUC: {aucC:.4f}  CI [{ciC[0]:.4f}, {ciC[1]:.4f}]  p={pvalC:.4f}  TPR@FPR≤5%={tpr5:.4f}")

tra = tr[adv]; tea = te[adv]
copa = TrainCopula().fit(Xa[tra]); Zatr, Zate = copa.transform(Xa[tra]), copa.transform(Xa[tea])
rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(Zatr, ya[tra]); pC_m = rf.predict(Zate)
f1C = mf1(ya[tea], pC_m)
ciC_m = group_bootstrap(ya[tea], pC_m, ga[tea], mf1)
print(f"Multiclass macro-F1 (unseen variants): {f1C:.4f}  CI [{ciC_m[0]:.4f}, {ciC_m[1]:.4f}]")
print(classification_report(ya[tea], pC_m, target_names=classes, digits=3))
results['C_unseen_variants'] = {'binary_auc': float(aucC), 'binary_ci': list(map(float,ciC)),
    'tpr_at_fpr5': float(tpr5), 'multi_f1': float(f1C), 'multi_f1_ci': list(map(float,ciC_m))}

# ──────────────────────────────────────────────────────────────
# 5. PROTOCOL D: cross-session probe (D10 → old scale_massive)
# ──────────────────────────────────────────────────────────────
print("\n" + "="*80); print("PROTOCOL D: CROSS-SESSION probe (D10 → scale_massive)"); print("="*80)
SM_DIR = pathlib.Path("data/scale_massive")
Xs2, ys2, cs2 = [], [], []
if SM_DIR.exists():
    for f in sorted(SM_DIR.glob("*.json")):
        stem = f.stem
        m = re.match(r'adv_cwe(\d+)_(\d+)$', stem)
        if m: lab, cw = 1, f"CWE-{m.group(1)}"
        elif stem.startswith('benign_'): lab, cw = 0, 'benign'
        else: continue
        try: ev = json.loads(f.read_text()).get('events', [])
        except Exception: continue
        x = extract_features(ev)
        if np.count_nonzero(x) < 5: continue
        Xs2.append(x[keep]); ys2.append(lab); cs2.append(cw)
if Xs2:
    X2, y2, c2 = np.array(Xs2), np.array(ys2), np.array(cs2)
    copD = TrainCopula().fit(X); Z2 = copD.transform(X2)
    clfD = LogisticRegression(max_iter=2000, random_state=42).fit(copD.transform(X), y)
    sD = clfD.predict_proba(Z2)[:,1]
    aucD = roc_auc_score(y2, sD)
    print(f"Loaded {len(X2)} old-session traces. Binary transfer AUC: {aucD:.4f}")
    print("NOTE: old dataset has context confound (benign=real sites, adv=local files).")
    print("A drop here = context/session shift, report as limitation probe, not headline.")
    results['D_cross_session'] = {'n': len(X2), 'binary_auc': float(aucD)}
else:
    print("scale_massive not found — skipped.")

# ──────────────────────────────────────────────────────────────
# 6. Feature importance (RF on multiclass, all adv)
# ──────────────────────────────────────────────────────────────
print("\n" + "="*80); print("FEATURE IMPORTANCE (RF, multiclass)"); print("="*80)
rf_full = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
rf_full.fit(TrainCopula().fit(Xa).transform(Xa), ya)
imp = rf_full.feature_importances_
order = np.argsort(imp)[::-1]
for i in order[:12]:
    print(f"  {feat_names[i]:20s} {imp[i]:.4f}")
results['top_features'] = [(feat_names[i], float(imp[i])) for i in order[:12]]

# ──────────────────────────────────────────────────────────────
# 7. Figures + leakage delta + save
# ──────────────────────────────────────────────────────────────
cm = confusion_matrix(ya, pB_m)
fig, ax = plt.subplots(figsize=(10,8))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha='right')
ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, cm[i,j], ha='center', va='center',
                color='white' if cm[i,j]>cm.max()/2 else 'black')
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title(f'D11 Protocol B (variant-grouped OOF) — macro-F1={f1B:.3f}')
plt.colorbar(im); plt.tight_layout()
plt.savefig(OUT/'d11_confusion_groupcv.png', dpi=150); plt.close()

leak_bin = results['A_random_cv']['binary_auc'] - aucB
leak_mc  = results['A_random_cv']['multi_f1'] - f1B
results['leakage_delta'] = {'binary': float(leak_bin), 'multiclass_f1': float(leak_mc)}

print("\n" + "="*80); print("HEADLINE SUMMARY"); print("="*80)
print(f"{'Protocol':<34}{'Binary AUC':>12}{'Multi F1':>12}")
print(f"{'A random CV (reproduce)':<34}{results['A_random_cv']['binary_auc']:>12.4f}{results['A_random_cv']['multi_f1']:>12.4f}")
print(f"{'B variant-grouped CV ★':<34}{aucB:>12.4f}{f1B:>12.4f}")
print(f"{'C unseen variants ★★':<34}{aucC:>12.4f}{f1C:>12.4f}")
if 'D_cross_session' in results:
    print(f"{'D cross-session probe':<34}{results['D_cross_session']['binary_auc']:>12.4f}{'—':>12}")
print(f"\nLeakage delta (A−B): binary {leak_bin:+.4f}, multiclass {leak_mc:+.4f}")
print("★ = cite this in the paper. ★★ = strongest claim (new attack implementations).")

(OUT/'d11_evaluation_results.json').write_text(json.dumps(results, indent=2))
print(f"\n✓ Saved: {OUT/'d11_evaluation_results.json'}")
print(f"✓ Figure: {OUT/'d11_confusion_groupcv.png'}")
