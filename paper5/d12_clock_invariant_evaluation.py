#!/usr/bin/env python3
"""
D12: Clock-invariant re-evaluation.
1) Prove temporal leakage: RF on [ts_mean, ts_std] ONLY.
2) Re-run protocols A/B/C/D with clock features REMOVED.
3) Context-matched cross-session: D10-adv -> scale_massive-adv (multiclass).
4) Quiet-payload diagnostic per class.
"""
import json, re, pathlib, warnings
import numpy as np
from collections import Counter
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score, f1_score, classification_report, roc_curve
from sklearn.base import clone
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

TRACES = pathlib.Path("data/semantic_diversity/traces")
OUT = pathlib.Path("data/semantic_diversity")
RNG = np.random.default_rng(42)
CALL = {'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}

def extract_features(events):
    if not events or len(events) < 5: return np.zeros(30)
    events = sorted(events, key=lambda e: e.get('ts', 0))
    ts = np.array([e.get('ts', 0) for e in events], float)
    gc = [e for e in events if 'GC' in e.get('name','')]
    call = [e for e in events if e.get('name','') in CALL]
    ct = sorted(e.get('ts',0) for e in call); gt = sorted(e.get('ts',0) for e in gc)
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

FEAT = ['interval_med','interval_mad','censor_frac','cv','skew','kurt','autocorr','H_rank',
 'q90_q50','q75_q50','q50_q10','call_cv','call_skew','call_kurt','call_autocorr','call_H',
 'call_q90_q50','call_q75_q50','call_q50_q10','irq_ratio','mem_read','n_events','n_gc','n_call',
 'ts_mean','ts_std','interval_med2','interval_p95','pad1','pad2']
CLOCK_IDX = [24, 25]

class TrainCopula:
    def fit(self, X):
        self.cols_ = [np.sort(X[:,j]) for j in range(X.shape[1])]; self.n_ = len(X); return self
    def transform(self, X):
        Z = np.zeros_like(X, dtype=float); n = self.n_
        for j, s in enumerate(self.cols_):
            if s[0] == s[-1]: continue
            lo = np.searchsorted(s, X[:,j], side='left'); hi = np.searchsorted(s, X[:,j], side='right')
            Z[:,j] = norm.ppf(np.clip((lo+hi)/2.0/n, 0.5/n, 1-0.5/n))
        return Z

def load_d10():
    Xs, ys, gs, cs, vs = [], [], [], [], []
    for f in sorted(TRACES.glob("*.json")):
        stem = f.stem
        m = re.match(r'adv_CWE-(\d+)_(\d+)_(\d+)$', stem)
        if m:
            cwe=f"CWE-{m.group(1)}"; v=int(m.group(2)); lab=1; g=f"{cwe}_v{v:02d}"
        elif stem.startswith("benign_"):
            i=int(stem.split('_')[1]); v=i%20; cwe="benign"; lab=0; g=f"ben_v{v:02d}"
        else: continue
        try: ev = json.loads(f.read_text()).get('events', [])
        except Exception: continue
        x = extract_features(ev)
        if np.count_nonzero(x) < 5: continue
        Xs.append(x); ys.append(lab); gs.append(g); cs.append(cwe); vs.append(v)
    return np.array(Xs), np.array(ys), np.array(gs), np.array(cs), np.array(vs)

def load_old():
    D = pathlib.Path("data/scale_massive")
    Xs, ys, cs = [], [], []
    if not D.exists(): return None
    for f in sorted(D.glob("*.json")):
        m = re.match(r'adv_cwe(\d+)_(\d+)$', f.stem)
        if m: lab, cw = 1, f"CWE-{m.group(1)}"
        elif f.stem.startswith('benign_'): lab, cw = 0, 'benign'
        else: continue
        try: ev = json.loads(f.read_text()).get('events', [])
        except Exception: continue
        x = extract_features(ev)
        if np.count_nonzero(x) < 5: continue
        Xs.append(x); ys.append(lab); cs.append(cw)
    return (np.array(Xs), np.array(ys), np.array(cs)) if Xs else None

def run_cv(splits, X, y, task, classes=None):
    n = len(y)
    oof_s = np.zeros(n); oof_p = np.zeros(n, dtype=int)
    oof_pr = np.zeros((n, len(classes))) if task=='multi' else None
    for tr, te in splits:
        cop = TrainCopula().fit(X[tr]); Ztr, Zte = cop.transform(X[tr]), cop.transform(X[te])
        if task == 'binary':
            c = LogisticRegression(max_iter=2000, random_state=42).fit(Ztr, y[tr])
            s = c.predict_proba(Zte)[:,1]; oof_s[te]=s; oof_p[te]=(s>=0.5).astype(int)
        else:
            c = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1).fit(Ztr, y[tr])
            p = c.predict_proba(Zte); oof_p[te] = c.classes_[np.argmax(p,axis=1)]
            for k, cl in enumerate(c.classes_): oof_pr[te, int(cl)] = p[:,k]
    return oof_s, oof_p, oof_pr

def gboot(y, sc, g, metric, B=1000):
    ug = np.unique(g); idx = {gg: np.where(g==gg)[0] for gg in ug}; vals=[]
    for _ in range(B):
        pick = RNG.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([idx[gg] for gg in pick])
        if len(np.unique(y[ii]))<2: continue
        vals.append(metric(y[ii], sc[ii]))
    return np.percentile(vals,[2.5,97.5]) if vals else (np.nan,np.nan)

def perm(y, sc, metric, B=1000):
    obs = metric(y, sc); cnt = sum(metric(RNG.permutation(y), sc) >= obs for _ in range(B))
    return (cnt+1)/(B+1)

auc = lambda yy,ss: roc_auc_score(yy,ss)
mf1 = lambda yy,pp: f1_score(yy,pp,average='macro')

print("="*80); print("D12: CLOCK-INVARIANT EVALUATION"); print("="*80)
X, y, groups, cwes, variants = load_d10()
adv = y==1
classes = sorted(set(cwes[adv])); ya = np.array([classes.index(c) for c in cwes[adv]])
Xa, ga, va = X[adv], groups[adv], variants[adv]
print(f"Loaded {len(X)} traces, {len(classes)} CWE classes")

# ── 1. PROOF: clock-only baseline ──
print("\n" + "="*80); print("PROOF OF LEAKAGE: classifier on [ts_mean, ts_std] ONLY"); print("="*80)
Xclock_a = Xa[:, CLOCK_IDX]
skf = list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xclock_a, ya))
_, pk, _ = run_cv(skf, Xclock_a, ya, 'multi', classes)
gkf = list(GroupKFold(5).split(Xclock_a, ya, ga))
_, pk_g, _ = run_cv(gkf, Xclock_a, ya, 'multi', classes)
Xclock = X[:, CLOCK_IDX]
skfb = list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xclock, y))
sb, _, _ = run_cv(skfb, Xclock, y, 'binary')
print(f"Clock-only multiclass F1 (random CV): {mf1(ya, pk):.4f}")
print(f"Clock-only multiclass F1 (group CV):  {mf1(ya, pk_g):.4f}")
print(f"Clock-only binary AUC (random CV):    {roc_auc_score(y, sb):.4f}")
print("→ If these are high, the clock IS the label proxy. Confirmed leakage.")

print("\nPer-class ts_mean ranges (collection-order blocks):")
for c in ['benign'] + classes:
    m = cwes==c
    print(f"  {c:10s} [{X[m,24].min():.3e} .. {X[m,24].max():.3e}]")

# ── 2. CLEAN features: drop clock + constants ──
keep = np.array([j for j in range(X.shape[1])
                 if j not in CLOCK_IDX and X[:,j].std() > 1e-12])
Xc, Xca = X[:, keep], Xa[:, keep]
feat_clean = [FEAT[j] for j in keep]
print(f"\nClean feature set: {len(keep)} features (clock removed)")

results = {'clock_only': {'multi_f1_random': float(mf1(ya,pk)),
                          'multi_f1_group': float(mf1(ya,pk_g)),
                          'binary_auc': float(roc_auc_score(y,sb))}}

# ── Protocol A clean ──
print("\n" + "="*80); print("PROTOCOL A (clean): random 5-fold"); print("="*80)
sA, _, _ = run_cv(list(StratifiedKFold(5,shuffle=True,random_state=42).split(Xc,y)), Xc, y, 'binary')
_, pA, prA = run_cv(list(StratifiedKFold(5,shuffle=True,random_state=42).split(Xca,ya)), Xca, ya, 'multi', classes)
aucA, f1A = roc_auc_score(y,sA), mf1(ya,pA)
print(f"Binary AUC: {aucA:.4f}   Multi F1: {f1A:.4f}   Multi AUC: {roc_auc_score(ya,prA,multi_class='ovr',average='macro'):.4f}")
results['A_clean'] = {'binary_auc': float(aucA), 'multi_f1': float(f1A)}

# ── Protocol B clean ──
print("\n" + "="*80); print("PROTOCOL B (clean): variant-grouped ★"); print("="*80)
sB, _, _ = run_cv(list(GroupKFold(5).split(Xc,y,groups)), Xc, y, 'binary')
_, pB, prB = run_cv(list(GroupKFold(5).split(Xca,ya,ga)), Xca, ya, 'multi', classes)
aucB, f1B = roc_auc_score(y,sB), mf1(ya,pB)
ciB, ciBm = gboot(y,sB,groups,auc), gboot(ya,pB,ga,mf1)
print(f"Binary AUC: {aucB:.4f} CI[{ciB[0]:.4f},{ciB[1]:.4f}] p={perm(y,sB,auc):.4f}")
print(f"Multi F1:   {f1B:.4f} CI[{ciBm[0]:.4f},{ciBm[1]:.4f}] p={perm(ya,pB,mf1):.4f}")
print(classification_report(ya, pB, target_names=classes, digits=3))
results['B_clean'] = {'binary_auc': float(aucB), 'binary_ci': list(map(float,ciB)),
                      'multi_f1': float(f1B), 'multi_f1_ci': list(map(float,ciBm))}

# ── Protocol C clean ──
print("\n" + "="*80); print("PROTOCOL C (clean): unseen variants v15-19 ★★"); print("="*80)
tr, te = variants<=14, variants>=15
cop = TrainCopula().fit(Xc[tr])
cb = LogisticRegression(max_iter=2000, random_state=42).fit(cop.transform(Xc[tr]), y[tr])
sC = cb.predict_proba(cop.transform(Xc[te]))[:,1]
aucC = roc_auc_score(y[te], sC); ciC = gboot(y[te], sC, groups[te], auc)
fpr,tpr,_ = roc_curve(y[te], sC); tpr5 = tpr[np.where(fpr<=0.05)[0][-1]]
tra, tea = tr[adv], te[adv]
copa = TrainCopula().fit(Xca[tra])
rf = RandomForestClassifier(n_estimators=300,max_depth=15,random_state=42,n_jobs=-1).fit(copa.transform(Xca[tra]), ya[tra])
pC = rf.predict(copa.transform(Xca[tea])); f1C = mf1(ya[tea], pC)
ciCm = gboot(ya[tea], pC, ga[tea], mf1)
print(f"Binary AUC: {aucC:.4f} CI[{ciC[0]:.4f},{ciC[1]:.4f}] TPR@FPR5%={tpr5:.4f}")
print(f"Multi F1:   {f1C:.4f} CI[{ciCm[0]:.4f},{ciCm[1]:.4f}]")
print(classification_report(ya[tea], pC, target_names=classes, digits=3))
results['C_clean'] = {'binary_auc': float(aucC), 'tpr_fpr5': float(tpr5),
                      'multi_f1': float(f1C), 'multi_f1_ci': list(map(float,ciCm))}

# ── Protocol D clean + context-matched adv→adv ──
print("\n" + "="*80); print("PROTOCOL D (clean): cross-session"); print("="*80)
old = load_old()
if old is not None:
    Xo, yo, co = old
    Xoc = Xo[:, keep]
    copD = TrainCopula().fit(Xc)
    cbD = LogisticRegression(max_iter=2000, random_state=42).fit(copD.transform(Xc), y)
    sD = cbD.predict_proba(copD.transform(Xoc))[:,1]
    aucD = roc_auc_score(yo, sD)
    print(f"Binary transfer (context-confounded): AUC={aucD:.4f}")
    results['D_clean_binary'] = float(aucD)
    # context-matched: adv→adv multiclass (both local-file payloads)
    oa = yo==1
    coa = np.array([classes.index(c) if c in classes else -1 for c in co[oa]])
    ok = coa>=0
    copA = TrainCopula().fit(Xca)
    rfA = RandomForestClassifier(n_estimators=300,max_depth=15,random_state=42,n_jobs=-1).fit(copA.transform(Xca), ya)
    pAA = rfA.predict(copA.transform(Xoc[oa][ok]))
    f1AA = mf1(coa[ok], pAA)
    print(f"Context-matched adv→adv multiclass transfer: F1={f1AA:.4f}  (n={ok.sum()})")
    print(classification_report(coa[ok], pAA, target_names=classes, digits=3))
    results['D_adv_to_adv_f1'] = float(f1AA)
else:
    print("scale_massive not found — skipped")

# ── Quiet-payload diagnostic ──
print("\n" + "="*80); print("QUIET-PAYLOAD DIAGNOSTIC (medians per class)"); print("="*80)
print(f"{'class':10s} {'n_events':>10s} {'n_gc':>8s} {'n_call':>8s} {'call_H':>10s}")
for c in classes:
    m = cwes==c
    print(f"{c:10s} {np.median(X[m,21]):10.0f} {np.median(X[m,22]):8.0f} {np.median(X[m,23]):8.0f} {np.median(X[m,15]):10.2f}")

# ── Feature importance (clean) ──
rfc = RandomForestClassifier(n_estimators=300,max_depth=15,random_state=42,n_jobs=-1)
rfc.fit(TrainCopula().fit(Xca).transform(Xca), ya)
imp = rfc.feature_importances_; order = np.argsort(imp)[::-1]
print("\nClean feature importance (top 10):")
for i in order[:10]: print(f"  {feat_clean[i]:20s} {imp[i]:.4f}")
results['clean_top_features'] = [(feat_clean[i], float(imp[i])) for i in order[:10]]

# ── Figure: with-clock (D11) vs clean (D12) ──
try:
    d11 = json.loads((OUT/'d11_evaluation_results.json').read_text())
    oldA = d11['A_random_cv']['binary_auc']; oldAf = d11['A_random_cv']['multi_f1']
    oldB = d11['B_group_cv']['binary_auc']; oldBf = d11['B_group_cv']['multi_f1']
    oldC = d11['C_unseen_variants']['binary_auc']; oldCf = d11['C_unseen_variants']['multi_f1']
    oldD = d11.get('D_cross_session',{}).get('binary_auc', np.nan)
except Exception:
    oldA,oldAf,oldB,oldBf,oldC,oldCf,oldD = 0.9986,0.9076,0.9934,0.8847,1.0,0.6917,0.4303
fig, axes = plt.subplots(1, 2, figsize=(12,5))
labels = ['A random','B group ★','C unseen ★★','D cross-sess']
x = np.arange(4); w=0.35
axes[0].bar(x-w/2,[oldA,oldB,oldC,oldD],w,label='D11 (with clock)',color='salmon')
axes[0].bar(x+w/2,[aucA,aucB,aucC,results.get('D_clean_binary',np.nan)],w,label='D12 (clean)',color='steelblue')
axes[0].set_xticks(x); axes[0].set_xticklabels(labels,rotation=15); axes[0].set_ylim(0,1.05)
axes[0].set_ylabel('Binary AUC'); axes[0].legend(); axes[0].set_title('Binary: clock vs clean')
axes[1].bar(x[:3]-w/2,[oldAf,oldBf,oldCf],w,label='D11 (with clock)',color='salmon')
axes[1].bar(x[:3]+w/2,[f1A,f1B,f1C],w,label='D12 (clean)',color='steelblue')
axes[1].set_xticks(x[:3]); axes[1].set_xticklabels(labels[:3],rotation=15); axes[1].set_ylim(0,1.05)
axes[1].set_ylabel('Multiclass macro-F1'); axes[1].legend(); axes[1].set_title('Multiclass: clock vs clean')
plt.tight_layout(); plt.savefig(OUT/'d12_clock_vs_clean.png', dpi=150); plt.close()

(OUT/'d12_results.json').write_text(json.dumps(results, indent=2))
print(f"\n✓ Saved: {OUT/'d12_results.json'}")
print(f"✓ Figure: {OUT/'d12_clock_vs_clean.png'}")
print("\nHEADLINE (clean): cite B and C. D-binary = limitation probe; adv→adv = context-matched claim.")
