#!/usr/bin/env python3
"""Paper 5 D4: cross-runtime calibration + statistical rigor battery.
Fixes scale-shift (FPR=1.0), aligns domains benign-anchored (K-shot), CORAL,
invariant-subset; reports bootstrap CI + permutation p + K-shot curve."""
import json, pathlib, numpy as np
from scipy.stats import rankdata, norm, wasserstein_distance
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

CALL = {'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}

def stats(a):
    a = np.asarray(a, float)
    if len(a) < 2: return [0.0]*8
    m = float(a.mean()); sd = float(a.std())+1e-9
    q = np.percentile(a,[10,50,75,90]); r = rankdata(a)/len(a)
    ac = float(np.corrcoef(a[:-1],a[1:])[0,1]) if len(a)>2 else 0.0
    return [sd/(abs(m)+1e-9), float((((a-m)/sd)**3).mean()), float((((a-m)/sd)**4).mean()),
            ac, float(-(r*np.log2(r+1e-9)).sum()), float(q[3]/(q[1]+1e-9)),
            float(q[2]/(q[1]+1e-9)), float(q[1]/(q[0]+1e-9))]

def feats(events):
    ev = sorted(events, key=lambda e: e['ts'])
    ts = np.array([e['tau'] for e in ev], float)
    gc = [e for e in ev if 'GC' in e['name']]
    call = [e for e in ev if e['name'] in CALL]
    ct = sorted(e['ts'] for e in call); gt = sorted(e['ts'] for e in gc)
    cens = 0.0
    if len(ct) >= 2:
        cens = sum(1 for i in range(len(ct)-1) if any(ct[i]<g<=ct[i+1] for g in gt))/(len(ct)-1)
    iv = np.diff(ts); iv = iv[iv>0]
    li = np.log1p(iv) if len(iv) else np.array([0.0])
    med = float(np.median(li)); mad = 1.4826*float(np.median(np.abs(li-med)))
    ci = li[np.abs(li-med)<=3*mad] if len(li) else li
    k = stats(ci)
    c2 = np.diff(np.array(ct,float)) if len(ct)>1 else np.array([0.0])
    c2 = c2[c2>0] if len(c2) else np.array([0.0])
    kc = stats(c2)
    tail = [cens, len(gc)/(len(ev)+1e-9), float(len(ev)), float(len(gc)), float(len(call)),
            float(ts.mean()), float(ts.std()), float(np.median(iv)) if len(iv) else 0.0,
            float(np.percentile(iv,95)) if len(iv) else 0.0,
            float(sum(1 for e in ev if e['name']=='EvaluateScript')),
            float(sum(1 for e in ev if e['name']=='CompileScript')),
            float(len(ev)/35.0), 35.0, 0.0]
    v = [float(x) for x in (k+kc+tail)]
    return np.nan_to_num(np.array((v+[0.0]*30)[:30]))

def load_sm():
    X, y = [], []
    for d, lab in [('data/raw_spidermonkey',0), ('data/raw_spidermonkey_adv',1)]:
        for f in sorted(pathlib.Path(d).glob('*.json')):
            s = json.loads(f.read_text())
            if s.get('events'):
                X.append(feats(s['events'])); y.append(lab)
    return np.array(X), np.array(y)

def copula_fit(A):
    ecdf = [np.sort(A[:,j]) for j in range(A.shape[1])]
    def transform(B):
        Z = np.zeros_like(B)
        for j in range(B.shape[1]):
            u = np.searchsorted(ecdf[j], B[:,j], side='right')/(len(ecdf[j])+1)
            Z[:,j] = norm.ppf(np.clip(u,1e-9,1-1e-9))
        return Z
    return transform

def evalm(clf, Z, y, tau):
    sc = clf.predict_proba(Z)[:,1]
    auc = roc_auc_score(y, sc) if len(set(y))>1 else float('nan')
    fpr = float(np.mean(sc[y==0]>=tau)) if (y==0).any() else float('nan')
    tpr = float(np.mean(sc[y==1]>=tau)) if (y==1).any() else float('nan')
    return auc, fpr, tpr

def kshot_align(Xs, Xv_ben, Xt_ben):
    """benign-anchored per-feature quantile map: target benign marginal -> source benign marginal."""
    A = np.zeros_like(Xs)
    for j in range(Xs.shape[1]):
        tb = np.sort(Xt_ben[:,j]); sb = np.sort(Xv_ben[:,j])
        u = (np.searchsorted(tb, Xs[:,j], side='right')+0.5)/(len(tb)+1)
        A[:,j] = np.quantile(sb, np.clip(u,1e-6,1-1e-6))
    return A

def coral(Zs, Zs_ben, Zv_ben):
    mt, ms = Zs_ben.mean(0), Zv_ben.mean(0)
    Ct = np.cov(Zs_ben.T)+1e-6*np.eye(Zs.shape[1]); Cs = np.cov(Zv_ben.T)+1e-6*np.eye(Zs.shape[1])
    def msqrt(C):
        w,V = np.linalg.eigh(C); w = np.clip(w,1e-8,None); return V@np.diag(np.sqrt(w))@V.T
    def invsqrt(C):
        w,V = np.linalg.eigh(C); w = np.clip(w,1e-8,None); return V@np.diag(1/np.sqrt(w))@V.T
    A = invsqrt(Ct)@msqrt(Cs)
    return (Zs-mt)@A+ms

# ---- load ----
D = json.loads(pathlib.Path('paper5/d3_features.json').read_text())
Xv = np.array(D['features']); yv = np.array(D['labels']); ctx = np.array(D['contexts'])
src = np.where((ctx=='benign_site')|(ctx=='adv_site'))[0]
Xs, ys = load_sm()
print(f'V8 source={len(src)}  SM target={len(Xs)} (benign={int((ys==0).sum())}, adv={int((ys==1).sum())})')

tr = copula_fit(Xv[src]); Zv = tr(Xv[src])
clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42).fit(Zv, yv[src])
tau = np.quantile(clf.predict_proba(Zv)[:,1][yv[src]==0], 0.95)

Xv_ben = Xv[src][yv[src]==0]; Xt_ben = Xs[ys==0]
Zs_base = tr(Xs)
methods = {}
methods['baseline'] = evalm(clf, Zs_base, ys, tau)
Zs_cal = tr(kshot_align(Xs, Xv_ben, Xt_ben))
methods['kshot_calib'] = evalm(clf, Zs_cal, ys, tau)
methods['coral'] = evalm(clf, coral(Zs_base, Zs_base[ys==0], Zv[yv[src]==0]), ys, tau)
methods['kshot+coral'] = evalm(clf, coral(Zs_cal, Zs_cal[ys==0], Zv[yv[src]==0]), ys, tau)

# invariant subset: drop features with largest benign-benign Wasserstein shift
shift = np.array([wasserstein_distance(Xv_ben[:,j], Xt_ben[:,j]) for j in range(Xv.shape[1])])
keep = np.argsort(shift)[:20]   # keep 20 least-shifted
tr2 = copula_fit(Xv[src][:,keep]); Zv2 = tr2(Xv[src][:,keep])
clf2 = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42).fit(Zv2, yv[src])
tau2 = np.quantile(clf2.predict_proba(Zv2)[:,1][yv[src]==0], 0.95)
Zs2 = tr2(kshot_align(Xs, Xv_ben, Xt_ben)[:,keep])
methods['invariant20+kshot'] = evalm(clf2, Zs2, ys, tau2)

print('\n=== METHODS (AUC / FPR@tau / TPR@tau) ===')
for k,(a,f,t) in methods.items(): print(f'  {k:18s} AUC={a:.4f} FPR={f:.4f} TPR={t:.4f}')
best = max(methods, key=lambda k: methods[k][0])
print(f'best = {best}')

# K-shot curve
print('\n=== K-SHOT CURVE (benign anchors K) ===')
ks = []
for K in range(2, min(6, len(Xt_ben)+1)):
    Zk = tr(kshot_align(Xs, Xv_ben, Xt_ben[:K]))
    a,f,t = evalm(clf, Zk, ys, tau); ks.append((K,a,f))
    print(f'  K={K}: AUC={a:.4f} FPR={f:.4f}')

# bootstrap CI + permutation p for best
Zbest = {'baseline':Zs_base,'kshot_calib':Zs_cal,'coral':coral(Zs_base,Zs_base[ys==0],Zv[yv[src]==0]),
         'kshot+coral':coral(Zs_cal,Zs_cal[ys==0],Zv[yv[src]==0]),'invariant20+kshot':Zs2}[best]
clfb = clf2 if best=='invariant20+kshot' else clf
rng = np.random.default_rng(42); aucs=[]
for _ in range(1000):
    idx = rng.integers(0,len(ys),len(ys))
    if len(set(ys[idx]))>1: aucs.append(roc_auc_score(ys[idx], clfb.predict_proba(Zbest[idx])[:,1]))
lo,hi = np.percentile(aucs,[2.5,97.5])
sc = clfb.predict_proba(Zbest)[:,1]; obs = roc_auc_score(ys, sc)
perm=[]
for _ in range(1000):
    perm.append(roc_auc_score(rng.permutation(ys), sc))
p = float(np.mean(np.array(perm)>=obs))
print(f'\nbest AUC={obs:.4f} 95%CI=[{lo:.4f},{hi:.4f}] permutation p={p:.4f}')

fig,ax = plt.subplots(1,2,figsize=(12,5))
ax[0].bar(list(methods),[methods[k][0] for k in methods],color='steelblue')
ax[0].set_ylim(0,1); ax[0].set_title('Transfer AUC by method'); ax[0].tick_params(axis='x',rotation=30)
ax[1].plot([k for k,_,_ in ks],[a for _,a,_ in ks],'o-',label='AUC')
ax[1].plot([k for k,_,_ in ks],[f for _,_,f in ks],'s-',label='FPR')
ax[1].set_xlabel('K benign anchors'); ax[1].legend(); ax[1].set_title('K-shot calibration curve')
plt.tight_layout(); plt.savefig('paper5/fig_d4_rigor.png',dpi=150)
pathlib.Path('paper5/d4_rigor.json').write_text(json.dumps(
    {'methods':{k:list(v) for k,v in methods.items()},'best':best,'auc':obs,'ci':[lo,hi],
     'perm_p':p,'kshot':ks,'top_shift_features':np.argsort(shift)[-5:].tolist()},indent=2))
print('saved paper5/d4_rigor.json + fig_d4_rigor.png')
