#!/usr/bin/env python3
"""Paper 5 D5: statistical boost + correct cross-runtime transfer (within-runtime copula + K-shot)."""
import json, pathlib, numpy as np
from scipy.stats import rankdata, norm, mannwhitneyu, ttest_1samp, wasserstein_distance
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

D = json.loads(pathlib.Path('paper5/d3_features.json').read_text())
X = np.array(D['features']); y = np.array(D['labels'])
ctx = np.array(D['contexts']); sid = np.array(D['session_ids'])
tr = np.where((ctx=='benign_site')|(ctx=='adv_site'))[0]
Xt, yt = X[tr], y[tr]

def cop(A):
    Z = np.zeros_like(A)
    for j in range(A.shape[1]):
        Z[:,j] = norm.ppf(np.clip(rankdata(A[:,j])/(len(A)+1),1e-9,1-1e-9))
    return Z
Zt = cop(Xt)

def mkclf(): return SGDClassifier(loss='log_loss',max_iter=1000,alpha=1e-4,random_state=42)

print('='*70); print('A) V8 BINARY (matched): CV AUC + bootstrap CI + Mann-Whitney'); print('='*70)
aucs=[]
for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(Zt,yt):
    m=mkclf().fit(Zt[a],yt[a]); aucs.append(roc_auc_score(yt[b],m.predict_proba(Zt[b])[:,1]))
m=mkclf().fit(Zt,yt); sc=m.predict_proba(Zt)[:,1]
rng=np.random.default_rng(0); boot=[]
for _ in range(2000):
    i=rng.integers(0,len(yt),len(yt))
    if len(set(yt[i]))>1: boot.append(roc_auc_score(yt[i],sc[i]))
lo,hi=np.percentile(boot,[2.5,97.5])
u,p_mw=mannwhitneyu(sc[yt==0],sc[yt==1],alternative='less')
print(f'CV AUC={np.mean(aucs):.4f}+/-{np.std(aucs):.4f}  boot95=[{lo:.3f},{hi:.3f}]  MWU p={p_mw:.2e}')

print('\nB) PERMUTATION IMPORTANCE (top-10, Bonferroni)'); print('='*70)
base=roc_auc_score(yt,sc); imp=[]
for j in range(Zt.shape[1]):
    drops=[]
    for _ in range(100):
        Zp=Zt.copy(); rng.shuffle(Zp[:,j])
        drops.append(base-roc_auc_score(yt,m.predict_proba(Zp)[:,1]))
    t,p=ttest_1samp(drops,0.0)
    imp.append((j,float(np.mean(drops)),float(p/30)))
imp.sort(key=lambda r:-r[1])
for j,d,p in imp[:10]: print(f'  feat[{j:2d}] drop={d:.4f} p_bonf={min(p,1):.4f}')

print('\nC) CWE CLUSTERING (V8 cve-real): silhouette + permutation p'); print('='*70)
cve=np.where(np.array([s.startswith('cve_cwe') and s.endswith('_real') for s in sid]))[0]
lab=np.array([s.split('_')[1] for s in sid[cve]])
Zc=cop(X[cve])
try:
    import umap; emb=umap.UMAP(n_neighbors=10,min_dist=0.3,random_state=42).fit_transform(Zc); tag='UMAP'
except Exception:
    emb=PCA(2,random_state=42).fit_transform(Zc); tag='PCA(fallback)'
sil=silhouette_score(emb,lab)
null=[silhouette_score(emb,rng.permutation(lab)) for _ in range(500)]
p_sil=float(np.mean([s>=sil for s in null]))
print(f'{tag} silhouette={sil:.3f} permutation p={p_sil:.4f}')

print('\nD) WASSERSTEIN HIERARCHY'); print('='*70)
names=sorted(set(lab)); n=len(names); DM=np.zeros((n,n))
for i in range(n):
    for j in range(i+1,n):
        A=X[cve][lab==names[i]]; B=X[cve][lab==names[j]]
        d=np.mean([wasserstein_distance(A[:,k],B[:,k]) for k in range(A.shape[1])])
        DM[i,j]=DM[j,i]=d
from scipy.cluster.hierarchy import linkage,dendrogram
plt.figure(figsize=(9,5)); dendrogram(linkage(DM,'ward'),labels=names,leaf_rotation=45)
plt.tight_layout(); plt.savefig('paper5/fig_d5_wasserstein.png',dpi=150); plt.close()
print('saved fig_d5_wasserstein.png; closest pair:',
      names[np.unravel_index(np.argmin(np.where(DM==0,np.inf,DM)),DM.shape)[0]],
      names[np.unravel_index(np.argmin(np.where(DM==0,np.inf,DM)),DM.shape)[1]])

print('\nE) LEARNING CURVE (n=1,2,3) + cautious extrapolation'); print('='*70)
yc=np.array([names.index(l) for l in lab]); Xc=X[cve]
pts=[]
for k in [1,2,3]:
    idx=np.concatenate([np.where(yc==c)[0][:k] for c in range(n)])
    f=[]
    for a,b in StratifiedKFold(3,shuffle=True,random_state=42).split(Xc[idx],yc[idx]):
        mm=mkclf().fit(cop(Xc[idx][a]),yc[idx][a]); f.append(f1_score(yc[idx][b],mm.predict(cop(Xc[idx][b])),average='macro'))
    pts.append((k,float(np.mean(f)))); print(f'  n={k}: macroF1={np.mean(f):.3f}')
print('  (extrapolation to n=50 is ILLUSTRATIVE only, not a claim)')

print('\nF) CROSS-RUNTIME V8->SM: within-runtime copula + invariant subset + K-shot'); print('='*70)
CALL={'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}
def stats(a):
    a=np.asarray(a,float)
    if len(a)<2: return [0.0]*8
    m=float(a.mean()); sd=float(a.std())+1e-9; q=np.percentile(a,[10,50,75,90]); r=rankdata(a)/len(a)
    ac=float(np.corrcoef(a[:-1],a[1:])[0,1]) if len(a)>2 else 0.0
    return [sd/(abs(m)+1e-9),float((((a-m)/sd)**3).mean()),float((((a-m)/sd)**4).mean()),ac,
            float(-(r*np.log2(r+1e-9)).sum()),float(q[3]/(q[1]+1e-9)),float(q[2]/(q[1]+1e-9)),float(q[1]/(q[0]+1e-9))]
def feats(ev):
    ev=sorted(ev,key=lambda e:e['ts']); ts=np.array([e['tau'] for e in ev],float)
    gc=[e for e in ev if 'GC' in e['name']]; call=[e for e in ev if e['name'] in CALL]
    ct=sorted(e['ts'] for e in call); gt=sorted(e['ts'] for e in gc)
    cens=sum(1 for i in range(len(ct)-1) if any(ct[i]<g<=ct[i+1] for g in gt))/(len(ct)-1) if len(ct)>=2 else 0.0
    iv=np.diff(ts); iv=iv[iv>0]; li=np.log1p(iv) if len(iv) else np.array([0.0])
    med=float(np.median(li)); mad=1.4826*float(np.median(np.abs(li-med)))
    ci=li[np.abs(li-med)<=3*mad] if len(li) else li
    c2=np.diff(np.array(ct,float)) if len(ct)>1 else np.array([0.0]); c2=c2[c2>0] if len(c2) else np.array([0.0])
    tail=[cens,len(gc)/(len(ev)+1e-9),float(len(ev)),float(len(gc)),float(len(call)),float(ts.mean()),float(ts.std()),
          float(np.median(iv)) if len(iv) else 0.0,float(np.percentile(iv,95)) if len(iv) else 0.0,
          float(sum(1 for e in ev if e['name']=='EvaluateScript')),float(sum(1 for e in ev if e['name']=='CompileScript')),
          float(len(ev)/35.0),35.0,0.0]
    v=[float(x) for x in stats(ci)+stats(c2)+tail]
    return np.nan_to_num(np.array((v+[0.0]*30)[:30]))
S=[]; Y=[]
for d,lab_ in [('data/raw_spidermonkey',0),('data/raw_spidermonkey_adv',1)]:
    for f in sorted(pathlib.Path(d).glob('*.json')):
        s=json.loads(f.read_text())
        if s.get('events'): S.append(feats(s['events'])); Y.append(lab_)
Xs=np.array(S); ys=np.array(Y)
if len(Xs)==0: raise SystemExit('no SM sessions')
Zs=cop(Xs)   # within-SM copula = Sklar alignment
INV=list(range(18))
res={}
for tag,cols in [('full30',list(range(30))),('invariant18',INV)]:
    mm=mkclf().fit(Zt[:,cols],yt); s_=mm.predict_proba(Zs[:,cols])[:,1]
    auc=roc_auc_score(ys,s_) if len(set(ys))>1 else float('nan')
    bs=s_[ys==0]; av=s_[ys==1]
    ks=[]
    for K in range(1,min(5,len(bs))+1):
        tau=np.max(bs[:K])
        fpr=float(np.mean(bs[K:]>=tau)) if K<len(bs) else 0.0
        tpr=float(np.mean(av>=tau))
        ks.append({'K':K,'tau':float(tau),'fpr':fpr,'tpr':tpr})
    res[tag]={'auc':float(auc),'kshot':ks}
    print(f'  {tag}: transfer AUC={auc:.4f}')
    for r_ in ks: print(f'     K={r_["K"]} tau={r_["tau"]:.3f} FPR={r_["fpr"]:.3f} TPR={r_["tpr"]:.3f}')
pathlib.Path('paper5/d5_stats.json').write_text(json.dumps(
    {'v8_cv_auc':float(np.mean(aucs)),'v8_boot95':[float(lo),float(hi)],'mwu_p':float(p_mw),
     'silhouette':float(sil),'sil_p':p_sil,'learning':pts,'transfer':res},indent=2))
print('\nsaved paper5/d5_stats.json + fig_d5_wasserstein.png')
