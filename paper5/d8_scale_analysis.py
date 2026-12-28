#!/usr/bin/env python3
import json, pathlib, re, numpy as np, sys
sys.path.insert(0,str(pathlib.Path('paper5').resolve()))
from d7_matched_pairs import feats, sm_events, cop
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
V8D=pathlib.Path('data/scale_v8'); SMD=pathlib.Path('data/scale_sm_profiles')
def load():
    Xv,yv,cv=[],[],[]; Xs,ys,cs=[],[],[]
    for f in sorted(V8D.glob('*.json')):
        e=json.loads(f.read_text()).get('events',[])
        if not e: continue
        m=re.match(r'adv_cwe(\d+)_',f.stem); lab=1 if f.stem.startswith('adv') else 0
        Xv.append(feats(e)); yv.append(lab); cv.append(m.group(1) if m else ('real' if f.stem.startswith('adv_real') else 'ben'))
    for f in sorted(SMD.glob('*.json')):
        e=sm_events(json.loads(f.read_text()))
        if len(e)<10: continue
        m=re.match(r'adv_cwe(\d+)_',f.stem); lab=1 if f.stem.startswith('adv') else 0
        Xs.append(feats(e)); ys.append(lab); cs.append(m.group(1) if m else ('real' if f.stem.startswith('adv_real') else 'ben'))
    return map(np.array,(Xv,yv,cv,Xs,ys,cs))
Xv,yv,cv,Xs,ys,cs=load()
print(f'V8 n={len(Xv)} (ben={int((yv==0).sum())},adv={int((yv==1).sum())}); SM n={len(Xs)} (ben={int((ys==0).sum())},adv={int((ys==1).sum())})')
Zv=cop(Xv); Zs=cop(Xs)
def clf(): return SGDClassifier(loss='log_loss',max_iter=1000,alpha=1e-4,random_state=42)
rng=np.random.default_rng(0)
out={}
for tag,(A,ya,B,yb) in {'V8-int':(Zv,yv,Zv,yv),'SM-int':(Zs,ys,Zs,ys),'V8->SM':(Zv,yv,Zs,ys)}.items():
    if tag=='V8->SM':
        m=clf().fit(A,ya); sc=m.predict_proba(B)[:,1]; auc=roc_auc_score(yb,sc)
        boot=[]
        for _ in range(2000):
            i=rng.integers(0,len(yb),len(yb))
            if len(set(yb[i]))>1: boot.append(roc_auc_score(yb[i],sc[i]))
        lo,hi=np.percentile(boot,[2.5,97.5])
        null=[]
        for _ in range(1000):
            null.append(roc_auc_score(rng.permutation(yb),sc))
        p=float(np.mean([n>=auc for n in null]))
        bs=sc[yb==0]; av=sc[yb==1]; tau=np.max(bs[:10])
        out[tag]={'auc':float(auc),'ci':[float(lo),float(hi)],'perm_p':p,'fpr':float(np.mean(bs>=tau)),'tpr':float(np.mean(av>=tau))}
        print(f'{tag}: AUC={auc:.4f} CI=[{lo:.3f},{hi:.3f}] perm_p={p:.4f} FPR={np.mean(bs>=tau):.3f} TPR={np.mean(av>=tau):.3f}')
    else:
        a=[]
        for t1,t2 in StratifiedKFold(5,shuffle=True,random_state=42).split(A,ya):
            m=clf().fit(A[t1],ya[t1]); a.append(roc_auc_score(ya[t2],m.predict_proba(A[t2])[:,1]))
        out[tag]={'cv_auc':float(np.mean(a)),'std':float(np.std(a))}
        print(f'{tag}: CV AUC={np.mean(a):.4f}+/-{np.std(a):.4f}')
# multiclass on CWE (adv only, V8)
adv=yv==1; ca=cv[adv]; names=sorted(set(ca)-{'ben','real'})
if names:
    ym=np.array([names.index(c) for c in ca]); Xa=Zv[adv]
    minc=min(np.bincount(ym)); ns=min(3,minc)
    if ns>=2:
        pr=np.zeros_like(ym)
        for t1,t2 in StratifiedKFold(ns,shuffle=True,random_state=42).split(Xa,ym):
            m=clf().fit(Xa[t1],ym[t1]); pr[t2]=m.predict(Xa[t2])
        out['multiclass']={'macro_f1':float(f1_score(ym,pr,average='macro')),'n_per_class':int(minc),'classes':len(names)}
        print(f'multiclass: macroF1={f1_score(ym,pr,average="macro"):.3f} n/class={minc} classes={len(names)}')
# overhead
ov=[json.loads(l) for l in pathlib.Path('data/scale_overhead.jsonl').read_text().splitlines()]
for eng in ['v8','sm']:
    s=[o['sec'] for o in ov if o['engine']==eng]
    if s: print(f'overhead {eng}: median={np.median(s):.1f}s p95={np.percentile(s,95):.1f}s n={len(s)}')
pathlib.Path('paper5/d8_scale.json').write_text(json.dumps(out,indent=2))
print('saved paper5/d8_scale.json')
