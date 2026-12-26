#!/usr/bin/env python3
"""ComBat-style location-scale harmonization v2.
Fixes: per-row batch arrays; batch stats from humans (supervised) or self-adapt (unsupervised).
Adds: units sanity check (median inter-action interval per OS).
"""
import argparse
import numpy as np

FEATS=['mu','sig','rate','zz','burst']

def sessions():
    from fisher_rao_alignment import load
    return load(spoof=False)

def sanity(S):
    print('== SANITY: median inter-action interval per OS (ms) ==')
    for o in ('linux','windows'):
        g=[s['f_raw']['mu'] for s in S if s['os']==o]
        med=float(np.exp(np.median(g)))
        flag='  <-- IMPOSSIBLE for HID input: units/ETL bug' if med<10 else ''
        print(f'  {o}: {med:.4f} ms{flag}')

def combat_fit(X,b,mask):
    gm=X[mask].mean(0) if mask is not None else X.mean(0)
    adj={}
    for u in np.unique(b):
        m=(b==u)
        if mask is not None: m=m&mask
        if m.sum()<2: continue
        Z=X[m]-gm; adj[str(u)]=(Z.mean(0),Z.var(0)+1e-9)
    return gm,adj

def combat_apply(X,b,gm,adj,self_adapt):
    out=np.empty((len(X),X.shape[1]))
    for i,u in enumerate(b):
        k=str(u)
        if k not in adj and self_adapt:
            m=(b==u); Z=X[m]-gm; adj[k]=(Z.mean(0),Z.var(0)+1e-9)
        g,d=adj.get(k,(np.zeros(X.shape[1]),np.ones(X.shape[1])))
        out[i]=(X[i]-gm-g)/np.sqrt(d)
    return out

def eval_cross(X,b,y,harmonized,seed=42):
    from sklearn.metrics import roc_auc_score
    res={}
    for tr,te in (('linux','windows'),('windows','linux')):
        mtr,mte=b==tr,b==te
        if harmonized:
            mask=y==0
            gm,adj=combat_fit(X,b,mask)          # supervised: humans of both OS
            Xh=combat_apply(X,b,gm,adj,False)
            Xu=combat_apply(X,b,gm,adj,True)     # unsupervised target self-adapt
        else: Xh,Xu=X,X
        for name,Xu_ in (('sup',Xh),('unsup',Xu)) if harmonized else (('raw',X),):
            try:
                from sklearn.linear_model import LogisticRegression
                from sklearn.preprocessing import StandardScaler
                from sklearn.pipeline import make_pipeline
                m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
                m.fit(Xu_[mtr],y[mtr]); p=m.predict_proba(Xu_[mte])[:,1]
                res[f'{tr}->{te}:{name}']=roc_auc_score(y[mte],p)
            except Exception as e: res[f'{tr}->{te}:{name}']=f'FAIL {str(e)[:40]}'
    return res

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--via-repo',action='store_true'); a=ap.parse_args()
    if a.via_repo:
        try:
            import inspect, src.feature_pipeline as fp
            src=inspect.getsource(fp.build_features).splitlines()
            print('== build_features signature =='); print(inspect.signature(fp.build_features))
            print('== build_features source (first 40 lines) ==')
            print('\n'.join(src[:40]))
        except Exception as e: print('repo pipeline probe failed:',e)
        return
    S=sessions(); sanity(S)
    X=np.array([[s['f_clean'][f] for f in FEATS] for s in S])
    b=np.array([s['os'] for s in S]); y=np.array([s['label'] for s in S])
    print('== baseline (no harmonization) ==')
    for k,v in eval_cross(X,b,y,False).items(): print(f'  {k}: {v}')
    print('== ComBat harmonization ==')
    for k,v in eval_cross(X,b,y,True).items(): print(f'  {k}: {v}')
    print('interpretation: sup>raw => humans-calibrated harmonization helps;')
    print('                unsup>raw => target self-adaptation alone helps;')
    print('                if SANITY flagged windows => fix units/ETL FIRST, harmonization is moot')

if __name__=='__main__': main()
