#!/usr/bin/env python3
"""Paper 4 spike v10: four attacks on cross-OS noise, repo-verified ETL only.
modes:
  raw          : no transform (current baseline)
  combat_sup   : location-scale per OS from humans of both OS (calibration set)
  combat_unsup : location-scale per OS from all sessions of that OS (self-adapt)
  shrink       : Bayesian shrinkage of session means to train-human prior, n0 fixed
  tca          : Transfer Component Analysis, unsupervised, MMD-min subspace
  ot_sup       : per-feature monotone OT map to pooled-human reference (noise-free point)
  ot_unsup     : per-feature monotone OT map to W2-barycenter of OS marginals
Threshold: Cartea 2026 P95 on train humans. Model: LGBM (reference learner).
"""
import numpy as np, pandas as pd
from pathlib import Path
from src.run_benchmark import load_verified_raw_sessions, calibrate_threshold_cartea2026
from src.feature_pipeline import build_features
from src.static_toxicity import attach_static_features
from src.feature_matrix import select_features
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

N0=20; K_TCA=3; QGRID=np.linspace(0.01,0.99,199)

def load_all():
    dfs, acts = [], []
    for d in (Path('data/raw_linux'), Path('data/raw_win')):
        if not d.exists() or not list(d.glob('*_manifest.json')): continue
        a,k,binaries = load_verified_raw_sessions(d)
        dfs.append(attach_static_features(build_features(a,k), session_binaries=binaries, is_real_data=True))
        acts.append(a)
    return pd.concat(dfs, ignore_index=True), pd.concat(acts, ignore_index=True)

def sanity(acts):
    print('== SANITY: median inter-action interval per OS (ms, no unit guessing) ==')
    for osn, pref in (('linux','linux'), ('win10','win10')):
        g = acts[acts['os_tag']==osn].groupby('session_id')['action_ts_ms']
        med = np.median([np.median(np.diff(np.sort(v.to_numpy(float)))) for _,v in g if len(v)>2])
        flag = '  <-- IMPOSSIBLE' if med < 10 else ''
        print(f'  {osn}: {med:.2f} ms{flag}')

def session_level(df, cols, acts):
    df = df.copy(); acts = acts.copy()
    df['sid'] = df['os_tag'].astype(str)+'_'+df['session_id'].astype(str)
    acts['sid'] = acts['os_tag'].astype(str)+'_'+acts['session_id'].astype(str)
    n = acts.groupby('sid').size().rename('n')
    g = df.groupby('sid')
    S = g[cols].mean(numeric_only=True)
    S = S.join(g.agg(y=('is_toxic','max'), os=('os_tag','first')))
    return S.join(n).reset_index()

def combat_stats(X, b, mask):
    gm = X[mask].mean(0); adj={}
    for u in np.unique(b):
        m=(b==u)&mask
        if m.sum()<2: continue
        Z=X[m]-gm; adj[str(u)]=(Z.mean(0), Z.var(0)+1e-9)
    return gm, adj

def ls_apply(X, b, gm, adj, self_adapt):
    out=np.empty_like(X, dtype=float)
    for i,u in enumerate(b):
        k=str(u)
        if k not in adj and self_adapt:
            m=(b==u); Z=X[m]-gm; adj[k]=(Z.mean(0), Z.var(0)+1e-9)
        g,d = adj.get(k,(np.zeros(X.shape[1]), np.ones(X.shape[1])))
        out[i]=(X[i]-gm-g)/np.sqrt(d)
    return out

def qq_ref_map(x_src, x_ref):
    xs=np.sort(x_src)
    def f(x):
        u=np.clip(np.searchsorted(xs,x,'left')/max(1,len(xs)),0,1)
        return np.quantile(x_ref,u)
    return f

def ot_apply(Xtr, Xte, ref_builder):
    d=Xtr.shape[1]; out_tr=Xtr.copy().astype(float); out_te=Xte.copy().astype(float)
    for j in range(d):
        ref = ref_builder(j)
        out_tr[:,j]=qq_ref_map(Xtr[:,j], ref)(Xtr[:,j])
        out_te[:,j]=qq_ref_map(Xte[:,j], ref)(Xte[:,j])
    return out_tr, out_te

def tca_map(Xtr, Xte, k=K_TCA):
    ns=len(Xtr); X=np.vstack([Xtr,Xte]); n=len(X)
    X=X-X.mean(0); K=X@X.T
    L=np.zeros((n,n)); nt=n-ns
    L[:ns,:ns]=1.0/ns**2; L[ns:,ns:]=1.0/nt**2; L[:ns,ns:]=-1.0/(ns*nt); L[ns:,:ns]=L[:ns,ns:].T
    H=np.eye(n)-1.0/n
    A=K@H@K; B=K@L@K
    A=A+1e-3*np.eye(n)*np.trace(A)/n
    w,V=np.linalg.eig(np.linalg.solve(A,B)); w,V=w.real,V.real
    idx=np.argsort(w)[:min(k,len(w))]
    Z=K@V[:,idx]
    return Z[:ns], Z[ns:]

def main():
    df, acts = load_all()
    sanity(acts)
    cols = select_features(df, 'tda')
    S = session_level(df, cols, acts)
    X=S[cols].to_numpy(float); b=S['os'].to_numpy(); y=S['y'].to_numpy(); n=S['n'].to_numpy(float)
    print(f'sessions={len(S)} feats={len(cols)} linux={np.sum(b=="linux")} win={np.sum(b=="win10")}')
    humans = y==0
    gm, adj_sup = combat_stats(X, b, humans)
    for tr,te in (('linux','win10'),('win10','linux'),('linux','linux'),('win10','win10')):
        mtr,mte = b==tr, b==te
        if mtr.sum()<10 or mte.sum()<10: print(f'{tr}->{te}: SKIP small'); continue
        Xtr_raw, Xte_raw = X[mtr], X[mte]
        btr, bte = b[mtr], b[mte]; ytr, yte = y[mtr], y[mte]
        ntr = n[mtr]
        m0 = X[mtr & humans].mean(0)
        results={}
        results['raw']=(Xtr_raw, Xte_raw)
        results['combat_sup']=(ls_apply(Xtr_raw,btr,gm,dict(adj_sup),False), ls_apply(Xte_raw,bte,gm,dict(adj_sup),False))
        results['combat_unsup']=(ls_apply(Xtr_raw,btr,gm,{},True), ls_apply(Xte_raw,bte,gm,{},True))
        Xsh_tr=(ntr[:,None]*Xtr_raw+N0*m0[None,:])/(ntr[:,None]+N0)
        results['shrink']=(Xsh_tr, Xte_raw)  # test shrunk with its own n inside eval below
        results['tca']=tca_map(Xtr_raw, Xte_raw)
        pool_hum = X[humans]
        results['ot_sup']=ot_apply(Xtr_raw, Xte_raw, lambda j: pool_hum[:,j])
        results['ot_unsup']=ot_apply(Xtr_raw, Xte_raw,
            lambda j: np.mean([np.quantile(Xtr_raw[:,j],QGRID), np.quantile(Xte_raw[:,j],QGRID)],axis=0))
        for mode,(A,B_) in results.items():
            if mode=='shrink':
                nte=n[mte]; B_=(nte[:,None]*Xte_raw+N0*m0[None,:])/(nte[:,None]+N0)
            clf=lgb.LGBMClassifier(n_estimators=120,learning_rate=0.05,num_leaves=15,
                                   class_weight='balanced',random_state=42,verbose=-1)
            clf.fit(A,ytr)
            p_tr=clf.predict_proba(A)[:,1]; p_te=clf.predict_proba(B_)[:,1]
            tau=calibrate_threshold_cartea2026(ytr,p_tr,target_fpr=0.05)
            auc=roc_auc_score(yte,p_te)
            tpr=float(((p_te>=tau)&(yte==1)).sum()/max(1,(yte==1).sum()))
            fpr=float(((p_te>=tau)&(yte==0)).sum()/max(1,(yte==0).sum()))
            print(f'{tr:6s}->{te:6s} mode={mode:12s} AUC={auc:.4f} TPR={tpr:.3f} FPR={fpr:.3f}')

if __name__=='__main__': main()
