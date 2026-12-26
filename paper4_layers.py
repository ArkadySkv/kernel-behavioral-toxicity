#!/usr/bin/env python3
"""Paper 4 layers v1: eggshell/yolk separation under any scheduler noise.
Eggshell = OS/workload nuisance; yolk = scale-free, rank-based, censor-robust invariants.
L0: OS-agnostic robust censoring of preemption gaps (label-free).
L1: scale-free & rank invariants (invariant to monotone per-OS clock distortion).
L2: blind per-OS calibration from held-out humans (--calib K), threshold from calib.
L3: provenance cascade (guardrails optional, reported same rows).
EXP: quat = rotation angles between unit quaternions of z-scored log-interval 4-windows;
     trop = tropical max-plus/min-plus scale-space gradients (time windows 4/8/16).
Model: logistic (non-greedy). Control: --perm (label permutation on test).
"""
import argparse
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata, skew, kurtosis
from src.run_benchmark import load_verified_raw_sessions, calibrate_threshold_cartea2026
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

DELTA=500.0; Q=0.95
SETS={'classic':['classic'],'L0':['L0'],'L1':['L1'],'L01':['L0','L1'],
      'L01QT':['L0','L1','QT','TROP']}

def load():
    As,Ks=[],[]
    for d,o in ((Path('data/raw_linux'),'linux'),(Path('data/raw_win'),'win10')):
        a,k,_=load_verified_raw_sessions(d)
        a=a.copy(); a['os']=o; k=k.copy(); k['os']=o; As.append(a); Ks.append(k)
    return pd.concat(As,ignore_index=True), pd.concat(Ks,ignore_index=True)

def session_rows(A,K):
    out=[]; cens_by_os={}
    for (o,sid),g in A.groupby(['os','session_id']):
        ts=np.sort(g['action_ts_ms'].to_numpy(float))
        if len(ts)<12: continue
        kg=K[(K['os']==o)&(K['session_id']==sid)].sort_values('kernel_ts_ms')
        kts=kg['kernel_ts_ms'].to_numpy(float)
        hw=kg['hw_irq'].to_numpy(float)==1
        mem=float(kg['mem_read_bytes'].to_numpy(float).sum())
        hts=kts[hw]
        l=np.searchsorted(hts,ts-DELTA,'left'); r=np.searchsorted(hts,ts,'right')
        irq=float(((r-l)>0).mean())
        iv=np.maximum(np.diff(ts),1e-3); lg=np.log(iv)
        med=np.median(lg); mad=np.median(np.abs(lg-med))*1.4826+1e-9
        mask=np.abs(lg-med)<=3.0*mad; cens=float(1-mask.mean())
        if mask.sum()<8: mask=np.ones_like(lg,bool); cens=0.0
        cens_by_os.setdefault(o,[]).append(cens)
        lc=lg[mask]
        q=np.percentile(lc,[10,25,50,75,90])
        sig_iqr=(q[3]-q[1])/1.349+1e-9
        cv=float(iv.std()/max(iv.mean(),1e-9))
        sk=float(skew(lc)); ku=float(kurtosis(lc))
        rk=rankdata(lc); dr=np.diff(rk)
        sgn=np.sign(dr).astype(int)+1
        cnt=np.bincount(sgn,minlength=3).astype(float); cnt/=max(1,cnt.sum())
        rent=float(-(cnt[cnt>0]*np.log(cnt[cnt>0])).sum())
        ac1=float(np.corrcoef(lc[:-1],lc[1:])[0,1]) if len(lc)>3 else 0.0
        ratios=[q[4]/max(q[2],1e-9), q[3]/max(q[2],1e-9), q[2]/max(q[0],1e-9)]
        z=(lg-lg.mean())/max(lg.std(),1e-9); th=[]
        for t in range(len(z)-4):
            q1,q2=z[t:t+4],z[t+1:t+5]
            d=abs(np.dot(q1/(np.linalg.norm(q1)+1e-12), q2/(np.linalg.norm(q2)+1e-12)))
            th.append(2*np.arccos(min(1.0,d)))
        th=np.array(th) if th else np.array([0.0])
        grads=[float(np.mean(pd.Series(lc).rolling(w,min_periods=1).max()-
                             pd.Series(lc).rolling(w,min_periods=1).min())) for w in (4,8,16)]
        trop=[grads[0]/max(grads[2],1e-9), grads[1]/max(grads[2],1e-9),
              np.mean(grads)/max(sig_iqr,1e-9)]
        out.append(dict(os=o,sid=sid,label=int(g['is_toxic'].mode()[0]),n=len(ts),
            f=dict(classic=[lg.mean(),lg.std(),len(ts)/max((ts[-1]-ts[0])/1e3,1e-6)],
                   L0=[np.median(lc),sig_iqr,cens],
                   L1=[cv,sk,ku,ac1,rent]+ratios,
                   QT=[th.mean(),th.std()], TROP=trop,
                   prov=[irq,float(mem>0)])))
    for o,v in cens_by_os.items():
        print(f'  L0 censor fraction {o}: median={np.median(v):.3f}')
    return out

def fv(s,mode): return np.concatenate([s['f'][k] for k in SETS[mode]])

def run(S,mode,pair,seed,calib,guard,perm):
    tr,te=pair; rng=np.random.default_rng(seed)
    Str=[s for s in S if s['os']==tr]; Ste=[s for s in S if s['os']==te]
    cal=[]
    if calib>0 and tr!=te:
        h=[s for s in Ste if s['label']==0]; idx=rng.permutation(len(h))
        cal=[h[i] for i in idx[:min(calib,len(h))]]
        cid={id(x) for x in cal}; Ste=[s for s in Ste if id(s) not in cid]
    if tr==te:
        idx=rng.permutation(len(Str)); hh=len(Str)//2
        trs=[Str[i] for i in idx[:hh]]; tes=[Str[i] for i in idx[hh:]]; cal=[]
    else: trs,tes=Str,Ste
    Xtr=np.array([fv(s,mode) for s in trs]); Xte=np.array([fv(s,mode) for s in tes])
    ytr=np.array([s['label'] for s in trs]); yte=np.array([s['label'] for s in tes])
    if perm: yte=rng.permutation(yte)
    if calib>0 and tr!=te:
        Xc=np.array([fv(s,mode) for s in cal]); mu,sd=Xc.mean(0),Xc.std(0)+1e-9
        Xh=np.array([fv(s,mode) for s in trs if s['label']==0])
        mu_tr,sd_tr=Xh.mean(0),Xh.std(0)+1e-9
        Xtr=(Xtr-mu_tr)/sd_tr; Xte=(Xte-mu)/sd
        Xh_src=(np.array([fv(s,mode) for s in cal])-mu)/sd
    else:
        sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xte=sc.transform(Xte)
        Xh_src=sc.transform(np.array([fv(s,mode) for s in trs if s['label']==0]))
    m=make_pipeline(LogisticRegression(max_iter=2000)); m.fit(Xtr,ytr)
    tau=np.quantile(m.predict_proba(Xh_src)[:,1],Q)
    p_te=m.predict_proba(Xte)[:,1]
    if guard:
        pv=np.array([s['f']['prov'] for s in tes])
        p_te=np.where((pv[:,0]<0.80)|(pv[:,1]>0), np.maximum(p_te,0.92), p_te)
    auc=roc_auc_score(yte,p_te) if len(np.unique(yte))>1 else float('nan')
    tpr=float(((p_te>=tau)&(yte==1)).sum()/max(1,(yte==1).sum()))
    fpr=float(((p_te>=tau)&(yte==0)).sum()/max(1,(yte==0).sum()))
    return auc,tpr,fpr

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--calib',type=int,default=8)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--perm',action='store_true')
    a=ap.parse_args()
    A,K=load(); S=session_rows(A,K)
    print(f'sessions={len(S)} linux={sum(s["os"]=="linux" for s in S)} win={sum(s["os"]=="win10" for s in S)} perm={a.perm}')
    pairs=[('linux','linux'),('win10','win10'),('linux','win10'),('win10','linux')]
    for mode in SETS:
        for tr,te in pairs:
            cals=(0,) if tr==te else (0,a.calib)
            for cb in cals:
                auc,tpr,fpr=run(S,mode,(tr,te),a.seed,cb,False,a.perm)
                print(f'{mode:7s} calib={cb} {tr:6s}->{te:6s} AUC={auc:.4f} TPR={tpr:.3f} FPR={fpr:.3f}')
        auc,tpr,fpr=run(S,mode,('linux','win10'),a.seed,a.calib,True,a.perm)
        print(f'{mode:7s} calib={a.calib} linux ->win10  +guard AUC={auc:.4f} TPR={tpr:.3f} FPR={fpr:.3f}')
if __name__=='__main__': main()
