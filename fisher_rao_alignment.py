#!/usr/bin/env python3
"""Paper 4 spike v8: diagnostics + target-OS calibration.
--diag: session sizes, class centroids, FR distance matrix between 4 groups.
--calib K: K human sessions of TARGET os calibrate threshold and/or alignment.
Separates two effects: threshold transfer vs manifold alignment.
"""
import argparse, glob, os, warnings
import numpy as np, pandas as pd
DELTA=500.0; IRQ_THRESH=0.80; FLOOR=0.92; Q=0.95
KT=['kernel_ts_ms','ts_ms','timestamp_ms','etw_ts_ms','time_ms','timestamp','Timestamp','ts','ts_ns','time_ns']
KH=['hw_irq','irq','hard_irq','HwIrq']
KM=['mem_read_bytes','mem_bytes','bytes_read','MemReadBytes','read_bytes']
KQ=['sched_queue_depth','sched_depth','queue_depth','SchedQueueDepth']
KP=['provider','Provider','provider_name']
def pick(df,cs):
    for c in cs:
        if c in df.columns: return c
    return None
def unit(col):
    v=col[col>0]; m=float(np.median(v)) if len(v) else 1.0
    if m>1e16: return 1e-4,'100ns'
    if m>1e12: return 1e-6,'ns'
    if m>1e9:  return 1e-3,'us'
    if m>1e6:  return 1.0,'ms'
    return 1e3,'s'
try:
    from scipy.spatial.distance import pdist, squareform
    def zz(p,r=0.35):
        if len(p)<3: return 0.0
        d=squareform(pdist(p)); return max(0,(np.count_nonzero(d<r)//2)-(len(p)-1))
except ImportError:
    def zz(p,r=0.35): return 0.0
def fr_normal(m1,s1,m2,s2):
    s1,s2=max(s1,1e-9),max(s2,1e-9)
    x=1.0+((m1-m2)**2+2*(s1-s2)**2)/(4*s1*s2)
    return np.sqrt(2.0)*np.log(x+np.sqrt(max(x*x-1.0,0.0)))
def fit_alignment(hb):
    mus=np.concatenate([np.array([f['mu'] for f in v]) for v in hb.values()])
    sgs=np.concatenate([np.array([f['sig'] for f in v]) for v in hb.values()])
    m0,s0=np.median(mus),np.median(sgs); act={}
    for o,fs in hb.items():
        act[o]=(np.median([f['mu'] for f in fs])-m0,max(np.median([f['sig'] for f in fs])/s0,1e-6))
    return act,(m0,s0)
def fvec(f,o,act,cent,al):
    a,b=act.get(o,(0.0,1.0)); mu,sig=(f['mu']-a,f['sig']/b) if al else (f['mu'],f['sig'])
    d=fr_normal(mu,sig,*cent) if al else 0.0
    return [mu,sig,d,f['rate'],f['zz'],f['burst']]
def guard(p,f): return max(p,FLOOR) if ((f['irq']<IRQ_THRESH and f['inj']) or f['mem']>0) else p
def load(spoof):
    out=[]; skip=[]; bind={}
    for d,o in (('data/raw_linux','linux'),('data/raw_win','windows')):
        for af in sorted(glob.glob(d+'/*_actions.parquet')):
            stem=os.path.basename(af)[:-len('_actions.parquet')]
            try:
                a=pd.read_parquet(af); k=pd.read_parquet(af.replace('_actions','_kernel'))
                at=pick(a,['action_ts_ms','ts_ms','timestamp_ms','timestamp','ts'])
                if at is None: raise KeyError(('actions-ts',list(a.columns)))
                au,an=unit(a[at].to_numpy(float)); ats=np.sort(a[at].to_numpy(float))*au
                kt=pick(k,KT)
                if kt is None: raise KeyError(('kernel-ts',list(k.columns)))
                ku,kn=unit(k[kt].to_numpy(float)); kts=k[kt].to_numpy(float)*ku; ok=np.argsort(kts); kts=kts[ok]
                kh=pick(k,KH); km=pick(k,KM); kq=pick(k,KQ); kpv=pick(k,KP)
                if kh is not None: khw=(k[kh].to_numpy(float)[ok]==1)
                elif kpv is not None:
                    pv=np.char.lower(k[kpv].astype(str).to_numpy()[ok])
                    khw=(np.char.find(pv,'interrupt')>=0)|(np.char.find(pv,'irq')>=0)
                else: raise KeyError(('kernel-hw',list(k.columns)))
                hts=kts[khw]
                if km is not None: kmem=k[km].to_numpy(float)[ok]
                elif kpv is not None:
                    pv2=np.char.lower(k[kpv].astype(str).to_numpy()[ok])
                    kmem=np.where(np.char.find(pv2,'read')>=0,4096.0,0.0)
                else: kmem=np.zeros_like(kts)
                if kq is not None: kqd=k[kq].to_numpy(float)[ok]; bmode='depth'
                elif kpv is not None:
                    pv3=np.char.lower(k[kpv].astype(str).to_numpy()[ok])
                    sm=(np.char.find(pv3,'scheduler')>=0)|(np.char.find(pv3,'thread')>=0)|(np.char.find(pv3,'dispatch')>=0)
                    kts_s=kts[sm]; kqd=None; bmode='count'
                else: kts_s=None; bmode='none'
                l=np.searchsorted(hts,ats-DELTA,'left'); r=np.searchsorted(hts,ats,'right')
                conf=(r-l)>0
                lm=np.searchsorted(kts,ats-DELTA,'left'); rm=np.searchsorted(kts,ats,'right')
                cw=np.concatenate([[0.0],np.cumsum(kmem)]); mem=float((cw[rm]-cw[lm]).sum())
                if bmode=='depth':
                    cq=np.concatenate([[0.0],np.cumsum(kqd)]); cnt=rm-lm
                    burst=float(np.where(cnt>0,(cq[rm]-cq[lm])/np.maximum(cnt,1),0.0).mean())
                elif bmode=='count':
                    ls=np.searchsorted(kts_s,ats-DELTA,'left'); rs=np.searchsorted(kts_s,ats,'right')
                    burst=float((rs-ls).mean())
                else: burst=0.0
                iv=np.maximum(np.diff(ats),1e-3); lg=np.log(iv)
                mu,sig=lg.mean(),max(lg.std(),1e-6)
                pts=np.column_stack([lg,np.diff(lg,prepend=lg[0])])
                irq=float(conf.mean()) if len(conf) else 1.0; inj=~conf
                if spoof: irq,inj,mem=1.0,np.zeros_like(conf),0.0
                rate=len(ats)/max((ats[-1]-ats[0])/1e3,1e-6) if len(ats)>1 else 0.0
                lab=int(a['is_toxic'].mode()[0]) if 'is_toxic' in a else (0 if 'human' in stem else 1)
                base=dict(mu=mu,sig=sig,irq=irq,inj=bool(np.any(inj)),mem=mem,rate=rate,zz=zz(pts),n=len(ats))
                out.append(dict(os=o,label=lab,stem=stem,f_raw={**base,'burst':burst},f_clean={**base,'burst':0.0}))
                bind[o]=f'ts={at}({an}) kts={kt}({kn}) hw={"col" if kh else "prov"} burst={bmode}'
            except Exception as e: skip.append((stem,str(e)[:120]))
    for o,b in bind.items(): print(f'BIND {o}: {b}')
    print(f'loaded={len(out)} skipped={len(skip)}')
    for s,r in skip[:3]: print('  skip',s,'->',r)
    return out
def diag(S):
    print('== DIAG: sizes and centroids ==')
    for o in ('linux','windows'):
        ss=[s for s in S if s['os']==o]
        nh=len([s for s in ss if s['label']==0])
        print(f'{o}: sessions={len(ss)} human={nh} bot={len(ss)-nh} median_actions={np.median([s["f_raw"]["n"] for s in ss]):.0f}')
        for lab,nm in ((0,'human'),(1,'bot')):
            g=[s['f_raw'] for s in ss if s['label']==lab]
            if g: print(f'  {nm}: mu={np.median([f["mu"] for f in g]):.3f} sig={np.median([f["sig"] for f in g]):.3f}')
    cents={}
    for o in ('linux','windows'):
        for lab,nm in ((0,'H'),(1,'B')):
            g=[s['f_raw'] for s in S if s['os']==o and s['label']==lab]
            if g: cents[nm+o[0].upper()]=(np.median([f['mu'] for f in g]),np.median([f['sig'] for f in g]))
    ks=list(cents); print('== DIAG: FR distances between group centroids ==')
    print('      '+' '.join(f'{k:>7s}' for k in ks))
    for i in ks:
        print(f'  {i} '+' '.join(f'{fr_normal(*cents[i],*cents[j]):7.3f}' for j in ks))
    print('  hypothesis needs: d(HL,HW) < d(HL,BL) and d(HL,HW) < d(HW,BW)')
def make_scorer(mode,trs,cl,al,cal):
    hb={}
    for s in list(trs)+list(cal):
        if s['label']==0: hb.setdefault(s['os'],[]).append(s['f_clean'] if cl else s['f_raw'])
    act,cent=fit_alignment(hb)
    if mode=='fr':
        cents={o:(np.median([f['mu'] for f in fs]),np.median([f['sig'] for f in fs])) for o,fs in hb.items()}
        fall=cents.get(sorted(hb)[0])
        def sc(f,o):
            if al:
                a,b=act.get(o,(0.0,1.0)); d=fr_normal(f['mu']-a,f['sig']/b,*cent)
            else:
                m0,s0=cents.get(o,fall); d=fr_normal(f['mu'],f['sig'],m0,s0)
            return d/(1.0+d)
        return sc,act
    X,y=[],[]
    for s in trs:
        f=s['f_clean'] if cl else s['f_raw']; X.append(fvec(f,s['os'],act,cent,al)); y.append(s['label'])
    if mode=='logit':
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    else:
        try:
            import lightgbm as lgb; m=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=15,verbose=-1)
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier; m=HistGradientBoostingClassifier(max_iter=200)
    m.fit(X,y)
    return (lambda f,o: m.predict_proba([fvec(f,o,act,cent,al)])[0][1]),act
def run_config(S,mode,al,cl,tr,te,seed,noguard,calib):
    rng=np.random.default_rng(seed); tra=[s for s in S if s['os']==tr]; tgt=[s for s in S if s['os']==te]
    cal=[]
    if calib>0 and tr!=te:
        ht=[s for s in tgt if s['label']==0]; idx=rng.permutation(len(ht))
        cal=[ht[i] for i in idx[:min(calib,len(ht))]]
        cid=set(id(x) for x in cal); tes=[s for s in tgt if id(s) not in cid]
    else: tes=tgt
    if tr==te:
        idx=rng.permutation(len(tra)); h=len(tra)//2
        trs=[tra[i] for i in idx[:h]]; tes=[tra[i] for i in idx[h:]]; cal=[]
    else: trs=tra
    sc,act=make_scorer(mode,trs,cl,al,cal)
    src=cal if cal else [s for s in trs if s['label']==0]
    ptr=[sc(s['f_clean'] if cl else s['f_raw'],s['os']) for s in src]
    thr=np.quantile(ptr,Q)
    from sklearn.metrics import roc_auc_score
    yt,pt=[],[]
    for s in tes:
        f=s['f_clean'] if cl else s['f_raw']; p=sc(f,s['os'])
        if not noguard: p=guard(p,f)
        yt.append(s['label']); pt.append(p)
    return (roc_auc_score(yt,pt),np.mean([p>thr for p,t in zip(pt,yt) if t==1]),np.mean([p>thr for p,t in zip(pt,yt) if t==0]))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--real',action='store_true'); ap.add_argument('--diag',action='store_true')
    ap.add_argument('--noguard',action='store_true'); ap.add_argument('--spoof',action='store_true')
    ap.add_argument('--calib',type=int,default=0); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args()
    if a.real: S=load(a.spoof); tag=f'REAL spoof={a.spoof}'
    else: warnings.warn('SYNTHETIC'); S=[]; tag='SYNTH'
    if a.diag and a.real: diag(S)
    print(f'=== Paper4 v8 [{tag}] n={len(S)} noguard={a.noguard} calib={a.calib} ===')
    pairs=(('linux','linux'),('windows','windows'),('linux','windows'),('windows','linux'))
    for mode in ('fr','logit','lgbm'):
        for al in (False,True):
            for cl in (False,True):
                for tr,te in pairs:
                    try:
                        auc,tpr,fpr=run_config(S,mode,al,cl,tr,te,a.seed,a.noguard,0)
                        print(f'{mode:5s} calib=0 align={int(al)} clean={int(cl)} train={tr:7s} test={te:7s} AUC={auc:.4f} TPR={tpr:.3f} FPR={fpr:.3f}')
                    except Exception as e: print(f'{mode:5s} calib=0 align={int(al)} {tr}->{te} FAIL: {str(e)[:60]}')
    if a.calib>0:
        for mode in ('fr','logit','lgbm'):
            for al in (False,True):
                for tr,te in (('linux','windows'),('windows','linux')):
                    try:
                        auc,tpr,fpr=run_config(S,mode,al,False,tr,te,a.seed,a.noguard,a.calib)
                        print(f'{mode:5s} calib={a.calib} align={int(al)} train={tr:7s} test={te:7s} AUC={auc:.4f} TPR={tpr:.3f} FPR={fpr:.3f}')
                    except Exception as e: print(f'{mode:5s} calib={a.calib} align={int(al)} {tr}->{te} FAIL: {str(e)[:60]}')
if __name__=='__main__': main()
