#!/usr/bin/env python3
"""Paper 5 D7: matched local-page pairs (benign=no script / adv=script) on V8 + SM, then V8->SM transfer."""
import os, json, time, pathlib, hashlib, asyncio, subprocess, tempfile, shutil, numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

N=20; DUR_V8=10; DUR_SM=35
ADV=pathlib.Path('data/sm_adv_pages'); BEN=pathlib.Path('data/sm_benign_pages'); BEN.mkdir(parents=True,exist_ok=True)
V8D=pathlib.Path('data/raw_v8_pair'); V8D.mkdir(parents=True,exist_ok=True)
SMP=pathlib.Path('data/raw_sm2_profiles'); SMP.mkdir(parents=True,exist_ok=True)
CALL={'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}
KEEP=CALL|{'V8.GCScavenger','V8.GCMarkSweepCompact','V8.GCIncrementalMarking','BlinkGC.Collection','Layout','Paint'}

def make_benign():
    for i in range(N):
        src=ADV/f'page_{i:03d}.html'; dst=BEN/f'page_{i:03d}.html'
        if dst.exists(): continue
        html=src.read_text()
        a=html.find('<script>'); b=html.find('</script>')
        if a>=0 and b>=0: html=html[:a]+html[b+len('</script>'):]
        dst.write_text(html)

async def v8_one(url,out):
    from pyppeteer import launch
    br=await launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--js-flags=--expose-gc'])
    pg=await br.newPage(); cl=await pg.target.createCDPSession()
    await cl.send('Tracing.start',{'categories':'v8,devtools.timeline,blink,disabled-by-default-devtools.timeline','transferMode':'ReturnAsStream'})
    try: await pg.goto(url,{'waitUntil':'networkidle2','timeout':20000})
    except Exception: pass
    await asyncio.sleep(DUR_V8)
    done=asyncio.get_event_loop().create_future(); h=[None]
    def cb(p):
        h[0]=p.get('stream')
        if not done.done(): done.set_result(True)
    cl.on('Tracing.tracingComplete',cb); await cl.send('Tracing.end')
    try: await asyncio.wait_for(done,timeout=10)
    except Exception: h[0]=None
    ev=[]
    if h[0]:
        data=''; eof=False
        while not eof:
            r=await cl.send('IO.read',{'handle':h[0]}); data+=r.get('data',''); eof=r.get('eof',False)
        await cl.send('IO.close',{'handle':h[0]})
        try: ev=json.loads(data).get('traceEvents',[])
        except Exception: ev=[]
    await br.close()
    f=[e for e in ev if e.get('name','') in KEEP or 'v8' in e.get('cat','').lower()]
    if f:
        t0=min(e['ts'] for e in f)
        for e in f: e['tau']=(e['ts']-t0)/1000.0
    out.write_text(json.dumps({'events':f}))
    return len(f)

async def v8_collect():
    for lab,dirp in [('benign',BEN),('adv',ADV)]:
        for i in range(N):
            out=V8D/f'{lab}_{i:03d}.json'
            if out.exists(): continue
            n=await v8_one('file://'+str((dirp/f'page_{i:03d}.html').resolve()),out)
            print('  V8',lab,i,n)

def sm_one(url,out):
    if out.exists(): return
    pd=tempfile.mkdtemp(prefix='ffp_')
    env=dict(os.environ); env.update(MOZ_PROFILER_STARTUP='1',MOZ_PROFILER_STARTUP_FEATURES='js,stackwalk,cpu,markers',
        MOZ_PROFILER_STARTUP_ENTRIES='10000000',MOZ_PROFILER_SHUTDOWN=str(out.resolve()))
    p=subprocess.Popen(['firefox','--headless','--new-instance','--profile',pd,url],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try: p.wait(timeout=DUR_SM+15)
    except Exception: p.kill()
    shutil.rmtree(pd,ignore_errors=True)

def sm_collect():
    for lab,dirp in [('benign',BEN),('adv',ADV)]:
        for i in range(N):
            out=SMP/f'pair_{lab}_{i:03d}.json'
            sm_one('file://'+str((dirp/f'page_{i:03d}.html').resolve()),out)
            print('  SM',lab,i,out.stat().st_size if out.exists() else 0)

NAME_MAP=[('GCMajor','GCMajor'),('GCMinor','GCMinor'),('GCSlice','GCSlice'),('CycleCollect','CycleCollection'),
 ('DOMEvent','EventDispatch'),('TimerFire','TimerFire'),('setTimeout','TimerFire'),('Interpreter','FunctionCall'),
 ('Baseline','FunctionCall'),('Ion','FunctionCall'),('Wasm','FunctionCall'),('Reflow','Layout'),('Styles','Layout'),('Paint','Paint')]
def sm_events(P):
    ev=[]
    for th in P.get('threads',[]):
        st=th.get('stringTable') or P.get('meta',{}).get('stringTable') or []
        mk=th.get('markers')
        if isinstance(mk,dict) and 'schema' in mk:
            sch=mk['schema']; iN,iT,iE=sch.get('name'),sch.get('startTime',sch.get('time')),sch.get('endTime')
            for row in mk.get('data',[]):
                if iN is None or iT is None or iT>=len(row): continue
                nm=row[iN]; nm=st[nm] if isinstance(nm,int) and nm<len(st) else str(nm)
                ts=row[iT]
                if ts is None: continue
                te=row[iE] if (iE is not None and iE<len(row)) else None
                ev.append((float(ts)*1000,float(te-ts)*1000 if te else 0.0,nm))
        elif isinstance(mk,list):
            for m in mk:
                ts=m.get('startTime',m.get('time'))
                if ts is not None: ev.append((float(ts)*1000,float((m.get('endTime') or ts)-ts)*1000,m.get('name','')))
        sm=th.get('samples')
        if isinstance(sm,dict) and 'schema' in sm:
            iT=sm['schema'].get('time')
            if iT is not None:
                for row in sm.get('data',[]):
                    if iT<len(row) and row[iT] is not None: ev.append((float(row[iT])*1000,0.0,'Sample'))
    out=[]
    for ts,dur,name in ev:
        our=next((o for sub,o in NAME_MAP if sub in name),None)
        if our is None and name=='Sample': our='FunctionCall'
        if our: out.append({'ts':int(ts),'dur':int(dur),'name':our,'tau':ts/1000.0})
    return out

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
def cop(A):
    Z=np.zeros_like(A)
    for j in range(A.shape[1]): Z[:,j]=norm.ppf(np.clip(rankdata(A[:,j])/(len(A)+1),1e-9,1-1e-9))
    return Z

if __name__=='__main__':
    import sys
    make_benign()
    if '--v8' in sys.argv: asyncio.run(v8_collect())
    if '--sm' in sys.argv: sm_collect()
    # load pairs
    Xv=[];yv=[]
    for lab,yy in [('benign',0),('adv',1)]:
        for i in range(N):
            f=V8D/f'{lab}_{i:03d}.json'
            if f.exists():
                e=json.loads(f.read_text()).get('events',[])
                if e: Xv.append(feats(e)); yv.append(yy)
    Xs=[];ys=[]
    for lab,yy in [('benign',0),('adv',1)]:
        for i in range(N):
            f=SMP/f'pair_{lab}_{i:03d}.json'
            if f.exists():
                e=sm_events(json.loads(f.read_text()))
                if len(e)>=10: Xs.append(feats(e)); ys.append(yy)
    Xv=np.array(Xv);yv=np.array(yv);Xs=np.array(Xs);ys=np.array(ys)
    print(f'V8 pair n={len(Xv)} (ben={int((yv==0).sum())},adv={int((yv==1).sum())}); SM pair n={len(Xs)} (ben={int((ys==0).sum())},adv={int((ys==1).sum())})')
    if len(Xv)==0 or len(Xs)==0: raise SystemExit('missing pairs; run --v8 and --sm')
    Zv=cop(Xv); Zs=cop(Xs)
    for tag,(A,ya,B,yb) in {'V8-internal':(Zv,yv,Zv,yv),'SM-internal':(Zs,ys,Zs,ys),'V8->SM':(Zv,yv,Zs,ys)}.items():
        aucs=[]
        for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(A,ya):
            m=SGDClassifier(loss='log_loss',max_iter=1000,alpha=1e-4,random_state=42).fit(A[a],ya[a])
            aucs.append(roc_auc_score(yb[b] if tag!='V8->SM' else ya[b], m.predict_proba(B[b] if tag!='V8->SM' else A[b])[:,1])) if tag!='V8->SM' else None
        if tag=='V8->SM':
            m=SGDClassifier(loss='log_loss',max_iter=1000,alpha=1e-4,random_state=42).fit(A,ya)
            sc=m.predict_proba(B)[:,1]; auc=roc_auc_score(yb,sc)
            bs=sc[yb==0]; av=sc[yb==1]; tau=np.max(bs[:5])
            print(f'  {tag}: AUC={auc:.4f} FPR={np.mean(bs>=tau):.3f} TPR={np.mean(av>=tau):.3f}')
        else:
            print(f'  {tag}: CV AUC={np.mean(aucs):.4f}+/-{np.std(aucs):.4f}')
