#!/usr/bin/env python3
"""Paper 5 D8 OPTIMIZED: active-loop pages + parallel V8/SM + graceful SM flush + jstracing + resume + overhead/marker log.
400 pages (200 benign / 200 adv) x {V8, SM}. Fixes degenerate SM channel."""
import os, json, time, pathlib, random, asyncio, subprocess, tempfile, shutil, multiprocessing as mp

PAGES=pathlib.Path('data/scale_pages'); PAGES.mkdir(parents=True,exist_ok=True)
V8D=pathlib.Path('data/scale_v8'); V8D.mkdir(parents=True,exist_ok=True)
SMD=pathlib.Path('data/scale_sm_profiles'); SMD.mkdir(parents=True,exist_ok=True)
OVH=pathlib.Path('data/scale_overhead.jsonl')
W=int(os.environ.get('W','8')); NB=200; NA=200
DUR_V8=12; DUR_SM=15
CALL={'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}
KEEP=CALL|{'V8.GCScavenger','V8.GCMarkSweepCompact','V8.GCIncrementalMarking','BlinkGC.Collection','Layout','Paint'}

BEN_T=[
 'var t=setInterval(function(){{document.title="x"+Math.random()}},{ms});setTimeout(function(){{clearInterval(t)}},4000)',
 'for(var i=0;i<{n};i++){{var d=document.createElement("div");d.textContent=i;document.body.appendChild(d)}}',
 'var a=[];for(var i=0;i<{n};i++)a.push(i*2);a.reduce(function(x,y){{return x+y}},0)',
 'requestAnimationFrame(function f(){{document.body.style.opacity=0.9+Math.random()*0.1;requestAnimationFrame(f)}})',
]
ADV_T={
 '94':['eval("{s}")','new Function("return {s}")()','setTimeout("{s}",0)','(0,eval)("{s}")'],
 '79':['document.body.innerHTML+="<img onerror=\'{s}\'>"','var e=document.createElement("script");e.textContent="{s}";document.body.appendChild(e)','document.head.insertAdjacentHTML("beforeend","<script>{s}</script>")'],
 '400':['var a=new Array({n});a.fill(0)','var s="";for(var i=0;i<{n};i++)s+="x"','try{{/(a+)+$/.test("aaaaaaaaaaaaaaaaaaaa!")}}catch(e){{}}','var o=[];for(var i=0;i<{n};i++)o.push({{x:i}})'],
 '1321':['Object.prototype.p{i}=1;delete Object.prototype.p{i}','var o={{}};o.__proto__.p{i}=1;delete Object.prototype.p{i}'],
 '200':['try{{Object.keys(localStorage)}}catch(e){{}}','try{{document.cookie}}catch(e){{}}'],
 '522':['var p=document.querySelector("input");if(p)p.addEventListener("input",function(){{}})','document.addEventListener("submit",function(e){{e.preventDefault()}})'],
 '918':['fetch("http://127.0.0.1:1/",{{method:"HEAD"}}).catch(function(){{}})'],
 '1021':['var f=document.createElement("iframe");f.style.opacity="0";f.style.position="fixed";document.body.appendChild(f)'],
 '330':['var a=[];for(var i=0;i<{n};i++)a.push(Date.now()%97)'],
 '502':['try{{JSON.parse(\'{{"a":\'+\'[\'+\'1,\'.repeat({n})+\'1]}}\')}}catch(e){{}}'],
}
def wrap(body):
    # active-loop: repeat body ~200x over ~10s so GC/JS markers fire
    return ('<html><body><p>page</p><script>var it=0;function tick(){try{'+body+
            '}catch(e){}if(++it<200)setTimeout(tick,50);}tick();</script></body></html>')
def gen():
    random.seed(1)
    for i in range(NB):
        p=PAGES/f'ben_{i:04d}.html'
        if not p.exists():
            p.write_text(wrap(random.choice(BEN_T).format(ms=random.randint(20,120),n=random.randint(200,2000))))
    k=0
    for cwe,ts in ADV_T.items():
        for i in range(NA//len(ADV_T)):
            p=PAGES/f'adv_cwe{cwe}_{i:04d}.html'
            if not p.exists():
                p.write_text(wrap(random.choice(ts).format(s='1+1',n=random.randint(500,5000),i=i))); 
            k+=1
    rd=pathlib.Path('data/real_skimmers')
    if rd.exists():
        for j,f in enumerate(sorted(rd.glob('*.js'))):
            p=PAGES/f'adv_real_{j:04d}.html'
            if not p.exists(): p.write_text(wrap(f.read_text()))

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

def sm_markers(P):
    n=0
    for th in P.get('threads',[]):
        mk=th.get('markers')
        if isinstance(mk,dict): n+=len(mk.get('data',[]))
        elif isinstance(mk,list): n+=len(mk)
    return n
def sm_one(url,out):
    import signal
    pd=tempfile.mkdtemp(prefix='ffp_')
    pathlib.Path(pd,'user.js').write_text(
        'user_pref("browser.tabs.remote.autostart", false);'
        'user_pref("fission.autostart", false);'
        'user_pref("dom.ipc.processCount", 1);'
        'user_pref("browser.cache.disk.enable", false);')
    pathlib.Path(pd,'user.js').write_text(
        'user_pref("browser.tabs.remote.autostart", false);'
        'user_pref("fission.autostart", false);'
        'user_pref("dom.ipc.processCount", 1);'
        'user_pref("browser.cache.disk.enable", false);')
    env=dict(os.environ); env.update(MOZ_PROFILER_STARTUP='1',
        MOZ_PROFILER_STARTUP_FEATURES='js,jstracing,stackwalk,cpu,markers',
        MOZ_PROFILER_STARTUP_ENTRIES='20000000', MOZ_PROFILER_SHUTDOWN=str(out.resolve()))
    p=subprocess.Popen(['firefox','--headless','--new-instance','--profile',pd,url],
                       env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                       start_new_session=True)
    time.sleep(DUR_SM)
    try: os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception: p.terminate()
    try: p.wait(timeout=25)
    except Exception:
        try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception: p.kill()
    shutil.rmtree(pd,ignore_errors=True)
    mk=0
    if out.exists():
        try: mk=sm_markers(json.loads(out.read_text()))
        except Exception: mk=0
    return mk

def job(a):
    eng,page,out=a
    if out.exists(): return None
    t0=time.time()
    if eng=='v8': n=asyncio.run(v8_one('file://'+str(page.resolve()),out)); extra={'events':n}
    else: mk=sm_one('file://'+str(page.resolve()),out); extra={'markers':mk}
    dt=time.time()-t0
    with OVH.open('a') as f: f.write(json.dumps({'engine':eng,'page':page.name,'sec':round(dt,2),**extra})+'\n')
    return (eng,page.name,round(dt,1),extra)
def main():
    gen()
    pages=sorted(PAGES.glob('*.html'))
    jobs=[(e,p,(V8D if e=='v8' else SMD)/f'{p.stem}.json') for p in pages for e in ('v8','sm')]
    jobs=[j for j in jobs if not j[2].exists()]
    print(f'pages={len(pages)} jobs={len(jobs)} workers={W} DUR_V8={DUR_V8} DUR_SM={DUR_SM}')
    done=0
    with mp.Pool(W) as pool:
        for r in pool.imap_unordered(job,jobs):
            if r is None: continue
            done+=1
            if done%40==0: print(f'  {done}/{len(jobs)}',r,flush=True)
    # quick SM sanity
    sms=[json.loads(l) for l in OVH.read_text().splitlines() if '"sm"' in l]
    if sms:
        import numpy as np
        mk=[s.get('markers',0) for s in sms]
        print(f'SM markers: median={np.median(mk):.0f} zero_frac={np.mean([m==0 for m in mk]):.2f}')
    print('DONE scale collect')
if __name__=='__main__':
    main()
