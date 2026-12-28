#!/usr/bin/env python3
"""
D13: Measurement-channel repair.
1) Prove pseudo-entropy bug analytically.
2) Collect with CDP Profiler (100us CPU profile) + time-budget amplification
   + RANDOMIZED collection order + identical wrapper for benign/adv.
3) Features = native-frame composition (runtime-portable), REAL entropy.
4) Protocols A/B/C with train-only copula, group bootstrap.
"""
import asyncio, json, re, pathlib, sys, warnings
import numpy as np
from collections import Counter
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score, f1_score, classification_report
warnings.filterwarnings('ignore')

OUT = pathlib.Path("data/d13_profiler"); OUT.mkdir(parents=True, exist_ok=True)
TR  = OUT/"traces"; TR.mkdir(exist_ok=True)
PG  = OUT/"pages";  PG.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)
N_WORKERS = 4

# ── 0. PROOF: pseudo-entropy is a function of n only ──
def pseudo_H(n):
    r = np.arange(1, n+1)/n
    return float(-(r*np.log2(r+1e-9)).sum())
print("="*80); print("D13: CHANNEL REPAIR"); print("="*80)
print("\n[PROOF] old H_rank = f(n) only:")
for n in (10,11,12,13):
    print(f"   n={n:2d} -> H={pseudo_H(n):.4f}")
print("   observed call_H≈3.92 with n_call=12 (11 intervals) -> 3.9085. ZERO shape info.")

# ── payloads from D10 ──
sys.path.insert(0, 'paper5')
try:
    from d10_semantic_diversity_pipeline import PAYLOADS
except Exception as e:
    print("Cannot import PAYLOADS from D10:", e); sys.exit(1)

def sanitize(p):
    return (p.replace('.repeat(25)', '.repeat(18)')
             .replace('fib(32)', 'fib(28)')
             .replace('.repeat(10000000)', '.repeat(1000000)')
             .replace('.repeat(1000000)', '.repeat(200000)')
             .replace('i < 10000000', 'i < 2000000'))

BENIGN_OPS = [
 'var a=[1,2,3,4,5]; a.map(function(x){return x*2});',
 'JSON.stringify({a:1,b:[2,3]}); JSON.parse(\'{"a":1}\');',
 'var d=document.createElement("div"); d.textContent="x"; document.body.appendChild(d);',
 'for(var i=0;i<2000;i++){Math.sqrt(i);}',
 '"hello world".split("").reverse().join("");',
 'Object.keys({a:1,b:2,c:3});',
 'var m=new Map(); m.set("k",1); m.get("k");',
 'var s=new Set([1,2,3]); s.has(2);',
 'new Date().toISOString();',
 'Array.from({length:200},function(_,i){return i*i;});',
 'document.querySelectorAll("p").length;',
 'String.fromCharCode(72,101,108,108,111);',
 'var t=0; for(var i=0;i<2000;i++){t+=i%7;}',
 'encodeURIComponent("a b c"); decodeURIComponent("a%20b");',
 'var re=/[a-z]+/g; "abc def".match(re);',
 'Math.max.apply(null,[1,2,3]); Math.min(1,2);',
 'var o={x:1}; Object.assign({},o,{y:2});',
 '[3,1,2].sort(function(a,b){return a-b;});',
 'parseFloat("3.14159"); isNaN("x");',
 'var b=new Uint8Array(64); b[0]=1; b.reduce(function(a,c){return a+c;},0);',
]

BUDGET = {c: (120 if c=="CWE-400" else 300) for c in PAYLOADS}

def html_for(payload, budget_ms, maxit=400):
    return f"""<!DOCTYPE html><html><head><title>t</title></head><body><h1>t</h1><p>t</p>
<script>
(function(){{
  var t0=performance.now(), it=0;
  while(performance.now()-t0 < {budget_ms} && it < {maxit}){{
    try{{ {payload} }}catch(e){{}}
    it++;
  }}
  window.__iters=it;
}})();
</script></body></html>"""

# ── manifest + RANDOMIZED order ──
manifest = []
for i in range(200):
    v = i % 20
    manifest.append(dict(name=f"benign_{i:03d}", label=0, cwe="benign",
                         variant=v, group=f"ben_v{v:02d}",
                         payload=BENIGN_OPS[v], budget=300))
for cwe, d in PAYLOADS.items():
    for v, p in enumerate(d['variants']):
        for rep in range(2):
            manifest.append(dict(name=f"adv_{cwe}_{v:02d}_{rep}", label=1, cwe=cwe,
                                 variant=v, group=f"{cwe}_v{v:02d}",
                                 payload=sanitize(p), budget=BUDGET[cwe]))
order = RNG.permutation(len(manifest))
manifest = [manifest[i] for i in order]
print(f"\nManifest: {len(manifest)} traces, order RANDOMIZED (seed 42)")

# ── collection ──
async def worker(wid, shard):
    from pyppeteer import launch
    browser = await launch(headless=True, args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
    done = 0
    for m in shard:
        tp = TR/f"{m['name']}.json"
        if tp.exists() and tp.stat().st_size > 500:
            done += 1; continue
        hp = PG/f"{m['name']}.html"
        hp.write_text(html_for(m['payload'], m['budget']))
        try:
            page = await browser.newPage()
            cdp = await page.target.createCDPSession()
            await cdp.send('Profiler.enable')
            await cdp.send('Profiler.setSamplingInterval', {'interval': 100})
            await cdp.send('Profiler.start')
            try:
                await page.goto(f"file://{hp.resolve()}",
                                {'waitUntil':'domcontentloaded','timeout':60000})
            except Exception:
                pass
            await asyncio.sleep(0.4)
            prof = await cdp.send('Profiler.stop')
            tp.write_text(json.dumps({'meta': {k:m[k] for k in ('name','label','cwe','variant','group')},
                                      'profile': prof.get('profile', {})}))
            await page.close()
            done += 1
        except Exception as e:
            print(f"  [w{wid}] {m['name']} FAIL {type(e).__name__}")
            try: await page.close()
            except Exception: pass
        if done % 25 == 0:
            print(f"  [w{wid}] {done}/{len(shard)}")
    await browser.close()
    return done

async def collect():
    shards = [manifest[i::N_WORKERS] for i in range(N_WORKERS)]
    return await asyncio.gather(*[worker(i, s) for i, s in enumerate(shards)])

print("\n[COLLECT] CDP Profiler @100us, time-budget amplification...")
counts = asyncio.get_event_loop().run_until_complete(collect())
print(f"  collected: {sum(counts)}/{len(manifest)}")

# ── features: native-frame composition (runtime-portable) ──
CATS = [
 ('gc',      lambda s: 'garbage collector' in s),
 ('idle',    lambda s: '(idle)' in s),
 ('program', lambda s: '(program)' in s),
 ('eval',    lambda s: s in ('eval','function') or 'newfunction' in s),
 ('regexp',  lambda s: 'regexp' in s or s=='test' or s=='exec'),
 ('json',    lambda s: 'parse' in s or 'stringify' in s),
 ('dom',     lambda s: any(k in s for k in ('createelement','appendchild','innerhtml','setattribute','queryselector','insertadjacent','clonenode','attachshadow'))),
 ('timer',   lambda s: 'settimeout' in s or 'setinterval' in s or 'timer' in s),
 ('net',     lambda s: any(k in s for k in ('fetch','xmlhttprequest','send','websocket','beacon'))),
 ('proto',   lambda s: any(k in s for k in ('assign','defineproperty','setprototypeof','getownpropertydescriptor','hasownproperty','__proto__'))),
 ('rng',     lambda s: 'random' in s),
 ('codec',   lambda s: any(k in s for k in ('atob','btoa','fromcharcode','charcodeat','encodeuri','decodeuri','repeat','split','replace','join'))),
]

def feats(profile):
    nodes = {n['id']: n for n in profile.get('nodes', [])}
    if not nodes: return None
    samples = profile.get('samples', []); deltas = profile.get('timeDeltas', [])
    self_t = Counter()
    if samples and len(deltas) == len(samples):
        for sid, dt in zip(samples, deltas):
            self_t[sid] += max(dt, 0)
    else:
        for nid, n in nodes.items(): self_t[nid] = n.get('hitCount', 0)*100.0
    total = sum(self_t.values()) or 1.0
    cat_t = {c: 0.0 for c, _ in CATS}; user_t = 0.0
    names = set(); depth = {}
    def walk(nid, d):
        n = nodes.get(nid)
        if not n: return
        depth[nid] = d
        for c in n.get('children', []): walk(c, d+1)
    roots = [nid for nid in nodes if not any(nid in n.get('children', []) for n in nodes.values())]
    for r in roots: walk(r, 0)
    for nid, t in self_t.items():
        fn = (nodes.get(nid, {}).get('callFrame', {}).get('functionName') or '').lower()
        names.add(fn)
        hit = False
        for c, pred in CATS:
            if pred(fn): cat_t[c] += t; hit = True; break
        if not hit and fn and not fn.startswith('('): user_t += t
    p = np.array([self_t[n]/total for n in self_t if self_t[n] > 0])
    H = float(-(p*np.log2(p+1e-12)).sum()) if len(p) else 0.0
    top = np.sort(p)[::-1]
    vec = [cat_t[c]/total for c, _ in CATS] + [
        user_t/total,
        H, float((p**2).sum()),
        float(top[0]) if len(top) else 0.0,
        float(top[:3].sum()) if len(top) >= 3 else float(top.sum()),
        float(len(names)), float(max(depth.values()) if depth else 0),
        float(len(nodes)), float(len(self_t)),
        float(np.log1p(total)),
        float(np.mean(list(self_t.values()))), float(np.std(list(self_t.values()))),
        float(np.percentile(list(self_t.values()), 95)),
    ]
    return np.nan_to_num(np.array(vec, dtype=float))

FN = [c for c,_ in CATS] + ['user_js','H_selftime','simpson','top1','top3','n_names',
                           'tree_depth','n_nodes','n_active','log_total','self_mean','self_std','self_p95']

X, y, groups, cwes, variants = [], [], [], [], []
for f in sorted(TR.glob("*.json")):
    d = json.loads(f.read_text()); m = d['meta']
    v = feats(d.get('profile', {}))
    if v is None or np.count_nonzero(v) < 4: continue
    X.append(v); y.append(m['label']); groups.append(m['group'])
    cwes.append(m['cwe']); variants.append(m['variant'])
X = np.array(X); y = np.array(y); groups = np.array(groups)
cwes = np.array(cwes); variants = np.array(variants)
keep = X.std(axis=0) > 1e-12; X = X[:, keep]
FNk = [FN[i] for i in range(len(FN)) if keep[i]]
print(f"\nLoaded {len(X)} traces, {X.shape[1]} active features")

class Cop:
    def fit(self, A):
        self.cols=[np.sort(A[:,j]) for j in range(A.shape[1])]; self.n=len(A); return self
    def tr(self, A):
        Z=np.zeros_like(A,dtype=float)
        for j,s in enumerate(self.cols):
            if s[0]==s[-1]: continue
            lo=np.searchsorted(s,A[:,j],'left'); hi=np.searchsorted(s,A[:,j],'right')
            Z[:,j]=norm.ppf(np.clip((lo+hi)/2/self.n, .5/self.n, 1-.5/self.n))
        return Z

adv = y==1
classes = sorted(set(cwes[adv])); ya = np.array([classes.index(c) for c in cwes[adv]])
Xa, ga, va = X[adv], groups[adv], variants[adv]

def gboot(yy, sc, gg, metric, B=800):
    ug=np.unique(gg); idx={g:np.where(gg==g)[0] for g in ug}; vals=[]
    for _ in range(B):
        ii=np.concatenate([idx[g] for g in RNG.choice(ug,len(ug),replace=True)])
        if len(np.unique(yy[ii]))<2: continue
        vals.append(metric(yy[ii], sc[ii]))
    return np.percentile(vals,[2.5,97.5]) if vals else (np.nan,np.nan)

auc=lambda a,b: roc_auc_score(a,b); mf1=lambda a,b: f1_score(a,b,average='macro')

def evaluate(tag, splits_bin, splits_mc):
    sb=np.zeros(len(y)); pb=np.zeros(len(ya),dtype=int)
    for tr_,te_ in splits_bin:
        c=Cop().fit(X[tr_])
        m=LogisticRegression(max_iter=2000).fit(c.tr(X[tr_]), y[tr_])
        sb[te_]=m.predict_proba(c.tr(X[te_]))[:,1]
    for tr_,te_ in splits_mc:
        c=Cop().fit(Xa[tr_])
        m=RandomForestClassifier(n_estimators=300,max_depth=15,random_state=42,n_jobs=-1).fit(c.tr(Xa[tr_]), ya[tr_])
        pb[te_]=m.predict(c.tr(Xa[te_]))
    A=auc(y,sb); F=mf1(ya,pb)
    ciA=gboot(y,sb,groups,auc); ciF=gboot(ya,pb,ga,mf1)
    print(f"\n[{tag}] Binary AUC={A:.4f} CI[{ciA[0]:.4f},{ciA[1]:.4f}] | Multi F1={F:.4f} CI[{ciF[0]:.4f},{ciF[1]:.4f}]")
    return A,F,pb

print("\n"+"="*80); print("EVALUATION"); print("="*80)
A_A,F_A,_ = evaluate("A random",
    list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y)),
    list(StratifiedKFold(5,shuffle=True,random_state=42).split(Xa,ya)))
A_B,F_B,pB = evaluate("B variant-grouped ★",
    list(GroupKFold(5).split(X,y,groups)),
    list(GroupKFold(5).split(Xa,ya,ga)))
print(classification_report(ya,pB,target_names=classes,digits=3))

tr_=variants<=14; te_=variants>=15
c=Cop().fit(X[tr_]); mb=LogisticRegression(max_iter=2000).fit(c.tr(X[tr_]),y[tr_])
sC=mb.predict_proba(c.tr(X[te_]))[:,1]; AC=auc(y[te_],sC)
tra=tr_[adv]; tea=te_[adv]
ca=Cop().fit(Xa[tra]); mr=RandomForestClassifier(n_estimators=300,max_depth=15,random_state=42,n_jobs=-1).fit(ca.tr(Xa[tra]),ya[tra])
pC=mr.predict(ca.tr(Xa[tea])); FC=mf1(ya[tea],pC)
print(f"\n[C unseen variants ★★] Binary AUC={AC:.4f} | Multi F1={FC:.4f}")
print(classification_report(ya[tea],pC,target_names=classes,digits=3))

rf=RandomForestClassifier(n_estimators=300,max_depth=15,random_state=42,n_jobs=-1)
rf.fit(Cop().fit(Xa).tr(Xa), ya)
imp=rf.feature_importances_; o=np.argsort(imp)[::-1]
print("Top-12 features:")
for i in o[:12]: print(f"   {FNk[i]:16s} {imp[i]:.4f}")

res={'A':{'auc':float(A_A),'f1':float(F_A)},'B':{'auc':float(A_B),'f1':float(F_B)},
     'C':{'auc':float(AC),'f1':float(FC)},'n':len(X),
     'top':[(FNk[i],float(imp[i])) for i in o[:12]]}
(OUT/'d13_results.json').write_text(json.dumps(res,indent=2))
print(f"\n✓ {OUT/'d13_results.json'}")
