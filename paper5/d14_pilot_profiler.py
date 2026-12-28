#!/usr/bin/env python3
"""
D14: Pilot CPU Profile Collection & Analysis.
Goal: Collect small dataset (30 traces) with CDP Profiler to prove semantic signal exists.
Time estimate: ~5-7 minutes.
"""
import asyncio, json, pathlib, sys, warnings
import numpy as np
from collections import Counter
from scipy.stats import rankdata, norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report
warnings.filterwarnings('ignore')

OUT = pathlib.Path("data/d14_pilot"); OUT.mkdir(parents=True, exist_ok=True)
TR = OUT/"traces"; TR.mkdir(exist_ok=True)
PG = OUT/"pages"; PG.mkdir(exist_ok=True)

# ── Selected Payloads (High Diversity) ──
PAYLOADS = {
    "CWE-94": [ # Code Exec
        'eval("1+1")', 'new Function("return 1")()', 'setTimeout("x=1",0)', 
        '(0,eval)("1+1")', 'document.body.innerHTML="<script>alert(1)</script>"'
    ],
    "CWE-79": [ # XSS
        'document.write("<img src=x onerror=alert(1)>")', 
        'var d=document.createElement("div"); d.innerHTML="<svg onload=alert(1)>"; document.body.appendChild(d)',
        'document.body.insertAdjacentHTML("beforeend","<script>alert(1)</script>")',
        'var s=document.createElement("script"); s.text="alert(1)"; document.head.appendChild(s)',
        'document.body.innerHTML="<iframe srcdoc=\'<script>alert(1)</script>\'>"'
    ],
    "CWE-400": [ # Resource Exhaustion (Heavy)
        'var s=0; for(var i=0;i<500000;i++) s+=Math.sqrt(i)',
        'var arr=[]; for(var i=0;i<5000;i++) arr.push(new Array(500))',
        '"a".repeat(500000).split("a")',
        'JSON.parse("[" + "1,".repeat(50000) + "1]")',
        'function fib(n){return n<=1?n:fib(n-1)+fib(n-2)}; fib(25)'
    ],
    "CWE-1321": [ # Prototype Pollution
        'var o={}; o.__proto__.polluted=1; delete Object.prototype.polluted',
        'Object.assign(Object.prototype, {polluted:1}); delete Object.prototype.polluted',
        'JSON.parse(\'{"__proto__":{"p":1}}\'); Object.assign({}, JSON.parse(\'{"__proto__":{"p":1}}\')); delete Object.prototype.p',
        'var a={}; var b={}; Object.setPrototypeOf(a,b); b.p=1; delete b.p',
        'Array.prototype.p=1; delete Array.prototype.p'
    ],
    "CWE-200": [ # Info Disclosure
        'try{console.log(document.cookie)}catch(e){}',
        'try{for(var i=0;i<localStorage.length;i++) console.log(localStorage.key(i))}catch(e){}',
        'JSON.stringify({ua:navigator.userAgent, p:navigator.platform})',
        'try{navigator.getBattery().then(b=>console.log(b.level)).catch(()=>{})}catch(e){}',
        'var c=document.createElement("canvas"); var ctx=c.getContext("2d"); ctx.fillText("x",0,0); c.toDataURL()'
    ]
}
BENIGN_OPS = [
    'var a=[1,2,3]; a.map(x=>x*2);',
    'JSON.stringify({a:1}); JSON.parse(\'{"b":2}\');',
    'var d=document.createElement("div"); d.textContent="test";',
    'for(var i=0;i<1000;i++) Math.sqrt(i);',
    'Object.keys({x:1,y:2});'
]

def html_for(payload, budget_ms=300):
    return f"""<!DOCTYPE html><html><body><h1>Pilot</h1><script>
(function(){{
  var t0=performance.now(), it=0;
  while(performance.now()-t0 < {budget_ms} && it < 500){{
    try{{ {payload} }}catch(e){{}}
    it++;
  }}
}})();
</script></body></html>"""

async def collect_pilot():
    from pyppeteer import launch
    browser = await launch(headless=True, args=['--no-sandbox','--disable-dev-shm-usage'])
    page = await browser.newPage()
    cdp = await page.target.createCDPSession()
    
    manifest = []
    # Add Benign
    for i, p in enumerate(BENIGN_OPS):
        manifest.append(('benign', i, p))
    # Add Adv
    for cwe, variants in PAYLOADS.items():
        for i, p in enumerate(variants):
            manifest.append((cwe, i, p))
    
    print(f"Collecting {len(manifest)} traces with CPU Profiler...")
    
    collected = 0
    for label, idx, payload in manifest:
        fname = f"{label}_{idx}.json"
        fpath = TR/fname
        if fpath.exists(): continue
        
        hpath = PG/f"{label}_{idx}.html"
        hpath.write_text(html_for(payload))
        
        try:
            await cdp.send('Profiler.enable')
            await cdp.send('Profiler.setSamplingInterval', {'interval': 100}) # 100us
            await cdp.send('Profiler.start')
            
            await page.goto(f"file://{hpath.resolve()}", {'waitUntil':'domcontentloaded', 'timeout':30000})
            await asyncio.sleep(0.5) # Let it run
            
            prof = await cdp.send('Profiler.stop')
            fpath.write_text(json.dumps({'label': label, 'profile': prof.get('profile', {})}))
            collected += 1
            print(f"  [{collected}/{len(manifest)}] {label}_{idx}")
        except Exception as e:
            print(f"  ERROR {label}_{idx}: {e}")
    
    await browser.close()
    return collected

# ── Feature Extraction (Native Frame Composition) ──
CATS = [
    ('gc', lambda s: 'garbage' in s),
    ('program', lambda s: '(program)' in s),
    ('eval', lambda s: s in ('eval','function') or 'newfunction' in s),
    ('regexp', lambda s: 'regexp' in s or s=='test'),
    ('json', lambda s: 'parse' in s or 'stringify' in s),
    ('dom', lambda s: any(k in s for k in ('createelement','appendchild','innerhtml','setattribute'))),
    ('timer', lambda s: 'settimeout' in s),
    ('proto', lambda s: 'prototype' in s or 'assign' in s or 'defineproperty' in s),
    ('rng', lambda s: 'random' in s),
    ('math', lambda s: 'sqrt' in s or 'pow' in s or 'abs' in s),
]

def extract_feats(profile):
    nodes = {n['id']: n for n in profile.get('nodes', [])}
    if not nodes: return None
    samples = profile.get('samples', [])
    deltas = profile.get('timeDeltas', [])
    
    self_t = Counter()
    if samples and len(deltas) == len(samples):
        for sid, dt in zip(samples, deltas): self_t[sid] += max(dt, 0)
    else:
        for nid, n in nodes.items(): self_t[nid] = n.get('hitCount', 0)*100.0
    
    total = sum(self_t.values()) or 1.0
    cat_t = {c: 0.0 for c, _ in CATS}
    
    for nid, t in self_t.items():
        fn = (nodes.get(nid, {}).get('callFrame', {}).get('functionName') or '').lower()
        for c, pred in CATS:
            if pred(fn): cat_t[c] += t; break
    
    return np.array([cat_t[c]/total for c, _ in CATS])

# ── Main ──
print("="*80); print("D14: PILOT CPU PROFILE COLLECTION"); print("="*80)
count = asyncio.get_event_loop().run_until_complete(collect_pilot())
print(f"\nCollected {count} traces. Starting analysis...")

# Load & Analyze
X, y, groups = [], [], []
for f in sorted(TR.glob("*.json")):
    d = json.loads(f.read_text())
    v = extract_feats(d.get('profile', {}))
    if v is None or np.sum(v) < 0.1: continue # Skip empty
    X.append(v)
    y.append(0 if d['label']=='benign' else 1)
    groups.append(d['label']) # Use label as group for simplicity in pilot

if len(X) < 10:
    print("ERROR: Not enough valid traces collected.")
    sys.exit(1)

X = np.array(X)
y = np.array(y)
groups = np.array(groups)

# Filter to Adversarial for Multiclass
adv_mask = np.array([g != 'benign' for g in groups])
X_adv = X[adv_mask]
y_str = np.array([g for g in groups if g != 'benign'])
g_adv = y_str # Group by CWE class

classes = sorted(set(y_str))
y_int = np.array([classes.index(c) for c in y_str])

print(f"Adversarial traces: {len(X_adv)}, Classes: {len(classes)} ({classes})")

# Copula
def copula(X):
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        r = rankdata(X[:,j])/(len(X)+1)
        Z[:,j] = norm.ppf(np.clip(r, 1e-9, 1-1e-9))
    return Z

Z_adv = copula(X_adv)

# GroupKFold
print("\nRunning GroupKFold (by CWE class)...")
gkf = GroupKFold(n_splits=min(5, len(set(g_adv))))
f1s = []

for tr, te in gkf.split(Z_adv, y_int, g_adv):
    if len(np.unique(y_int[tr])) < 2: continue
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(Z_adv[tr], y_int[tr])
    pred = clf.predict(Z_adv[te])
    f1 = f1_score(y_int[te], pred, average='macro')
    f1s.append(f1)
    print(f"  Fold F1: {f1:.4f}")

if f1s:
    avg_f1 = np.mean(f1s)
    print(f"\n✅ PILOT RESULT: Macro-F1 = {avg_f1:.4f}")
    if avg_f1 > 0.6:
        print("🚀 SUCCESS! CPU Profiles provide SEMANTIC SIGNAL for CWE classification.")
        print("   We can now write the paper with this strong result.")
    else:
        print("⚠️ Signal is weak. Might need more diverse payloads or longer budget.")
else:
    print("❌ Could not compute metrics (too few classes in folds).")

