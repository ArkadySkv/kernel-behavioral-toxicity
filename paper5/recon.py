#!/usr/bin/env python3
"""READ-ONLY recon: provenance of Paper 5 numbers + LaTeX hygiene. Writes nothing."""
import json, re, pathlib

def find_root():
    p = pathlib.Path.cwd()
    for _ in range(6):
        if (p/'paper5'/'main.tex').exists(): return p
        p = p.parent
    raise SystemExit("run from repo root or paper5/")
ROOT = find_root()
P5 = ROOT/'paper5'
SD = ROOT/'data'/'semantic_diversity'

def hr(t): print("\n" + "="*72 + f"\n{t}\n" + "="*72)

def leaves(o, path=''):
    if isinstance(o, dict):
        for k,v in o.items(): yield from leaves(v, f"{path}.{k}")
    elif isinstance(o, list):
        if len(o) <= 12 and all(isinstance(x,(int,float)) for x in o):
            yield path, o
        else:
            for i,v in enumerate(o[:400]): yield from leaves(v, f"{path}[{i}]")
    elif isinstance(o,(int,float)) and not isinstance(o,bool):
        yield path, float(o)

# ---------- 1. inventory ----------
hr("1. RESULT JSON INVENTORY")
files = sorted(P5.glob('*.json')) + sorted(SD.glob('*.json')) + sorted((ROOT/'data').glob('*.json'))
store = {}
for f in files:
    try:
        if f.stat().st_size > 25_000_000:
            print(f"  SKIP(large) {f.relative_to(ROOT)}  {f.stat().st_size/1e6:.1f}MB"); continue
        d = json.loads(f.read_text())
        store[f] = d
        keys = list(d)[:12] if isinstance(d,dict) else f"list[{len(d)}]"
        print(f"  {f.relative_to(ROOT)}  {f.stat().st_size/1024:.0f}KB  keys={keys}")
    except Exception as e:
        print(f"  ERR {f.relative_to(ROOT)}: {e}")

# ---------- 2. where do the headline numbers live ----------
hr("2. VALUE PROVENANCE (tolerance 5e-4)")
targets = [0.005,0.926,0.921,0.993,0.985,0.830,0.811,0.511,0.875,0.468,0.407,0.877,0.939]
flat = {}
for f,d in store.items():
    for p,v in leaves(d):
        flat.setdefault(f, []).append((p,v))
for t in targets:
    hits = [(f.relative_to(ROOT),p,v) for f,items in flat.items() for p,v in items
            if isinstance(v,float) and abs(v-t) < 5e-4]
    print(f"\n  --- {t} ---")
    for h in hits[:14]: print(f"    {h[0]} :: {h[1]} = {h[2]:.6f}")
    if not hits: print("    (none)")
    if len(hits)>14: print(f"    ... +{len(hits)-14} more")

# ---------- 3. hunt the 0.005 pair ----------
hr("3. PAIRS WITH DELTA ~0.005 (candidate source of the abstract claim)")
for f,items in flat.items():
    scal = [(p,v) for p,v in items if isinstance(v,float) and 0.5 < v <= 1.0]
    found=[]
    for i in range(len(scal)):
        for j in range(i+1,len(scal)):
            d = abs(scal[i][1]-scal[j][1])
            if 0.0035 <= d <= 0.0065:
                found.append((scal[i],scal[j],d))
    if found:
        print(f"\n  {f.relative_to(ROOT)}")
        for a,b,d in found[:12]:
            print(f"    {a[0]}={a[1]:.4f}  vs  {b[0]}={b[1]:.4f}   delta={d:.4f}")

# ---------- 4. d11 / d12 full scalar dump ----------
hr("4. d11 / d12 FULL SCALARS (grouped vs random, all-30 vs clean-26)")
for name in ['d11_evaluation_results.json','d12_results.json','d10_results.json']:
    f = SD/name
    if f in store:
        print(f"\n  --- {name} ---")
        for p,v in leaves(store[f]):
            print(f"    {p} = {v}")

# ---------- 5. d4 unified: within-SM vs transfer ----------
hr("5. d4_unified_results.json FULL SCALARS")
f = P5/'d4_unified_results.json'
if f in store:
    for p,v in leaves(store[f]): print(f"    {p} = {v}")
else:
    print("  missing")
for name in ['d4_transfer.json','d4_rigor.json','d4_domain_adaptation_results.json']:
    f = P5/name
    if f in store:
        print(f"\n  --- {name} ---")
        for p,v in list(leaves(store[f]))[:60]: print(f"    {p} = {v}")

# ---------- 6. code path: how within-SM and transfer are computed ----------
hr("6. CODE PATH in d4_unified_cross_runtime.py")
src = P5/'d4_unified_cross_runtime.py'
if src.exists():
    lines = src.read_text().splitlines()
    pat = re.compile(r'sm_internal|within|scale_sm|raw_sm|spidermonkey|marionette|'
                     r'def extract|glob\(|load|copula|LogisticRegression|roc_auc|'
                     r'features|X_sm|X_v8|y_sm|y_v8', re.I)
    for i,l in enumerate(lines,1):
        if pat.search(l): print(f"  {i:4d}| {l.rstrip()}")
else:
    print("  missing")

# ---------- 7. LaTeX hygiene ----------
hr("7. main.tex AUDIT")
tex = (P5/'main.tex').read_text()
print(f"  backspace chars (\\x08): {tex.count(chr(8))}")
print(f"  bare 'egin{{' without backslash: {len(re.findall(r'(?<![\\\\a-zA-Z])egin\{', tex))}")
print(f"  'SpiderMonkey (within)' rows: {tex.count('SpiderMonkey (within)')}")
print(f"  FloatBarrier count: {tex.count('FloatBarrier')}")
print(f"  begin figure count: {tex.count(chr(92)+'begin{figure}')}")
print("\n  captions with internal 'Figure N:' prefix:")
for m in re.finditer(r'\\caption\{(Figure\s*\d+:[^}]{0,70})', tex):
    print(f"    {m.group(1)}")
print("\n  label sec:setup placement:")
i_sec = tex.find('\\section{Experimental Setup}')
i_lab = tex.find('\\label{sec:setup}')
i_fig = tex.find('\\begin{figure}', i_sec)
i_end = tex.find('\\end{figure}', i_sec)
print(f"    section@{i_sec}  figure@{i_fig}..{i_end}  label@{i_lab}  "
      f"-> {'BAD (after figure)' if i_end>0 and i_lab>i_end else 'ok'}")
print("\n  includegraphics existence:")
for m in re.finditer(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', tex):
    p = P5/m.group(1)
    print(f"    {'OK ' if p.exists() else 'MISSING'} {m.group(1)}")
print("\n  abstract '0.005' context:")
for m in re.finditer(r'.{90}0\.005.{90}', tex, re.S):
    print("    ..." + m.group(0).replace("\n"," ") + "...")

hr("DONE — read-only, nothing written")
