#!/usr/bin/env python3
"""Paper 5 D4: SpiderMonkey full pipeline (gecko-format aware) + V8->SM transfer."""
import json, pathlib, sys, hashlib, numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

SRC = pathlib.Path('data/raw_sm_profiles')
DST_B = pathlib.Path('data/raw_spidermonkey'); DST_B.mkdir(parents=True, exist_ok=True)
DST_A = pathlib.Path('data/raw_spidermonkey_adv'); DST_A.mkdir(parents=True, exist_ok=True)

NAME_MAP = [('GCMajor','GCMajor'),('GCMinor','GCMinor'),('GCSlice','GCSlice'),
            ('CycleCollect','CycleCollection'),('DOMEvent','EventDispatch'),
            ('TimerFire','TimerFire'),('setTimeout','TimerFire'),
            ('Interpreter','FunctionCall'),('Baseline','FunctionCall'),
            ('Ion','FunctionCall'),('Wasm','FunctionCall'),
            ('Reflow','Layout'),('Styles','Layout'),('Paint','Paint')]
CALL = {'FunctionCall','EventDispatch','TimerFire','EvaluateScript','CompileScript','RequestAnimationFrame'}

def thread_events(th, P):
    st = th.get('stringTable') or P.get('meta',{}).get('stringTable') or P.get('stringArray') or []
    ev = []
    mk = th.get('markers')
    if isinstance(mk, dict) and 'schema' in mk and 'data' in mk:
        sch = mk['schema']
        iN, iT, iE = sch.get('name'), sch.get('startTime', sch.get('time')), sch.get('endTime')
        for row in mk['data']:
            if iN is None or iT is None or iT >= len(row): continue
            nm = row[iN]; nm = st[nm] if isinstance(nm,int) and nm < len(st) else str(nm)
            ts = row[iT]
            if ts is None: continue
            te = row[iE] if (iE is not None and iE < len(row)) else None
            ev.append((float(ts), float(te-ts) if te else 0.0, nm, 'marker'))
    elif isinstance(mk, list):
        for m in mk:
            ts = m.get('startTime', m.get('time'))
            if ts is None: continue
            te = m.get('endTime')
            ev.append((float(ts), float(te-ts) if te else 0.0, m.get('name',''), 'marker'))
    n_marker = len(ev)
    sm = th.get('samples')
    if isinstance(sm, dict) and 'schema' in sm and 'data' in sm:
        iT = sm['schema'].get('time')
        if iT is not None:
            for row in sm['data']:
                if iT < len(row) and row[iT] is not None:
                    ev.append((float(row[iT]), 0.0, 'Sample', 'sample'))
    return ev, n_marker

def stats(a):
    a = np.asarray(a, float)
    if len(a) < 2: return [0.0]*8
    m = float(a.mean()); sd = float(a.std())+1e-9
    q = np.percentile(a,[10,50,75,90]); r = rankdata(a)/len(a)
    ac = float(np.corrcoef(a[:-1],a[1:])[0,1]) if len(a)>2 else 0.0
    return [sd/(abs(m)+1e-9), float((((a-m)/sd)**3).mean()), float((((a-m)/sd)**4).mean()),
            ac, float(-(r*np.log2(r+1e-9)).sum()), float(q[3]/(q[1]+1e-9)),
            float(q[2]/(q[1]+1e-9)), float(q[1]/(q[0]+1e-9))]

def feats(events):
    ev = sorted(events, key=lambda e: e[0])
    ts = np.array([e[0] for e in ev], float)
    gc = [e for e in ev if 'GC' in e[2]]
    call = [e for e in ev if e[2] in CALL]
    ct = sorted(e[0] for e in call); gt = sorted(e[0] for e in gc)
    cens = 0.0
    if len(ct) >= 2:
        cens = sum(1 for i in range(len(ct)-1) if any(ct[i]<g<=ct[i+1] for g in gt))/(len(ct)-1)
    iv = np.diff(ts); iv = iv[iv>0]
    li = np.log1p(iv) if len(iv) else np.array([0.0])
    med = float(np.median(li)); mad = 1.4826*float(np.median(np.abs(li-med)))
    ci = li[np.abs(li-med)<=3*mad] if len(li) else li
    k = stats(ci)
    c2 = np.diff(np.array(ct,float)) if len(ct)>1 else np.array([0.0])
    c2 = c2[c2>0] if len(c2) else np.array([0.0])
    kc = stats(c2)
    tail = [cens, len(gc)/(len(ev)+1e-9), float(len(ev)), float(len(gc)), float(len(call)),
            float(ts.mean()), float(ts.std()), float(np.median(iv)) if len(iv) else 0.0,
            float(np.percentile(iv,95)) if len(iv) else 0.0,
            float(sum(1 for e in ev if e[2]=='EvaluateScript')),
            float(sum(1 for e in ev if e[2]=='CompileScript')),
            float(len(ev)/35.0), 35.0, 0.0]
    v = [float(x) for x in (k+kc+tail)]
    return np.nan_to_num(np.array((v+[0.0]*30)[:30]))

def convert(path):
    P = json.loads(path.read_text())
    allev, n_marker = [], 0
    for th in P.get('threads', []):
        ev, nm = thread_events(th, P)
        allev += ev; n_marker += nm
    if not allev: return None, 0, 0
    mapped = []
    for ts, dur, name, kind in allev:
        our = next((o for sub,o in NAME_MAP if sub in name), None)
        if our is None and kind == 'sample': our = 'FunctionCall'   # sampling-tick fallback
        if our is None: continue
        mapped.append((ts*1000.0, dur*1000.0, our))   # ms -> us to match V8 ts units
    if len(mapped) < 10: return None, n_marker, len(allev)
    mapped.sort(key=lambda e: e[0]); t0 = mapped[0][0]
    events = [{'ts': int(ts-t0), 'dur': int(dur), 'cat': 'sm', 'name': nm,
               'tau': (ts-t0)/1000.0} for ts,dur,nm in mapped]
    adv = path.name.startswith('sm_adv_')
    sid = f"sm_{path.stem}_{hashlib.sha256(path.name.encode()).hexdigest()[:6]}"
    sess = {'session_id': sid, 'runtime': 'SpiderMonkey', 'url': path.stem,
            'duration_s': 35, 'event_count': len(events), 'events': events}
    (DST_A if adv else DST_B).joinpath(f'{sid}.json').write_text(json.dumps(sess))
    return sess, n_marker, len(allev)

print('='*70); print('PAPER 5 D4: SpiderMonkey full pipeline'); print('='*70)
profiles = sorted(SRC.glob('sm_*.json'))
print(f'profiles found: {len(profiles)}')
sessions, tot_marker, tot_raw = [], 0, 0
for p in profiles:
    s, nm, nr = convert(p)
    tot_marker += nm; tot_raw += nr
    if s: sessions.append(s)
print(f'markers total={tot_marker}, raw events total={tot_raw}, converted sessions={len(sessions)}')
if not sessions:
    print('\nNO SM sessions converted. Diagnostics: markers empty => profiler captured only samples or nothing.')
    print('Remediation: re-collect with markers enabled, e.g.')
    print('  MOZ_PROFILER_STARTUP_FEATURES=js,stackwalk,cpu,markers  (add "markers")')
    print('  and ensure clean shutdown (timeout -s INT, not TERM) so MOZ_PROFILER_SHUTDOWN flushes.')
    sys.exit(0)

X = np.array([feats([(e['ts'],e['dur'],e['name']) for e in s['events']]) for s in sessions])
y = np.array([1 if s['session_id'].startswith('sm_sm_adv') or '_adv_' in s['session_id'] else 0 for s in sessions])
# label by source dir membership
adv_ids = {f.stem for f in DST_A.glob('*.json')}
y = np.array([1 if s['session_id'] in adv_ids else 0 for s in sessions])
print(f'SM sessions: benign={int((y==0).sum())}, adv={int((y==1).sum())}')

D = json.loads(pathlib.Path('paper5/d3_features.json').read_text())
Xv = np.array(D['features']); yv = np.array(D['labels']); ctx = np.array(D['contexts'])
tr = np.where((ctx=='benign_site')|(ctx=='adv_site'))[0]
Xt, yt = Xv[tr], yv[tr]
Zt = np.zeros_like(Xt); ecdf=[]
for j in range(Xt.shape[1]):
    r = rankdata(Xt[:,j])/(len(Xt)+1); Zt[:,j] = norm.ppf(np.clip(r,1e-9,1-1e-9)); ecdf.append(np.sort(Xt[:,j]))
Zs = np.zeros_like(X)
for j in range(X.shape[1]):
    u = np.searchsorted(ecdf[j], X[:,j], side='right')/(len(ecdf[j])+1)
    Zs[:,j] = norm.ppf(np.clip(u,1e-9,1-1e-9))
clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42).fit(Zt, yt)
sc = clf.predict_proba(Zs)[:,1]
auc = roc_auc_score(y, sc) if len(set(y))>1 else float('nan')
tau = np.quantile(clf.predict_proba(Zt)[:,1][yt==0], 0.95)
fpr = float(np.mean(sc[y==0]>=tau)) if (y==0).any() else float('nan')
tpr = float(np.mean(sc[y==1]>=tau)) if (y==1).any() else float('nan')
print('\n'+'='*70); print('V8 -> SpiderMonkey transfer'); print('='*70)
print(f'AUC={auc:.4f}  FPR@tau={fpr:.4f}  TPR@tau={tpr:.4f}  tau={tau:.4f}')
pathlib.Path('paper5/d4_transfer.json').write_text(json.dumps(
    {'transfer_auc':float(auc),'fpr':fpr,'tpr':tpr,'tau':float(tau),
     'n_sm':len(sessions),'markers_total':tot_marker}, indent=2))
print('saved paper5/d4_transfer.json')
