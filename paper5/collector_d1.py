#!/usr/bin/env python3
"""Paper 5 D1: Multi-runtime collector.
Real: V8/Chrome via CDP (20 benign traces, Tranco top-20, 30s each).
Synthetic: SpiderMonkey/JVM/.NET (20k sessions each, GC-calibrated profiles).
"""
import asyncio, json, time, hashlib, pathlib, sys
from datetime import datetime, timezone
import numpy as np
from scipy.stats import rankdata, norm

try:
    from pyppeteer import launch
except ImportError:
    print("ERROR: pip install pyppeteer")
    sys.exit(1)

# ── Tranco top-20 benign sites ──
BENIGN_URLS = [
    "https://www.wikipedia.org", "https://www.github.com",
    "https://www.stackoverflow.com", "https://www.reddit.com",
    "https://www.nytimes.com", "https://www.bbc.com",
    "https://www.amazon.com", "https://www.google.com",
    "https://www.youtube.com", "https://www.twitter.com",
    "https://www.facebook.com", "https://www.linkedin.com",
    "https://www.apple.com", "https://www.microsoft.com",
    "https://www.netflix.com", "https://www.spotify.com",
    "https://www.twitch.tv", "https://www.imgur.com",
    "https://www.quora.com", "https://www.medium.com",
]

# ── Runtime profiles (calibrated from literature + P4 measurements) ──
RUNTIME_PROFILES = {
    'spidermonkey_firefox': {
        'gc_mu': 0.050, 'gc_sigma': 0.021,
        'call_mu': 0.026, 'call_sigma': 0.013,
        'gc_censor': 0.042,
        'irq_h': 0.83, 'irq_b': 0.17,
        'mem_h': 0.0, 'mem_b': 4096.0,
        'gc_events': ['MinorGC', 'MajorGC', 'CycleCollection', 'JS::Run'],
    },
    'jvm': {
        'gc_mu': 0.055, 'gc_sigma': 0.023,
        'call_mu': 0.030, 'call_sigma': 0.015,
        'gc_censor': 0.048,
        'irq_h': 0.80, 'irq_b': 0.20,
        'mem_h': 0.0, 'mem_b': 4096.0,
        'gc_events': ['GCPhasePause', 'SafepointBegin', 'CompilerCompilation'],
    },
    'dotnet': {
        'gc_mu': 0.053, 'gc_sigma': 0.022,
        'call_mu': 0.029, 'call_sigma': 0.014,
        'gc_censor': 0.045,
        'irq_h': 0.82, 'irq_b': 0.18,
        'mem_h': 0.0, 'mem_b': 4096.0,
        'gc_events': ['GC/Start', 'GC/Stop', 'JIT/MethodLoad'],
    },
}

def make_manifest(runtime_id, unit="ms", epoch="isolate_birth"):
    return {
        "runtime": {"id": runtime_id, "unit": unit, "epoch": epoch},
        "actions": {"id": "event_loop_dispatch", "unit": unit, "epoch": "page_load_start"},
        "join": "offset_aligned_within_session",
        "gc_events": RUNTIME_PROFILES[runtime_id]["gc_events"] if runtime_id in RUNTIME_PROFILES else ["V8.GCScavenger"],
        "provenance_signals": ["eval_chain_depth", "wasm_compile_no_sourcemap", "csp_violation"],
    }

def manifest_sha256(m):
    return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()

def gen_synthetic_sessions(runtime, n_per_class=10000, seed=42):
    prof = RUNTIME_PROFILES[runtime]
    rng = np.random.default_rng(seed)
    n = n_per_class
    labels = np.concatenate([np.zeros(n), np.ones(n)])
    
    X = np.column_stack([
        rng.normal(prof['gc_mu'], prof['gc_sigma'], 2*n),
        rng.normal(prof['call_mu'], prof['call_sigma'], 2*n),
        rng.normal(0.15, 0.05, 2*n),
        rng.normal(0.3, 0.2, 2*n),
        rng.normal(2.5, 0.5, 2*n),
        rng.normal(0.1, 0.1, 2*n),
        rng.normal(1.2, 0.3, 2*n),
        rng.normal(1.8, 0.3, 2*n),
        rng.normal(1.3, 0.2, 2*n),
        rng.normal(2.5, 0.4, 2*n),
        rng.normal(0.25, 0.08, 2*n),
        rng.normal(0.5, 0.3, 2*n),
        rng.normal(3.0, 0.8, 2*n),
        rng.normal(0.05, 0.15, 2*n),
        rng.normal(1.5, 0.4, 2*n),
        rng.normal(2.0, 0.4, 2*n),
        rng.normal(1.4, 0.3, 2*n),
        rng.normal(2.8, 0.5, 2*n),
        np.where(labels==0,
                 rng.normal(prof['irq_h'], 0.05, 2*n),
                 rng.normal(prof['irq_b'], 0.1, 2*n)),
        np.where(labels==0,
                 rng.normal(prof['mem_h'], 100, 2*n),
                 rng.normal(prof['mem_b'], 500, 2*n)),
    ])
    X[labels==1, 2] -= 0.05
    X[labels==1, 10] += 0.08
    X[labels==1, 18] -= 0.3
    
    return X, labels

def copula_transform(X):
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        ranks = rankdata(X[:, j]) / (n + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1-1e-9))
    return Z

async def collect_chrome_trace(url, duration_s=30, out_dir="data/raw_v8"):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    browser = await launch(headless=True, args=[
        '--no-sandbox', '--disable-dev-shm-usage',
        '--disable-gpu', '--disable-extensions',
        '--js-flags=--expose-gc'
    ])
    page = await browser.newPage()
    client = await page.target.createCDPSession()
    await client.send('Performance.enable')
    await client.send('Tracing.start', {
        'categories': 'v8,devtools.timeline,blink,disabled-by-default-devtools.timeline',
        'transferMode': 'ReturnAsStream'
    })
    
    session_start = time.perf_counter_ns()
    try:
        await page.goto(url, {'waitUntil': 'networkidle2', 'timeout': 30000})
    except Exception as e:
        print(f"  [WARN] {url}: {e}")
    
    await asyncio.sleep(duration_s)
    
    try:
        await page.evaluate('if(typeof gc!=="undefined") gc()')
    except:
        pass
    
    tracing_complete = asyncio.get_event_loop().create_future()
    stream_handle = None
    
    def on_tracing_complete(params):
        nonlocal stream_handle
        stream_handle = params.get('stream')
        if not tracing_complete.done():
            tracing_complete.set_result(True)
    
    client.on('Tracing.tracingComplete', on_tracing_complete)
    await client.send('Tracing.end')
    
    try:
        await asyncio.wait_for(tracing_complete, timeout=10.0)
    except asyncio.TimeoutError:
        stream_handle = None
    
    trace_events = []
    if stream_handle:
        data = ''
        eof = False
        while not eof:
            try:
                result = await client.send('IO.read', {'handle': stream_handle})
                data += result.get('data', '')
                eof = result.get('eof', False)
            except:
                break
        await client.send('IO.close', {'handle': stream_handle})
        try:
            trace = json.loads(data)
            trace_events = trace.get('traceEvents', [])
        except:
            pass
    
    await browser.close()
    
    gc_names = {'V8.GCScavenger', 'V8.GCMarkSweepCompact', 'V8.GCIncrementalMarking',
                'V8.GCCompactor', 'BlinkGC.Collection', 'BlinkGC.Sweep',
                'FunctionCall', 'EventDispatch', 'TimerFire',
                'EvaluateScript', 'CompileScript', 'RequestAnimationFrame',
                'FireAnimationFrame', 'Layout', 'Paint'}
    
    filtered = []
    for ev in trace_events:
        name = ev.get('name', '')
        cat = ev.get('cat', '')
        if name in gc_names or 'v8' in cat.lower() or 'gc' in name.lower():
            filtered.append({
                'ts': ev.get('ts', 0), 'dur': ev.get('dur', 0),
                'cat': cat, 'name': name, 'args': ev.get('args', {}),
            })
    
    if filtered:
        t_first = min(e['ts'] for e in filtered)
        for e in filtered:
            e['tau'] = (e['ts'] - t_first) / 1000.0
    
    session_id = f"v8_{int(time.time())}_{hashlib.sha256(url.encode()).hexdigest()[:8]}"
    manifest = make_manifest('v8_chrome')
    
    session = {
        'session_id': session_id, 'os': 'v8_chrome', 'runtime': 'V8',
        'url': url, 'duration_s': duration_s,
        'manifest': manifest, 'manifest_sha256': manifest_sha256(manifest),
        'event_count': len(filtered), 'total_trace_events': len(trace_events),
        'events': filtered,
        'recorded_at': datetime.now(timezone.utc).isoformat()
    }
    
    out_path = out_dir / f"{session_id}.json"
    with open(out_path, 'w') as f:
        json.dump(session, f, indent=2)
    
    return session

def analyze_censor(session):
    events = session.get('events', [])
    if not events:
        return None
    
    gc_names = {'V8.GCScavenger', 'V8.GCMarkSweepCompact', 'V8.GCIncrementalMarking',
                'MinorGC', 'MajorGC', 'CycleCollection', 'GCPhasePause', 'SafepointBegin'}
    call_names = {'FunctionCall', 'EventDispatch', 'TimerFire',
                  'EvaluateScript', 'CompileScript', 'RequestAnimationFrame'}
    
    gc_events = [e for e in events if e.get('name', '') in gc_names]
    call_events = [e for e in events if e.get('name', '') in call_names]
    
    call_times = sorted([e['ts'] for e in call_events])
    gc_times = sorted([e['ts'] for e in gc_events])
    
    if len(call_times) < 2:
        return {'session_id': session['session_id'], 'censor': 0.0,
                'gc': len(gc_events), 'call': len(call_events), 'total': len(events)}
    
    censored = 0
    for i in range(len(call_times) - 1):
        t0, t1 = call_times[i], call_times[i+1]
        for gt in gc_times:
            if t0 < gt <= t1:
                censored += 1
                break
    
    return {
        'session_id': session['session_id'],
        'censor_fraction': censored / (len(call_times) - 1),
        'gc': len(gc_events), 'call': len(call_events), 'total': len(events),
    }

async def main():
    print("=" * 70)
    print("PAPER 5 D1: Multi-Runtime Collector")
    print("=" * 70)
    
    summary = {'chrome_real': [], 'synthetic': {}}
    
    print(f"\n[Phase 1] Collecting {len(BENIGN_URLS)} real Chrome traces (30s each)...")
    t0 = time.time()
    
    for i, url in enumerate(BENIGN_URLS):
        print(f"  [{i+1}/{len(BENIGN_URLS)}] {url}")
        try:
            session = await collect_chrome_trace(url, duration_s=30)
            analysis = analyze_censor(session)
            summary['chrome_real'].append(analysis)
            print(f"    ✓ {session['event_count']} events, censor={analysis['censor_fraction']:.4f}")
        except Exception as e:
            print(f"    ✗ {e}")
            summary['chrome_real'].append({'session_id': f'fail_{i}', 'censor_fraction': -1.0})
    
    dt_chrome = time.time() - t0
    print(f"  Chrome phase: {dt_chrome:.1f}s")
    
    print(f"\n[Phase 2] Generating synthetic sessions (20k per runtime × 3 runtimes)...")
    t0 = time.time()
    out_dir = pathlib.Path("data/raw_synthetic")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for runtime, prof in RUNTIME_PROFILES.items():
        print(f"  Generating {runtime}...")
        X, y = gen_synthetic_sessions(runtime, n_per_class=10000, seed=hash(runtime) % 2**31)
        Z = copula_transform(X)
        
        out_path = out_dir / f"{runtime}_20k.json"
        data = {
            'runtime': runtime, 'n_sessions': len(X), 'n_features': X.shape[1],
            'profile': {k: v for k, v in prof.items() if k != 'gc_events'},
            'manifest': make_manifest(runtime),
            'manifest_sha256': manifest_sha256(make_manifest(runtime)),
            'X_copula_mean': Z.mean(axis=0).tolist()[:5],
            'X_copula_std': Z.std(axis=0).tolist()[:5],
            'bot_signal_shift': {'dim_2': -0.05, 'dim_10': +0.08, 'dim_18': -0.3},
            'generated_at': datetime.now(timezone.utc).isoformat(),
        }
        with open(out_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        summary['synthetic'][runtime] = {
            'n_sessions': len(X), 'n_features': X.shape[1],
            'file': str(out_path), 'size_mb': out_path.stat().st_size / 1e6,
        }
        print(f"    ✓ {len(X)} sessions → {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)")
    
    dt_synth = time.time() - t0
    print(f"  Synthetic phase: {dt_synth:.1f}s")
    
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    
    chrome_censors = [s['censor_fraction'] for s in summary['chrome_real'] if s['censor_fraction'] >= 0]
    if chrome_censors:
        print(f"\nChrome (real, n={len(chrome_censors)}):")
        print(f"  Median censor: {np.median(chrome_censors):.4f}")
        print(f"  Mean censor:   {np.mean(chrome_censors):.4f}")
        print(f"  Max censor:    {np.max(chrome_censors):.4f}")
        print(f"  Total events:  {sum(s.get('total',0) for s in summary['chrome_real'])}")
    
    print(f"\nSynthetic:")
    for rt, info in summary['synthetic'].items():
        print(f"  {rt}: {info['n_sessions']} sessions, {info['n_features']} features, {info['size_mb']:.1f} MB")
    
    summary['timestamp'] = datetime.now(timezone.utc).isoformat()
    summary['total_time_s'] = dt_chrome + dt_synth
    
    with open('paper5/d1_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Summary saved to paper5/d1_summary.json")
    print(f"✓ Total time: {dt_chrome + dt_synth:.1f}s")

if __name__ == "__main__":
    asyncio.run(main())
