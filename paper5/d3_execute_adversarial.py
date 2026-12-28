#!/usr/bin/env python3
"""Paper 5 D3: Execute adversarial payloads in headless Chrome, capture CDP traces.
Fixed: all payloads are bounded (no infinite loops), evaluate() has timeout."""
import asyncio, json, pathlib, time, hashlib
from datetime import datetime, timezone
try:
    from pyppeteer import launch
except ImportError:
    raise RuntimeError("pip install pyppeteer")

ADVERSARIAL_DIR = pathlib.Path("paper5/adversarial")
OUTPUT_DIR = pathlib.Path("data/raw_v8_adversarial")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Bounded versions of adversarial payloads (no infinite loops)
BOUNDED_PAYLOADS = {
    'eval_chain_depth_3': 'eval("eval(\\"eval(\\\\\\"1+1\\\\\\")\\")")',
    'eval_chain_depth_5': 'eval("eval(\\"eval(\\\\\\"eval(\\\\\\\\\\\\\\"1+1\\\\\\\\\\\\\\")\\\\\\")\\")")',
    'string_split_obfuscation': 'var a="ev";var b="al";var c=a+b;window[c]("1+1")',
    'hex_encoding': 'var f=String.fromCharCode(101,118,97,108);window[f]("1+1")',  # FIXED: window[f] not f()
    'base64_exec': 'var code=atob("MSsx");eval(code)',
    'skimmer_data_exfil': 'var inputs=document.querySelectorAll("input");for(var i=0;i<inputs.length;i++){inputs[i].value}',
    'keylogger_pattern': 'var keys=[];document.addEventListener("keypress",function(e){keys.push(e.key)});keys.length',
    'crypto_miner': 'var s=0;for(var i=0;i<1e6;i++){s+=Math.sqrt(i)};s',
    'dom_manipulation_burst': 'for(var i=0;i<100;i++){var d=document.createElement("div");d.id="x"+i;document.body.appendChild(d)};document.body.childElementCount',
    'timing_mimicry': '(async function(){function d(ms){return new Promise(function(r){setTimeout(r,ms)})};await d(100);await d(100);return "ok"})()',  # FIXED: IIFE wrapper
}

async def execute_payload(trace_json_path, duration_s=5):
    with open(trace_json_path) as f:
        manifest = json.load(f)
    
    preset = manifest["preset"]
    trace_id = manifest["trace_id"]
    
    # Use bounded version
    payload = BOUNDED_PAYLOADS.get(preset, manifest["payload"])
    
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
    
    await page.goto('about:blank', {'waitUntil': 'networkidle0', 'timeout': 10000})
    
    # Execute with timeout (5s max per payload)
    try:
        await asyncio.wait_for(page.evaluate(payload), timeout=5.0)
    except asyncio.TimeoutError:
        print(f"  [WARN] Payload timed out for {trace_id}")
    except Exception as e:
        print(f"  [WARN] Payload failed for {trace_id}: {e}")
    
    # Capture for duration_s
    await asyncio.sleep(duration_s)
    
    # Force GC
    try:
        await page.evaluate('if(typeof gc!=="undefined") gc()')
    except:
        pass
    
    # Stop tracing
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
    
    # Filter V8/GC events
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
    
    out_path = OUTPUT_DIR / f"{trace_id}.json"
    session = {
        'session_id': trace_id, 'os': 'v8_chrome', 'runtime': 'V8',
        'url': f"adversarial://{preset}",
        'duration_s': duration_s,
        'manifest': manifest,
        'event_count': len(filtered), 'total_trace_events': len(trace_events),
        'events': filtered,
        'recorded_at': datetime.now(timezone.utc).isoformat()
    }
    with open(out_path, 'w') as f:
        json.dump(session, f, indent=2)
    
    print(f"  ✓ {trace_id}: {len(filtered)} V8/GC events → {out_path.name}")
    return session


async def main():
    print("=" * 70)
    print("PAPER 5 D3: Execute Adversarial Payloads + Capture CDP Traces")
    print("=" * 70)
    
    adversarial_files = sorted(ADVERSARIAL_DIR.glob("adversarial_*.json"))
    print(f"\nFound {len(adversarial_files)} adversarial traces to execute...")
    
    sessions = []
    for i, f in enumerate(adversarial_files):
        print(f"\n[{i+1}/{len(adversarial_files)}] Executing {f.stem}...")
        try:
            session = await execute_payload(f, duration_s=5)
            sessions.append(session)
        except Exception as e:
            print(f"  ✗ Failed: {e}")
    
    print(f"\n{'=' * 70}")
    print(f"SUMMARY: {len(sessions)}/{len(adversarial_files)} adversarial traces captured")
    total_events = sum(s['event_count'] for s in sessions)
    print(f"Total V8/GC events: {total_events}")
    print(f"Events per trace (avg): {total_events / max(1, len(sessions)):.1f}")
    print(f"✓ Output directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    asyncio.run(main())
