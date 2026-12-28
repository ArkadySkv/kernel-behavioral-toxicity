#!/usr/bin/env python3
"""Paper 5 D3: Execute advanced adversarial payloads (session hijack, DOM injection, C2, etc.)."""
import asyncio, json, pathlib, time, hashlib
from datetime import datetime, timezone
try:
    from pyppeteer import launch
except ImportError:
    raise RuntimeError("pip install pyppeteer")

ADVANCED_DIR = pathlib.Path("paper5/advanced_adversarial")
OUTPUT_DIR = pathlib.Path("data/raw_v8_advanced")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Bounded/safe versions of advanced payloads
BOUNDED_ADVANCED = {
    'cookie_theft_fetch': 'try{document.cookie}catch(e){"denied"}',
    'session_storage_exfil': 'try{JSON.stringify({s:sessionStorage,l:localStorage})}catch(e){"denied"}',
    'iframe_injection': 'var f=document.createElement("iframe");f.style.display="none";document.body.appendChild(f)',
    'script_tag_injection': 'var s=document.createElement("script");document.head.appendChild(s)',
    'event_listener_spy': 'var keys=[];document.addEventListener("input",function(e){keys.push(e.target.value)});keys.length',
    'beacon_polling': 'var c=0;setInterval(function(){c++},1000);setTimeout(function(){},2000);c',
    'websocket_c2': 'try{var ws=new WebSocket("wss://echo.websocket.org");ws.onopen=function(){ws.close()}}catch(e){}',
    'form_autofill_steal': 'document.addEventListener("submit",function(e){e.preventDefault()});0',
    'password_field_monitor': 'var p=document.querySelector("input[type=password]");if(p){p.addEventListener("input",function(){})};0',
    'human_like_browsing': '(async function(){function d(ms){return new Promise(function(r){setTimeout(r,ms)})};await d(200);await d(300);return "ok"})()',
    'fingerprint_spoof': 'Object.defineProperty(navigator,"plugins",{get:function(){return[1,2,3]}});Object.defineProperty(navigator,"languages",{get:function(){return["en-US"]}})',
    'webdriver_hide': 'Object.defineProperty(navigator,"webdriver",{get:function(){return false}})',
}

async def execute_payload(trace_json_path, duration_s=5):
    with open(trace_json_path) as f:
        manifest = json.load(f)
    
    preset = manifest["preset"]
    trace_id = manifest["trace_id"]
    payload = BOUNDED_ADVANCED.get(preset, manifest["payload"])
    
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
    
    try:
        await asyncio.wait_for(page.evaluate(payload), timeout=5.0)
    except asyncio.TimeoutError:
        print(f"  [WARN] Payload timed out for {trace_id}")
    except Exception as e:
        print(f"  [WARN] Payload failed for {trace_id}: {e}")
    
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
    
    out_path = OUTPUT_DIR / f"{trace_id}.json"
    session = {
        'session_id': trace_id, 'os': 'v8_chrome', 'runtime': 'V8',
        'url': f"advanced://{preset}",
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
    print("PAPER 5 D3: Execute Advanced Adversarial Payloads")
    print("=" * 70)
    
    advanced_files = sorted(f for f in ADVANCED_DIR.glob("advanced_*.json")
                        if f.name != "advanced_manifest.json")
    print(f"\nFound {len(advanced_files)} advanced traces to execute...")
    
    sessions = []
    for i, f in enumerate(advanced_files):
        print(f"\n[{i+1}/{len(advanced_files)}] Executing {f.stem}...")
        try:
            session = await execute_payload(f, duration_s=5)
            sessions.append(session)
        except Exception as e:
            print(f"  ✗ Failed: {e}")
    
    print(f"\n{'=' * 70}")
    print(f"SUMMARY: {len(sessions)}/{len(advanced_files)} advanced traces captured")
    total_events = sum(s['event_count'] for s in sessions)
    print(f"Total V8/GC events: {total_events}")
    print(f"Events per trace (avg): {total_events / max(1, len(sessions)):.1f}")
    print(f"✓ Output directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    asyncio.run(main())
