#!/usr/bin/env python3
"""Execute CWE attack-patterns in headless Chrome, capture CDP traces."""
import asyncio, json, pathlib, time, hashlib
from datetime import datetime, timezone
from pyppeteer import launch

CVE_DIR = pathlib.Path("paper5/cve_patterns")
OUT = pathlib.Path("data/raw_v8_cve")
OUT.mkdir(parents=True, exist_ok=True)

async def run_one(path, duration_s=5):
    manifest = json.loads(path.read_text())
    browser = await launch(headless=True, args=[
        '--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu',
        '--disable-extensions', '--js-flags=--expose-gc'])
    page = await browser.newPage()
    client = await page.target.createCDPSession()
    await client.send('Performance.enable')
    await client.send('Tracing.start', {
        'categories': 'v8,devtools.timeline,blink,disabled-by-default-devtools.timeline',
        'transferMode': 'ReturnAsStream'})
    await page.goto('about:blank', {'waitUntil': 'networkidle0', 'timeout': 10000})
    try:
        await asyncio.wait_for(page.evaluate(manifest['payload']), timeout=5.0)
    except Exception as e:
        print(f"  [WARN] {manifest['trace_id']}: {e}")
    await asyncio.sleep(duration_s)
    try:
        await page.evaluate('if(typeof gc!=="undefined") gc()')
    except Exception:
        pass
    done = asyncio.get_event_loop().create_future()
    handle = [None]
    def on_done(params):
        handle[0] = params.get('stream')
        if not done.done():
            done.set_result(True)
    client.on('Tracing.tracingComplete', on_done)
    await client.send('Tracing.end')
    try:
        await asyncio.wait_for(done, timeout=10.0)
    except asyncio.TimeoutError:
        handle[0] = None
    events = []
    if handle[0]:
        data, eof = '', False
        while not eof:
            try:
                r = await client.send('IO.read', {'handle': handle[0]})
                data += r.get('data', ''); eof = r.get('eof', False)
            except Exception:
                break
        await client.send('IO.close', {'handle': handle[0]})
        try:
            events = json.loads(data).get('traceEvents', [])
        except Exception:
            events = []
    await browser.close()
    keep = {'V8.GCScavenger', 'V8.GCMarkSweepCompact', 'V8.GCIncrementalMarking',
            'BlinkGC.Collection', 'FunctionCall', 'EventDispatch', 'TimerFire',
            'EvaluateScript', 'CompileScript', 'RequestAnimationFrame',
            'FireAnimationFrame', 'Layout', 'Paint'}
    filt = [e for e in events if e.get('name', '') in keep or 'v8' in e.get('cat', '').lower()]
    if filt:
        t0 = min(e['ts'] for e in filt)
        for e in filt:
            e['tau'] = (e['ts'] - t0) / 1000.0
    session = {
        'session_id': manifest['trace_id'], 'os': 'v8_chrome', 'runtime': 'V8',
        'url': f"cve://{manifest['cwe']}", 'duration_s': duration_s,
        'manifest': manifest, 'event_count': len(filt),
        'total_trace_events': len(events), 'events': filt,
        'recorded_at': datetime.now(timezone.utc).isoformat()}
    (OUT / f"{manifest['trace_id']}.json").write_text(json.dumps(session, indent=2))
    print(f"  OK {manifest['trace_id']}: {len(filt)} events")
    return session

async def main():
    files = sorted(f for f in CVE_DIR.glob("cve_*.json") if f.name != 'cve_manifest.json')
    print(f"Executing {len(files)} CVE-pattern traces...")
    for i, f in enumerate(files):
        print(f"[{i+1}/{len(files)}] {f.stem}")
        try:
            await run_one(f)
        except Exception as e:
            print(f"  FAIL {e}")
    print(f"Done. Output: {OUT}")

if __name__ == '__main__':
    asyncio.run(main())
