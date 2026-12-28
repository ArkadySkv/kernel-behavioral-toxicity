#!/usr/bin/env python3
"""Paper 5 D3b: context ablation.
mode control : 10 benign traces on about:blank (no payload)
mode matched : re-run ALL adversarial manifests with payload injected INTO a real page
mode all     : both
Usage: python paper5/d3b_matched_context.py all
"""
import asyncio, json, pathlib, sys, time, hashlib
from datetime import datetime, timezone
from pyppeteer import launch

BENIGN_URLS = ["https://www.google.com", "https://www.wikipedia.org",
               "https://www.github.com", "https://www.stackoverflow.com",
               "https://www.reddit.com"]

BASIC_BOUNDED = {
    'eval_chain_depth_3': 'eval("eval(\\"eval(\\\\\\"1+1\\\\\\")\\")")',
    'eval_chain_depth_5': 'eval("eval(\\"eval(\\\\\\"eval(\\\\\\\\\\\\\\"1+1\\\\\\\\\\\\\\")\\\\\\")\\")")',
    'string_split_obfuscation': 'var a="ev";var b="al";var c=a+b;window[c]("1+1")',
    'hex_encoding': 'var f=String.fromCharCode(101,118,97,108);window[f]("1+1")',
    'base64_exec': 'var code=atob("MSsx");eval(code)',
    'skimmer_data_exfil': 'var inputs=document.querySelectorAll("input");for(var i=0;i<inputs.length;i++){inputs[i].value}',
    'keylogger_pattern': 'var keys=[];document.addEventListener("keypress",function(e){keys.push(e.key)});keys.length',
    'crypto_miner': 'var s=0;for(var i=0;i<1e6;i++){s+=Math.sqrt(i)};s',
    'dom_manipulation_burst': 'for(var i=0;i<100;i++){var d=document.createElement("div");d.id="x"+i;document.body.appendChild(d)};document.body.childElementCount',
    'timing_mimicry': '(async function(){function d(ms){return new Promise(function(r){setTimeout(r,ms)})};await d(100);await d(100);return "ok"})()',
}
ADV_BOUNDED = {
    'cookie_theft_fetch': 'try{document.cookie}catch(e){"denied"}',
    'session_storage_exfil': 'try{JSON.stringify({s:sessionStorage,l:localStorage})}catch(e){"denied"}',
    'iframe_injection': 'var f=document.createElement("iframe");f.style.display="none";document.body.appendChild(f)',
    'script_tag_injection': 'var s=document.createElement("script");document.head.appendChild(s)',
    'event_listener_spy': 'var keys=[];document.addEventListener("input",function(e){keys.push(e.target.value)});keys.length',
    'beacon_polling': 'var c=0;setInterval(function(){c++},1000);c',
    'websocket_c2': 'try{var ws=new WebSocket("wss://echo.websocket.org");ws.onopen=function(){ws.close()}}catch(e){}',
    'form_autofill_steal': 'document.addEventListener("submit",function(e){e.preventDefault()});0',
    'password_field_monitor': 'var p=document.querySelector("input[type=password]");if(p){p.addEventListener("input",function(){})};0',
    'human_like_browsing': '(async function(){function d(ms){return new Promise(function(r){setTimeout(r,ms)})};await d(200);await d(300);return "ok"})()',
    'fingerprint_spoof': 'Object.defineProperty(navigator,"plugins",{get:function(){return[1,2,3]}});1',
    'webdriver_hide': 'Object.defineProperty(navigator,"webdriver",{get:function(){return false}})',
}
KEEP = {'V8.GCScavenger', 'V8.GCMarkSweepCompact', 'V8.GCIncrementalMarking',
        'BlinkGC.Collection', 'FunctionCall', 'EventDispatch', 'TimerFire',
        'EvaluateScript', 'CompileScript', 'RequestAnimationFrame',
        'FireAnimationFrame', 'Layout', 'Paint'}

async def trace(url, payload=None, duration=6):
    browser = await launch(headless=True, args=['--no-sandbox', '--disable-dev-shm-usage',
                                                '--disable-gpu', '--disable-extensions',
                                                '--js-flags=--expose-gc'])
    page = await browser.newPage()
    client = await page.target.createCDPSession()
    await client.send('Performance.enable')
    await client.send('Tracing.start', {'categories': 'v8,devtools.timeline,blink,disabled-by-default-devtools.timeline',
                                        'transferMode': 'ReturnAsStream'})
    try:
        await page.goto(url, {'waitUntil': 'networkidle2', 'timeout': 20000})
    except Exception as e:
        print(f'    [warn nav] {e}')
    if payload:
        try:
            await asyncio.wait_for(page.evaluate(payload), timeout=5.0)
        except Exception as e:
            print(f'    [warn payload] {str(e)[:80]}')
    await asyncio.sleep(duration)
    try:
        await page.evaluate('if(typeof gc!=="undefined") gc()')
    except Exception:
        pass
    done = asyncio.get_event_loop().create_future(); h = [None]
    def on_done(p):
        h[0] = p.get('stream')
        if not done.done(): done.set_result(True)
    client.on('Tracing.tracingComplete', on_done)
    await client.send('Tracing.end')
    try:
        await asyncio.wait_for(done, timeout=10.0)
    except asyncio.TimeoutError:
        h[0] = None
    raw = []
    if h[0]:
        data, eof = '', False
        while not eof:
            try:
                r = await client.send('IO.read', {'handle': h[0]})
                data += r.get('data', ''); eof = r.get('eof', False)
            except Exception:
                break
        await client.send('IO.close', {'handle': h[0]})
        try:
            raw = json.loads(data).get('traceEvents', [])
        except Exception:
            raw = []
    await browser.close()
    ev = [e for e in raw if e.get('name', '') in KEEP or 'v8' in e.get('cat', '').lower()]
    if ev:
        t0 = min(e['ts'] for e in ev)
        for e in ev:
            e['tau'] = (e['ts'] - t0) / 1000.0
    return ev, len(raw)

def save(outdir, sid, url, ev, nraw, extra):
    outdir.mkdir(parents=True, exist_ok=True)
    s = {'session_id': sid, 'os': 'v8_chrome', 'runtime': 'V8', 'url': url,
         'event_count': len(ev), 'total_trace_events': nraw, 'events': ev,
         'recorded_at': datetime.now(timezone.utc).isoformat(), **extra}
    (outdir / f'{sid}.json').write_text(json.dumps(s))
    print(f'  OK {sid}: {len(ev)} events')

async def control():
    out = pathlib.Path('data/raw_v8_aboutblank')
    for i in range(10):
        ev, n = await trace('about:blank', None, duration=5)
        save(out, f'v8_blank_{i}', 'about:blank', ev, n,
             {'label': 0, 'context': 'about_blank', 'manifest': {'category': 'benign_blank'}})

async def matched():
    out = pathlib.Path('data/raw_v8_adv_realpage')
    jobs = []
    for d, skip in [('paper5/adversarial', 'manifest.json'),
                    ('paper5/advanced_adversarial', 'advanced_manifest.json'),
                    ('paper5/cve_patterns', 'cve_manifest.json')]:
        for f in sorted(pathlib.Path(d).glob('*.json')):
            if f.name == skip: continue
            jobs.append(json.loads(f.read_text()))
    print(f'matched: {len(jobs)} adversarial manifests on real pages')
    for i, m in enumerate(jobs):
        preset = m['preset']
        payload = BASIC_BOUNDED.get(preset) or ADV_BOUNDED.get(preset) or ('try{' + m['payload'] + '}catch(e){}')
        url = BENIGN_URLS[i % len(BENIGN_URLS)]
        ev, n = await trace(url, payload, duration=6)
        save(out, m['trace_id'] + '_real', url, ev, n,
             {'label': 1, 'context': 'real_page', 'manifest': m})

async def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('control', 'all'): await control()
    if mode in ('matched', 'all'): await matched()
    print('DONE', mode)

if __name__ == '__main__':
    asyncio.run(main())
