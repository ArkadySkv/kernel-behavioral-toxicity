#!/usr/bin/env python3
"""Paper 5 D6: SM matched-context collection via built-in Marionette (no selenium/geckodriver)."""
import os, json, time, socket, subprocess, tempfile, shutil, pathlib, sys

PROF = pathlib.Path('data/raw_sm2_profiles'); PROF.mkdir(parents=True, exist_ok=True)
DUR = int(os.environ.get('DUR', '35'))
SITES = ["https://www.wikipedia.org","https://www.github.com","https://www.stackoverflow.com",
         "https://www.reddit.com","https://www.nytimes.com","https://www.bbc.com"]
PAYLOADS = [
 'eval("1+1")','new Function("return 1+1")()','setTimeout("1+1",0)',
 'var s=document.createElement("script");s.textContent="1+1";document.body.appendChild(s)',
 'document.body.innerHTML+="<img onerror=\'1+1\'>"','var a=[];for(var i=0;i<1e5;i++)a.push({x:i})',
 'var s="";for(var i=0;i<1e6;i++)s+="x"','try{/(a+)+$/.test("aaaaaaaaaaaaaaaaaaaa!")}catch(e){}',
 'Object.prototype.polluted=1;delete Object.prototype.polluted',
 'var c=0;setInterval(function(){c++},1000)',
]

class Marionette:
    def __init__(self, port=2828):
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=30)
        self.f = self.sock.makefile('rb'); self.mid = 0
        self._read()  # hello
    def _read(self):
        buf = b''
        while True:
            c = self.f.read(1)
            if not c: raise ConnectionError('marionette closed')
            if c == b':': break
            buf += c
        return json.loads(self.f.read(int(buf)))
    def cmd(self, name, params=None):
        self.mid += 1
        data = json.dumps([0, self.mid, name, params or {}]).encode()
        self.sock.sendall(str(len(data)).encode() + b':' + data)
        while True:
            r = self._read()
            if r[0] == 1 and r[1] == self.mid:
                if r[2]: raise RuntimeError(str(r[2])[:80])
                return r[3]
    def close(self):
        try: self.sock.close()
        except Exception: pass

def run_one(name, url, payload):
    out = PROF / f'{name}.json'
    if out.exists(): return
    profdir = tempfile.mkdtemp(prefix='ffprof_')
    env = dict(os.environ)
    env.update(MOZ_PROFILER_STARTUP='1',
               MOZ_PROFILER_STARTUP_FEATURES='js,stackwalk,cpu,markers',
               MOZ_PROFILER_STARTUP_ENTRIES='10000000',
               MOZ_PROFILER_SHUTDOWN=str(out.resolve()))
    proc = subprocess.Popen(['firefox','--headless','--marionette','--new-instance',
                             '--profile', profdir, 'about:blank'],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    m = None
    for _ in range(60):
        try: m = Marionette(); break
        except OSError: time.sleep(1)
    if m is None:
        proc.kill(); shutil.rmtree(profdir, ignore_errors=True); print('  FAIL connect', name); return
    try:
        m.cmd('WebDriver:NewSession', {})
        m.cmd('WebDriver:SetTimeouts', {'script': 5000})
        m.cmd('WebDriver:Navigate', {'url': url})
        if payload:
            try: m.cmd('WebDriver:ExecuteScript', {'script': 'try{'+payload+'}catch(e){}', 'args': []})
            except Exception as e: print('  [warn]', name, str(e)[:60])
        time.sleep(DUR)
        try: m.cmd('WebDriver:Quit', {})
        except Exception: pass
    finally:
        m.close()
        try: proc.wait(timeout=15)
        except Exception: proc.kill()
        shutil.rmtree(profdir, ignore_errors=True)
    print('  OK', name, out.stat().st_size if out.exists() else 0)

def main():
    jobs = []
    for i in range(30): jobs.append((f'benign_site_{i}', SITES[i%len(SITES)], None))
    for i in range(10): jobs.append((f'benign_blank_{i}', 'about:blank', None))
    for i in range(30): jobs.append((f'adv_site_{i}', SITES[i%len(SITES)], PAYLOADS[i%len(PAYLOADS)]))
    for i in range(10): jobs.append((f'adv_blank_{i}', 'about:blank', PAYLOADS[i%len(PAYLOADS)]))
    print(f'collecting {len(jobs)} SM2 sessions, DUR={DUR}s ...')
    for name, url, payload in jobs:
        run_one(name, url, payload)
    print('DONE collect')

if __name__ == '__main__':
    main()
