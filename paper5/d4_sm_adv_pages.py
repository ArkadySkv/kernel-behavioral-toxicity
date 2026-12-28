#!/usr/bin/env python3
"""Build local HTML pages with inline payloads for SpiderMonkey profiling (file://)."""
import json, pathlib
SRC = [('paper5/adversarial', 'manifest.json'),
       ('paper5/advanced_adversarial', 'advanced_manifest.json'),
       ('paper5/cve_patterns', 'cve_manifest.json')]
OUT = pathlib.Path('data/sm_adv_pages'); OUT.mkdir(parents=True, exist_ok=True)
BOUNDED = {'crypto_miner': 'var s=0;for(var i=0;i<1e6;i++){s+=Math.sqrt(i)};s',
           'timing_mimicry': '(function(){function d(ms){return new Promise(function(r){setTimeout(r,ms)})};d(100);d(100);return 1})()',
           'human_like_browsing': '(function(){return 1})()',
           'beacon_polling': 'var c=0;setInterval(function(){c++},1000);c'}
k = 0
for d, skip in SRC:
    for f in sorted(pathlib.Path(d).glob('*.json')):
        if f.name == skip: continue
        m = json.loads(f.read_text())
        payload = BOUNDED.get(m['preset'], m['payload'])
        html = f"<html><head><title>adv{k}</title></head><body><p>page {k}</p>" \
               f"<script>try{{{payload}}}catch(e){{}}</script></body></html>"
        (OUT / f'page_{k:03d}.html').write_text(html)
        k += 1
print(f'wrote {k} adversarial pages to {OUT}')
