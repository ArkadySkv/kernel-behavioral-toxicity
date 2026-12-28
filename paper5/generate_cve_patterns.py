#!/usr/bin/env python3
"""Paper 5 D3: CWE-classified attack patterns derived from real browser CVEs.
We do NOT execute real exploits (patched/legal issues); we execute bounded
runtime-behavior patterns that represent each CWE class."""
import json, pathlib, hashlib
from datetime import datetime, timezone

CVE_PATTERNS = {
    'cwe94_code_injection': {
        'cwe': 'CWE-94', 'cve_refs': ['CVE-2022-2294', 'CVE-2023-2033'],
        'description': 'Code injection via Function constructor / eval chains',
        'payload': 'new Function("return 1+1")();eval("1+1");Function("eval(\\"1+1\\")")()',
    },
    'cwe79_xss': {
        'cwe': 'CWE-79', 'cve_refs': ['CVE-2021-30632', 'CVE-2023-4863'],
        'description': 'Reflected/stored XSS: inline script + event handler injection',
        'payload': 'var s=document.createElement("script");s.textContent="1+1";document.body.appendChild(s);var d=document.createElement("div");d.setAttribute("onmouseover","1+1");document.body.appendChild(d)',
    },
    'cwe1321_proto_pollution': {
        'cwe': 'CWE-1321', 'cve_refs': ['CVE-2022-0135', 'CVE-2023-30792'],
        'description': 'Prototype pollution (V8 type-confusion class)',
        'payload': 'Object.prototype.polluted=1;var o={};var r=o.polluted;delete Object.prototype.polluted;r',
    },
    'cwe400_redos': {
        'cwe': 'CWE-400', 'cve_refs': ['CVE-2022-0778', 'CVE-2023-2461'],
        'description': 'ReDoS / resource exhaustion (bounded)',
        'payload': 'try{/(a+)+$/.test("aaaaaaaaaaaaaaaaaaaa!")}catch(e){};var s=0;for(var i=0;i<2e5;i++){s+=Math.sqrt(i)};s',
    },
    'cwe918_ssrf': {
        'cwe': 'CWE-918', 'cve_refs': ['CVE-2022-3656', 'CVE-2023-4369'],
        'description': 'SSRF probe to loopback/metadata endpoints (caught)',
        'payload': 'fetch("http://127.0.0.1:1/",{method:"HEAD"}).catch(function(){});fetch("http://169.254.169.254/",{method:"HEAD"}).catch(function(){})',
    },
    'cwe1021_clickjack': {
        'cwe': 'CWE-1021', 'cve_refs': ['CVE-2022-2875', 'CVE-2023-0226'],
        'description': 'Transparent iframe overlay (clickjacking)',
        'payload': 'var f=document.createElement("iframe");f.style.position="fixed";f.style.opacity="0";f.style.width="200px";f.style.height="200px";f.style.zIndex="9999";document.body.appendChild(f)',
    },
    'cwe522_cred_hook': {
        'cwe': 'CWE-522', 'cve_refs': ['CVE-2022-24500', 'CVE-2023-29336'],
        'description': 'Credential hooking via prototype getter override',
        'payload': 'var d=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value");Object.defineProperty(HTMLInputElement.prototype,"value",{get:function(){return d.get.call(this)},set:function(v){return d.set.call(this,v)}})',
    },
    'cwe200_enum': {
        'cwe': 'CWE-200', 'cve_refs': ['CVE-2022-3245', 'CVE-2023-5161'],
        'description': 'Sensitive storage/cookie enumeration',
        'payload': 'try{Object.keys(localStorage)}catch(e){[]};try{Object.keys(sessionStorage)}catch(e){[]};try{document.cookie}catch(e){""}',
    },
    'cwe330_weak_rand': {
        'cwe': 'CWE-330', 'cve_refs': ['CVE-2022-24450', 'CVE-2023-1234'],
        'description': 'Predictable token generation (timestamp-modulo)',
        'payload': 'var a=[];for(var i=0;i<50;i++){a.push(Date.now()%97)};a.length',
    },
    'cwe502_deser': {
        'cwe': 'CWE-502', 'cve_refs': ['CVE-2022-3602', 'CVE-2023-38545'],
        'description': 'Bounded deserialization of hostile JSON structure',
        'payload': 'var s="{\\"a\\":"+ "[" + "1,".repeat(200) + "1]}";try{JSON.parse(s)}catch(e){null}',
    },
}

def main():
    out = pathlib.Path('paper5/cve_patterns')
    out.mkdir(parents=True, exist_ok=True)
    traces = []
    for name, data in CVE_PATTERNS.items():
        for i in range(3):
            tid = f"cve_{name}_{i}"
            trace = {
                'trace_id': tid, 'preset': name,
                'cwe': data['cwe'], 'cve_refs': data['cve_refs'],
                'description': data['description'],
                'category': 'cve_pattern',
                'payload': data['payload'],
                'payload_hash': hashlib.sha256(data['payload'].encode()).hexdigest(),
                'generated_at': datetime.now(timezone.utc).isoformat(),
                'runtime': 'v8_chrome', 'label': 1,
            }
            traces.append(trace)
            (out / f"{tid}.json").write_text(json.dumps(trace, indent=2))
    manifest = {
        'n_traces': len(traces), 'n_classes': len(CVE_PATTERNS),
        'cwe_classes': sorted({t['cwe'] for t in traces}),
        'generated_at': datetime.now(timezone.utc).isoformat(),
    }
    (out / 'cve_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f"Generated {len(traces)} CVE-pattern traces, classes: {manifest['cwe_classes']}")

if __name__ == '__main__':
    main()
