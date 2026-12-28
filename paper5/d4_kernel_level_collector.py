#!/usr/bin/env python3
"""
Paper 5 D4: Kernel-level observability for SpiderMonkey
Используем perf + strace вместо Firefox Profiler
"""
import json
import pathlib
import subprocess
import tempfile
import shutil
import os
import time
import signal
import re
from collections import defaultdict

OUTPUT_DIR = pathlib.Path("data/kernel_level_traces")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def collect_perf_strace(url: str, payload: str = None, duration_s: int = 15, output_name: str = "trace"):
    """
    Collect kernel-level metrics using perf + strace
    """
    output_path = OUTPUT_DIR / f"{output_name}.json"
    profile_dir = tempfile.mkdtemp(prefix="firefox_kernel_")
    
    # Single-process mode
    user_js = pathlib.Path(profile_dir) / "user.js"
    user_js.write_text("""
user_pref("browser.tabs.remote.autostart", false);
user_pref("fission.autostart", false);
""")
    
    # Create test page
    html_path = OUTPUT_DIR / f"{output_name}.html"
    html_content = f"""<!DOCTYPE html>
<html><head><title>Test</title></head>
<body><h1>Test Page</h1>
<script>
{payload or 'console.log("benign"); var x = 1 + 1;'}
</script>
</body></html>"""
    html_path.write_text(html_content)
    
    file_url = f"file://{html_path.absolute()}"
    
    # Launch Firefox with strace
    strace_output = OUTPUT_DIR / f"{output_name}.strace"
    proc = subprocess.Popen(
        ['strace', '-f', '-e', 'trace=mmap,munmap,brk,futex,read,write', 
         '-o', str(strace_output), '-T', '-tt',
         'firefox', '--headless', '--new-instance', '--profile', profile_dir, file_url],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True
    )
    
    print(f"  Firefox PID: {proc.pid}, collecting {duration_s}s...")
    time.sleep(duration_s)
    
    # Graceful shutdown
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait()
    
    shutil.rmtree(profile_dir, ignore_errors=True)
    
    # Parse strace output
    syscalls = defaultdict(list)
    if strace_output.exists():
        with open(strace_output) as f:
            for line in f:
                # Parse: PID syscall(args) = result <duration>
                match = re.match(r'\s*(\d+)\s+(\d+:\d+:\d+\.\d+)\s+(\w+)\((.*?)\)\s+=\s+([^<]+)<([^>]+)>', line)
                if match:
                    pid, timestamp, syscall, args, result, duration = match.groups()
                    try:
                        dur_us = float(duration) * 1e6  # convert to microseconds
                        syscalls[syscall].append({
                            'timestamp': timestamp,
                            'duration_us': dur_us,
                            'result': result.strip()
                        })
                    except:
                        pass
    
    # Aggregate metrics
    metrics = {
        'total_syscalls': sum(len(v) for v in syscalls.values()),
        'mmap_count': len(syscalls.get('mmap', [])),
        'munmap_count': len(syscalls.get('munmap', [])),
        'brk_count': len(syscalls.get('brk', [])),
        'futex_count': len(syscalls.get('futex', [])),
        'read_count': len(syscalls.get('read', [])),
        'write_count': len(syscalls.get('write', [])),
    }
    
    # Duration statistics per syscall type
    for syscall_type in ['mmap', 'munmap', 'futex', 'read', 'write']:
        durations = [s['duration_us'] for s in syscalls.get(syscall_type, [])]
        if durations:
            import numpy as np
            metrics[f'{syscall_type}_mean_us'] = float(np.mean(durations))
            metrics[f'{syscall_type}_std_us'] = float(np.std(durations))
            metrics[f'{syscall_type}_max_us'] = float(np.max(durations))
            metrics[f'{syscall_type}_p95_us'] = float(np.percentile(durations, 95))
    
    # Save results
    result = {
        'output_name': output_name,
        'url': url,
        'payload': payload,
        'duration_s': duration_s,
        'metrics': metrics,
        'syscall_counts': {k: len(v) for k, v in syscalls.items()}
    }
    
    output_path.write_text(json.dumps(result, indent=2))
    print(f"  ✓ Saved: {output_path}")
    print(f"    Total syscalls: {metrics['total_syscalls']}")
    print(f"    mmap: {metrics['mmap_count']}, futex: {metrics['futex_count']}")
    
    return result

def main():
    print("=" * 80)
    print("Paper 5 D4: Kernel-Level Observability (strace)")
    print("=" * 80)
    print()
    
    # Test 1: Benign page
    print("[1/2] Collecting benign trace...")
    benign = collect_perf_strace(
        "file://benign",
        payload="console.log('benign'); var x = 1 + 1;",
        duration_s=10,
        output_name="kernel_benign_000"
    )
    
    print()
    
    # Test 2: Adversarial page
    print("[2/2] Collecting adversarial trace...")
    adv = collect_perf_strace(
        "file://adversarial",
        payload="""
        for (let i = 0; i < 100; i++) {
            eval("eval('1+1')");
        }
        let arr = [];
        for (let i = 0; i < 10000; i++) {
            arr.push({data: new Array(1000).fill(i)});
        }
        console.log('adversarial done');
        """,
        duration_s=10,
        output_name="kernel_adv_000"
    )
    
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Benign:  {benign['metrics']['total_syscalls']} syscalls")
    print(f"Adversarial: {adv['metrics']['total_syscalls']} syscalls")
    print(f"Difference: {adv['metrics']['total_syscalls'] - benign['metrics']['total_syscalls']}")
    print()
    print("If adversarial has significantly more mmap/futex calls,")
    print("kernel-level observability is working!")

if __name__ == "__main__":
    main()
