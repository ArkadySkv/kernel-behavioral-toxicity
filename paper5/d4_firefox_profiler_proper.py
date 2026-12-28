#!/usr/bin/env python3
"""
Paper 5 D4: Proper Firefox Profiler collection.
- Playwright для навигации + injection payloads
- Firefox Profiler (MOZ_PROFILER_*) для сбора GC/JS events
- Single-process mode (e10s off) для полного coverage
"""
import asyncio
import json
import pathlib
import subprocess
import tempfile
import shutil
import os
import time
import signal

OUTPUT_DIR = pathlib.Path("data/firefox_profiler_traces")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def collect_firefox_trace(url: str, payload: str = None, duration_s: int = 15, output_name: str = "trace"):
    """
    Collect Firefox Profiler trace with proper shutdown.
    
    Args:
        url: URL to navigate to
        payload: Optional JS payload to execute
        duration_s: How long to wait before shutdown
        output_name: Base name for output file
    """
    output_path = OUTPUT_DIR / f"{output_name}.json"
    profile_dir = tempfile.mkdtemp(prefix="firefox_profile_")
    
    # Disable e10s (multi-process) so content runs in parent process
    # This is CRITICAL for profiler to see JS execution
    user_js = pathlib.Path(profile_dir) / "user.js"
    user_js.write_text("""
user_pref("browser.tabs.remote.autostart", false);
user_pref("browser.tabs.remote.autostart.2", false);
user_pref("fission.autostart", false);
user_pref("dom.ipc.processCount", 1);
user_pref("network.proxy.type", 0);
""")
    
    env = os.environ.copy()
    env.update({
        'MOZ_PROFILER_STARTUP': '1',
        'MOZ_PROFILER_STARTUP_FEATURES': 'js,stackwalk,cpu,markers,jstracing',
        'MOZ_PROFILER_STARTUP_ENTRIES': '10000000',
        'MOZ_PROFILER_SHUTDOWN': str(output_path.resolve()),
    })
    
    # Launch Firefox headless
    proc = subprocess.Popen(
        ['firefox', '--headless', '--new-instance', '--profile', profile_dir, url],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True  # Create new process group for clean shutdown
    )
    
    # Wait for page load
    time.sleep(3)
    
    # Inject payload if provided (via remote debugging port or file)
    # For now, payloads are embedded in local HTML files
    
    # Wait for execution
    time.sleep(duration_s)
    
    # Graceful shutdown: SIGTERM to process group
    # This triggers profiler flush
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    
    # Wait for clean exit (with timeout)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    
    # Cleanup
    shutil.rmtree(profile_dir, ignore_errors=True)
    
    # Verify trace was created
    if output_path.exists() and output_path.stat().st_size > 1000:
        print(f"✓ Saved: {output_path} ({output_path.stat().st_size} bytes)")
        return output_path
    else:
        print(f"✗ Failed: {output_path}")
        return None

def parse_firefox_profile(profile_path: pathlib.Path):
    """Parse Firefox Profiler JSON and extract GC/JS events."""
    try:
        profile = json.loads(profile_path.read_text())
    except json.JSONDecodeError:
        print(f"✗ Invalid JSON: {profile_path}")
        return []
    
    events = []
    
    for thread in profile.get('threads', []):
        thread_name = thread.get('name', '')
        markers = thread.get('markers', {})
        
        # Schema-based markers (gecko format)
        if isinstance(markers, dict) and 'schema' in markers:
            schema = markers['schema']
            data = markers['data']
            string_table = thread.get('stringTable', [])
            
            name_idx = schema.get('name')
            start_idx = schema.get('startTime', schema.get('time'))
            end_idx = schema.get('endTime')
            
            for row in data:
                if name_idx is None or start_idx is None:
                    continue
                if start_idx >= len(row):
                    continue
                
                name = row[name_idx]
                if isinstance(name, int) and name < len(string_table):
                    name = string_table[name]
                else:
                    name = str(name)
                
                ts = row[start_idx]
                if ts is None:
                    continue
                
                dur = 0.0
                if end_idx is not None and end_idx < len(row):
                    end_ts = row[end_idx]
                    if end_ts is not None:
                        dur = end_ts - ts
                
                events.append({
                    'ts': float(ts) * 1000,  # ms -> us
                    'dur': float(dur) * 1000,
                    'name': name,
                    'thread': thread_name
                })
    
    return events

def main():
    print("=" * 80)
    print("Firefox Profiler Proper Collection")
    print("=" * 80)
    print()
    
    # Create test HTML pages with payloads
    test_pages_dir = OUTPUT_DIR / "pages"
    test_pages_dir.mkdir(parents=True, exist_ok=True)
    
    # Benign page
    benign_html = test_pages_dir / "benign.html"
    benign_html.write_text("""<!DOCTYPE html>
<html>
<head><title>Benign</title></head>
<body>
<h1>Normal Page</h1>
<script>
console.log("Benign page loaded");
var x = 1 + 1;
</script>
</body>
</html>""")
    
    # Adversarial page with eval chain
    adv_html = test_pages_dir / "adv_eval.html"
    adv_html.write_text("""<!DOCTYPE html>
<html>
<head><title>Test</title></head>
<body>
<script>
for (let i = 0; i < 100; i++) {
    eval("eval('1+1')");
}
console.log("Eval chain done");
</script>
</body>
</html>""")
    
    # Collect traces
    print("[1/3] Collecting benign trace...")
    benign_trace = collect_firefox_trace(
        f"file://{benign_html.absolute()}",
        duration_s=10,
        output_name="sm_benign_test"
    )
    
    print()
    print("[2/3] Collecting adversarial trace...")
    adv_trace = collect_firefox_trace(
        f"file://{adv_html.absolute()}",
        duration_s=10,
        output_name="sm_adv_eval_test"
    )
    
    print()
    print("[3/3] Parsing traces...")
    
    for trace_path in [benign_trace, adv_trace]:
        if not trace_path:
            continue
        
        events = parse_firefox_profile(trace_path)
        print(f"\n{trace_path.name}: {len(events)} events")
        
        # Count by type
        from collections import Counter
        event_types = Counter(e['name'] for e in events)
        print("Top event types:")
        for name, count in event_types.most_common(10):
            print(f"  {name}: {count}")

if __name__ == "__main__":
    main()
