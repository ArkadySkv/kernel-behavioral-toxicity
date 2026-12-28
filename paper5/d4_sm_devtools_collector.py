#!/usr/bin/env python3
"""
Paper 5 D4: SpiderMonkey collector via DevTools Protocol
Uses CDP to control Firefox profiler programmatically.
"""
import asyncio
import json
import pathlib
import subprocess
import time
import socket
from contextlib import contextmanager

OUTPUT_DIR = pathlib.Path("data/sm_devtools")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def find_free_port():
    """Find a free port for remote debugging."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port

@contextmanager
def firefox_with_debugging(port):
    """Launch Firefox with remote debugging enabled."""
    proc = subprocess.Popen([
        'firefox',
        '--headless',
        '--new-instance',
        '--remote-debugging-port', str(port),
        '--no-remote'
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # Wait for Firefox to start
    time.sleep(3)
    
    try:
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

async def collect_sm_trace(page_url: str, output_name: str, duration_s: int = 15):
    """Collect SpiderMonkey trace using DevTools Protocol."""
    try:
        from pyppeteer import connect
    except ImportError:
        print("pyppeteer not installed, trying websockets directly")
        return await collect_sm_trace_websocket(page_url, output_name, duration_s)
    
    port = find_free_port()
    
    with firefox_with_debugging(port) as proc:
        # Connect to Firefox
        browser = await connect(
            browserURL=f'http://127.0.0.1:{port}',
            defaultViewport=None
        )
        
        page = await browser.newPage()
        
        # Enable profiler via CDP
        client = await page.target.createCDPSession()
        
        # Start profiling
        await client.send('Profiler.start', {
            'interval': 1,  # 1ms sampling
            'features': ['js', 'stackwalk', 'cpu']
        })
        
        # Navigate to page
        await page.goto(page_url, waitUntil='networkidle0', timeout=30000)
        
        # Wait for execution
        await asyncio.sleep(duration_s)
        
        # Stop profiling and get data
        profile_data = await client.send('Profiler.stop')
        
        await browser.close()
        
        # Save profile
        output_path = OUTPUT_DIR / f"{output_name}.json"
        output_path.write_text(json.dumps(profile_data, indent=2))
        
        print(f"✓ Saved: {output_path} ({output_path.stat().st_size} bytes)")
        return profile_data

async def collect_sm_trace_websocket(page_url: str, output_name: str, duration_s: int = 15):
    """Fallback: collect trace using raw websockets."""
    try:
        import websockets
    except ImportError:
        print("ERROR: Neither pyppeteer nor websockets available")
        print("Install: pip install websockets")
        return None
    
    port = find_free_port()
    
    with firefox_with_debugging(port) as proc:
        time.sleep(2)  # Extra wait for debugging server
        
        # Connect to browser websocket
        ws_url = f"ws://127.0.0.1:{port}/devtools/browser"
        
        try:
            async with websockets.connect(ws_url) as ws:
                # Create new target (page)
                await ws.send(json.dumps({
                    'id': 1,
                    'method': 'Target.createTarget',
                    'params': {'url': page_url}
                }))
                response = json.loads(await ws.recv())
                target_id = response['result']['targetId']
                
                # Attach to target
                await ws.send(json.dumps({
                    'id': 2,
                    'method': 'Target.attachToTarget',
                    'params': {'targetId': target_id}
                }))
                response = json.loads(await ws.recv())
                session_id = response['result']['sessionId']
                
                # Start profiler
                await ws.send(json.dumps({
                    'id': 3,
                    'sessionId': session_id,
                    'method': 'Profiler.start',
                    'params': {
                        'interval': 1,
                        'features': ['js', 'stackwalk', 'cpu']
                    }
                }))
                await ws.recv()
                
                # Wait for execution
                await asyncio.sleep(duration_s)
                
                # Stop profiler
                await ws.send(json.dumps({
                    'id': 4,
                    'sessionId': session_id,
                    'method': 'Profiler.stop',
                    'params': {}
                }))
                response = json.loads(await ws.recv())
                profile_data = response.get('result', {})
                
        except Exception as e:
            print(f"WebSocket error: {e}")
            return None
        
        # Save profile
        output_path = OUTPUT_DIR / f"{output_name}.json"
        output_path.write_text(json.dumps(profile_data, indent=2))
        
        print(f"✓ Saved: {output_path} ({output_path.stat().st_size} bytes)")
        return profile_data

async def main():
    """Collect test traces to verify SM channel works."""
    print("=" * 80)
    print("SpiderMonkey DevTools Protocol Collector")
    print("=" * 80)
    
    # Test with simple page
    test_html = OUTPUT_DIR / "test_page.html"
    test_html.write_text("""
    <!DOCTYPE html>
    <html>
    <body>
    <script>
    function fibonacci(n) {
        if (n <= 1) return n;
        return fibonacci(n-1) + fibonacci(n-2);
    }
    
    // Generate CPU work
    for (let i = 0; i < 100; i++) {
        fibonacci(20);
    }
    
    // Generate GC pressure
    let arr = [];
    for (let i = 0; i < 10000; i++) {
        arr.push({data: new Array(1000).fill(i)});
    }
    arr = null;  // Make it collectable
    
    console.log('Done');
    </script>
    </body>
    </html>
    """)
    
    print("\nCollecting test trace...")
    profile = await collect_sm_trace(
        f"file://{test_html.absolute()}",
        "sm_test_000",
        duration_s=15
    )
    
    if profile:
        print("\n✓ Test trace collected successfully")
        print(f"Profile keys: {list(profile.keys())}")
        
        # Check for JS markers
        if 'profile' in profile:
            threads = profile['profile'].get('threads', [])
            print(f"Threads: {len(threads)}")
            
            for thread in threads:
                markers = thread.get('markers', {})
                if isinstance(markers, dict):
                    data = markers.get('data', [])
                    print(f"  Markers in {thread.get('name', 'unknown')}: {len(data)}")
                    
                    # Sample marker names
                    if data:
                        names = [m.get('name') for m in data[:10]]
                        print(f"  Sample markers: {names}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    asyncio.run(main())
