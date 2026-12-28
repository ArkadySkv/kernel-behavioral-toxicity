#!/usr/bin/env python3
"""
Paper 5 D4: SpiderMonkey collector via Playwright
Playwright natively supports Firefox and can collect traces.
"""
import asyncio
import json
import pathlib
import tempfile
from playwright.async_api import async_playwright

OUTPUT_DIR = pathlib.Path("data/sm_playwright")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

async def collect_sm_trace(page_url: str, output_name: str, duration_s: int = 15):
    """Collect SpiderMonkey trace using Playwright's Firefox support."""
    async with async_playwright() as p:
        # Launch Firefox with tracing enabled
        browser = await p.firefox.launch(
            headless=True,
            firefox_user_prefs={
                'javascript.options.mem.gc_zeal': 0,
                'dom.min_background_timeout_value': 0,
            }
        )
        
        context = await browser.new_context()
        
        # Start tracing
        await context.tracing.start(
            screenshots=True,
            snapshots=True,
            sources=True
        )
        
        page = await context.new_page()
        
        try:
            # Navigate to page
            await page.goto(page_url, wait_until='networkidle', timeout=30000)
            
            # Wait for execution
            await asyncio.sleep(duration_s)
            
        except Exception as e:
            print(f"  [WARN] Navigation/execution error: {e}")
        
        # Stop tracing and save
        trace_path = OUTPUT_DIR / f"{output_name}.zip"
        await context.tracing.stop(path=str(trace_path))
        
        await browser.close()
        
        print(f"  ✓ Saved: {trace_path} ({trace_path.stat().st_size} bytes)")
        return trace_path

async def main():
    print("=" * 80)
    print("SpiderMonkey Collector via Playwright")
    print("=" * 80)
    
    # Test with simple HTML page
    test_html = OUTPUT_DIR / "test_page.html"
    test_html.write_text("""
    <!DOCTYPE html>
    <html>
    <body>
    <h1>Test Page</h1>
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
    trace = await collect_sm_trace(
        f"file://{test_html.absolute()}",
        "sm_test_000",
        duration_s=15
    )
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Trace saved to: {trace}")
    print("\nNote: Playwright traces are in ZIP format containing:")
    print("  - trace.trace (execution events)")
    print("  - network/*.har (network requests)")
    print("  - screenshots/*.png (visual snapshots)")
    print("\nTo view: playwright show-trace " + str(trace))
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(main())
