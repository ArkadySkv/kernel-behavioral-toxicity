#!/usr/bin/env python3
"""Complete missing strace traces (benign + firefox)."""
import subprocess
import pathlib
import time

OUTPUT_DIR = pathlib.Path("data/strace_massive")
OUTPUT_DIR.mkdir(exist_ok=True)

REAL_SITES = [
    "https://example.com",
    "https://httpbin.org/get", 
    "https://www.wikipedia.org",
    "https://www.github.com",
    "https://www.stackoverflow.com"
]

def collect_strace(browser, url, output_name, duration=15):
    """Collect strace from browser process."""
    output_file = OUTPUT_DIR / f"{output_name}.strace"
    
    if output_file.exists() and output_file.stat().st_size > 100000:
        print(f"  SKIP {output_name} (already exists)")
        return
    
    if browser == "chrome":
        cmd = [
            "strace", "-f", "-e", "trace=process,network,file,ipc",
            "-o", str(output_file),
            "google-chrome",
            "--headless",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "--dump-dom",
            url
        ]
    else:  # firefox
        cmd = [
            "strace", "-f", "-e", "trace=process,network,file,ipc",
            "-o", str(output_file),
            "firefox",
            "--headless",
            url
        ]
    
    print(f"  Collecting {output_name} ({browser})...")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(duration)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    
    if output_file.exists():
        size = output_file.stat().st_size
        print(f"    ✓ Saved: {output_file.name} ({size} bytes)")
    else:
        print(f"    ✗ FAILED: {output_name}")

print("=" * 80)
print("Completing missing strace traces")
print("=" * 80)

# 1. Chrome benign (50 traces)
print("\n[1/4] Chrome benign traces...")
for i in range(50):
    site = REAL_SITES[i % len(REAL_SITES)]
    collect_strace("chrome", site, f"chrome_benign_{i:03d}", duration=15)

# 2. Firefox benign (50 traces)
print("\n[2/4] Firefox benign traces...")
for i in range(50):
    site = REAL_SITES[i % len(REAL_SITES)]
    collect_strace("firefox", site, f"firefox_benign_{i:03d}", duration=15)

# 3. Firefox adversarial (50 traces)
print("\n[3/4] Firefox adversarial traces...")
adv_pages = sorted(pathlib.Path("data/strace_massive/adversarial_html").glob("*.html"))
for i, html_file in enumerate(adv_pages[:50]):
    file_url = f"file://{html_file.absolute()}"
    collect_strace("firefox", file_url, f"firefox_adv_{i:03d}", duration=15)

print("\n" + "=" * 80)
print("Collection complete!")
print("=" * 80)

# Verify counts
benign_count = len(list(OUTPUT_DIR.glob("*benign*.strace")))
adv_count = len(list(OUTPUT_DIR.glob("*adv*.strace")))
chrome_count = len(list(OUTPUT_DIR.glob("chrome_*.strace")))
firefox_count = len(list(OUTPUT_DIR.glob("firefox_*.strace")))

print(f"\nSummary:")
print(f"  Benign traces: {benign_count}")
print(f"  Adversarial traces: {adv_count}")
print(f"  Chrome traces: {chrome_count}")
print(f"  Firefox traces: {firefox_count}")
print(f"  Total: {benign_count + adv_count}")
