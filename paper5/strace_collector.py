#!/usr/bin/env python3
"""
Paper 5: Strace-based Cross-Runtime Collector
Собираем syscall traces для V8 (Chrome) и SpiderMonkey (Firefox)
"""
import subprocess
import json
import pathlib
import time
import os
from datetime import datetime

OUTPUT_DIR = pathlib.Path("data/strace_traces")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def collect_strace_chrome(url, duration=10, output_name="chrome_trace"):
    """Collect strace from Chrome/V8 process"""
    output_file = OUTPUT_DIR / f"{output_name}.strace"
    profile_dir = OUTPUT_DIR / f"chrome_profile_{output_name}"
    profile_dir.mkdir(exist_ok=True)
    
    # Запускаем Chrome с strace
    chrome_cmd = [
        "strace", "-f", "-e", "trace=process,network,file,ipc",
        "-o", str(output_file),
        "google-chrome",
        "--headless",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        f"--user-data-dir={profile_dir}",
        "--dump-dom",
        url
    ]
    
    print(f"Collecting Chrome strace: {url}")
    proc = subprocess.Popen(chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(duration)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except:
        proc.kill()
    
    return output_file

def collect_strace_firefox(url, duration=10, output_name="firefox_trace"):
    """Collect strace from Firefox/SpiderMonkey process"""
    output_file = OUTPUT_DIR / f"{output_name}.strace"
    profile_dir = OUTPUT_DIR / f"firefox_profile_{output_name}"
    profile_dir.mkdir(exist_ok=True)
    
    # Запускаем Firefox с strace
    firefox_cmd = [
        "strace", "-f", "-e", "trace=process,network,file,ipc",
        "-o", str(output_file),
        "firefox",
        "--headless",
        "--profile", str(profile_dir),
        "--url", url
    ]
    
    print(f"Collecting Firefox strace: {url}")
    proc = subprocess.Popen(firefox_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(duration)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except:
        proc.kill()
    
    return output_file

def main():
    print("=" * 80)
    print("Strace Cross-Runtime Collector")
    print("=" * 80)
    
    # Тестовые URL
    test_urls = [
        "https://example.com",
        "https://httpbin.org/get",
        "file:///dev/null"
    ]
    
    # Собираем traces
    for i, url in enumerate(test_urls):
        print(f"\n[{i+1}/{len(test_urls)}] Collecting traces for: {url}")
        
        # Chrome traces (benign)
        collect_strace_chrome(url, duration=8, output_name=f"chrome_benign_{i}")
        
        # Firefox traces (benign)
        collect_strace_firefox(url, duration=8, output_name=f"firefox_benign_{i}")
    
    print("\n" + "=" * 80)
    print("Collection complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 80)

if __name__ == "__main__":
    main()
