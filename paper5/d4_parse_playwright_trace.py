#!/usr/bin/env python3
"""
Paper 5 D4: Parse Playwright SpiderMonkey trace and extract features.
Playwright traces are ZIP archives containing trace.trace + network + screenshots.
"""
import json
import zipfile
import pathlib
import numpy as np
from collections import defaultdict

def parse_playwright_trace(zip_path):
    """Extract and parse Playwright trace ZIP."""
    events = []
    
    with zipfile.ZipFile(zip_path, 'r') as zf:
        # List all files in archive
        print(f"Files in {zip_path.name}:")
        for name in zf.namelist():
            print(f"  {name}")
        
        # Read trace.trace (main trace file)
        if 'trace.trace' in zf.namelist():
            trace_data = zf.read('trace.trace')
            # Try JSON first
            try:
                trace_json = json.loads(trace_data)
                print(f"\ntrace.trace: JSON format, {len(trace_json)} entries")
                
                # Parse events
                for entry in trace_json:
                    if isinstance(entry, dict):
                        event_type = entry.get('type', '')
                        timestamp = entry.get('timestamp', entry.get('ts', 0))
                        
                        # Extract JS execution events
                        if 'call' in event_type.lower() or 'function' in event_type.lower():
                            events.append({
                                'ts': timestamp,
                                'type': 'FunctionCall',
                                'name': entry.get('name', 'unknown')
                            })
                        elif 'gc' in event_type.lower() or 'collect' in event_type.lower():
                            events.append({
                                'ts': timestamp,
                                'type': 'GC',
                                'name': event_type
                            })
                        
            except json.JSONDecodeError:
                # Binary format - try line-by-line
                print("trace.trace: binary format, parsing lines...")
                lines = trace_data.decode('utf-8', errors='ignore').split('\n')
                for line in lines:
                    if line.strip():
                        try:
                            entry = json.loads(line)
                            # Process entry
                        except:
                            pass
        
        # Check for other trace files
        for name in zf.namelist():
            if name.endswith('.json') and name != 'trace.trace':
                data = zf.read(name)
                try:
                    json_data = json.loads(data)
                    print(f"\n{name}: {len(json_data)} entries")
                except:
                    pass
    
    return events

def extract_sm_features(events):
    """Extract 30-dim features from SpiderMonkey events."""
    if not events:
        return np.zeros(30)
    
    # Sort by timestamp
    events = sorted(events, key=lambda e: e['ts'])
    timestamps = [e['ts'] for e in events]
    
    # Separate GC and call events
    gc_events = [e for e in events if e['type'] == 'GC']
    call_events = [e for e in events if e['type'] == 'FunctionCall']
    
    call_times = sorted([e['ts'] for e in call_events])
    gc_times = sorted([e['ts'] for e in gc_events])
    
    # GC censor fraction
    censor_frac = 0.0
    if len(call_times) >= 2:
        censored = 0
        for i in range(len(call_times) - 1):
            t0, t1 = call_times[i], call_times[i+1]
            for gt in gc_times:
                if t0 < gt <= t1:
                    censored += 1
                    break
        censor_frac = censored / (len(call_times) - 1)
    
    # Interval statistics
    if len(timestamps) >= 2:
        intervals = np.diff(timestamps)
        intervals = intervals[intervals > 0]
        log_intervals = np.log1p(intervals)
    else:
        log_intervals = np.array([0.0])
    
    # MAD-clipped intervals
    if len(log_intervals) > 0:
        med = np.median(log_intervals)
        mad = 1.4826 * np.median(np.abs(log_intervals - med))
        mask = np.abs(log_intervals - med) <= 3 * mad
        censored_intervals = log_intervals[mask]
    else:
        med, mad, censored_intervals = 0.0, 0.0, log_intervals
    
    # Statistical features
    if len(censored_intervals) >= 2:
        cv = np.std(censored_intervals) / (np.mean(censored_intervals) + 1e-9)
        skew = np.mean(((censored_intervals - np.mean(censored_intervals)) / (np.std(censored_intervals) + 1e-9))**3)
        kurt = np.mean(((censored_intervals - np.mean(censored_intervals)) / (np.std(censored_intervals) + 1e-9))**4)
        autocorr = np.corrcoef(censored_intervals[:-1], censored_intervals[1:])[0, 1] if len(censored_intervals) >= 3 else 0.0
        
        # Rank entropy
        ranks = np.argsort(np.argsort(censored_intervals)) + 1
        rank_probs = ranks / len(ranks)
        H_rank = -np.sum(rank_probs * np.log2(rank_probs + 1e-9))
        
        # Quantile ratios
        q10, q50, q75, q90 = np.percentile(censored_intervals, [10, 50, 75, 90])
        q90_q50 = q90 / (q50 + 1e-9)
        q75_q50 = q75 / (q50 + 1e-9)
        q50_q10 = q50 / (q10 + 1e-9)
    else:
        cv, skew, kurt, autocorr, H_rank = 0.0, 0.0, 0.0, 0.0, 0.0
        q90_q50, q75_q50, q50_q10 = 1.0, 1.0, 1.0
    
    # Call interval features
    call_intervals = np.diff(call_times) if len(call_times) >= 2 else np.array([0.0])
    call_intervals = call_intervals[call_intervals > 0]
    if len(call_intervals) >= 2:
        call_cv = np.std(call_intervals) / (np.mean(call_intervals) + 1e-9)
        call_skew = np.mean(((call_intervals - np.mean(call_intervals)) / (np.std(call_intervals) + 1e-9))**3)
        call_kurt = np.mean(((call_intervals - np.mean(call_intervals)) / (np.std(call_intervals) + 1e-9))**4)
        call_autocorr = np.corrcoef(call_intervals[:-1], call_intervals[1:])[0, 1] if len(call_intervals) >= 3 else 0.0
        call_ranks = np.argsort(np.argsort(call_intervals)) + 1
        call_H = -np.sum((call_ranks / len(call_ranks)) * np.log2(call_ranks / len(call_ranks) + 1e-9))
        call_q10, call_q50, call_q75, call_q90 = np.percentile(call_intervals, [10, 50, 75, 90])
        call_q90_q50 = call_q90 / (call_q50 + 1e-9)
        call_q75_q50 = call_q75 / (call_q50 + 1e-9)
        call_q50_q10 = call_q50 / (call_q10 + 1e-9)
    else:
        call_cv, call_skew, call_kurt, call_autocorr, call_H = 0.0, 0.0, 0.0, 0.0, 0.0
        call_q90_q50, call_q75_q50, call_q50_q10 = 1.0, 1.0, 1.0
    
    # Aggregate features
    irq_ratio = len(gc_events) / (len(events) + 1e-9)
    mem_read = len([e for e in events if 'compile' in e.get('name', '').lower() or 'evaluate' in e.get('name', '').lower()])
    
    return np.array([
        med, mad, censor_frac, cv, skew, kurt, autocorr, H_rank,
        q90_q50, q75_q50, q50_q10,
        call_cv, call_skew, call_kurt, call_autocorr, call_H,
        call_q90_q50, call_q75_q50, call_q50_q10,
        irq_ratio, mem_read,
        len(events), len(gc_events), len(call_events),
        np.mean(timestamps), np.std(timestamps),
        np.median(intervals) if len(intervals) > 0 else 0.0,
        np.percentile(intervals, 95) if len(intervals) > 0 else 0.0,
        0.0,  # duration_s (placeholder)
        hash(str(zip_path)) % 1000 / 1000.0
    ])

if __name__ == '__main__':
    trace_file = pathlib.Path('data/sm_playwright/sm_test_000.zip')
    
    print("=" * 80)
    print("Parsing Playwright SpiderMonkey Trace")
    print("=" * 80)
    
    events = parse_playwright_trace(trace_file)
    print(f"\nExtracted {len(events)} events")
    
    if events:
        features = extract_sm_features(events)
        print(f"\nFeature vector shape: {features.shape}")
        print(f"Sample features (first 10): {features[:10]}")
        
        # Save features
        output = {
            'trace_file': str(trace_file),
            'n_events': len(events),
            'features': features.tolist()
        }
        
        out_path = pathlib.Path('data/sm_playwright/sm_test_000_features.json')
        with open(out_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"\n✓ Features saved to {out_path}")
    else:
        print("\n⚠ No events extracted - trace format may need different parser")
