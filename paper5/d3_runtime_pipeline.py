#!/usr/bin/env python3
"""
Paper 5 D3: Runtime Telemetry Pipeline
Extract 30-dim features from all collected traces.
"""
import json
import pathlib
import numpy as np
from datetime import datetime

def extract_features(session_data):
    """Extract 30 features from V8 trace events."""
    events = session_data.get('events', [])
    if not events:
        return np.zeros(30)
    
    # Filter GC and call events
    gc_events = [e for e in events if 'name' in e and 'GC' in e['name']]
    call_events = [e for e in events if 'name' in e and 
                   e['name'] in ['FunctionCall', 'CompileCode', 'V8.CompileCode']]
    
    # 1-5: GC event features
    gc_count = len(gc_events)
    gc_durations = [e.get('dur', 0) for e in gc_events if 'dur' in e]
    gc_mean = np.mean(gc_durations) if gc_durations else 0
    gc_max = np.max(gc_durations) if gc_durations else 0
    gc_rate = gc_count / max(len(events), 1)
    gc_entropy = -np.log2(gc_count / max(len(events), 1) + 1e-10) if gc_count > 0 else 0
    
    # 6-10: Call event features
    call_count = len(call_events)
    call_durations = [e.get('dur', 0) for e in call_events if 'dur' in e]
    call_mean = np.mean(call_durations) if call_durations else 0
    call_max = np.max(call_durations) if call_durations else 0
    call_rate = call_count / max(len(events), 1)
    
    # 11-15: Timing features
    timestamps = [e.get('ts', 0) for e in events if 'ts' in e]
    if len(timestamps) > 1:
        intervals = np.diff(sorted(timestamps))
        timing_mean = np.mean(intervals)
        timing_std = np.std(intervals)
        timing_cv = timing_std / (timing_mean + 1e-10)
    else:
        timing_mean = timing_std = timing_cv = 0
    
    # 16-20: Event type distribution
    event_names = [e.get('name', '') for e in events]
    unique_events = len(set(event_names))
    event_entropy = -sum(event_names.count(n) / len(event_names) * 
                        np.log2(event_names.count(n) / len(event_names) + 1e-10) 
                        for n in set(event_names))
    
    # 21-25: Burst detection
    burst_threshold = 1000  # 1ms
    bursts = sum(1 for i in range(len(intervals)-1) 
                 if intervals[i] < burst_threshold and intervals[i+1] > burst_threshold * 10) if len(intervals) > 1 else 0
    burst_ratio = bursts / max(len(intervals), 1) if len(intervals) > 1 else 0
    
    # 26-30: Aggregate stats
    total_duration = (max(timestamps) - min(timestamps)) if timestamps else 0
    event_density = len(events) / max(total_duration, 1)
    
    return np.array([
        gc_count, gc_mean, gc_max, gc_rate, gc_entropy,
        call_count, call_mean, call_max, call_rate, call_entropy := 0,
        timing_mean, timing_std, timing_cv, timing_entropy := 0, timing_skew := 0,
        unique_events, event_entropy, unique_ratio := unique_events / max(len(events), 1), event_skew := 0, event_kurt := 0,
        bursts, burst_ratio, burst_entropy := 0, burst_skew := 0, burst_kurt := 0,
        total_duration, event_density, session_entropy := 0, session_skew := 0, session_kurt := 0
    ])

def load_sessions_from_dir(data_dir, label, context):
    """Load all session JSON files from directory."""
    sessions = []
    for json_file in pathlib.Path(data_dir).glob('*.json'):
        with open(json_file) as f:
            data = json.load(f)
            sessions.append({
                'file': json_file.name,
                'features': extract_features(data),
                'label': label,
                'context': context
            })
    return sessions

def main():
    """Main pipeline: load data, extract features, prepare for analysis."""
    print("=" * 70)
    print("Paper 5 D3: Runtime Telemetry Pipeline")
    print("=" * 70)
    
    # Load sessions from all directories
    sessions = []
    
    # Benign traces (real websites)
    sessions += load_sessions_from_dir('data/raw_v8', 0, 'benign_site')
    print(f"Loaded {len([s for s in sessions if s['context'] == 'benign_site'])} benign traces (raw_v8)")
    
    # Basic adversarial (about:blank + payload)
    sessions += load_sessions_from_dir('data/raw_v8_adversarial', 1, 'adv_blank')
    print(f"Loaded {len([s for s in sessions if s['context'] == 'adv_blank'])} basic adversarial traces")
    
    # Advanced adversarial (real sites + payload)
    sessions += load_sessions_from_dir('data/raw_v8_advanced', 1, 'adv_site')
    print(f"Loaded {len([s for s in sessions if s['context'] == 'adv_site'])} advanced adversarial traces")
    
    # CVE patterns
    sessions += load_sessions_from_dir('data/raw_v8_cve', 1, 'cve')
    print(f"Loaded {len([s for s in sessions if s['context'] == 'cve'])} CVE pattern traces")
    
    # Scale massive (500 traces)
    sessions += load_sessions_from_dir('data/scale_massive', None, 'scale')
    # Parse labels from filenames
    for s in sessions:
        if s['context'] == 'scale':
            if 'benign' in s['file']:
                s['label'] = 0
                s['context'] = 'scale_benign'
            elif 'adv' in s['file']:
                s['label'] = 1
                s['context'] = 'scale_adv'
    
    print(f"Loaded {len([s for s in sessions if 'scale' in s['context']])} scale traces")
    
    print(f"\nTotal sessions: {len(sessions)}")
    
    # Feature matrix
    X = np.array([s['features'] for s in sessions])
    y = np.array([s['label'] for s in sessions])
    contexts = np.array([s['context'] for s in sessions])
    
    print(f"Feature matrix: {X.shape}")
    print(f"Labels: {np.bincount(y)}")
    print(f"Contexts: {dict(zip(*np.unique(contexts, return_counts=True)))}")
    
    # Save for D3 analysis
    output = {
        'features': X.tolist(),
        'labels': y.tolist(),
        'files': [s['file'] for s in sessions],
        'contexts': contexts.tolist(),
        'timestamp': datetime.now().isoformat()
    }
    
    with open('paper5/d3_features.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Features saved to paper5/d3_features.json")
    print("=" * 70)

if __name__ == '__main__':
    main()
