#!/usr/bin/env python3
"""
Paper 5: Strace Feature Extractor for MASSIVE dataset
Извлекаем 30 kernel-level features из всех strace файлов в data/strace_massive/
"""
import pathlib
import re
import numpy as np
from collections import Counter
import json

SYSCALL_CATEGORIES = {
    'file': ['open', 'openat', 'read', 'write', 'close', 'stat', 'fstat', 'lstat', 
             'poll', 'lseek', 'mmap', 'mprotect', 'munmap', 'access'],
    'process': ['clone', 'fork', 'vfork', 'execve', 'exit', 'exit_group', 'wait4', 
                'kill', 'getpid', 'getppid'],
    'network': ['socket', 'connect', 'accept', 'sendto', 'recvfrom', 'bind', 'listen',
                'getsockname', 'getpeername', 'setsockopt', 'getsockopt'],
    'memory': ['brk', 'mmap', 'munmap', 'mremap', 'mprotect', 'madvise'],
    'ipc': ['pipe', 'pipe2', 'select', 'poll', 'epoll_wait', 'eventfd2', 'futex'],
    'time': ['nanosleep', 'clock_gettime', 'gettimeofday', 'timer_settime', 'epoll_wait']
}

def parse_strace_line(line):
    """Parse single strace line: PID syscall(args) = result <duration>"""
    pattern = r'^\s*(\d+)\s+(\w+)\((.*?)\)\s+=\s+([^<\s]+)(?:\s+<([^>]+)>)?'
    match = re.match(pattern, line)
    if not match:
        return None
    
    pid, syscall, args, result, duration = match.groups()
    return {
        'pid': int(pid),
        'syscall': syscall,
        'args': args,
        'result': result,
        'duration': float(duration) if duration else 0.0
    }

def extract_features(strace_file):
    """Extract 30 features from strace file"""
    lines = strace_file.read_text().splitlines()
    parsed = [parse_strace_line(line) for line in lines]
    parsed = [p for p in parsed if p is not None]
    
    if not parsed:
        return np.zeros(30)
    
    # 1-6: Syscall category counts
    syscall_counts = Counter(p['syscall'] for p in parsed)
    cat_counts = {}
    for cat, syscalls in SYSCALL_CATEGORIES.items():
        cat_counts[cat] = sum(syscall_counts.get(s, 0) for s in syscalls)
    
    # 7: Total syscalls
    total_syscalls = len(parsed)
    
    # 8-12: Duration statistics
    durations = np.array([p['duration'] for p in parsed if p['duration'] > 0])
    if len(durations) > 0:
        dur_mean = np.mean(durations)
        dur_std = np.std(durations)
        dur_max = np.max(durations)
        dur_p95 = np.percentile(durations, 95)
        dur_p99 = np.percentile(durations, 99)
    else:
        dur_mean = dur_std = dur_max = dur_p95 = dur_p99 = 0.0
    
    # 13: Unique PIDs (multi-process indicator)
    unique_pids = len(set(p['pid'] for p in parsed))
    
    # 14-18: Error rates per category
    errors = [p for p in parsed if p['result'].startswith('-')]
    error_rate = len(errors) / total_syscalls if total_syscalls > 0 else 0
    
    # 19: Memory allocation intensity (mmap/brk per second approximation)
    mem_allocs = syscall_counts.get('mmap', 0) + syscall_counts.get('brk', 0)
    mem_alloc_rate = mem_allocs / total_syscalls if total_syscalls > 0 else 0
    
    # 20: File I/O intensity
    file_io = syscall_counts.get('read', 0) + syscall_counts.get('write', 0)
    file_io_rate = file_io / total_syscalls if total_syscalls > 0 else 0
    
    # 21-25: Top 5 most frequent syscalls (normalized)
    top_syscalls = syscall_counts.most_common(5)
    top_rates = [count / total_syscalls for _, count in top_syscalls]
    top_rates += [0.0] * (5 - len(top_rates))  # pad to 5
    
    # 26: Network activity
    net_activity = sum(syscall_counts.get(s, 0) for s in ['socket', 'connect', 'sendto', 'recvfrom'])
    
    # 27: IPC intensity (futex, pipe, epoll)
    ipc_intensity = sum(syscall_counts.get(s, 0) for s in ['futex', 'pipe', 'pipe2', 'epoll_wait'])
    ipc_rate = ipc_intensity / total_syscalls if total_syscalls > 0 else 0
    
    # 28: Sleep/wait ratio
    sleep_calls = syscall_counts.get('nanosleep', 0) + syscall_counts.get('select', 0) + syscall_counts.get('poll', 0)
    sleep_rate = sleep_calls / total_syscalls if total_syscalls > 0 else 0
    
    # 29: Entropy of syscall distribution
    if total_syscalls > 0:
        probs = np.array(list(syscall_counts.values())) / total_syscalls
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
    else:
        entropy = 0.0
    
    # 30: Burst detection (consecutive same syscalls)
    bursts = sum(1 for i in range(1, len(parsed)) if parsed[i]['syscall'] == parsed[i-1]['syscall'])
    burst_rate = bursts / total_syscalls if total_syscalls > 0 else 0
    
    features = np.array([
        cat_counts.get('file', 0),
        cat_counts.get('process', 0),
        cat_counts.get('network', 0),
        cat_counts.get('ipc', 0),
        cat_counts.get('memory', 0),
        total_syscalls,
        dur_mean,
        dur_std,
        dur_max,
        dur_p95,
        dur_p99,
        unique_pids,
        error_rate,
        mem_alloc_rate,
        file_io_rate,
        top_rates[0],
        top_rates[1],
        top_rates[2],
        top_rates[3],
        top_rates[4],
        net_activity,
        ipc_rate,
        sleep_rate,
        entropy,
        burst_rate,
        # Additional composite features
        file_io / (dur_mean + 1e-10) if dur_mean > 0 else 0,  # I/O throughput
        mem_allocs / unique_pids if unique_pids > 0 else 0,  # Memory per process
        net_activity / total_syscalls if total_syscalls > 0 else 0,  # Network ratio
        error_rate * dur_mean  # Error-weighted duration
    ])
    
    return features

def main():
    strace_dir = pathlib.Path("data/strace_massive")
    
    results = []
    for strace_file in sorted(strace_dir.glob("*.strace")):
        features = extract_features(strace_file)
        
        # Determine label and runtime from filename
        name = strace_file.stem
        if 'chrome' in name:
            runtime = 'v8'
        elif 'firefox' in name:
            runtime = 'spidermonkey'
        else:
            runtime = 'unknown'
        
        if 'benign' in name:
            label = 0
        elif 'adv' in name:
            label = 1
        else:
            label = -1
        
        results.append({
            'file': strace_file.name,
            'runtime': runtime,
            'label': label,
            'features': features.tolist()
        })
        
        print(f"{strace_file.name}: runtime={runtime}, label={label}, features={features[:5]}...")
    
    # Save results
    output_file = pathlib.Path("data/strace_massive_features.json")
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Saved {len(results)} traces to {output_file}")

if __name__ == "__main__":
    main()
