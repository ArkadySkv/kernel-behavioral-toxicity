#!/usr/bin/env python3
"""
Paper 5: Strace Cross-Runtime Transfer Analysis (MASSIVE dataset)
Train on V8, test on SpiderMonkey
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import pathlib

def load_features(json_file):
    """Load features from JSON"""
    with open(json_file) as f:
        data = json.load(f)
    
    X = []
    y = []
    runtimes = []
    
    for entry in data:
        X.append(entry['features'])
        y.append(entry['label'])
        runtimes.append(entry['runtime'])
    
    return np.array(X), np.array(y), np.array(runtimes)

def main():
    print("=" * 80)
    print("Paper 5: Strace Cross-Runtime Transfer Analysis (MASSIVE)")
    print("=" * 80)
    
    # Load features
    features_file = pathlib.Path("data/strace_massive_features.json")
    if not features_file.exists():
        print("ERROR: Run strace_massive_extractor.py first")
        return
    
    X, y, runtimes = load_features(features_file)
    
    print(f"\nLoaded {len(X)} traces:")
    print(f"  V8 (Chrome): {np.sum(runtimes == 'v8')}")
    print(f"  SpiderMonkey (Firefox): {np.sum(runtimes == 'spidermonkey')}")
    print(f"  Benign: {np.sum(y == 0)}")
    print(f"  Adversarial: {np.sum(y == 1)}")
    
    # Split by runtime
    v8_mask = runtimes == 'v8'
    sm_mask = runtimes == 'spidermonkey'
    
    X_v8, y_v8 = X[v8_mask], y[v8_mask]
    X_sm, y_sm = X[sm_mask], y[sm_mask]
    
    print("\n" + "=" * 80)
    print("EXPERIMENT 1: V8 Internal (train/test on Chrome)")
    print("=" * 80)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_v8, y_v8, test_size=0.3, random_state=42, stratify=y_v8
    )
    
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]
    
    print(f"\nV8 Internal Results:")
    print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    if len(np.unique(y_test)) > 1:
        print(f"  AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")
    
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Cross-Runtime Transfer (train V8 → test SM)")
    print("=" * 80)
    
    # Train on ALL V8 data
    clf_transfer = LogisticRegression(max_iter=1000, random_state=42)
    clf_transfer.fit(X_v8, y_v8)
    
    # Test on SpiderMonkey
    y_pred_sm = clf_transfer.predict(X_sm)
    y_proba_sm = clf_transfer.predict_proba(X_sm)[:, 1]
    
    print(f"\nCross-Runtime Transfer Results:")
    print(f"  Accuracy: {accuracy_score(y_sm, y_pred_sm):.4f}")
    
    if len(np.unique(y_sm)) > 1:
        print(f"  AUC: {roc_auc_score(y_sm, y_proba_sm):.4f}")
        print(f"\n{classification_report(y_sm, y_pred_sm)}")
    else:
        print("  (Cannot compute AUC: only one class in SM data)")
    
    # Feature importance
    print("\n" + "=" * 80)
    print("Feature Importance (top 10)")
    print("=" * 80)
    
    feature_names = [
        'file_syscalls', 'process_syscalls', 'network_syscalls',
        'ipc_syscalls', 'memory_syscalls', 'total_syscalls',
        'dur_mean', 'dur_std', 'dur_max', 'dur_p95',
        'dur_p99', 'unique_pids', 'error_rate', 'mem_alloc_rate',
        'file_io_rate', 'top1_rate', 'top2_rate', 'top3_rate',
        'top4_rate', 'top5_rate', 'net_activity', 'ipc_rate',
        'sleep_rate', 'entropy', 'burst_rate', 'io_throughput',
        'mem_per_process', 'net_ratio', 'error_weighted_dur'
    ]
    
    importances = np.abs(clf_transfer.coef_[0])
    top_indices = np.argsort(importances)[::-1][:10]
    
    for i, idx in enumerate(top_indices, 1):
        print(f"{i}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    # Save results
    results = {
        'v8_internal': {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'auc': float(roc_auc_score(y_test, y_proba)) if len(np.unique(y_test)) > 1 else None
        },
        'cross_runtime': {
            'accuracy': float(accuracy_score(y_sm, y_pred_sm)),
            'auc': float(roc_auc_score(y_sm, y_proba_sm)) if len(np.unique(y_sm)) > 1 else None
        },
        'n_v8': int(np.sum(v8_mask)),
        'n_sm': int(np.sum(sm_mask)),
        'n_benign': int(np.sum(y == 0)),
        'n_adversarial': int(np.sum(y == 1))
    }
    
    with open('paper5/strace_massive_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to paper5/strace_massive_results.json")
    print("=" * 80)

if __name__ == "__main__":
    main()
