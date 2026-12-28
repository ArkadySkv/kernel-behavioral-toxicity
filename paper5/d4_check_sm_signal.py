#!/usr/bin/env python3
"""
Paper 5 D4: Check SpiderMonkey signal with multiple feature types.
Исправляет проблему с пробелами в ключах JSON и тестирует разные подходы.
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import pathlib

print("=" * 80)
print("SpiderMonkey Signal Check - Multiple Feature Types")
print("=" * 80)

# Load data (fix spaces in keys)
print("\n[1/5] Loading data...")
with open('paper5/d3_features.json') as f:
    data = json.load(f)

# Fix key names (remove trailing spaces)
X = np.array(data['features' if 'features' in data else 'features '])
y = np.array(data['labels' if 'labels' in data else 'labels '])
runtimes = np.array(data['contexts' if 'contexts' in data else 'contexts '])

print(f"Loaded {len(X)} traces total")
print(f"Features shape: {X.shape}")

# Split by runtime
sm_mask = runtimes == 'scale_benign'
X_sm = X[sm_mask]
y_sm = y[sm_mask]

v8_mask = runtimes == 'scale_adv'
X_v8 = X[v8_mask]
y_v8 = y[v8_mask]

print(f"\nSpiderMonkey traces: {len(X_sm)}")
print(f"V8 traces: {len(X_v8)}")
print(f"SM labels: benign={np.sum(y_sm == 0)}, adversarial={np.sum(y_sm == 1)}")

# ============================================================================
# APPROACH 1: Original 30-dim features
# ============================================================================
print("\n" + "=" * 80)
print("APPROACH 1: Original 30-dim Features")
print("=" * 80)

clf = LogisticRegression(max_iter=1000, random_state=42)
cv_scores = cross_val_score(clf, X_sm, y_sm, cv=5, scoring='roc_auc')
print(f"SM Internal 5-fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"Individual folds: {np.round(cv_scores, 4)}")

# ============================================================================
# APPROACH 2: Normalized features (ratios)
# ============================================================================
print("\n" + "=" * 80)
print("APPROACH 2: Normalized Features (divide by total syscalls)")
print("=" * 80)

def normalize_features(X):
    """Normalize features by dividing by total syscalls (feature index 5)"""
    X_norm = X.copy()
    total_syscalls = X[:, 5]  # feature 5 is total syscalls
    for i in range(X.shape[1]):
        if i != 5:  # Don't divide total by itself
            X_norm[:, i] = X[:, i] / (total_syscalls + 1e-9)
    return X_norm

X_sm_norm = normalize_features(X_sm)
X_v8_norm = normalize_features(X_v8)

clf_norm = LogisticRegression(max_iter=1000, random_state=42)
cv_scores_norm = cross_val_score(clf_norm, X_sm_norm, y_sm, cv=5, scoring='roc_auc')
print(f"SM Internal 5-fold CV AUC (normalized): {cv_scores_norm.mean():.4f} ± {cv_scores_norm.std():.4f}")
print(f"Individual folds: {np.round(cv_scores_norm, 4)}")

# ============================================================================
# APPROACH 3: Log-transformed features
# ============================================================================
print("\n" + "=" * 80)
print("APPROACH 3: Log-transformed Features")
print("=" * 80)

def log_transform(X):
    """Apply log1p transform to handle wide range of values"""
    return np.log1p(np.abs(X))

X_sm_log = log_transform(X_sm)
X_v8_log = log_transform(X_v8)

clf_log = LogisticRegression(max_iter=1000, random_state=42)
cv_scores_log = cross_val_score(clf_log, X_sm_log, y_sm, cv=5, scoring='roc_auc')
print(f"SM Internal 5-fold CV AUC (log): {cv_scores_log.mean():.4f} ± {cv_scores_log.std():.4f}")
print(f"Individual folds: {np.round(cv_scores_log, 4)}")

# ============================================================================
# APPROACH 4: Z-score normalized
# ============================================================================
print("\n" + "=" * 80)
print("APPROACH 4: Z-score Standardization")
print("=" * 80)

scaler = StandardScaler()
X_sm_scaled = scaler.fit_transform(X_sm)

clf_scaled = LogisticRegression(max_iter=1000, random_state=42)
cv_scores_scaled = cross_val_score(clf_scaled, X_sm_scaled, y_sm, cv=5, scoring='roc_auc')
print(f"SM Internal 5-fold CV AUC (z-score): {cv_scores_scaled.mean():.4f} ± {cv_scores_scaled.std():.4f}")
print(f"Individual folds: {np.round(cv_scores_scaled, 4)}")

# ============================================================================
# APPROACH 5: Reduced feature set (top variance features)
# ============================================================================
print("\n" + "=" * 80)
print("APPROACH 5: Reduced Feature Set (top 10 by variance)")
print("=" * 80)

variances = np.var(X_sm, axis=0)
top_features = np.argsort(variances)[::-1][:10]
print(f"Top 10 features by variance: {top_features}")

X_sm_reduced = X_sm[:, top_features]

clf_reduced = LogisticRegression(max_iter=1000, random_state=42)
cv_scores_reduced = cross_val_score(clf_reduced, X_sm_reduced, y_sm, cv=5, scoring='roc_auc')
print(f"SM Internal 5-fold CV AUC (reduced): {cv_scores_reduced.mean():.4f} ± {cv_scores_reduced.std():.4f}")
print(f"Individual folds: {np.round(cv_scores_reduced, 4)}")

# ============================================================================
# Feature analysis: benign vs adversarial differences
# ============================================================================
print("\n" + "=" * 80)
print("FEATURE ANALYSIS: Benign vs Adversarial (SpiderMonkey)")
print("=" * 80)

feature_names = [
    'file_syscalls', 'process_syscalls', 'network_syscalls', 'ipc_syscalls',
    'memory_syscalls', 'total_syscalls', 'dur_mean', 'dur_std', 'dur_max',
    'dur_p95', 'dur_p99', 'unique_pids', 'error_rate', 'mem_alloc_rate',
    'file_io_rate', 'top1_rate', 'top2_rate', 'top3_rate', 'top4_rate',
    'top5_rate', 'net_activity', 'ipc_rate', 'sleep_rate', 'entropy',
    'burst_rate', 'io_throughput', 'mem_per_process', 'net_ratio',
    'error_weighted_dur', 'feature_29'
]

print("\nTop features with largest benign vs adversarial difference:")
print(f"{'Feature':<25} {'Benign Mean':<15} {'Adv Mean':<15} {'Difference':<15}")
print("-" * 70)

benign_mask = y_sm == 0
adv_mask = y_sm == 1

differences = []
for i, name in enumerate(feature_names):
    ben_mean = X_sm[benign_mask, i].mean()
    adv_mean = X_sm[adv_mask, i].mean()
    diff = abs(adv_mean - ben_mean)
    differences.append((name, ben_mean, adv_mean, diff))

# Sort by difference
differences.sort(key=lambda x: x[3], reverse=True)

for name, ben_mean, adv_mean, diff in differences[:15]:
    print(f"{name:<25} {ben_mean:<15.4f} {adv_mean:<15.4f} {diff:<15.4f}")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

results = {
    'Original': cv_scores.mean(),
    'Normalized': cv_scores_norm.mean(),
    'Log-transformed': cv_scores_log.mean(),
    'Z-score': cv_scores_scaled.mean(),
    'Reduced (top 10)': cv_scores_reduced.mean()
}

print("\nMethod Comparison:")
for method, auc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    status = "✓✓✓" if auc > 0.75 else "✓✓" if auc > 0.65 else "✓" if auc > 0.55 else "❌"
    print(f"  {method:<25} AUC={auc:.4f} {status}")

best_method = max(results.items(), key=lambda x: x[1])
print(f"\n🏆 Best method: {best_method[0]} (AUC={best_method[1]:.4f})")

if best_method[1] < 0.6:
    print("\n⚠️  WARNING: SpiderMonkey traces show weak discriminative signal")
    print("   Possible reasons:")
    print("   1. Firefox headless mode minimizes syscall differences")
    print("   2. JS execution doesn't translate to visible kernel-level patterns")
    print("   3. Need application-level telemetry (not just syscalls)")
    print("\n   Recommendation: Focus on V8 results, document SM as limitation")
elif best_method[1] < 0.7:
    print("\n⚠️  Moderate signal - may need more traces or better features")
else:
    print("\n✅ Good signal detected! SpiderMonkey classification is viable")

print("\n" + "=" * 80)
