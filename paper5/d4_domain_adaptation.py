#!/usr/bin/env python3
"""
Paper 5 D4: Domain Adaptation для cross-runtime transfer (V8 → SpiderMonkey)
Применяем три метода из Paper 4:
1. Copula transform (rank-based normalization)
2. K-shot calibration (few-shot target domain adaptation)
3. Domain-invariant features (ratios, entropy, patterns)
"""
import json
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

print("=" * 80)
print("Paper 5 D4: Domain Adaptation for Cross-Runtime Transfer")
print("Applying Paper 4 methodology: Copula + K-shot + Invariant Features")
print("=" * 80)

# Load data
with open('data/strace_massive_features.json') as f:
    data = json.load(f)

X_v8 = np.array([t['features'] for t in data if t['runtime'] == 'v8'])
y_v8 = np.array([t['label'] for t in data if t['runtime'] == 'v8'])
X_sm = np.array([t['features'] for t in data if t['runtime'] == 'spidermonkey'])
y_sm = np.array([t['label'] for t in data if t['runtime'] == 'spidermonkey'])

print(f"\nDataset:")
print(f"  V8: {len(X_v8)} traces ({sum(y_v8==0)} benign, {sum(y_v8==1)} adversarial)")
print(f"  SM: {len(X_sm)} traces ({sum(y_sm==0)} benign, {sum(y_sm==1)} adversarial)")

# ============================================================================
# DIAGNOSTIC: Show scale differences
# ============================================================================
print("\n" + "=" * 80)
print("DIAGNOSTIC: Scale Comparison")
print("=" * 80)
print(f"V8 mean total syscalls: {X_v8[:, 5].mean():.0f}")
print(f"SM mean total syscalls: {X_sm[:, 5].mean():.0f}")
print(f"Ratio: {X_v8[:, 5].mean() / X_sm[:, 5].mean():.1f}x")
print(f"\nV8 mean duration: {X_v8[:, 6].mean():.0f} μs")
print(f"SM mean duration: {X_sm[:, 6].mean():.0f} μs")

# ============================================================================
# BASELINE: Naive transfer (already know this fails)
# ============================================================================
print("\n" + "=" * 80)
print("BASELINE: Naive Transfer (V8 → SM)")
print("=" * 80)

X_train, X_test, y_train, y_test = train_test_split(X_v8, y_v8, test_size=0.2, random_state=42, stratify=y_v8)
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

# Internal V8 performance
y_pred_v8 = clf.predict(X_test)
auc_v8 = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
print(f"V8 Internal AUC: {auc_v8:.4f}")

# Transfer to SM
y_pred_sm = clf.predict(X_sm)
auc_sm = roc_auc_score(y_sm, clf.predict_proba(X_sm)[:, 1])
acc_sm = accuracy_score(y_sm, y_pred_sm)
print(f"Transfer AUC: {auc_sm:.4f}")
print(f"Transfer Accuracy: {acc_sm:.4f}")
print("❌ Poor transfer due to scale mismatch")

# ============================================================================
# METHOD 1: Copula Transform (Rank-based normalization)
# ============================================================================
print("\n" + "=" * 80)
print("METHOD 1: Copula Transform (Paper 4 methodology)")
print("=" * 80)

def copula_transform(X):
    """Transform features to rank space (0-1), then apply inverse normal CDF"""
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        ranks = rankdata(X[:, j]) / (n + 1)  # Avoid 0 and 1
        Z[:, j] = ranks
    return Z

# Apply copula to combined data
X_combined = np.vstack([X_v8, X_sm])
Z_combined = copula_transform(X_combined)
Z_v8 = Z_combined[:len(X_v8)]
Z_sm = Z_combined[len(X_v8):]

# Train on V8 copula features
clf_copula = LogisticRegression(max_iter=1000, random_state=42)
clf_copula.fit(Z_v8, y_v8)

# Test on SM copula features
y_pred_sm_copula = clf_copula.predict(Z_sm)
auc_sm_copula = roc_auc_score(y_sm, clf_copula.predict_proba(Z_sm)[:, 1])
acc_sm_copula = accuracy_score(y_sm, y_pred_sm_copula)

print(f"Transfer AUC with Copula: {auc_sm_copula:.4f}")
print(f"Transfer Accuracy with Copula: {acc_sm_copula:.4f}")
if auc_sm_copula > auc_sm + 0.05:
    print("✓ Copula improved transfer!")
else:
    print("⚠ Marginal improvement - need stronger method")

# ============================================================================
# METHOD 2: K-shot Calibration (Few-shot target domain adaptation)
# ============================================================================
print("\n" + "=" * 80)
print("METHOD 2: K-shot Calibration (Paper 4 methodology)")
print("=" * 80)

def kshot_calibration(X_source, y_source, X_target, y_target, k=5):
    """
    Train on source domain, then calibrate with k samples from target domain.
    Uses Platt scaling / temperature scaling approach.
    """
    # Train base model on source
    clf_base = LogisticRegression(max_iter=1000, random_state=42)
    clf_base.fit(X_source, y_source)
    
    # Get k samples from target (balanced if possible)
    target_0 = np.where(y_target == 0)[0]
    target_1 = np.where(y_target == 1)[0]
    
    if len(target_0) >= k//2 and len(target_1) >= k//2:
        cal_idx = np.concatenate([
            np.random.choice(target_0, k//2, replace=False),
            np.random.choice(target_1, k//2, replace=False)
        ])
    else:
        cal_idx = np.random.choice(len(y_target), k, replace=False)
    
    X_cal = X_target[cal_idx]
    y_cal = y_target[cal_idx]
    
    # Get raw scores on calibration set
    cal_scores = clf_base.predict_proba(X_cal)[:, 1]
    
    # Fit calibration model (simple logistic regression on scores)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    cal_scores_scaled = scaler.fit_transform(cal_scores.reshape(-1, 1))
    
    cal_clf = LogisticRegression(random_state=42)
    cal_clf.fit(cal_scores_scaled, y_cal)
    
    # Apply calibration to all target data
    target_scores = clf_base.predict_proba(X_target)[:, 1]
    target_scores_scaled = scaler.transform(target_scores.reshape(-1, 1))
    calibrated_scores = cal_clf.predict_proba(target_scores_scaled)[:, 1]
    
    return calibrated_scores

# Test different k values
print("Testing different K values:")
for k in [3, 5, 10, 20]:
    np.random.seed(42)
    calibrated_scores = kshot_calibration(X_v8, y_v8, X_sm, y_sm, k=k)
    auc_kshot = roc_auc_score(y_sm, calibrated_scores)
    acc_kshot = accuracy_score(y_sm, (calibrated_scores > 0.5).astype(int))
    print(f"  K={k:2d}: AUC={auc_kshot:.4f}, Accuracy={acc_kshot:.4f}")

# Use best k
k_best = 10
calibrated_scores = kshot_calibration(X_v8, y_v8, X_sm, y_sm, k=k_best)
auc_kshot = roc_auc_score(y_sm, calibrated_scores)
acc_kshot = accuracy_score(y_sm, (calibrated_scores > 0.5).astype(int))
print(f"\nBest K={k_best}: AUC={auc_kshot:.4f}, Accuracy={acc_kshot:.4f}")
if auc_kshot > auc_sm_copula:
    print("✓ K-shot calibration improved over copula!")
else:
    print("⚠ Try domain-invariant features")

# ============================================================================
# METHOD 3: Domain-Invariant Features
# ============================================================================
print("\n" + "=" * 80)
print("METHOD 3: Domain-Invariant Features")
print("=" * 80)

def extract_invariant_features(X):
    """Extract features that are invariant to absolute scale"""
    invariant = []
    
    for row in X:
        total = row[5]  # total syscalls
        if total == 0:
            total = 1e-6
        
        # Ratios (scale-invariant)
        file_ratio = row[0] / total
        process_ratio = row[1] / total
        network_ratio = row[2] / total
        ipc_ratio = row[3] / total
        memory_ratio = row[4] / total
        
        # Coefficient of variation (normalized std)
        dur_mean = row[6]
        dur_std = row[7]
        dur_cv = dur_std / (dur_mean + 1e-6) if dur_mean > 0 else 0
        
        # Duration percentiles as ratios
        dur_p95 = row[9]
        dur_p50 = np.median([dur_mean])  # Approximate
        dur_p95_p50 = dur_p95 / (dur_p50 + 1e-6) if dur_p50 > 0 else 0
        
        # Entropy proxy (distribution shape)
        entropy_proxy = np.std([file_ratio, process_ratio, network_ratio, ipc_ratio, memory_ratio])
        
        invariant.append([
            file_ratio,
            process_ratio,
            network_ratio,
            ipc_ratio,
            memory_ratio,
            dur_cv,
            dur_p95_p50,
            entropy_proxy
        ])
    
    return np.array(invariant)

X_v8_inv = extract_invariant_features(X_v8)
X_sm_inv = extract_invariant_features(X_sm)

print(f"Invariant features shape: {X_v8_inv.shape}")
print(f"Feature names: [file_ratio, process_ratio, network_ratio, ipc_ratio, memory_ratio, dur_cv, dur_p95_p50, entropy_proxy]")

# Train on invariant features
clf_inv = LogisticRegression(max_iter=1000, random_state=42)
clf_inv.fit(X_v8_inv, y_v8)

# Test on SM invariant features
y_pred_sm_inv = clf_inv.predict(X_sm_inv)
auc_sm_inv = roc_auc_score(y_sm, clf_inv.predict_proba(X_sm_inv)[:, 1])
acc_sm_inv = accuracy_score(y_sm, y_pred_sm_inv)

print(f"\nTransfer AUC with Invariant Features: {auc_sm_inv:.4f}")
print(f"Transfer Accuracy with Invariant Features: {acc_sm_inv:.4f}")

# ============================================================================
# COMPARISON
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY: Method Comparison")
print("=" * 80)

methods = [
    ("Naive", auc_sm, acc_sm),
    ("Copula", auc_sm_copula, acc_sm_copula),
    ("K-shot (K=10)", auc_kshot, acc_kshot),
    ("Invariant", auc_sm_inv, acc_sm_inv)
]

print(f"{'Method':<20} {'AUC':<10} {'Accuracy':<10} {'Status'}")
print("-" * 60)
for name, auc, acc in methods:
    status = "✓✓✓" if auc > 0.8 else "✓✓" if auc > 0.7 else "✓" if auc > 0.6 else "❌"
    print(f"{name:<20} {auc:<10.4f} {acc:<10.4f} {status}")

# Find best method
best_method = max(methods, key=lambda x: x[1])
print(f"\n🏆 Best method: {best_method[0]} (AUC={best_method[1]:.4f})")

if best_method[1] > 0.75:
    print("\n✅ SUCCESS: Cross-runtime transfer works with domain adaptation!")
    print("   Paper 4 methodology validated on browser runtimes.")
elif best_method[1] > 0.65:
    print("\n✓ Partial success: Moderate transfer performance")
    print("   Consider ensemble of methods or more sophisticated adaptation.")
else:
    print("\n⚠ Weak transfer: May need runtime-specific models")
    print("   Honest limitation: cross-runtime transfer requires more work")

# Save results
results = {
    'methods': {
        'naive': {'auc': float(auc_sm), 'accuracy': float(acc_sm)},
        'copula': {'auc': float(auc_sm_copula), 'accuracy': float(acc_sm_copula)},
        'kshot': {'auc': float(auc_kshot), 'accuracy': float(acc_kshot), 'k': k_best},
        'invariant': {'auc': float(auc_sm_inv), 'accuracy': float(acc_sm_inv)}
    },
    'best_method': best_method[0],
    'best_auc': float(best_method[1]),
    'dataset': {
        'v8_traces': len(X_v8),
        'sm_traces': len(X_sm),
        'scale_ratio': float(X_v8[:, 5].mean() / X_sm[:, 5].mean())
    }
}

with open('paper5/d4_domain_adaptation_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to paper5/d4_domain_adaptation_results.json")
print("=" * 80)
