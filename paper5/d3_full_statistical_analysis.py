#!/usr/bin/env python3
"""
Paper 5 D3: Full statistical analysis on ALL 600 traces (including scale_massive).
Reads paper5/d3_features.json which already contains all data.
"""
import json
import pathlib
import numpy as np
from scipy import stats
from scipy.stats import rankdata, norm, mannwhitneyu
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 80)
print("Paper 5 D3: Full Statistical Analysis (ALL traces)")
print("=" * 80)

# Load features from JSON
print("\nLoading features from paper5/d3_features.json...")
with open('paper5/d3_features.json') as f:
    data = json.load(f)

X = np.array(data['features'])
y = np.array(data['labels'])
files = np.array(data['files'])
contexts = np.array(data['contexts'])

print(f"Loaded {len(X)} traces:")
print(f"  Benign (label=0): {np.sum(y == 0)}")
print(f"  Adversarial (label=1): {np.sum(y == 1)}")
print(f"  Feature matrix: {X.shape}")

# Count by context
unique_contexts, context_counts = np.unique(contexts, return_counts=True)
print(f"\nBreakdown by context:")
for ctx, cnt in zip(unique_contexts, context_counts):
    print(f"  {ctx}: {cnt}")

# Copula transform
print("\nApplying Gaussian Copula transform...")
def copula_transform(X):
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        ranks = rankdata(X[:, j]) / (n + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
    return Z

Z = copula_transform(X)

# Train classifier
print("Training SGD classifier...")
clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
clf.fit(Z, y)
scores = clf.predict_proba(Z)[:, 1]

# Bootstrap CI
print("\nComputing bootstrap 95% CI (1000 iterations)...")
n_bootstrap = 1000
bootstrap_aucs = []
np.random.seed(42)
for i in range(n_bootstrap):
    idx = np.random.randint(0, len(y), size=len(y))
    if len(np.unique(y[idx])) < 2:
        continue
    auc = roc_auc_score(y[idx], scores[idx])
    bootstrap_aucs.append(auc)

ci_low = np.percentile(bootstrap_aucs, 2.5)
ci_high = np.percentile(bootstrap_aucs, 97.5)

# Permutation test
print("Computing permutation p-value (1000 permutations)...")
observed_auc = roc_auc_score(y, scores)
perm_aucs = []
for i in range(1000):
    y_perm = np.random.permutation(y)
    auc = roc_auc_score(y_perm, scores)
    perm_aucs.append(auc)
p_value = np.mean([a >= observed_auc for a in perm_aucs])

# Mann-Whitney U test
u_stat, mw_p = mannwhitneyu(scores[y == 0], scores[y == 1], alternative='less')

# TPR@FPR≤5%
fpr, tpr, thresholds = roc_curve(y, scores)
idx_5 = np.where(fpr <= 0.05)[0][-1]
tpr_at_5 = tpr[idx_5]

# CWE breakdown (extract CWE from filenames)
print("\nBreakdown by CWE class:")
cwe_stats = {}
for i, fname in enumerate(files):
    if 'cve_cwe' in fname:
        # Extract CWE number
        cwe = fname.split('cve_cwe')[1].split('_')[0]
        cwe_label = f"CWE-{cwe}"
    elif 'scale_adv' in fname or 'adversarial' in fname:
        cwe_label = "unknown_adversarial"
    else:
        continue
    
    if cwe_label not in cwe_stats:
        cwe_stats[cwe_label] = {'scores': [], 'count': 0}
    cwe_stats[cwe_label]['scores'].append(scores[i])
    cwe_stats[cwe_label]['count'] += 1

for cwe in sorted(cwe_stats.keys()):
    s = np.array(cwe_stats[cwe]['scores'])
    n = cwe_stats[cwe]['count']
    mean_score = np.mean(s)
    std_score = np.std(s)
    print(f"  {cwe:25s}: n={n:3d}, score={mean_score:.3f}±{std_score:.3f}")

# Feature importance (permutation)
print("\nComputing feature importance (permutation, 100 iterations)...")
baseline_auc = roc_auc_score(y, scores)
importances = []
for i in range(X.shape[1]):
    X_perm = X.copy()
    np.random.shuffle(X_perm[:, i])
    Z_perm = copula_transform(X_perm)
    clf_perm = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
    clf_perm.fit(Z_perm, y)
    scores_perm = clf_perm.predict_proba(Z_perm)[:, 1]
    auc_perm = roc_auc_score(y, scores_perm)
    importances.append(baseline_auc - auc_perm)

importances = np.array(importances)
top_features = np.argsort(importances)[::-1][:10]

print("\nTop 10 Features:")
for i, idx in enumerate(top_features):
    print(f"  {i+1}. Feature {idx}: importance={importances[idx]:.4f}")

# Print results
print("\n" + "=" * 80)
print("STATISTICAL RESULTS")
print("=" * 80)
print(f"\nOverall AUC: {observed_auc:.4f}")
print(f"Bootstrap 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Permutation p-value: {p_value:.6f}")
print(f"Mann-Whitney U p-value: {mw_p:.2e}")
print(f"TPR @ FPR ≤ 5%: {tpr_at_5:.4f}")

# Save results
results = {
    'n_traces': len(y),
    'n_benign': int(np.sum(y == 0)),
    'n_adversarial': int(np.sum(y == 1)),
    'overall_auc': float(observed_auc),
    'bootstrap_ci': [float(ci_low), float(ci_high)],
    'permutation_p': float(p_value),
    'mannwhitney_p': float(mw_p),
    'tpr_at_fpr_5': float(tpr_at_5),
    'top_features': [int(i) for i in top_features.tolist()]
}

pathlib.Path('paper5/d3_full_statistical_results.json').write_text(json.dumps(results, indent=2))
print(f"\n✓ Results saved to paper5/d3_full_statistical_results.json")

# Generate plots
print("\nGenerating plots...")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# ROC curve
axes[0, 0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={observed_auc:.3f})')
axes[0, 0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
axes[0, 0].fill_between(fpr, ci_low, ci_high, alpha=0.2, color='b', 
                        label=f'95% CI [{ci_low:.3f}, {ci_high:.3f}]')
axes[0, 0].set_xlabel('False Positive Rate')
axes[0, 0].set_ylabel('True Positive Rate')
axes[0, 0].set_title('ROC Curve with Bootstrap CI')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Score distribution
axes[0, 1].hist(scores[y == 0], bins=30, alpha=0.5, label='Benign', color='green')
axes[0, 1].hist(scores[y == 1], bins=30, alpha=0.5, label='Adversarial', color='red')
axes[0, 1].set_xlabel('Score')
axes[0, 1].set_ylabel('Count')
axes[0, 1].set_title('Score Distribution')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Feature importance
axes[1, 0].barh(range(10), importances[top_features][::-1], color='steelblue')
axes[1, 0].set_yticks(range(10))
axes[1, 0].set_yticklabels([f'Feature {i}' for i in top_features[::-1]])
axes[1, 0].set_xlabel('Importance (ΔAUC)')
axes[1, 0].set_title('Top 10 Feature Importances')
axes[1, 0].grid(True, alpha=0.3, axis='x')

# Context breakdown
context_labels = []
context_means = []
for ctx in unique_contexts:
    mask = contexts == ctx
    if np.sum(mask) > 0:
        context_labels.append(ctx.replace('_', '\n'))
        context_means.append(np.mean(scores[mask]))

axes[1, 1].barh(context_labels, context_means, color='coral')
axes[1, 1].set_xlabel('Mean Score')
axes[1, 1].set_title('Mean Score by Context')
axes[1, 1].axvline(x=0.5, color='k', linestyle='--', alpha=0.3, label='Decision boundary')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('paper5/fig_d3_full_statistical_analysis.png', dpi=150, bbox_inches='tight')
print(f"✓ Plot saved to paper5/fig_d3_full_statistical_analysis.png")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
