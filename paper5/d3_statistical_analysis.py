#!/usr/bin/env python3
"""
Paper 5 D3: Full Statistical Analysis — Fixed for actual d3_features.json structure.
"""
import json
import re
import pathlib
import warnings
import numpy as np
from collections import Counter
from scipy.stats import rankdata, norm, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')

print("=" * 80)
print("Paper 5 D3: Full Statistical Analysis (FIXED)")
print("=" * 80)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("\n[1/7] Loading data...")
with open('paper5/d3_features.json') as f:
    raw = json.load(f)

def find_key(d, base):
    for k in d:
        if k.strip() == base:
            return k
    return base

X_all = np.array(raw[find_key(raw, 'features')])
y_all = np.array(raw[find_key(raw, 'labels')])
files_all = [f.strip() for f in raw[find_key(raw, 'files')]]
contexts_all = [c.strip() for c in raw[find_key(raw, 'contexts')]]

print(f"  Total traces loaded: {len(X_all)}")
print(f"  Feature shape: {X_all.shape}")
print(f"  Labels: benign={np.sum(y_all==0)}, adversarial={np.sum(y_all==1)}")

# ─────────────────────────────────────────────
# 2. CLASSIFY RUNTIMES & FILTER
# ─────────────────────────────────────────────
print("\n[2/7] Classifying runtimes and filtering zero traces...")

V8_CTXS = {'benign_site', 'adv_blank', 'adv_site', 'cve'}
SM_CTXS = {'scale_benign', 'scale_adv'}

is_v8 = np.array([c in V8_CTXS for c in contexts_all])
is_sm = np.array([c in SM_CTXS for c in contexts_all])

# Filter zero/near-zero traces
nonzero_counts = np.count_nonzero(X_all, axis=1)
valid_mask = nonzero_counts >= 5
filtered_count = np.sum(~valid_mask)

print(f"\n  V8 traces: {np.sum(is_v8)} (valid: {np.sum(is_v8 & valid_mask)})")
print(f"  SM traces: {np.sum(is_sm)} (valid: {np.sum(is_sm & valid_mask)})")
print(f"  Zero/near-zero traces filtered: {filtered_count}")

# Apply filter
X_v8 = X_all[is_v8 & valid_mask]
y_v8 = y_all[is_v8 & valid_mask]
ctx_v8 = [contexts_all[i] for i in range(len(contexts_all)) if is_v8[i] and valid_mask[i]]
files_v8 = [files_all[i] for i in range(len(files_all)) if is_v8[i] and valid_mask[i]]

X_sm = X_all[is_sm & valid_mask]
y_sm = y_all[is_sm & valid_mask]
ctx_sm = [contexts_all[i] for i in range(len(contexts_all)) if is_sm[i] and valid_mask[i]]
files_sm = [files_all[i] for i in range(len(files_all)) if is_sm[i] and valid_mask[i]]

print(f"\n  V8 valid: {len(X_v8)} (benign={np.sum(y_v8==0)}, adv={np.sum(y_v8==1)})")
print(f"  SM valid: {len(X_sm)} (benign={np.sum(y_sm==0)}, adv={np.sum(y_sm==1)})")

# ─────────────────────────────────────────────
# 3. COPULA TRANSFORM
# ─────────────────────────────────────────────
print("\n[3/7] Applying copula transform...")

def copula_transform(X):
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        col = X[:, j]
        if np.std(col) < 1e-12:
            Z[:, j] = 0.0
        else:
            ranks = rankdata(col) / (n + 1)
            Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
    return Z

Z_v8 = copula_transform(X_v8) if len(X_v8) > 0 else np.array([])
Z_sm = copula_transform(X_sm) if len(X_sm) > 0 else np.array([])

# Combined copula for cross-runtime
if len(X_v8) > 0 and len(X_sm) > 0:
    X_combined = np.vstack([X_v8, X_sm])
    Z_combined = copula_transform(X_combined)
    Z_v8_comb = Z_combined[:len(X_v8)]
    Z_sm_comb = Z_combined[len(X_v8):]
else:
    Z_v8_comb = Z_v8
    Z_sm_comb = Z_sm

print("  Copula transform complete.")

# ─────────────────────────────────────────────
# 4. V8 INTERNAL CLASSIFICATION
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("EXPERIMENT 1: V8 Internal Classification (5-fold CV)")
print("=" * 80)

v8_aucs = []
v8_f1s = []

if len(X_v8) >= 10 and len(np.unique(y_v8)) >= 2:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(skf.split(Z_v8, y_v8)):
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(Z_v8[tr], y_v8[tr])
        sc = clf.predict_proba(Z_v8[te])[:, 1]
        pr = clf.predict(Z_v8[te])
        auc = roc_auc_score(y_v8[te], sc)
        f1 = f1_score(y_v8[te], pr, average='macro')
        v8_aucs.append(auc)
        v8_f1s.append(f1)
        print(f"  Fold {fold+1}: AUC={auc:.4f}, macro-F1={f1:.4f}")

    print(f"\n  V8 CV AUC:      {np.mean(v8_aucs):.4f} +/- {np.std(v8_aucs):.4f}")
    print(f"  V8 CV macro-F1: {np.mean(v8_f1s):.4f} +/- {np.std(v8_f1s):.4f}")
else:
    print("  SKIP: insufficient V8 data or single class")

# ─────────────────────────────────────────────
# 5. V8 MULTICLASS CWE CLASSIFICATION
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("EXPERIMENT 2: V8 Multiclass CWE Classification")
print("=" * 80)

# Build CWE labels from filenames
cwe_labels_v8 = []
cwe_X = []
cwe_files = []

for i, (fname, ctx) in enumerate(zip(files_v8, ctx_v8)):
    label = None
    if ctx == 'cve':
        m = re.search(r'cwe(\d+)', fname)
        if m:
            label = f"CWE-{m.group(1)}"
    elif ctx in ('adv_blank', 'adv_site'):
        m = re.search(r'adversarial_(.+?)_\d', fname)
        if m:
            label = f"adv_{m.group(1)}"
        else:
            m = re.search(r'advanced_(.+?)_\d', fname)
            if m:
                label = f"adv_{m.group(1)}"

    if label:
        cwe_labels_v8.append(label)
        cwe_X.append(Z_v8[i])
        cwe_files.append(fname)

cwe_counts = Counter(cwe_labels_v8)
print(f"  Adversarial classes found: {len(cwe_counts)}")
for cwe, cnt in sorted(cwe_counts.items(), key=lambda x: -x[1]):
    print(f"    {cwe}: {cnt} traces")

# Filter to classes with >= 3 samples
valid_classes = {k: v for k, v in cwe_counts.items() if v >= 3}
print(f"\n  Classes with >= 3 samples: {len(valid_classes)}")

if len(valid_classes) >= 2:
    mc_X = []
    mc_y = []
    unique_labels = sorted(valid_classes.keys())
    label_to_int = {l: i for i, l in enumerate(unique_labels)}

    for lbl, x in zip(cwe_labels_v8, cwe_X):
        if lbl in valid_classes:
            mc_X.append(x)
            mc_y.append(label_to_int[lbl])

    mc_X = np.array(mc_X)
    mc_y = np.array(mc_y)

    n_splits = min(5, min(Counter(mc_y).values()))
    if n_splits >= 2:
        skf_mc = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        mc_f1s = []
        for fold, (tr, te) in enumerate(skf_mc.split(mc_X, mc_y)):
            clf_mc = LogisticRegression(max_iter=1000, random_state=42)
            clf_mc.fit(mc_X[tr], mc_y[tr])
            pr = clf_mc.predict(mc_X[te])
            f1 = f1_score(mc_y[te], pr, average='macro')
            mc_f1s.append(f1)
            print(f"  Fold {fold+1}: macro-F1={f1:.4f}")
        print(f"\n  Multiclass macro-F1: {np.mean(mc_f1s):.4f} +/- {np.std(mc_f1s):.4f}")
        print(f"  ({len(valid_classes)} classes, {len(mc_X)} traces)")
    else:
        print("  SKIP: not enough samples per class for CV")
        mc_f1s = []
else:
    print("  SKIP: not enough classes with sufficient samples")
    mc_f1s = []

# ─────────────────────────────────────────────
# 6. SM INTERNAL CLASSIFICATION
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("EXPERIMENT 3: SpiderMonkey Internal Classification")
print("=" * 80)

sm_aucs = []
if len(X_sm) > 0 and len(np.unique(y_sm)) >= 2:
    n_splits_sm = min(5, min(np.bincount(y_sm)))
    skf_sm = StratifiedKFold(n_splits=n_splits_sm, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(skf_sm.split(Z_sm, y_sm)):
        clf_sm = LogisticRegression(max_iter=1000, random_state=42)
        clf_sm.fit(Z_sm[tr], y_sm[tr])
        sc = clf_sm.predict_proba(Z_sm[te])[:, 1]
        auc = roc_auc_score(y_sm[te], sc)
        sm_aucs.append(auc)
        print(f"  Fold {fold+1}: AUC={auc:.4f}")
    print(f"\n  SM CV AUC: {np.mean(sm_aucs):.4f} +/- {np.std(sm_aucs):.4f}")
else:
    print(f"  SKIP: SM valid traces={len(X_sm)}, unique labels={len(np.unique(y_sm)) if len(X_sm) > 0 else 0}")

# ─────────────────────────────────────────────
# 7. CROSS-RUNTIME TRANSFER (V8 -> SM)
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("EXPERIMENT 4: Cross-Runtime Transfer (V8 -> SpiderMonkey)")
print("=" * 80)

xfer_auc = 0.0
ci_lo = ci_hi = 0.0
p_val = 1.0

if len(X_sm) > 0 and len(np.unique(y_sm)) >= 2:
    clf_xfer = LogisticRegression(max_iter=1000, random_state=42)
    clf_xfer.fit(Z_v8_comb, y_v8)
    sm_scores = clf_xfer.predict_proba(Z_sm_comb)[:, 1]

    xfer_auc = roc_auc_score(y_sm, sm_scores)

    # Bootstrap CI
    rng = np.random.default_rng(42)
    boot_aucs = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_sm), len(y_sm))
        if len(np.unique(y_sm[idx])) >= 2:
            boot_aucs.append(roc_auc_score(y_sm[idx], sm_scores[idx]))
    if boot_aucs:
        ci_lo, ci_hi = np.percentile(boot_aucs, [2.5, 97.5])

    # Permutation test
    perm_aucs = []
    for _ in range(1000):
        perm_aucs.append(roc_auc_score(np.random.permutation(y_sm), sm_scores))
    p_val = np.mean([a >= xfer_auc for a in perm_aucs])

    # ROC points
    fpr, tpr, thr = roc_curve(y_sm, sm_scores)
    j_idx = np.argmax(tpr - fpr)
    opt_thr = thr[j_idx]

    print(f"  Transfer AUC:       {xfer_auc:.4f}")
    print(f"  Bootstrap 95% CI:   [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Permutation p:      {p_val:.4f}")
    print(f"  Optimal threshold:  {opt_thr:.4f}")
    print(f"  TPR @ optimal:      {tpr[j_idx]:.4f}")
    print(f"  FPR @ optimal:      {fpr[j_idx]:.4f}")
    print(f"  SM benign score mean:  {sm_scores[y_sm==0].mean():.4f} +/- {sm_scores[y_sm==0].std():.4f}")
    print(f"  SM adv score mean:     {sm_scores[y_sm==1].mean():.4f} +/- {sm_scores[y_sm==1].std():.4f}")
else:
    print("  SKIP: insufficient SM data")

# ─────────────────────────────────────────────
# SUMMARY & SAVE
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"""
Dataset:
  Total traces:    {len(X_all)}
  V8 valid:        {len(X_v8)} ({np.sum(y_v8==0)} ben / {np.sum(y_v8==1)} adv)
  SM valid:        {len(X_sm)} ({np.sum(y_sm==0)} ben / {np.sum(y_sm==1)} adv)
  Filtered (zero): {filtered_count}

Results:
  V8 binary detection:   AUC = {np.mean(v8_aucs):.4f} +/- {np.std(v8_aucs):.4f}
  V8 multiclass CWE:     macro-F1 = {np.mean(mc_f1s):.4f} +/- {np.std(mc_f1s):.4f} ({len(valid_classes)} classes)
  SM internal:           {'AUC = {:.4f} +/- {:.4f}'.format(np.mean(sm_aucs), np.std(sm_aucs)) if sm_aucs else 'N/A'}
  Cross-runtime V8->SM:  AUC = {xfer_auc:.4f} [{ci_lo:.4f}, {ci_hi:.4f}], p={p_val:.4f}

Conclusion:
  {"V8 detection is strong. " if v8_aucs and np.mean(v8_aucs) > 0.85 else "V8 detection needs improvement. "}
  {"Cross-runtime transfer works. " if xfer_auc > 0.75 else "Cross-runtime transfer is weak or N/A." if xfer_auc < 0.01 else "Cross-runtime transfer needs improvement."}
""")

results = {
    'v8_internal_auc': float(np.mean(v8_aucs)) if v8_aucs else None,
    'v8_internal_std': float(np.std(v8_aucs)) if v8_aucs else None,
    'v8_multiclass_f1': float(np.mean(mc_f1s)) if mc_f1s else None,
    'v8_multiclass_classes': len(valid_classes) if 'valid_classes' in dir() else 0,
    'sm_internal_auc': float(np.mean(sm_aucs)) if sm_aucs else None,
    'sm_internal_std': float(np.std(sm_aucs)) if sm_aucs else None,
    'cross_runtime_auc': float(xfer_auc),
    'cross_runtime_ci': [float(ci_lo), float(ci_hi)],
    'cross_runtime_p': float(p_val),
    'n_v8': int(len(X_v8)),
    'n_sm': int(len(X_sm)),
    'n_total': int(len(X_all)),
    'n_filtered': int(filtered_count)
}
pathlib.Path('paper5/d3_statistical_results.json').write_text(json.dumps(results, indent=2))
print("Results saved to paper5/d3_statistical_results.json")
print("=" * 80)
