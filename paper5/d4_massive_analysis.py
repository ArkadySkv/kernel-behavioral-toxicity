#!/usr/bin/env python3
"""Paper 5 D4: Massive scale analysis (1000 traces).
100 benign + 400 adversarial = 500 traces (or 1000 if you ran scale to 1000)
Binary detection + multiclass CWE classification + statistical tests."""
import json
import pathlib
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, roc_curve
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt

# Load traces from scale_massive directory
SCALE_DIR = pathlib.Path("data/scale_massive")

def load_traces(directory):
    """Load all traces from directory."""
    traces = []
    for f in sorted(directory.glob("*.json")):
        with open(f) as fh:
            session = json.load(fh)
        
        # Parse session_id to determine label
        session_id = f.stem
        if session_id.startswith("benign"):
            session['label'] = 0
            session['category'] = 'benign'
        elif session_id.startswith("adv_cwe"):
            session['label'] = 1
            # Extract CWE class
            cwe = session_id.split("_")[1]  # "cwe94" -> "94"
            session['category'] = cwe
        else:
            continue
        
        traces.append(session)
    return traces

print("Loading traces from data/scale_massive...")
all_traces = load_traces(SCALE_DIR)

benign_count = sum(1 for t in all_traces if t['label'] == 0)
adv_count = sum(1 for t in all_traces if t['label'] == 1)

print(f"Loaded {len(all_traces)} traces:")
print(f"  Benign: {benign_count}")
print(f"  Adversarial: {adv_count}")

# Extract features (30-dim K01A-runtime)
def extract_runtime_features(session):
    """Extract 30 features from runtime trace."""
    events = session.get('events', [])
    if not events:
        return np.zeros(30)
    
    events = sorted(events, key=lambda e: e.get('ts', 0))
    timestamps = np.array([e['tau'] for e in events])
    
    gc_names = {'V8.GCScavenger', 'V8.GCMarkSweepCompact', 'V8.GCIncrementalMarking',
                'BlinkGC.Collection', 'BlinkGC.Sweep'}
    call_names = {'FunctionCall', 'EventDispatch', 'TimerFire',
                  'EvaluateScript', 'CompileScript', 'RequestAnimationFrame'}
    
    gc_events = [e for e in events if e.get('name', '') in gc_names]
    call_events = [e for e in events if e.get('name', '') in call_names]
    
    call_times = sorted([e['ts'] for e in call_events])
    gc_times = sorted([e['ts'] for e in gc_events])
    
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
    
    if len(timestamps) >= 2:
        intervals = np.diff(timestamps)
        intervals = intervals[intervals > 0]
        log_intervals = np.log1p(intervals)
    else:
        log_intervals = np.array([0.0])
    
    if len(log_intervals) > 0:
        med = np.median(log_intervals)
        mad = 1.4826 * np.median(np.abs(log_intervals - med))
        mask = np.abs(log_intervals - med) <= 3 * mad
        censored_intervals = log_intervals[mask]
    else:
        med, mad, censored_intervals = 0.0, 0.0, log_intervals
    
    if len(censored_intervals) >= 2:
        cv = np.std(censored_intervals) / (np.mean(censored_intervals) + 1e-9)
        skew = np.mean(((censored_intervals - np.mean(censored_intervals)) / (np.std(censored_intervals) + 1e-9))**3)
        kurt = np.mean(((censored_intervals - np.mean(censored_intervals)) / (np.std(censored_intervals) + 1e-9))**4)
        autocorr = np.corrcoef(censored_intervals[:-1], censored_intervals[1:])[0, 1] if len(censored_intervals) >= 3 else 0.0
        ranks = rankdata(censored_intervals)
        rank_probs = ranks / len(ranks)
        H_rank = -np.sum(rank_probs * np.log2(rank_probs + 1e-9))
        q10, q50, q75, q90 = np.percentile(censored_intervals, [10, 50, 75, 90])
        q90_q50 = q90 / (q50 + 1e-9)
        q75_q50 = q75 / (q50 + 1e-9)
        q50_q10 = q50 / (q10 + 1e-9)
    else:
        cv, skew, kurt, autocorr, H_rank = 0.0, 0.0, 0.0, 0.0, 0.0
        q90_q50, q75_q50, q50_q10 = 1.0, 1.0, 1.0
    
    call_intervals = np.diff(call_times) if len(call_times) >= 2 else np.array([0.0])
    call_intervals = call_intervals[call_intervals > 0]
    if len(call_intervals) >= 2:
        call_cv = np.std(call_intervals) / (np.mean(call_intervals) + 1e-9)
        call_skew = np.mean(((call_intervals - np.mean(call_intervals)) / (np.std(call_intervals) + 1e-9))**3)
        call_kurt = np.mean(((call_intervals - np.mean(call_intervals)) / (np.std(call_intervals) + 1e-9))**4)
        call_autocorr = np.corrcoef(call_intervals[:-1], call_intervals[1:])[0, 1] if len(call_intervals) >= 3 else 0.0
        call_H = -np.sum((rankdata(call_intervals)/len(call_intervals)) * np.log2(rankdata(call_intervals)/len(call_intervals) + 1e-9))
        call_q10, call_q50, call_q75, call_q90 = np.percentile(call_intervals, [10, 50, 75, 90])
        call_q90_q50 = call_q90 / (call_q50 + 1e-9)
        call_q75_q50 = call_q75 / (call_q50 + 1e-9)
        call_q50_q10 = call_q50 / (call_q10 + 1e-9)
    else:
        call_cv, call_skew, call_kurt, call_autocorr, call_H = 0.0, 0.0, 0.0, 0.0, 0.0
        call_q90_q50, call_q75_q50, call_q50_q10 = 1.0, 1.0, 1.0
    
    irq_ratio = len(gc_events) / (len(events) + 1e-9)
    mem_read = len([e for e in events if 'Compile' in e.get('name', '') or 'Evaluate' in e.get('name', '')])
    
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
        session.get('duration_s', 0),
        hash(session.get('session_id', '')) % 1000 / 1000.0
    ])

print("\nExtracting runtime features...")
X = np.array([extract_runtime_features(t) for t in all_traces])
y = np.array([t['label'] for t in all_traces])
categories = np.array([t['category'] for t in all_traces])

print(f"Feature matrix shape: {X.shape}")
print(f"Labels: {np.bincount(y)}")
print(f"Categories: {np.unique(categories)}")

# Copula transform
print("\nApplying Gaussian Copula transform...")
def copula_transform(X):
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        ranks = rankdata(X[:, j]) / (n + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1-1e-9))
    return Z

Z = copula_transform(X)

# Stratified 5-fold CV
print("\n" + "=" * 70)
print("STRATIFIED 5-FOLD CROSS-VALIDATION")
print("=" * 70)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_aucs = []
cv_fprs = []
cv_tprs = []

for fold, (train_idx, test_idx) in enumerate(skf.split(Z, y)):
    Z_train, Z_test = Z[train_idx], Z[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
    clf.fit(Z_train, y_train)
    
    scores = clf.predict_proba(Z_test)[:, 1]
    auc = roc_auc_score(y_test, scores)
    cv_aucs.append(auc)
    
    # Optimal threshold (Youden's J)
    fpr_curve, tpr_curve, thresholds = roc_curve(y_test, scores)
    j_scores = tpr_curve - fpr_curve
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    tpr_opt = tpr_curve[optimal_idx]
    fpr_opt = fpr_curve[optimal_idx]
    cv_tprs.append(tpr_opt)
    cv_fprs.append(fpr_opt)
    
    print(f"Fold {fold+1}: AUC={auc:.4f}, TPR@optimal={tpr_opt:.4f}, FPR@optimal={fpr_opt:.4f}")

print(f"\nCV AUC: {np.mean(cv_aucs):.4f} ± {np.std(cv_aucs):.4f}")
print(f"CV TPR@optimal: {np.mean(cv_tprs):.4f} ± {np.std(cv_tprs):.4f}")
print(f"CV FPR@optimal: {np.mean(cv_fprs):.4f} ± {np.std(cv_fprs):.4f}")

# Bootstrap CI for AUC
print("\n" + "=" * 70)
print("BOOTSTRAP 95% CI FOR AUC")
print("=" * 70)

n_bootstrap = 1000
bootstrap_aucs = []

for i in range(n_bootstrap):
    idx = np.random.choice(len(y), size=len(y), replace=True)
    if len(np.unique(y[idx])) < 2:
        continue
    
    clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
    clf.fit(Z[idx], y[idx])
    scores = clf.predict_proba(Z[idx])[:, 1]
    auc = roc_auc_score(y[idx], scores)
    bootstrap_aucs.append(auc)

ci_low = np.percentile(bootstrap_aucs, 2.5)
ci_high = np.percentile(bootstrap_aucs, 97.5)
print(f"Bootstrap 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")

# Final model on full data
print("\n" + "=" * 70)
print("FINAL MODEL (full data)")
print("=" * 70)

clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
clf.fit(Z, y)
scores = clf.predict_proba(Z)[:, 1]

benign_scores = scores[y == 0]
adversarial_scores = scores[y == 1]

print(f"\nBenign scores: min={benign_scores.min():.4f}, max={benign_scores.max():.4f}, mean={benign_scores.mean():.4f}")
print(f"Adversarial scores: min={adversarial_scores.min():.4f}, max={adversarial_scores.max():.4f}, mean={adversarial_scores.mean():.4f}")

fpr_curve, tpr_curve, thresholds = roc_curve(y, scores)
j_scores = tpr_curve - fpr_curve
optimal_idx = np.argmax(j_scores)
optimal_threshold = thresholds[optimal_idx]
tpr_opt = tpr_curve[optimal_idx]
fpr_opt = fpr_curve[optimal_idx]

print(f"\nOptimal threshold: {optimal_threshold:.4f}")
print(f"TPR at optimal: {tpr_opt:.4f}")
print(f"FPR at optimal: {fpr_opt:.4f}")

# Multiclass CWE classification
print("\n" + "=" * 70)
print("MULTICLASS CWE CLASSIFICATION (10 classes)")
print("=" * 70)

# Filter to adversarial only
adv_mask = y == 1
Z_adv = Z[adv_mask]
categories_adv = categories[adv_mask]

# Map categories to integers
unique_cats = sorted(set(categories_adv))
cat_to_int = {cat: i for i, cat in enumerate(unique_cats)}
y_adv = np.array([cat_to_int[cat] for cat in categories_adv])

print(f"Adversarial traces: {len(Z_adv)}")
print(f"CWE classes: {len(unique_cats)}")
print(f"Traces per class: {np.bincount(y_adv)}")

# Multiclass CV
skf_multi = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
f1_scores = []

for fold, (train_idx, test_idx) in enumerate(skf_multi.split(Z_adv, y_adv)):
    Z_train, Z_test = Z_adv[train_idx], Z_adv[test_idx]
    y_train, y_test = y_adv[train_idx], y_adv[test_idx]
    
    clf_multi = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
    clf_multi.fit(Z_train, y_train)
    y_pred = clf_multi.predict(Z_test)
    
    f1 = f1_score(y_test, y_pred, average='macro')
    f1_scores.append(f1)
    print(f"Fold {fold+1}: macro-F1={f1:.4f}")

print(f"\nMulticlass macro-F1: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")

# Save results
results = {
    'cv': {
        'AUC_mean': float(np.mean(cv_aucs)),
        'AUC_std': float(np.std(cv_aucs)),
        'AUC_95CI': [float(ci_low), float(ci_high)],
        'TPR_optimal_mean': float(np.mean(cv_tprs)),
        'TPR_optimal_std': float(np.std(cv_tprs)),
        'FPR_optimal_mean': float(np.mean(cv_fprs)),
        'FPR_optimal_std': float(np.std(cv_fprs)),
    },
    'final': {
        'AUC': float(roc_auc_score(y, scores)),
        'optimal_threshold': float(optimal_threshold),
        'TPR_at_optimal': float(tpr_opt),
        'FPR_at_optimal': float(fpr_opt),
        'benign_score_mean': float(benign_scores.mean()),
        'adversarial_score_mean': float(adversarial_scores.mean()),
    },
    'multiclass': {
        'macro_F1_mean': float(np.mean(f1_scores)),
        'macro_F1_std': float(np.std(f1_scores)),
        'n_classes': len(unique_cats),
    },
    'n_benign': int(benign_count),
    'n_adversarial': int(adv_count),
    'n_total': len(y),
}

with open('paper5/d4_massive_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to paper5/d4_massive_results.json")
print(f"\n{'=' * 70}")
print("SUMMARY")
print(f"{'=' * 70}")
print(f"Total traces: {results['n_total']} ({results['n_benign']} benign, {results['n_adversarial']} adversarial)")
print(f"Binary CV AUC: {results['cv']['AUC_mean']:.4f} ± {results['cv']['AUC_std']:.4f}")
print(f"Binary 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Multiclass macro-F1: {results['multiclass']['macro_F1_mean']:.4f} ± {results['multiclass']['macro_F1_std']:.4f}")
