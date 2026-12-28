#!/usr/bin/env python3
"""Paper 5 D3: Full analysis — scores, CV, optimal threshold, per-category."""
import json, pathlib, numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, roc_curve
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt

# ── Load traces ──
BENIGN_DIR = pathlib.Path("data/raw_v8")
ADVERSARIAL_DIR = pathlib.Path("data/raw_v8_adversarial")

def load_traces(directory, label):
    traces = []
    for f in sorted(directory.glob("*.json")):
        with open(f) as fh:
            session = json.load(fh)
        session['label'] = label
        traces.append(session)
    return traces

benign_traces = load_traces(BENIGN_DIR, 0)
adversarial_traces = load_traces(ADVERSARIAL_DIR, 1)
all_traces = benign_traces + adversarial_traces

print(f"Loaded {len(benign_traces)} benign + {len(adversarial_traces)} adversarial = {len(all_traces)} total")

# ── Runtime feature extraction (30-dim K01A-runtime) ──
def extract_runtime_features(session):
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
trace_ids = [t['session_id'] for t in all_traces]
categories = [t.get('manifest', {}).get('category', 'benign') for t in all_traces]

print(f"Feature matrix shape: {X.shape}")
print(f"Labels: {np.sum(y==0)} benign, {np.sum(y==1)} adversarial")

# ── Copula transform ──
print("\nApplying Gaussian Copula transform...")
def copula_transform(X):
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        ranks = rankdata(X[:, j]) / (n + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1-1e-9))
    return Z

Z = copula_transform(X)

# ── Stratified 5-fold CV ──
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
    
    fpr_curve, tpr_curve, thresholds = roc_curve(y_test, scores)
    j_scores = tpr_curve - fpr_curve
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    tpr_opt = tpr_curve[optimal_idx]
    fpr_opt = fpr_curve[optimal_idx]
    cv_tprs.append(tpr_opt)
    cv_fprs.append(fpr_opt)
    
    print(f"Fold {fold+1}: AUC={auc:.4f}, TPR@optimal={tpr_opt:.4f}, FPR@optimal={fpr_opt:.4f}, threshold={optimal_threshold:.4f}")

print(f"\nCV AUC: {np.mean(cv_aucs):.4f} ± {np.std(cv_aucs):.4f}")
print(f"CV TPR@optimal: {np.mean(cv_tprs):.4f} ± {np.std(cv_tprs):.4f}")
print(f"CV FPR@optimal: {np.mean(cv_fprs):.4f} ± {np.std(cv_fprs):.4f}")

# ── Final model on full data ──
print("\n" + "=" * 70)
print("FINAL MODEL (full data)")
print("=" * 70)

clf = SGDClassifier(loss='log_loss', max_iter=1000, alpha=1e-4, random_state=42)
clf.fit(Z, y)
scores = clf.predict_proba(Z)[:, 1]

np.savez('paper5/d3_scores.npz', scores=scores, y=y, trace_ids=trace_ids, categories=categories)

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

print(f"\n{'=' * 70}")
print("PER-CATEGORY BREAKDOWN")
print("=" * 70)

for trace_id, score, label, cat in zip(trace_ids, scores, y, categories):
    label_str = 'ADV' if label == 1 else 'BEN'
    print(f"  {trace_id:40s} cat={cat:12s} score={score:.4f} label={label_str}")

# ── Plot score distribution (FIXED: handle constant scores) ──
plt.figure(figsize=(10, 6))

# Check if scores are constant
if len(np.unique(benign_scores)) > 1:
    plt.hist(benign_scores, bins='auto', alpha=0.5, label='Benign', color='blue', edgecolor='black')
else:
    # All benign scores are the same — draw vertical line
    plt.axvline(benign_scores[0], color='blue', linewidth=3, label=f'Benign (all={benign_scores[0]:.4f})')

if len(np.unique(adversarial_scores)) > 1:
    plt.hist(adversarial_scores, bins='auto', alpha=0.5, label='Adversarial', color='red', edgecolor='black')
else:
    # All adversarial scores are the same — draw vertical line
    plt.axvline(adversarial_scores[0], color='red', linewidth=3, label=f'Adversarial (all={adversarial_scores[0]:.4f})')

plt.axvline(optimal_threshold, color='black', linestyle='--', linewidth=2, label=f'Optimal threshold={optimal_threshold:.3f}')
plt.xlabel('Score')
plt.ylabel('Count')
plt.title('Score Distribution: Benign vs Adversarial (V8 Runtime)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('paper5/fig_d3_score_distribution.png', dpi=150)
print(f"\n✓ Score distribution plot saved to paper5/fig_d3_score_distribution.png")

# ── Save results ──
results = {
    'cv': {
        'AUC_mean': float(np.mean(cv_aucs)), 'AUC_std': float(np.std(cv_aucs)),
        'TPR_optimal_mean': float(np.mean(cv_tprs)), 'TPR_optimal_std': float(np.std(cv_tprs)),
        'FPR_optimal_mean': float(np.mean(cv_fprs)), 'FPR_optimal_std': float(np.std(cv_fprs)),
    },
    'final': {
        'AUC': float(roc_auc_score(y, scores)),
        'optimal_threshold': float(optimal_threshold),
        'TPR_at_optimal': float(tpr_opt),
        'FPR_at_optimal': float(fpr_opt),
        'benign_score_mean': float(benign_scores.mean()),
        'adversarial_score_mean': float(adversarial_scores.mean()),
    },
    'n_benign': int(np.sum(y==0)), 'n_adversarial': int(np.sum(y==1)),
    'n_total': len(y),
}

with open('paper5/d3_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to paper5/d3_results.json")
print(f"\n{'=' * 70}")
print("SUMMARY")
print(f"{'=' * 70}")
print(f"CV AUC: {results['cv']['AUC_mean']:.4f} ± {results['cv']['AUC_std']:.4f}")
print(f"Final AUC: {results['final']['AUC']:.4f}")
print(f"Optimal threshold: {results['final']['optimal_threshold']:.4f}")
print(f"TPR@optimal: {results['final']['TPR_at_optimal']:.4f}")
print(f"FPR@optimal: {results['final']['FPR_at_optimal']:.4f}")
