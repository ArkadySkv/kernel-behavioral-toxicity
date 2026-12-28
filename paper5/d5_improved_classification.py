#!/usr/bin/env python3
"""
Paper 5 D5: Improved Multiclass Classification
Multiple classifiers + confusion matrix + feature importance + diagnostics
"""
import json
import re
import pathlib
import numpy as np
import warnings
from collections import Counter
from scipy.stats import rankdata, norm

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ─── CWE → Category mapping ───
CWE_CATEGORIES = {
    'CWE-94': 'code_exec', 'CWE-79': 'code_exec',
    'adv_cookie_theft_fetch': 'data_exfil', 'adv_session_storage_exfil': 'data_exfil',
    'adv_skimmer_data_exfil': 'data_exfil', 'adv_form_autofill_steal': 'data_exfil',
    'adv_password_field_monitor': 'data_exfil', 'CWE-200': 'data_exfil', 'CWE-522': 'data_exfil',
    'adv_base64_exec': 'obfuscation', 'adv_hex_encoding': 'obfuscation',
    'adv_string_split_obfuscation': 'obfuscation', 'adv_timing_mimicry': 'obfuscation',
    'adv_webdriver_hide': 'obfuscation', 'adv_human_like_browsing': 'obfuscation',
    'adv_fingerprint_spoof': 'obfuscation',
    'adv_eval_chain_depth': 'persistence', 'adv_script_tag_injection': 'persistence',
    'adv_iframe_injection': 'persistence', 'adv_websocket_c2': 'persistence',
    'adv_beacon_polling': 'persistence', 'adv_event_listener_spy': 'persistence',
    'adv_dom_manipulation_burst': 'persistence',
    'adv_crypto_miner': 'resource_abuse', 'adv_keylogger_pattern': 'resource_abuse',
    'CWE-400': 'resource_abuse',
    'CWE-918': 'protocol_abuse', 'CWE-1021': 'protocol_abuse',
    'CWE-1321': 'protocol_abuse', 'CWE-502': 'protocol_abuse', 'CWE-330': 'protocol_abuse',
}

print("=" * 80)
print("Paper 5 D5: IMPROVED Multiclass Classification")
print("=" * 80)

# ─── Load data ───
with open('paper5/d3_features.json') as f:
    raw = json.load(f)

def fk(d, base):
    for k in d:
        if k.strip() == base: return k
    return base

X_all = np.array(raw[fk(raw, 'features')])
y_all = np.array(raw[fk(raw, 'labels')])
files_all = [f.strip() for f in raw[fk(raw, 'files')]]
contexts_all = [c.strip() for c in raw[fk(raw, 'contexts')]]

# ─── Filter to adversarial + label ───
coarse_labels = []
valid_idx = []

for i, (fname, ctx, label) in enumerate(zip(files_all, contexts_all, y_all)):
    if label != 1:
        continue
    cat = None
    m = re.search(r'cwe(\d+)', fname)
    if m:
        cat = CWE_CATEGORIES.get(f'CWE-{m.group(1)}')
    else:
        for key, val in CWE_CATEGORIES.items():
            if key in fname:
                cat = val
                break
    if cat:
        coarse_labels.append(cat)
        valid_idx.append(i)

X = X_all[valid_idx]
y_str = np.array(coarse_labels)
unique_cats = sorted(set(y_str))
cat_to_int = {c: i for i, c in enumerate(unique_cats)}
y = np.array([cat_to_int[c] for c in y_str])

print(f"\nDataset: {len(X)} adversarial traces, {len(unique_cats)} classes")
for c in unique_cats:
    print(f"  {c}: {np.sum(y_str == c)} traces")

# ─── Feature transforms ───
def copula(X):
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        r = rankdata(X[:, j]) / (len(X) + 1)
        Z[:, j] = norm.ppf(np.clip(r, 1e-9, 1 - 1e-9))
    return Z

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_copula = copula(X)

# ─── Classifiers to test ───
classifiers = {
    'LogReg (copula)': LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    'LogReg (scaled)': LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42),
    'SVM-RBF (scaled)': SVC(kernel='rbf', probability=True, random_state=42, C=10, gamma='scale'),
}

data_for_clf = {
    'LogReg (copula)': X_copula,
    'LogReg (scaled)': X_scaled,
    'RandomForest': X,
    'GradientBoosting': X,
    'SVM-RBF (scaled)': X_scaled,
}

# ─── 5-fold CV for each classifier ───
print("\n" + "=" * 80)
print("5-FOLD CROSS-VALIDATION COMPARISON")
print("=" * 80)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for clf_name, clf in classifiers.items():
    X_data = data_for_clf[clf_name]
    f1s = []
    aucs = []
    
    for tr, te in skf.split(X_data, y):
        from sklearn.base import clone
        c = clone(clf)
        c.fit(X_data[tr], y[tr])
        pred = c.predict(X_data[te])
        proba = c.predict_proba(X_data[te])
        
        f1 = f1_score(y[te], pred, average='macro')
        f1s.append(f1)
        
        # One-vs-rest AUC
        try:
            auc_val = roc_auc_score(y[te], proba, multi_class='ovr', average='macro')
            aucs.append(auc_val)
        except:
            aucs.append(0.0)
    
    results[clf_name] = {
        'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
        'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs)
    }
    print(f"  {clf_name:25s}: macro-F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}, "
          f"AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

# ─── Best classifier detailed analysis ───
best_clf_name = max(results, key=lambda k: results[k]['f1_mean'])
best_X = data_for_clf[best_clf_name]
print(f"\n🏆 Best classifier: {best_clf_name} (F1={results[best_clf_name]['f1_mean']:.4f})")

print("\n" + "=" * 80)
print(f"DETAILED ANALYSIS: {best_clf_name}")
print("=" * 80)

# Train final model on all data
best_clf = classifiers[best_clf_name]
best_clf.fit(best_X, y)
y_pred = best_clf.predict(best_X)

# Classification report
print("\nClassification Report (full data):")
print(classification_report(y, y_pred, target_names=unique_cats))

# Confusion matrix
print("\nConfusion Matrix (rows=true, cols=predicted):")
cm = confusion_matrix(y, y_pred)
cm_df = cm.copy()

# Print with labels
header = "            " + "".join(f"{c[:8]:>10s}" for c in unique_cats)
print(header)
for i, cat in enumerate(unique_cats):
    row = f"{cat[:12]:>12s}" + "".join(f"{cm[i,j]:10d}" for j in range(len(unique_cats)))
    print(row)

# ─── Feature importance (RandomForest-based) ───
print("\n" + "=" * 80)
print("FEATURE IMPORTANCE (RandomForest on raw features)")
print("=" * 80)

rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)
rf.fit(X, y)
importances = rf.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

feature_names = [
    'interval_med', 'interval_mad', 'censor_frac', 'cv', 'skew', 'kurt',
    'autocorr', 'H_rank', 'q90_q50', 'q75_q50', 'q50_q10',
    'call_cv', 'call_skew', 'call_kurt', 'call_autocorr', 'call_H',
    'call_q90_q50', 'call_q75_q50', 'call_q50_q10',
    'irq_ratio', 'mem_read', 'n_events', 'n_gc', 'n_call',
    'ts_mean', 'ts_std', 'interval_med2', 'interval_p95',
    'duration', 'hash_feat'
]

print("\nTop 15 features:")
for i in range(min(15, len(sorted_idx))):
    idx = sorted_idx[i]
    name = feature_names[idx] if idx < len(feature_names) else f'feature_{idx}'
    print(f"  {i+1:2d}. {name:20s}: {importances[idx]:.4f}")

# ─── Per-class diagnostic ───
print("\n" + "=" * 80)
print("PER-CLASS DIAGNOSTIC")
print("=" * 80)

for i, cat in enumerate(unique_cats):
    mask = y == i
    n_total = np.sum(mask)
    n_correct = np.sum(y_pred[mask] == i)
    accuracy = n_correct / n_total if n_total > 0 else 0
    
    # Where do misclassified go?
    misclass = y_pred[mask] != i
    if np.any(misclass):
        misclass_as = Counter(y_str[mask][misclass])
        top_confused = misclass_as.most_common(3)
    else:
        top_confused = []
    
    # Feature statistics for this class
    class_features = X[mask]
    feat_mean = np.mean(class_features, axis=0)
    feat_std = np.std(class_features, axis=0)
    
    status = "✅" if accuracy > 0.8 else "⚠️" if accuracy > 0.5 else "❌"
    print(f"\n{status} {cat} (n={n_total}, accuracy={accuracy:.2f}):")
    if top_confused:
        print(f"   Misclassified as: {top_confused}")
    
    # Top 3 distinguishing features (highest absolute mean vs global mean)
    global_mean = np.mean(X, axis=0)
    diff = np.abs(feat_mean - global_mean)
    top_feats = np.argsort(diff)[::-1][:3]
    print(f"   Top distinguishing features:")
    for fi in top_feats:
        name = feature_names[fi] if fi < len(feature_names) else f'feature_{fi}'
        print(f"     {name}: mean={feat_mean[fi]:.2f} vs global={global_mean[fi]:.2f} (diff={diff[fi]:.2f})")

# ─── Save confusion matrix plot ───
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=unique_cats, yticklabels=unique_cats, ax=ax)
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
ax.set_title(f'Confusion Matrix — {best_clf_name}')
plt.tight_layout()
plt.savefig('paper5/fig_confusion_matrix.png', dpi=150)
print(f"\n✓ Saved: paper5/fig_confusion_matrix.png")

# ─── Save feature importance plot ───
fig2, ax2 = plt.subplots(figsize=(10, 8))
top_n = 15
ax2.barh(range(top_n), importances[sorted_idx[:top_n]][::-1], color='steelblue')
ax2.set_yticks(range(top_n))
ax2.set_yticklabels([feature_names[i] if i < len(feature_names) else f'f{i}'
                      for i in sorted_idx[:top_n]][::-1])
ax2.set_xlabel('Importance')
ax2.set_title('Top 15 Feature Importances (RandomForest)')
plt.tight_layout()
plt.savefig('paper5/fig_feature_importance.png', dpi=150)
print(f"✓ Saved: paper5/fig_feature_importance.png")

# ─── Save results ───
out = {
    'classifier_comparison': results,
    'best_classifier': best_clf_name,
    'best_f1': float(results[best_clf_name]['f1_mean']),
    'n_traces': len(X),
    'n_classes': len(unique_cats),
    'class_counts': {c: int(np.sum(y_str == c)) for c in unique_cats}
}
pathlib.Path('paper5/d5_improved_results.json').write_text(json.dumps(out, indent=2))
print(f"✓ Saved: paper5/d5_improved_results.json")
print("\n" + "=" * 80)
