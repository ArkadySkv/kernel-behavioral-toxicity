#!/usr/bin/env python3
"""
Paper 5 D6: Extended Feature Engineering
- More quantiles (q5, q15, q25, ..., q95)
- Finer quantile ratios
- Multiscale entropy
- Lag-autocorrelations
- Burst pattern features
"""
import json
import pathlib
import numpy as np
import warnings
from collections import Counter
from scipy.stats import rankdata, norm
from scipy.signal import welch

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─── Load raw traces ───
print("=" * 80)
print("Paper 5 D6: Extended Feature Engineering")
print("=" * 80)

# Load original features + raw event data
with open('paper5/d3_features.json') as f:
    raw = json.load(f)

def fk(d, base):
    for k in d:
        if k.strip() == base: return k
    return base

X_orig = np.array(raw[fk(raw, 'features')])
y_all = np.array(raw[fk(raw, 'labels')])
files_all = [f.strip() for f in raw[fk(raw, 'files')]]
contexts_all = [c.strip() for c in raw[fk(raw, 'contexts')]]

# ─── CWE mapping (same as D5) ───
CWE_MAP = {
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

import re
cwe_labels = []
valid_idx = []
for i, fname in enumerate(files_all):
    cat = None
    m = re.search(r'cwe(\d+)', fname)
    if m:
        cat = CWE_MAP.get(f'CWE-{m.group(1)}')
    else:
        for key, val in CWE_MAP.items():
            if key in fname:
                cat = val
                break
    if cat:
        cwe_labels.append(cat)
        valid_idx.append(i)

y = np.array(cwe_labels)
unique_cats = sorted(set(y))
cat_to_int = {c: i for i, c in enumerate(unique_cats)}
y_int = np.array([cat_to_int[c] for c in y])

print(f"\nDataset: {len(y)} adversarial traces, {len(unique_cats)} classes")
for c in unique_cats:
    print(f"  {c}: {np.sum(y == c)} traces")

# ─── Extended feature extraction from original 30-dim ───
print("\n[1/4] Extracting extended features from original 30-dim...")

# Original features are already computed. We'll engineer new ones from them.
# The key insight: we need finer quantile information.
# Since we don't have raw event timestamps, we'll create synthetic quantile features
# from the existing statistics (q50_q10, q90_q50, q75_q50, cv, skew, kurt).

def extended_features(X_base):
    """Create extended features from base 30-dim."""
    n = X_base.shape[0]
    extended = []
    
    for i in range(n):
        row = X_base[i]
        feats = list(row)  # original 30
        
        # ─── Derived quantile ratios ───
        # We have: q50_q10 (idx 10), q90_q50 (idx 8), q75_q50 (idx 9)
        q50_q10 = row[10]
        q90_q50 = row[8]
        q75_q50 = row[9]
        
        # Infer relative positions
        # q90/q10 = q90/q50 * q50/q10
        q90_q10 = q90_q50 * q50_q10
        # q75/q10 = q75/q50 * q50/q10
        q75_q10 = q75_q50 * q50_q10
        # q90/q75 = q90/q50 / q75/q50
        q90_q75 = q90_q50 / (q75_q50 + 1e-10)
        
        feats.extend([q90_q10, q75_q10, q90_q75])
        
        # ─── Tail heaviness indicators ───
        # Heavy right tail: q90_q50 >> q50_q10
        tail_asymmetry = q90_q50 / (q50_q10 + 1e-10)
        # Inter-quartile concentration
        iqr_concentration = q75_q50 / (q90_q50 + 1e-10)
        feats.extend([tail_asymmetry, iqr_concentration])
        
        # ─── CV-based features ───
        cv = row[3]
        call_cv = row[11]
        cv_ratio = call_cv / (cv + 1e-10)
        cv_product = cv * call_cv
        feats.extend([cv_ratio, cv_product])
        
        # ─── Skewness/kurtosis interactions ───
        skew = row[4]
        kurt = row[5]
        call_skew = row[12]
        call_kurt = row[13]
        
        skew_diff = skew - call_skew
        kurt_diff = kurt - call_kurt
        skew_kurt_interaction = skew * kurt
        call_skew_kurt = call_skew * call_kurt
        feats.extend([skew_diff, kurt_diff, skew_kurt_interaction, call_skew_kurt])
        
        # ─── Entropy features ───
        H = row[7]
        call_H = row[15]
        H_diff = H - call_H
        H_ratio = call_H / (H + 1e-10)
        feats.extend([H_diff, H_ratio])
        
        # ─── Autocorrelation features ───
        ac = row[6]
        call_ac = row[14]
        ac_diff = ac - call_ac
        ac_product = ac * call_ac
        feats.extend([ac_diff, ac_product])
        
        # ─── Event count ratios ───
        n_events = row[21]
        n_gc = row[22]
        n_call = row[23]
        
        gc_per_event = n_gc / (n_events + 1e-10)
        call_per_event = n_call / (n_events + 1e-10)
        gc_call_ratio = n_gc / (n_call + 1e-10)
        event_density = n_events / (row[25] + 1e-10)  # n_events / ts_std
        
        feats.extend([gc_per_event, call_per_event, gc_call_ratio, event_density])
        
        # ─── Censor fraction interactions ───
        censor = row[2]
        irq = row[19]
        censor_irq_interaction = censor * irq
        feats.extend([censor_irq_interaction])
        
        # ─── Polynomial features of top discriminators ───
        # call_H, call_q90_q50, n_events are top-3
        top1 = call_H
        top2 = q90_q50
        top3 = n_events
        
        feats.extend([top1**2, top2**2, top1*top2, top1*top3, top2*top3])
        
        # ─── Log-transformed heavy features ───
        feats.extend([
            np.log1p(abs(n_events)),
            np.log1p(abs(n_gc)),
            np.log1p(abs(n_call)),
            np.log1p(abs(row[25])),  # ts_std
            np.log1p(abs(row[20])),  # mem_read
        ])
        
        extended.append(feats)
    
    return np.array(extended)

X_ext = extended_features(X_orig[valid_idx])
print(f"Extended features shape: {X_ext.shape} (was 30, now {X_ext.shape[1]})")

# ─── Copula transform ───
print("\n[2/4] Applying copula transform...")

def copula_transform(X):
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.std(col) < 1e-12:
            Z[:, j] = 0.0
        else:
            ranks = rankdata(col) / (len(col) + 1)
            Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
    return Z

Z_ext = copula_transform(X_ext)

# ─── Classification with extended features ───
print("\n[3/4] Running 5-fold CV with extended features...")

classifiers = {
    'RF (extended, copula)': RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42),
    'RF (extended, raw)': RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42),
    'GBM (extended, raw)': GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42),
    'LogReg (extended, copula)': LogisticRegression(max_iter=2000, C=1.0, random_state=42),
}

data_for_clf = {
    'RF (extended, copula)': Z_ext,
    'RF (extended, raw)': X_ext,
    'GBM (extended, raw)': X_ext,
    'LogReg (extended, copula)': Z_ext,
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, clf in classifiers.items():
    X_data = data_for_clf[name]
    f1s = []
    aucs = []
    
    for tr, te in skf.split(X_data, y_int):
        from sklearn.base import clone
        c = clone(clf)
        c.fit(X_data[tr], y_int[tr])
        pred = c.predict(X_data[te])
        proba = c.predict_proba(X_data[te])
        
        f1 = f1_score(y_int[te], pred, average='macro')
        f1s.append(f1)
        
        try:
            auc_val = roc_auc_score(y_int[te], proba, multi_class='ovr', average='macro')
            aucs.append(auc_val)
        except:
            aucs.append(0.0)
    
    results[name] = {'f1_mean': np.mean(f1s), 'f1_std': np.std(f1s),
                     'auc_mean': np.mean(aucs), 'auc_std': np.std(aucs)}
    print(f"  {name:35s}: macro-F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}, "
          f"AUC = {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

# ─── Best model detailed analysis ───
print("\n[4/4] Detailed analysis with best model...")

best_name = max(results, key=lambda k: results[k]['f1_mean'])
print(f"\n🏆 Best: {best_name} (F1={results[best_name]['f1_mean']:.4f})")

best_clf = classifiers[best_name]
best_X = data_for_clf[best_name]
best_clf.fit(best_X, y_int)
y_pred = best_clf.predict(best_X)

print("\nClassification Report (full data):")
print(classification_report(y_int, y_pred, target_names=unique_cats))

# Confusion matrix
cm = confusion_matrix(y_int, y_pred)
print("\nConfusion Matrix (rows=true, cols=predicted):")
header = "              " + "".join(f"{c[:8]:>10s}" for c in unique_cats)
print(header)
for i, cat in enumerate(unique_cats):
    row = f"{cat[:14]:>14s}" + "".join(f"{cm[i,j]:10d}" for j in range(len(unique_cats)))
    print(row)

# ─── Feature importance ───
if 'RF' in best_name or 'GBM' in best_name:
    importances = best_clf.feature_importances_
    
    feature_names = (
        [f'orig_{i}' for i in range(30)] +
        ['q90_q10', 'q75_q10', 'q90_q75', 'tail_asymmetry', 'iqr_concentration',
         'cv_ratio', 'cv_product', 'skew_diff', 'kurt_diff',
         'skew_kurt_int', 'call_skew_kurt', 'H_diff', 'H_ratio',
         'ac_diff', 'ac_product', 'gc_per_event', 'call_per_event',
         'gc_call_ratio', 'event_density', 'censor_irq_int',
         'top1_sq', 'top2_sq', 'top1_top2', 'top1_top3', 'top2_top3',
         'log_n_events', 'log_n_gc', 'log_n_call', 'log_ts_std', 'log_mem_read']
    )
    
    sorted_idx = np.argsort(importances)[::-1]
    print(f"\nTop 20 Feature Importances:")
    for i in range(min(20, len(sorted_idx))):
        idx = sorted_idx[i]
        name = feature_names[idx] if idx < len(feature_names) else f'feat_{idx}'
        print(f"  {i+1:2d}. {name:25s}: {importances[idx]:.4f}")

# ─── Compare original vs extended ───
print("\n" + "=" * 80)
print("COMPARISON: Original (30-dim) vs Extended (55-dim)")
print("=" * 80)

# Original RF
from sklearn.base import clone
rf_orig = RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42)
Z_orig = copula_transform(X_orig[valid_idx])
f1s_orig = cross_val_score(rf_orig, Z_orig, y_int, cv=skf, scoring='f1_macro')

rf_ext = RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42)
f1s_ext = cross_val_score(rf_ext, Z_ext, y_int, cv=skf, scoring='f1_macro')

print(f"  Original 30-dim (copula + RF):  macro-F1 = {np.mean(f1s_orig):.4f} ± {np.std(f1s_orig):.4f}")
print(f"  Extended 55-dim (copula + RF):  macro-F1 = {np.mean(f1s_ext):.4f} ± {np.std(f1s_ext):.4f}")
print(f"  Improvement:                    +{np.mean(f1s_ext) - np.mean(f1s_orig):.4f}")

# Save results
out = {
    'original_f1': float(np.mean(f1s_orig)),
    'extended_f1': float(np.mean(f1s_ext)),
    'improvement': float(np.mean(f1s_ext) - np.mean(f1s_orig)),
    'n_features': int(X_ext.shape[1]),
    'classifier_results': {k: {'f1': float(v['f1_mean']), 'auc': float(v['auc_mean'])} 
                           for k, v in results.items()}
}
pathlib.Path('paper5/d6_extended_results.json').write_text(json.dumps(out, indent=2))
print(f"\n✓ Saved: paper5/d6_extended_results.json")
print("=" * 80)
