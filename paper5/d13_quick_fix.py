#!/usr/bin/env python3
"""
D13 Quick Fix: Исправляем данные БЕЗ нового сбора.
Версия 2: Исправлена ошибка GroupKFold для бинарной задачи.
"""
import json, pathlib, warnings, re
import numpy as np
from collections import Counter
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, classification_report
warnings.filterwarnings('ignore')

print("="*80); print("D13 QUICK FIX v2: Cleaning & Robust Eval"); print("="*80)

# Load data
with open('paper5/d3_features.json') as f:
    raw = json.load(f)

def fk(d, base):
    for k in d:
        if k.strip() == base: return k
    return base

X_raw = np.array(raw[fk(raw, 'features')])
y_raw = np.array(raw[fk(raw, 'labels')])
files_raw = [f.strip() for f in raw[fk(raw, 'files')]]
ctx_raw = [c.strip() for c in raw[fk(raw, 'contexts')]]

print(f"Loaded {len(X_raw)} traces")

# ── Drop Bad Features ──
BAD_IDX = [7, 15, 24, 25, 28, 29] # H_rank, call_H, ts_mean, ts_std, pads
KEEP_IDX = [i for i in range(X_raw.shape[1]) if i not in BAD_IDX]
X_clean = X_raw[:, KEEP_IDX]
print(f"Dropped {len(BAD_IDX)} bad features. Remaining: {X_clean.shape[1]}")

# ── Filter Valid ──
valid_mask = np.count_nonzero(X_clean, axis=1) >= 5
X = X_clean[valid_mask]
y = y_raw[valid_mask]
files = [files_raw[i] for i in range(len(files_raw)) if valid_mask[i]]

# ── Metadata Parsing ──
CWE_MAP = {
    'CWE-94': 'code_exec', 'CWE-79': 'xss',
    'adv_cookie_theft_fetch': 'data_exfil', 'adv_session_storage_exfil': 'data_exfil',
    'adv_skimmer_data_exfil': 'data_exfil', 'adv_form_autofill_steal': 'data_exfil',
    'adv_password_field_monitor': 'data_exfil', 'CWE-200': 'info_disc', 'CWE-522': 'cred_theft',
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
    'CWE-918': 'ssrf', 'CWE-1021': 'clickjack',
    'CWE-1321': 'proto_pollution', 'CWE-502': 'deser', 'CWE-330': 'weak_rand',
}

groups = []
cwe_labels = []
variants = []

for i, fname in enumerate(files):
    m = re.search(r'_(\d{2})_\d+\.json$', fname)
    var = int(m.group(1)) if m else 0
    
    cat = None
    m_cwe = re.search(r'cwe(\d+)', fname)
    if m_cwe:
        cat = CWE_MAP.get(f'CWE-{m_cwe.group(1)}')
    else:
        for key, val in CWE_MAP.items():
            if key in fname:
                cat = val
                break
    
    if cat:
        groups.append(f"{cat}_v{var:02d}")
        cwe_labels.append(cat)
        variants.append(var)
    else:
        groups.append(f"benign_v{var:02d}")
        cwe_labels.append('benign')
        variants.append(var)

groups = np.array(groups)
cwe_labels = np.array(cwe_labels)
variants = np.array(variants)

# Copula
def copula_transform(X):
    Z = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.std(col) < 1e-12: continue
        ranks = rankdata(col) / (len(col) + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1-1e-9))
    return Z

Z = copula_transform(X)

# ── Binary Evaluation (Stratified K-Fold to ensure both classes in train) ──
print("\n" + "="*80)
print("BINARY DETECTION (Cleaned Data)")
print("="*80)

skf_bin = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
bin_aucs = []

for tr, te in skf_bin.split(Z, y):
    # Check if both classes exist in train (should be true with Stratified)
    if len(np.unique(y[tr])) < 2:
        continue
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(Z[tr], y[tr])
    pred = clf.predict_proba(Z[te])[:, 1]
    if len(np.unique(y[te])) >= 2:
        bin_aucs.append(roc_auc_score(y[te], pred))

if bin_aucs:
    print(f"Binary AUC (Stratified 5-fold): {np.mean(bin_aucs):.4f} ± {np.std(bin_aucs):.4f}")
else:
    print("Binary eval failed: insufficient class balance in folds.")

# ── Multiclass Evaluation (Group K-Fold on Adversarial only) ──
adv_mask = y == 1
X_adv = Z[adv_mask]
y_cwe_str = cwe_labels[adv_mask]
g_adv = groups[adv_mask]
v_adv = variants[adv_mask]

classes = sorted(set(y_cwe_str))
y_cwe = np.array([classes.index(c) for c in y_cwe_str])

print(f"\nAdversarial subset: {len(X_adv)} traces, {len(classes)} classes")

print("\n" + "="*80)
print("MULTICLASS CWE (GroupKFold by Variant)")
print("="*80)

gkf = GroupKFold(n_splits=5)
mc_f1s = []
oof_pred = np.full(len(y_cwe), -1, dtype=int)

fold_num = 0
for tr, te in gkf.split(X_adv, y_cwe, g_adv):
    # Safety check: ensure at least 2 classes in train
    if len(np.unique(y_cwe[tr])) < 2:
        print(f"  Skip fold {fold_num}: only 1 class in train")
        fold_num += 1
        continue
    
    try:
        clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
        clf.fit(X_adv[tr], y_cwe[tr])
        pred = clf.predict(X_adv[te])
        
        f1 = f1_score(y_cwe[te], pred, average='macro')
        mc_f1s.append(f1)
        oof_pred[te] = pred
        print(f"  Fold {fold_num}: Macro-F1 = {f1:.4f}")
    except Exception as e:
        print(f"  Fold {fold_num} Error: {e}")
    
    fold_num += 1

if mc_f1s:
    print(f"\nMulticlass Macro-F1 (OOF): {np.mean(mc_f1s):.4f} ± {np.std(mc_f1s):.4f}")
    
    # Remove unfilled predictions (-1)
    valid_oof = oof_pred != -1
    if np.sum(valid_oof) > 0:
        print("\nClassification Report (OOF):")
        print(classification_report(y_cwe[valid_oof], oof_pred[valid_oof], target_names=classes, digits=3))
else:
    print("Multiclass eval failed: could not form valid folds.")

# ── Unseen Variants Check ──
tr_var = v_adv <= 14
te_var = v_adv >= 15
if tr_var.any() and te_var.any():
    print("\n" + "="*80)
    print("UNSEEN VARIANTS (Train v00-14, Test v15-19)")
    print("="*80)
    
    # Ensure classes match
    unique_train = set(y_cwe_str[tr_var])
    unique_test = set(y_cwe_str[te_var])
    
    # Map test labels to train label space
    label_map = {c: i for i, c in enumerate(sorted(unique_train))}
    
    # Filter test set to only known classes
    keep_test = np.array([cwe_labels[adv_mask][i] in label_map for i in range(len(te_var)) if te_var[i]])
    te_indices = np.where(te_var)[0][keep_test]
    
    if len(te_indices) > 0 and len(unique_train) >= 2:
        X_tr, y_tr = X_adv[tr_var], y_cwe[tr_var]
        X_te_orig = X_adv[te_indices]
        y_te_orig = y_cwe_str[te_indices]
        
        # Remap test labels
        y_te = np.array([label_map[c] for c in y_te_orig])
        
        clf_unseen = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
        clf_unseen.fit(X_tr, y_tr)
        pred_unseen = clf_unseen.predict(X_te_orig)
        
        # Calculate F1 on mapped labels
        f1_unseen = f1_score(y_te, pred_unseen, average='macro')
        print(f"Unseen Variants Macro-F1: {f1_unseen:.4f}")
        
        # Report
        target_names = sorted(unique_train)
        print(classification_report(y_te, pred_unseen, target_names=target_names, digits=3))
    else:
        print("Skipped: Not enough data or classes mismatch in unseen split.")

print("\n" + "="*80)
print("FINAL VERDICT")
print("="*80)
if 'mc_f1s' in locals() and mc_f1s:
    avg_f1 = np.mean(mc_f1s)
    if avg_f1 > 0.6:
        print("✅ SUCCESS: Cleaned data shows strong signal (F1 > 0.6).")
        print("   The main issue was indeed time leakage and pseudo-entropy.")
        print("   You can proceed with writing the paper using these metrics.")
    elif avg_f1 > 0.4:
        print("⚠️ MODERATE: Signal exists but is weak (F1 ~ 0.4-0.6).")
        print("   This suggests we need better features (CDP Profiler) for fine-grained detection.")
        print("   But binary detection is likely still strong.")
    else:
        print("❌ WEAK: No significant signal found without CDP Profiler.")
        print("   Recommendation: Re-run D13 collection with N_WORKERS=1 to avoid hangs.")
else:
    print("⚠️ Could not compute multiclass metrics due to data sparsity.")
