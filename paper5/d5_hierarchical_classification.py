#!/usr/bin/env python3
"""
Paper 5 D5: Hierarchical CWE Classification
Группируем CWE в semantic categories для robust multiclass
"""
import json
import re
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata, norm

# CWE → Semantic Category mapping
CWE_CATEGORIES = {
    # Code Execution
    'CWE-94': 'code_exec',      # Code Injection
    'CWE-79': 'code_exec',      # XSS
    
    # Data Exfiltration
    'adv_cookie_theft_fetch': 'data_exfil',
    'adv_session_storage_exfil': 'data_exfil',
    'adv_skimmer_data_exfil': 'data_exfil',
    'CWE-200': 'data_exfil',    # Information Disclosure
    'CWE-522': 'data_exfil',    # Credential Theft
    
    # Obfuscation & Evasion
    'adv_base64_exec': 'obfuscation',
    'adv_hex_encoding': 'obfuscation',
    'adv_string_split_obfuscation': 'obfuscation',
    'adv_timing_mimicry': 'obfuscation',
    'adv_webdriver_hide': 'obfuscation',
    'adv_human_like_browsing': 'obfuscation',
    'adv_fingerprint_spoof': 'obfuscation',
    
    # Persistence & Control
    'adv_eval_chain_depth': 'persistence',
    'adv_script_tag_injection': 'persistence',
    'adv_iframe_injection': 'persistence',
    'adv_websocket_c2': 'persistence',
    'adv_beacon_polling': 'persistence',
    'adv_event_listener_spy': 'persistence',
    'adv_dom_manipulation_burst': 'persistence',
    
    # Resource Abuse
    'adv_crypto_miner': 'resource_abuse',
    'adv_keylogger_pattern': 'resource_abuse',
    'CWE-400': 'resource_abuse',
    
    # Protocol Abuse
    'CWE-918': 'protocol_abuse',  # SSRF
    'CWE-1021': 'protocol_abuse', # Clickjacking
    'CWE-1321': 'protocol_abuse', # Prototype Pollution
    'CWE-502': 'protocol_abuse',  # Deserialization
    'CWE-330': 'protocol_abuse',  # Weak Randomness
}

print("=" * 80)
print("Paper 5 D5: Hierarchical CWE Classification")
print("=" * 80)

# Load features
with open('paper5/d3_features.json') as f:
    data = json.load(f)

# Fix key names (trailing spaces)
def find_key(d, base):
    for k in d:
        if k.strip() == base:
            return k
    return base

X_all = np.array(data[find_key(data, 'features')])
y_all = np.array(data[find_key(data, 'labels')])
files_all = data[find_key(data, 'files')]
contexts_all = [c.strip() for c in data[find_key(data, 'contexts')]]

print(f"\nTotal traces loaded: {len(X_all)}")
print(f"Benign: {np.sum(y_all == 0)}, Adversarial: {np.sum(y_all == 1)}")

# Filter to adversarial traces only
adv_mask = y_all == 1
X_adv = X_all[adv_mask]
y_adv = y_all[adv_mask]
files_adv = [files_all[i].strip() for i in range(len(files_all)) if adv_mask[i]]

print(f"\nAdversarial traces: {len(X_adv)}")

# Extract CWE/attack labels from filenames
attack_labels = []
valid_indices = []

for i, fname in enumerate(files_adv):
    label = None
    
    # Pattern 1: cve_cwe94_code_injection_0.json
    m = re.search(r'cwe(\d+)', fname)
    if m:
        label = f"CWE-{m.group(1)}"
    
    # Pattern 2: adversarial_eval_chain_depth_3_1.json
    elif fname.startswith('adversarial_'):
        m = re.search(r'adversarial_(.+?)_\d+\.json', fname)
        if m:
            label = f"adv_{m.group(1)}"
    
    # Pattern 3: adv_cwe94_009.json (from scale)
    elif fname.startswith('adv_cwe'):
        m = re.search(r'adv_cwe(\d+)_', fname)
        if m:
            label = f"CWE-{m.group(1)}"
    
    # Pattern 4: advanced_cookie_theft_fetch_0.json
    elif fname.startswith('advanced_'):
        m = re.search(r'advanced_(.+?)_\d+\.json', fname)
        if m:
            label = f"adv_{m.group(1)}"
    
    if label:
        attack_labels.append(label)
        valid_indices.append(i)

X_valid = X_adv[valid_indices]
attack_labels = np.array(attack_labels)

print(f"Successfully labeled: {len(X_valid)} traces")
print(f"\nAttack type distribution:")
attack_counts = Counter(attack_labels)
for attack, count in sorted(attack_counts.items(), key=lambda x: -x[1])[:20]:
    print(f"  {attack}: {count}")

# Map to coarse categories
coarse_labels = []
coarse_indices = []

for i, attack in enumerate(attack_labels):
    if attack in CWE_CATEGORIES:
        coarse_labels.append(CWE_CATEGORIES[attack])
        coarse_indices.append(i)
    else:
        # Try to infer from attack name
        if 'cookie' in attack or 'steal' in attack or 'exfil' in attack or 'skimmer' in attack:
            coarse_labels.append('data_exfil')
            coarse_indices.append(i)
        elif 'eval' in attack or 'inject' in attack or 'script' in attack:
            coarse_labels.append('code_exec')
            coarse_indices.append(i)
        elif 'obfusc' in attack or 'encode' in attack or 'base64' in attack:
            coarse_labels.append('obfuscation')
            coarse_indices.append(i)
        elif 'c2' in attack or 'beacon' in attack or 'websocket' in attack:
            coarse_labels.append('persistence')
            coarse_indices.append(i)
        elif 'miner' in attack or 'crypto' in attack:
            coarse_labels.append('resource_abuse')
            coarse_indices.append(i)

X_coarse = X_valid[coarse_indices]
coarse_labels = np.array(coarse_labels)

print(f"\nCoarse category distribution:")
coarse_counts = Counter(coarse_labels)
for cat, count in sorted(coarse_counts.items(), key=lambda x: -x[1]):
    print(f"  {cat}: {count}")

if len(coarse_labels) < 10:
    print("\n⚠ Not enough data for classification")
    exit(1)

# Copula transform
def copula_transform(X):
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        ranks = rankdata(X[:, j]) / (n + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
    return Z

Z = copula_transform(X_coarse)

# Encode labels
unique_cats = sorted(set(coarse_labels))
cat_to_int = {cat: i for i, cat in enumerate(unique_cats)}
y_int = np.array([cat_to_int[cat] for cat in coarse_labels])

print(f"\n" + "=" * 80)
print(f"Hierarchical Classification ({len(unique_cats)} classes, 5-fold CV)")
print("=" * 80)

# 5-fold CV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f1_scores = []

for fold, (train_idx, test_idx) in enumerate(skf.split(Z, y_int)):
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(Z[train_idx], y_int[train_idx])
    y_pred = clf.predict(Z[test_idx])
    
    f1 = f1_score(y_int[test_idx], y_pred, average='macro')
    f1_scores.append(f1)
    print(f"Fold {fold+1}: macro-F1={f1:.4f}")

print(f"\nOverall macro-F1: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")

# Final model
print("\n" + "=" * 80)
print("Final Model Classification Report")
print("=" * 80)

clf_final = LogisticRegression(max_iter=1000, random_state=42)
clf_final.fit(Z, y_int)
y_pred_final = clf_final.predict(Z)

print(classification_report(y_int, y_pred_final, target_names=unique_cats))

# Save results
results = {
    'n_traces': len(X_coarse),
    'n_categories': len(unique_cats),
    'categories': {cat: int(np.sum(coarse_labels == cat)) for cat in unique_cats},
    'cv_macro_f1_mean': float(np.mean(f1_scores)),
    'cv_macro_f1_std': float(np.std(f1_scores)),
    'cv_macro_f1_folds': [float(f1) for f1 in f1_scores]
}

with open('paper5/d5_hierarchical_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to paper5/d5_hierarchical_results.json")
print("=" * 80)
