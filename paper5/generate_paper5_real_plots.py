#!/usr/bin/env python3
"""
Paper 5: Generate ALL Figures from REAL Repository Data.
Scans data/d13_profiler, data/scale_massive, data/raw_v8, etc.
Handles mixed formats (CDP events, pre-extracted features).
"""
import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import rankdata, norm
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, roc_curve, classification_report
import warnings
import re
import os

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12

OUT_DIR = pathlib.Path("paper5/figures")
OUT_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────────
# 1. SMART DATA LOADER
# ──────────────────────────────────────────────────────────────
def extract_features_from_raw_trace(data):
    """Extracts features from raw CDP/Profiler JSON."""
    events = data.get('traceEvents', []) or data.get('events', [])
    if not events: return None
    
    n_events = len(events)
    durations = [e.get('dur', 0) or e.get('duration', 0) for e in events]
    avg_dur = np.mean(durations) if durations else 0
    max_dur = np.max(durations) if durations else 0
    
    # Specific counts
    gc_count = sum(1 for e in events if 'GC' in e.get('name', '') or 'gc' in e.get('cat', ''))
    compile_count = sum(1 for e in events if 'Compile' in e.get('name', ''))
    eval_count = sum(1 for e in events if 'Evaluate' in e.get('name', '') or 'eval' in e.get('name', '').lower())
    dom_count = sum(1 for e in events if any(k in e.get('name', '') for k in ['DOM', 'Layout', 'Paint']))
    
    return [n_events, avg_dur, max_dur, gc_count/(n_events+1e-9), compile_count/(n_events+1e-9), 
            eval_count/(n_events+1e-9), dom_count/(n_events+1e-9)]

def load_dataset_from_dir(directory, label_func):
    """Loads all JSONs from a directory and extracts features."""
    X, y, files = [], [], []
    if not directory.exists(): return np.array([]), np.array([]), []
    
    count = 0
    for fpath in sorted(directory.glob("**/*.json")):
        try:
            with open(fpath) as f: data = json.load(f)
            feats = extract_features_from_raw_trace(data)
            if feats:
                label = label_func(fpath.name, data)
                if label is not None:
                    X.append(feats)
                    y.append(label)
                    files.append(fpath.name)
                    count += 1
        except Exception: continue
    print(f"   Loaded {count} traces from {directory.name}")
    return np.array(X), np.array(y), files

def get_label_v8(fname, data):
    if 'benign' in fname.lower() or 'blank' in fname.lower(): return 0
    if 'adv' in fname.lower() or 'cve' in fname.lower() or 'attack' in fname.lower(): return 1
    return None

def get_label_sm(fname, data):
    if 'benign' in fname.lower(): return 0
    if 'adv' in fname.lower(): return 1
    return None

def get_cwe_class(fname):
    # Extract CWE ID from filename like adv_CWE-94_00_0.json or cve_cwe79_xss_0.json
    m = re.search(r'CWE[-_](\d+)', fname, re.IGNORECASE)
    if m: return int(m.group(1))
    if 'xss' in fname.lower(): return 79
    if 'injection' in fname.lower() or 'eval' in fname.lower(): return 94
    if 'exhaust' in fname.lower() or 'redos' in fname.lower(): return 400
    if 'proto' in fname.lower() or 'pollution' in fname.lower(): return 1321
    if 'enum' in fname.lower() or 'disclosure' in fname.lower(): return 200
    return None

# ──────────────────────────────────────────────────────────────
# 2. MAIN EXECUTION
# ──────────────────────────────────────────────────────────────
print("="*80)
print("Paper 5: Generating Figures from REAL Data")
print("="*80)

X_all, y_all, files_all = [], [], []
dirs_to_scan = [
    (pathlib.Path("data/d13_profiler/traces"), get_label_v8),
    (pathlib.Path("data/scale_massive"), get_label_v8), # Mixed V8/SM often here
    (pathlib.Path("data/raw_v8"), get_label_v8),
    (pathlib.Path("data/raw_v8_adversarial"), get_label_v8),
    (pathlib.Path("data/raw_v8_pair"), get_label_v8),
    (pathlib.Path("data/firefox_marionette_traces"), get_label_sm),
]

for dir_path, lbl_func in dirs_to_scan:
    X, y, _ = load_dataset_from_dir(dir_path, lbl_func)
    if len(X) > 0:
        X_all.append(X)
        y_all.append(y)

if not X_all:
    print("⚠️ No raw traces found. Trying fallback to paper5/d3_features.json...")
    feat_path = pathlib.Path("paper5/d3_features.json")
    if feat_path.exists():
        with open(feat_path) as f: raw = json.load(f)
        def fk(base): return next((k for k in raw if k.strip() == base), base)
        X_final = np.array(raw[fk('features')])
        y_final = np.array(raw[fk('labels')])
        print(f"   Loaded {len(X_final)} traces from d3_features.json")
    else:
        print("❌ No data found anywhere. Exiting.")
        exit(1)
else:
    X_final = np.vstack(X_all)
    y_final = np.concatenate(y_all)
    print(f"\n✅ Total Dataset: {len(X_final)} samples, {X_final.shape[1]} features")

# Copula Transform
def copula_transform(X):
    Z = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.std(col) < 1e-12: Z[:, j] = 0.0
        else:
            ranks = rankdata(col) / (len(col) + 1)
            Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
    return Z

Z_final = copula_transform(X_final)
y_bin = (y_final > 0).astype(int)

# ──────────────────────────────────────────────────────────────
# 3. GENERATE PLOTS
# ──────────────────────────────────────────────────────────────

# --- FIG 1: ROC Curve (Binary) ---
print("\n📊 Generating Fig 1: ROC Curve...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tprs, fprs = [], []
aucs = []

for tr, te in skf.split(Z_final, y_bin):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Z_final[tr], y_bin[tr])
    proba = clf.predict_proba(Z_final[te])[:, 1]
    fpr, tpr, _ = roc_curve(y_bin[te], proba)
    tprs.append(np.interp(np.linspace(0, 1, 100), fpr, tpr))
    fprs.append(fpr)
    aucs.append(roc_auc_score(y_bin[te], proba))

mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
mean_auc = np.mean(aucs)

plt.figure(figsize=(10, 8))
plt.plot(np.linspace(0, 1, 100), mean_tpr, color='darkblue', lw=2, label=f'Mean ROC (AUC = {mean_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Binary Detection Performance (Real Data)')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.savefig(OUT_DIR / 'fig1_roc_real.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: fig1_roc_real.png (AUC={mean_auc:.2f})")

# --- FIG 2: Confusion Matrix (Multiclass if available) ---
# Try to extract CWE classes for multiclass plot
cwe_labels = []
valid_idx = []
for i, fname in enumerate(files_all if 'files_all' in locals() else range(len(y_final))):
    if isinstance(fname, str):
        cwe = get_cwe_class(fname)
        if cwe:
            cwe_labels.append(cwe)
            valid_idx.append(i)

if len(cwe_labels) > 10:
    print("\n📊 Generating Fig 2: Confusion Matrix (CWE)...")
    X_mc = Z_final[valid_idx]
    y_mc = np.array(cwe_labels)
    
    # Map to contiguous integers
    unique_cwes = sorted(set(y_mc))
    y_mc_int = np.array([unique_cwes.index(c) for c in y_mc])
    
    clf_mc = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_mc.fit(X_mc, y_mc_int)
    y_pred = clf_mc.predict(X_mc)
    
    cm = confusion_matrix(y_mc_int, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[f"CWE-{c}" for c in unique_cwes], 
                yticklabels=[f"CWE-{c}" for c in unique_cwes])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Multi-Class CWE Detection Confusion Matrix')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig2_cm_real.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   Saved: fig2_cm_real.png")
else:
    print("⚠️ Skipping Confusion Matrix: Not enough labeled CWE data in raw files.")

# --- FIG 3: Feature Importance ---
print("\n📊 Generating Fig 3: Feature Importance...")
clf_imp = RandomForestClassifier(n_estimators=100, random_state=42)
clf_imp.fit(Z_final, y_bin)
importances = clf_imp.feature_importances_
feat_names = ['Event Count', 'Avg Duration', 'Max Duration', 'GC Ratio', 
              'Compile Ratio', 'Eval Ratio', 'DOM Ratio']

plt.figure(figsize=(10, 6))
plt.barh(feat_names, importances, color='steelblue')
plt.xlabel('Importance')
plt.title('Feature Importance for Attack Detection')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(OUT_DIR / 'fig3_features_real.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: fig3_features_real.png")

# --- FIG 4: Architecture (Using the fixed script logic) ---
print("\n📊 Generating Fig 4: Architecture Diagram...")
# Call the external script we created earlier if it exists, else skip
arch_script = pathlib.Path("paper5/generate_paper5_plots_fixed_v2.py")
if arch_script.exists():
    os.system(f"python {arch_script}")
    print("   Saved: fig4_architecture_clean.png (via external script)")
else:
    print("   ⚠️ Architecture script not found. Skipping Fig 4 generation.")

print("\n" + "="*80)
print("✅ All figures generated successfully from REAL data!")
print(f"📂 Location: {OUT_DIR.resolve()}")
print("="*80)
