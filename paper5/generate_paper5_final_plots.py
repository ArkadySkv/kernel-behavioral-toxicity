#!/usr/bin/env python3
"""
Paper 5: Generate ALL Figures from REAL Data + Architecture Diagram.
Fixed: Smart CWE parsing, Embedded Architecture generation.
"""
import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as patches
from matplotlib.path import Path
from scipy.stats import rankdata, norm
from sklearn.model_selection import StratifiedKFold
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
# 1. SMART DATA LOADER & CWE PARSER
# ──────────────────────────────────────────────────────────────
def extract_features_from_raw_trace(data):
    events = data.get('traceEvents', []) or data.get('events', [])
    if not events: return None
    
    n_events = len(events)
    durations = [e.get('dur', 0) or e.get('duration', 0) for e in events]
    avg_dur = np.mean(durations) if durations else 0
    max_dur = np.max(durations) if durations else 0
    
    gc_count = sum(1 for e in events if 'GC' in e.get('name', '') or 'gc' in e.get('cat', ''))
    compile_count = sum(1 for e in events if 'Compile' in e.get('name', ''))
    eval_count = sum(1 for e in events if 'Evaluate' in e.get('name', '') or 'eval' in e.get('name', '').lower())
    dom_count = sum(1 for e in events if any(k in e.get('name', '') for k in ['DOM', 'Layout', 'Paint']))
    
    return [n_events, avg_dur, max_dur, gc_count/(n_events+1e-9), compile_count/(n_events+1e-9), 
            eval_count/(n_events+1e-9), dom_count/(n_events+1e-9)]

def get_cwe_from_filename(fname):
    """Extracts CWE ID or Category from filename."""
    fname_lower = fname.lower()
    
    # Direct CWE ID match
    m = re.search(r'CWE[-_]?(\d+)', fname, re.IGNORECASE)
    if m: return int(m.group(1))
    
    # Keyword mapping
    if any(k in fname_lower for k in ['xss', 'script_injection', 'dom']): return 79
    if any(k in fname_lower for k in ['eval', 'injection', 'code_exec']): return 94
    if any(k in fname_lower for k in ['exhaust', 'redos', 'loop', 'miner']): return 400
    if any(k in fname_lower for k in ['proto', 'pollution']): return 1321
    if any(k in fname_lower for k in ['enum', 'disclosure', 'cookie', 'storage']): return 200
    if any(k in fname_lower for k in ['clickjack', 'ui_redress']): return 1021
    if any(k in fname_lower for k in ['weak_rand', 'random']): return 330
    if any(k in fname_lower for k in ['deser', 'deserialize']): return 502
    
    return None

def load_dataset_from_dir(directory, label_func):
    X, y, files, cwe_labels = [], [], [], []
    if not directory.exists(): return np.array([]), np.array([]), [], []
    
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
                    cwe_labels.append(get_cwe_from_filename(fpath.name))
                    count += 1
        except Exception: continue
    print(f"   Loaded {count} traces from {directory.name}")
    return np.array(X), np.array(y), files, np.array(cwe_labels)

def get_label_v8(fname, data):
    if 'benign' in fname.lower() or 'blank' in fname.lower(): return 0
    if 'adv' in fname.lower() or 'cve' in fname.lower() or 'attack' in fname.lower(): return 1
    return None

# ──────────────────────────────────────────────────────────────
# 2. MAIN EXECUTION
# ──────────────────────────────────────────────────────────────
print("="*80)
print("Paper 5: Generating FINAL Figures from REAL Data")
print("="*80)

X_all, y_all, files_all, cwe_all = [], [], [], []
dirs_to_scan = [
    (pathlib.Path("data/d13_profiler/traces"), get_label_v8),
    (pathlib.Path("data/scale_massive"), get_label_v8),
    (pathlib.Path("data/raw_v8"), get_label_v8),
    (pathlib.Path("data/raw_v8_adversarial"), get_label_v8),
    (pathlib.Path("data/raw_v8_pair"), get_label_v8),
    (pathlib.Path("data/firefox_marionette_traces"), get_label_v8),
]

for dir_path, lbl_func in dirs_to_scan:
    X, y, f, c = load_dataset_from_dir(dir_path, lbl_func)
    if len(X) > 0:
        X_all.append(X)
        y_all.append(y)
        files_all.extend(f)
        cwe_all.extend(c)

if not X_all:
    # Fallback to d3_features.json if raw data fails completely
    feat_path = pathlib.Path("paper5/d3_features.json")
    if feat_path.exists():
        with open(feat_path) as f: raw = json.load(f)
        def fk(base): return next((k for k in raw if k.strip() == base), base)
        X_final = np.array(raw[fk('features')])
        y_final = np.array(raw[fk('labels')])
        # Try to map filenames to CWE if available
        files_raw = raw.get(fk('files'), [])
        cwe_final = [get_cwe_from_filename(fn) for fn in files_raw]
        print(f"   Loaded {len(X_final)} traces from d3_features.json")
    else:
        print("❌ No data found. Exiting.")
        exit(1)
else:
    X_final = np.vstack(X_all)
    y_final = np.concatenate(y_all)
    cwe_final = np.array(cwe_all)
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

# --- FIG 1: ROC Curve ---
print("\n📊 Generating Fig 1: ROC Curve...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tprs, aucs = [], []

for tr, te in skf.split(Z_final, y_bin):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Z_final[tr], y_bin[tr])
    proba = clf.predict_proba(Z_final[te])[:, 1]
    fpr, tpr, _ = roc_curve(y_bin[te], proba)
    tprs.append(np.interp(np.linspace(0, 1, 100), fpr, tpr))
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

# --- FIG 2: Confusion Matrix (If CWE labels exist) ---
valid_cwe_mask = ~np.isnan(cwe_final.astype(float)) # Filter out None/NaN
if np.sum(valid_cwe_mask) > 20:
    print("\n📊 Generating Fig 2: Confusion Matrix (CWE)...")
    X_mc = Z_final[valid_cwe_mask]
    y_mc = cwe_final[valid_cwe_mask]
    
    # Keep only classes with enough samples
    unique_cwes, counts = np.unique(y_mc, return_counts=True)
    valid_classes = unique_cwes[counts >= 5]
    mask_valid_classes = np.isin(y_mc, valid_classes)
    
    if len(valid_classes) >= 2:
        X_mc = X_mc[mask_valid_classes]
        y_mc = y_mc[mask_valid_classes]
        
        # Map to 0..N
        y_mc_int = np.array([np.where(valid_classes == c)[0][0] for c in y_mc])
        
        clf_mc = RandomForestClassifier(n_estimators=100, random_state=42)
        clf_mc.fit(X_mc, y_mc_int)
        y_pred = clf_mc.predict(X_mc)
        
        cm = confusion_matrix(y_mc_int, y_pred)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=[f"CWE-{int(c)}" for c in valid_classes], 
                    yticklabels=[f"CWE-{int(c)}" for c in valid_classes])
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Multi-Class CWE Detection Confusion Matrix')
        plt.tight_layout()
        plt.savefig(OUT_DIR / 'fig2_cm_real.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   Saved: fig2_cm_real.png")
    else:
        print("   ⚠️ Not enough diverse CWE classes for matrix.")
else:
    print("   ⚠️ Skipping Confusion Matrix: No valid CWE labels found.")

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

# --- FIG 4: Architecture Diagram (Embedded Generation) ---
print("\n📊 Generating Fig 4: Architecture Diagram...")
fig, ax = plt.subplots(figsize=(12, 7))
ax.axis('off')
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)

def draw_block(x, y, w, h, text_lines, color):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", 
                                 fc=color, ec="black", lw=2, alpha=0.95, zorder=2)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, "\n".join(text_lines), ha='center', va='center', 
            fontsize=11, fontweight='bold', wrap=True, zorder=3)
    return x + w, y + h/2

def draw_arrow(sx, sy, ex, ey, curve=0.0, label=None):
    ctrl_x, ctrl_y = (sx + ex) / 2, (sy + ey) / 2 + curve
    verts = [(sx, sy), (ctrl_x, ctrl_y), (ex, ey)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    path = Path(verts, codes)
    patch = patches.PathPatch(path, facecolor='none', ec='black', lw=2, zorder=1)
    ax.add_patch(patch)
    angle = np.arctan2(ey - ctrl_y, ex - ctrl_x) * 180 / np.pi
    ax.plot(ex, ey, marker='>', markersize=12, color='black', transform=ax.transData, rotation=angle, zorder=1)
    if label: ax.text(ctrl_x, ctrl_y + 0.2, label, ha='center', va='bottom', fontsize=9, style='italic')

# Draw Blocks
p1 = draw_block(0.5, 4.0, 2.0, 1.0, ["Browser Runtime", "(V8 / SpiderMonkey)"], '#e3f2fd')
p2 = draw_block(3.0, 4.0, 2.0, 1.0, ["Telemetry\nCollector", "(CDP / strace)"], '#fff3e0')
p3 = draw_block(5.5, 4.0, 2.0, 1.0, ["Feature\nExtractor", "(Copula / Stats)"], '#ffebee')
p4 = draw_block(3.0, 1.5, 2.0, 1.0, ["ML Classifier", "(Random Forest)"], '#f3e5f5')
p5 = draw_block(5.5, 1.5, 2.0, 1.0, ["Sentinel Engine", "(Real-Time Plugins)"], '#e8f5e9')

# Draw Arrows
draw_arrow(p1[0], p1[1], 3.0, p2[1], 0.0, "Raw Events")
draw_arrow(p2[0], p2[1], 5.5, p3[1], 0.0, "Normalized Features")
draw_arrow(6.5, 4.0, 4.0, 2.5, -0.8, "Training")
draw_arrow(4.0, 2.0, 5.5, 2.0, 0.0, "Model Weights")
draw_arrow(6.5, 4.0, 6.5, 2.5, 0.0, "Live Inference")

plt.text(5, 5.6, "Figure 4: End-to-End Behavioral Detection Pipeline", ha='center', fontsize=16, fontweight='bold')
plt.savefig(OUT_DIR / 'fig4_architecture_clean.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: fig4_architecture_clean.png")

print("\n" + "="*80)
print("✅ ALL FIGURES GENERATED SUCCESSFULLY!")
print(f"📂 Location: {OUT_DIR.resolve()}")
print("="*80)
