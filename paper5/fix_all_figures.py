#!/usr/bin/env python3
"""
Fix ALL Paper 5 Figures - Correct Version
Generates proper ROC, Confusion Matrix, Feature Importance, and Architecture diagrams.
"""
import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as patches
from matplotlib.path import Path
from scipy.stats import rankdata, norm
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12

OUT_DIR = pathlib.Path("paper5/figures")
OUT_DIR.mkdir(exist_ok=True)

print("="*80)
print("FIXING ALL PAPER 5 FIGURES")
print("="*80)

# ──────────────────────────────────────────────────────────────
# LOAD REAL DATA
# ──────────────────────────────────────────────────────────────
def load_real_data():
    """Load real data from repository."""
    X_all, y_all = [], []
    
    # Scan key directories
    dirs_to_scan = [
        pathlib.Path("data/scale_massive"),
        pathlib.Path("data/raw_v8_adversarial"), 
        pathlib.Path("data/raw_v8_pair"),
        pathlib.Path("data/d13_profiler/traces"),
    ]
    
    for dir_path in dirs_to_scan:
        if not dir_path.exists():
            print(f"⚠️ Directory not found: {dir_path}")
            continue
            
        count = 0
        for fpath in sorted(dir_path.glob("**/*.json")):
            try:
                with open(fpath) as f:
                    data = json.load(f)
                
                # Extract features
                events = data.get('traceEvents', []) or data.get('events', [])
                if not events:
                    continue
                    
                n_events = len(events)
                durations = [e.get('dur', 0) or e.get('duration', 0) for e in events]
                avg_dur = np.mean(durations) if durations else 0
                max_dur = np.max(durations) if durations else 0
                gc_count = sum(1 for e in events if 'GC' in e.get('name', ''))
                
                features = [n_events, avg_dur, max_dur, gc_count/(n_events+1e-9)]
                
                # Determine label
                fname = fpath.name.lower()
                if any(x in fname for x in ['benign', 'ben_', 'blank']):
                    label = 0
                else:
                    label = 1
                
                X_all.append(features)
                y_all.append(label)
                count += 1
                
            except Exception as e:
                continue
        
        print(f"   Loaded {count} traces from {dir_path.name}")
    
    if not X_all:
        print("❌ No real data found!")
        return None, None
    
    X = np.array(X_all)
    y = np.array(y_all)
    print(f"\n✅ Total: {len(X)} samples, {X.shape[1]} features")
    return X, y

X, y = load_real_data()
if X is None:
    print("Exiting due to no data.")
    exit(1)

# Copula Transform
def copula_transform(X):
    Z = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.std(col) < 1e-12:
            Z[:, j] = 0.0
        else:
            ranks = rankdata(col) / (len(col) + 1)
            Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
    return Z

Z = copula_transform(X)
y_bin = (y > 0).astype(int)

# ──────────────────────────────────────────────────────────────
# FIGURE 1: ROC CURVE (PROPER)
# ──────────────────────────────────────────────────────────────
print("\n📊 Generating Fig 1: ROC Curve...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tprs, aucs = [], []

for tr, te in skf.split(Z, y_bin):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Z[tr], y_bin[tr])
    proba = clf.predict_proba(Z[te])[:, 1]
    fpr, tpr, _ = roc_curve(y_bin[te], proba)
    tprs.append(np.interp(np.linspace(0, 1, 100), fpr, tpr))
    aucs.append(roc_auc_score(y_bin[te], proba))

mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
mean_auc = np.mean(aucs)

plt.figure(figsize=(10, 8))
plt.plot(np.linspace(0, 1, 100), mean_tpr, color='darkblue', lw=3, 
         label=f'Mean ROC (AUC = {mean_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
plt.title('Binary Detection Performance (Real Data)', fontsize=16, fontweight='bold')
plt.legend(loc='lower right', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xlim([0, 1])
plt.ylim([0, 1.05])
plt.tight_layout()
plt.savefig(OUT_DIR / 'fig1_roc_proper.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: fig1_roc_proper.png (AUC={mean_auc:.2f})")

# ──────────────────────────────────────────────────────────────
# FIGURE 2: CONFUSION MATRIX (SIMPLIFIED)
# ──────────────────────────────────────────────────────────────
print("\n📊 Generating Fig 2: Confusion Matrix...")
clf_cm = RandomForestClassifier(n_estimators=100, random_state=42)
clf_cm.fit(Z, y_bin)
y_pred = clf_cm.predict(Z)
cm = confusion_matrix(y_bin, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign', 'Attack'], 
            yticklabels=['Benign', 'Attack'])
plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
plt.ylabel('True Label', fontsize=12, fontweight='bold')
plt.title('Binary Classification Confusion Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'fig2_cm_proper.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✅ Saved: fig2_cm_proper.png")

# ──────────────────────────────────────────────────────────────
# FIGURE 3: FEATURE IMPORTANCE (PROPER)
# ──────────────────────────────────────────────────────────────
print("\n📊 Generating Fig 3: Feature Importance...")
importances = clf_cm.feature_importances_
feat_names = ['Event Count', 'Avg Duration', 'Max Duration', 'GC Ratio']

plt.figure(figsize=(10, 6))
plt.barh(feat_names, importances, color='steelblue', edgecolor='black', linewidth=1.5)
plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
plt.title('Feature Importance for Attack Detection', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / 'fig3_features_proper.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✅ Saved: fig3_features_proper.png")

# ──────────────────────────────────────────────────────────────
# FIGURE 4: ARCHITECTURE DIAGRAM (PROPER ARROWS)
# ──────────────────────────────────────────────────────────────
print("\n📊 Generating Fig 4: Architecture Diagram...")
fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('off')
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)

def draw_block(x, y, w, h, text_lines, color, border_color='black'):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", 
                                 fc=color, ec=border_color, lw=2.5, alpha=0.95, zorder=2)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, "\n".join(text_lines), ha='center', va='center', 
            fontsize=13, fontweight='bold', wrap=True, zorder=3)
    return x + w, y + h/2

def draw_proper_arrow(sx, sy, ex, ey, curve_height=0.3, label=None, color='black'):
    """Draw smooth curved arrow without rotation issues."""
    # Create curved path
    ctrl_x = (sx + ex) / 2
    ctrl_y = (sy + ey) / 2 + curve_height
    
    verts = [(sx, sy), (ctrl_x, ctrl_y), (ex, ey)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    path = Path(verts, codes)
    
    patch = patches.PathPatch(path, facecolor='none', ec=color, lw=2.5, zorder=1)
    ax.add_patch(patch)
    
    # Add arrowhead at end point
    arrow_len = 0.3
    angle = np.arctan2(ey - ctrl_y, ex - ctrl_x)
    arrow_x = ex - arrow_len * np.cos(angle)
    arrow_y = ey - arrow_len * np.sin(angle)
    
    ax.arrow(arrow_x, arrow_y, 
             arrow_len * np.cos(angle), arrow_len * np.sin(angle),
             head_width=0.15, head_length=0.2, fc=color, ec=color, zorder=1)
    
    if label:
        ax.text(ctrl_x, ctrl_y + 0.3, label, ha='center', va='bottom', 
                fontsize=11, style='italic', fontweight='bold', color='#333')

# Draw blocks with better spacing
p1_end, p1_mid = draw_block(0.5, 5.0, 2.5, 1.2, ["Browser Runtime", "(V8 / SpiderMonkey)"], '#e3f2fd')
p2_end, p2_mid = draw_block(3.5, 5.0, 2.5, 1.2, ["Telemetry\nCollector", "(CDP / strace)"], '#fff3e0')
p3_end, p3_mid = draw_block(6.5, 5.0, 2.5, 1.2, ["Feature\nExtractor", "(Copula Transform)"], '#ffebee')
p4_end, p4_mid = draw_block(3.5, 2.0, 2.5, 1.2, ["ML Classifier", "(Random Forest)"], '#f3e5f5')
p5_end, p5_mid = draw_block(6.5, 2.0, 2.5, 1.2, ["Sentinel Engine", "(Real-Time Plugins)"], '#e8f5e9')

# Draw arrows with proper curves
draw_proper_arrow(p1_end, p1_mid, 3.5, p2_mid, 0.2, "Raw Events")
draw_proper_arrow(p2_end, p2_mid, 6.5, p3_mid, 0.2, "Normalized Features")
draw_proper_arrow(7.75, 4.4, 4.75, 3.2, -0.5, "Training Phase")
draw_proper_arrow(4.75, 2.6, 6.5, 3.2, 0.2, "Model Weights")
draw_proper_arrow(7.75, 4.4, 7.75, 3.2, 0.0, "Live Inference")

# Title
plt.text(6, 6.5, "Figure 4: End-to-End Behavioral Detection Pipeline", 
         ha='center', va='center', fontsize=18, fontweight='bold', color='#222')

plt.tight_layout()
plt.savefig(OUT_DIR / 'fig4_architecture_proper.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✅ Saved: fig4_architecture_proper.png")

print("\n" + "="*80)
print("🎉 ALL FIGURES GENERATED SUCCESSFULLY!")
print(f"📂 Location: {OUT_DIR.resolve()}")
print("="*80)
