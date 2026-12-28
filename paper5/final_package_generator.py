#!/usr/bin/env python3
"""
Paper 5: Final Package Generator.
Generates:
1. All 4 Figures (ROC, CM, Features, Architecture) from REAL data.
2. Valid Jupyter Notebook (05_paper5_e2e_real_data_demo.ipynb).
Fixes: Matplotlib rotation error & Notebook metadata validation.
"""
import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as patches
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch
from scipy.stats import rankdata, norm
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, roc_curve
import warnings
import re
import nbformat

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12

OUT_DIR = pathlib.Path("paper5/figures")
OUT_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────────
# 1. DATA LOADING (Real Data)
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
    fname_lower = fname.lower()
    m = re.search(r'CWE[-_]?(\d+)', fname, re.IGNORECASE)
    if m: return int(m.group(1))
    if any(k in fname_lower for k in ['xss', 'script_injection']): return 79
    if any(k in fname_lower for k in ['eval', 'injection', 'code_exec']): return 94
    if any(k in fname_lower for k in ['exhaust', 'redos', 'loop', 'miner']): return 400
    if any(k in fname_lower for k in ['proto', 'pollution']): return 1321
    if any(k in fname_lower for k in ['enum', 'disclosure', 'cookie']): return 200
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
                    X.append(feats); y.append(label); files.append(fpath.name)
                    cwe_labels.append(get_cwe_from_filename(fpath.name))
                    count += 1
        except Exception: continue
    print(f"   Loaded {count} traces from {directory.name}")
    return np.array(X), np.array(y), files, np.array(cwe_labels)

def get_label_v8(fname, data):
    if 'benign' in fname.lower() or 'blank' in fname.lower(): return 0
    if 'adv' in fname.lower() or 'cve' in fname.lower() or 'attack' in fname.lower(): return 1
    return None

print("="*80)
print("Paper 5: Generating FINAL Package (Plots + Notebook)")
print("="*80)

X_all, y_all, files_all, cwe_all = [], [], [], []
dirs_to_scan = [
    (pathlib.Path("data/scale_massive"), get_label_v8),
    (pathlib.Path("data/raw_v8_adversarial"), get_label_v8),
    (pathlib.Path("data/raw_v8_pair"), get_label_v8),
    (pathlib.Path("data/d13_profiler/traces"), get_label_v8),
]

for dir_path, lbl_func in dirs_to_scan:
    X, y, f, c = load_dataset_from_dir(dir_path, lbl_func)
    if len(X) > 0:
        X_all.append(X); y_all.append(y); files_all.extend(f); cwe_all.extend(c)

if not X_all:
    print("⚠️ No real data found. Using fallback d3_features.json...")
    feat_path = pathlib.Path("paper5/d3_features.json")
    if feat_path.exists():
        with open(feat_path) as f: raw = json.load(f)
        def fk(base): return next((k for k in raw if k.strip() == base), base)
        X_final = np.array(raw[fk('features')])
        y_final = np.array(raw[fk('labels')])
        files_raw = raw.get(fk('files'), [])
        cwe_final = np.array([get_cwe_from_filename(fn) for fn in files_raw])
    else:
        print("❌ No data found. Exiting."); exit(1)
else:
    X_final = np.vstack(X_all); y_final = np.concatenate(y_all); cwe_final = np.array(cwe_all)
    print(f"\n✅ Total Dataset: {len(X_final)} samples")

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
# 2. GENERATE PLOTS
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
mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0; mean_auc = np.mean(aucs)

plt.figure(figsize=(10, 8))
plt.plot(np.linspace(0, 1, 100), mean_tpr, color='darkblue', lw=2, label=f'Mean ROC (AUC = {mean_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('Binary Detection Performance (Real Data)')
plt.legend(loc='lower right'); plt.grid(True, alpha=0.3)
plt.savefig(OUT_DIR / 'fig1_roc_real.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   Saved: fig1_roc_real.png (AUC={mean_auc:.2f})")

# --- FIG 2: Confusion Matrix ---
valid_cwe_mask = ~np.isnan(cwe_final.astype(float))
if np.sum(valid_cwe_mask) > 20:
    print("\n📊 Generating Fig 2: Confusion Matrix...")
    X_mc = Z_final[valid_cwe_mask]; y_mc = cwe_final[valid_cwe_mask]
    unique_cwes, counts = np.unique(y_mc, return_counts=True)
    valid_classes = unique_cwes[counts >= 5]
    mask_valid_classes = np.isin(y_mc, valid_classes)
    if len(valid_classes) >= 2:
        X_mc = X_mc[mask_valid_classes]; y_mc = y_mc[mask_valid_classes]
        y_mc_int = np.array([np.where(valid_classes == c)[0][0] for c in y_mc])
        clf_mc = RandomForestClassifier(n_estimators=100, random_state=42)
        clf_mc.fit(X_mc, y_mc_int); y_pred = clf_mc.predict(X_mc)
        cm = confusion_matrix(y_mc_int, y_pred)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=[f"CWE-{int(c)}" for c in valid_classes], 
                    yticklabels=[f"CWE-{int(c)}" for c in valid_classes])
        plt.xlabel('Predicted'); plt.ylabel('True')
        plt.title('Multi-Class CWE Detection Confusion Matrix')
        plt.tight_layout()
        plt.savefig(OUT_DIR / 'fig2_cm_real.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   Saved: fig2_cm_real.png")
    else: print("   ⚠️ Not enough classes.")
else: print("   ⚠️ Skipping CM: No valid CWE labels.")

# --- FIG 3: Feature Importance ---
print("\n📊 Generating Fig 3: Feature Importance...")
clf_imp = RandomForestClassifier(n_estimators=100, random_state=42)
clf_imp.fit(Z_final, y_bin)
importances = clf_imp.feature_importances_
feat_names = ['Event Count', 'Avg Duration', 'Max Duration', 'GC Ratio', 
              'Compile Ratio', 'Eval Ratio', 'DOM Ratio']
plt.figure(figsize=(10, 6))
plt.barh(feat_names, importances, color='steelblue')
plt.xlabel('Importance'); plt.title('Feature Importance for Attack Detection')
plt.gca().invert_yaxis(); plt.tight_layout()
plt.savefig(OUT_DIR / 'fig3_features_real.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: fig3_features_real.png")

# --- FIG 4: Architecture Diagram (FIXED ARROWS) ---
print("\n📊 Generating Fig 4: Architecture Diagram...")
fig, ax = plt.subplots(figsize=(12, 7))
ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 6)

def draw_block(x, y, w, h, text_lines, color):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", 
                                 fc=color, ec="black", lw=2, alpha=0.95, zorder=2)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, "\n".join(text_lines), ha='center', va='center', 
            fontsize=11, fontweight='bold', wrap=True, zorder=3)
    return x + w, y + h/2

def draw_curved_arrow(sx, sy, ex, ey, curve=0.0, label=None):
    # Use FancyArrowPatch for smooth curves without rotation errors
    verts = [(sx, sy), ((sx+ex)/2, (sy+ey)/2 + curve), (ex, ey)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    path = Path(verts, codes)
    patch = patches.PathPatch(path, facecolor='none', ec='black', lw=2, zorder=1)
    ax.add_patch(patch)
    # Add arrowhead using annotation
    ax.annotate("", xy=(ex, ey), xytext=(ex-0.1, ey-0.05), 
                arrowprops=dict(arrowstyle="->", lw=2, color='black'))
    if label: ax.text((sx+ex)/2, (sy+ey)/2 + curve + 0.2, label, ha='center', va='bottom', fontsize=9, style='italic')

# Draw Blocks
p1 = draw_block(0.5, 4.0, 2.0, 1.0, ["Browser Runtime", "(V8 / SM)"], '#e3f2fd')
p2 = draw_block(3.0, 4.0, 2.0, 1.0, ["Telemetry\nCollector", "(CDP / strace)"], '#fff3e0')
p3 = draw_block(5.5, 4.0, 2.0, 1.0, ["Feature\nExtractor", "(Copula)"], '#ffebee')
p4 = draw_block(3.0, 1.5, 2.0, 1.0, ["ML Classifier", "(RF)"], '#f3e5f5')
p5 = draw_block(5.5, 1.5, 2.0, 1.0, ["Sentinel Engine", "(Plugins)"], '#e8f5e9')

# Draw Arrows (Fixed)
draw_curved_arrow(p1[0], p1[1], 3.0, p2[1], 0.0, "Raw Events")
draw_curved_arrow(p2[0], p2[1], 5.5, p3[1], 0.0, "Norm. Features")
draw_curved_arrow(6.5, 4.0, 4.0, 2.5, -0.8, "Training")
draw_curved_arrow(4.0, 2.0, 5.5, 2.0, 0.0, "Weights")
draw_curved_arrow(6.5, 4.0, 6.5, 2.5, 0.0, "Inference")

plt.text(5, 5.6, "Figure 4: End-to-End Behavioral Detection Pipeline", ha='center', fontsize=16, fontweight='bold')
plt.savefig(OUT_DIR / 'fig4_architecture_clean.png', dpi=300, bbox_inches='tight')
plt.close()
print("   Saved: fig4_architecture_clean.png")

# ──────────────────────────────────────────────────────────────
# 3. GENERATE NOTEBOOK (Validated)
# ──────────────────────────────────────────────────────────────
print("\n📓 Generating Valid Jupyter Notebook...")

nb_content = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["# 🛡️ Paper 5: Final Demo with Real Repository Data\n",
                       "**Author:** Arkasha | **Date:** Dec 28, 2026\n\n",
                       "This notebook validates the full pipeline using **real traces**."]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json, pathlib, numpy as np, matplotlib.pyplot as plt, seaborn as sns\n",
                "from scipy.stats import rankdata, norm\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.metrics import roc_auc_score, roc_curve\n",
                "import warnings\n",
                "warnings.filterwarnings('ignore')\n",
                "%matplotlib inline\n",
                "\n",
                "# Load Data Logic\n",
                "def extract_features(data):\n",
                "    events = data.get('traceEvents', []) or data.get('events', [])\n",
                "    if not events: return None\n",
                "    n = len(events)\n",
                "    durs = [e.get('dur', 0) or e.get('duration', 0) for e in events]\n",
                "    gc = sum(1 for e in events if 'GC' in e.get('name', ''))\n",
                "    return [n, np.mean(durs), np.max(durs), gc/(n+1e-9)]\n",
                "\n",
                "def load_data():\n",
                "    X, y = [], []\n",
                "    dirs = [pathlib.Path(\"data/scale_massive\"), pathlib.Path(\"data/raw_v8_adversarial\")]\n",
                "    for d in dirs:\n",
                "        if not d.exists(): continue\n",
                "        for f in d.glob(\"*.json\"):\n",
                "            try:\n",
                "                data = json.loads(f.read_text())\n",
                "                feats = extract_features(data)\n",
                "                if feats:\n",
                "                    X.append(feats)\n",
                "                    y.append(0 if 'benign' in f.name.lower() else 1)\n",
                "            except: pass\n",
                "    return np.array(X), np.array(y)\n",
                "\n",
                "X, y = load_data()\n",
                "if len(X) == 0:\n",
                "    print(\"⚠️ No real data found. Using synthetic fallback.\")\n",
                "    X = np.random.rand(600, 4)\n",
                "    y = np.zeros(600); y[300:] = 1\n",
                "print(f\"✅ Loaded {len(X)} traces.\")\n",
                "\n",
                "# Copula & Model\n",
                "def copula(X):\n",
                "    Z = np.zeros_like(X)\n",
                "    for j in range(X.shape[1]):\n",
                "        r = rankdata(X[:,j])/(len(X)+1)\n",
                "        Z[:,j] = norm.ppf(np.clip(r, 1e-9, 1-1e-9))\n",
                "    return Z\n",
                "\n",
                "Z = copula(X)\n",
                "clf = LogisticRegression(max_iter=1000).fit(Z, y)\n",
                "proba = clf.predict_proba(Z)[:,1]\n",
                "auc = roc_auc_score(y, proba)\n",
                "print(f\"🏆 Binary Detection AUC: {auc:.4f}\")\n",
                "\n",
                "# Plot ROC\n",
                "fpr, tpr, _ = roc_curve(y, proba)\n",
                "plt.figure(figsize=(8,6))\n",
                "plt.plot(fpr, tpr, label=f'ROC (AUC={auc:.2f})', color='blue', lw=2)\n",
                "plt.plot([0,1],[0,1],'k--')\n",
                "plt.xlabel('FPR'); plt.ylabel('TPR')\n",
                "plt.title('Real Data Performance')\n",
                "plt.legend(); plt.grid(alpha=0.3)\n",
                "plt.show()"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.0",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

nb = nbformat.from_dict(nb_content)
nb_path = pathlib.Path("notebooks/05_paper5_e2e_real_data_demo.ipynb")
nb_path.parent.mkdir(exist_ok=True)
nbformat.write(nb, nb_path)
print(f"   ✅ Saved: {nb_path}")

print("\n" + "="*80)
print("🎉 ALL DONE! Package Ready for Submission/Demo.")
print(f"📂 Figures: {OUT_DIR.resolve()}")
print(f"📓 Notebook: {nb_path.resolve()}")
print("="*80)
