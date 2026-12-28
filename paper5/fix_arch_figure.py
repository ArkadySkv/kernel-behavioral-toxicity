#!/usr/bin/env python3
"""Regenerate fig4_architecture.png with safe margins (no clipped blocks)."""
import pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = pathlib.Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)

BW, BH = 3.0, 1.6
fig, ax = plt.subplots(figsize=(13, 7.5))
ax.set_xlim(0, 16)          # margin: last block ends 15.6 (+pad .1) < 16
ax.set_ylim(0, 9)
ax.set_aspect('equal')
ax.axis('off')

def box(x, y, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0.1",
                                fc=color, ec='#222222', lw=1.8, zorder=2))
    ax.text(x + BW/2, y + BH/2, "\n".join(lines), ha='center', va='center',
            fontsize=10, fontweight='bold', zorder=3)
    return (x, y, x + BW, y + BH)

def arrow(p1, p2, rad=0.0, label=None, lpos=None):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=16,
                                 lw=1.6, color='#333333', zorder=1,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text(lpos[0], lpos[1], label, ha='center', va='center',
                fontsize=8, style='italic', color='#444444', zorder=4,
                bbox=dict(fc='white', ec='none', alpha=0.9, pad=1.0))

# top row (y=6.2): gaps of 1.0 between blocks for arrows+labels
b1 = box(0.6,  6.2, ["Browser Runtime", "(V8 / SpiderMonkey)"], '#dbeafe')
b2 = box(4.6,  6.2, ["Telemetry Collector", "(CDP / strace)"],   '#fef3c7')
b3 = box(8.6,  6.2, ["Feature Extractor", "(Copula Transform)"],'#fee2e2')
b4 = box(12.6, 6.2, ["Sentinel Engine", "(Real-Time Plugins)"], '#dcfce7')
# bottom row
b5 = box(6.6,  2.2, ["ML Classifier", "(LogReg / RF)"],         '#f3e5f5')

cy = 6.2 + BH/2                      # 7.0
arrow((3.72, cy), (4.48, cy), 0.0, "raw events",        (4.1, 7.45))
arrow((7.72, cy), (8.48, cy), 0.0, "normalized\nfeatures", (8.1, 7.60))
arrow((11.72, cy), (12.48, cy), 0.0, "live\ninference",  (12.1, 7.60))
arrow((10.1, 6.08), (8.1, 3.92), 0.25, "training",      (9.9, 5.0))
arrow((9.72, 3.0), (14.1, 6.12), -0.25, "model weights", (12.3, 4.2))

ax.text(8, 8.6, "End-to-end behavioral detection pipeline",
        ha='center', va='center', fontsize=14, fontweight='bold')
ax.text(8, 0.9, "Runtime-agnostic: one feature space for V8 and SpiderMonkey; "
        "pluggable CWE detectors in Sentinel.",
        ha='center', va='center', fontsize=9, style='italic', color='#555555')

fig.savefig(OUT / 'fig4_architecture.png', dpi=200,
            bbox_inches='tight', pad_inches=0.2)
plt.close(fig)
print("[ok] saved", OUT / 'fig4_architecture.png')
