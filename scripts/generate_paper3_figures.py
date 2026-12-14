#!/usr/bin/env python3
"""scripts/generate_paper3_figures.py — Paper 3 figures from bench_advanced_v7.log."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LOG = Path("docs/bench_advanced_v7.log")
OUT = Path("paper3/figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "legend.fontsize": 9, "figure.dpi": 300})

def parse_log(path):
    text = path.read_text()
    blocks = re.split(r"########## RAW DIR: (\S+) ##########", text)
    results = {}
    for i in range(1, len(blocks), 2):
        os_name = "linux" if "linux" in blocks[i] else "win10"
        body = blocks[i + 1]
        table = re.search(
            r"=== Advanced Feature Ablation ===\s*\n\s*stage\s+roc_auc_mean\s+roc_auc_std\s*\n(.*?)\n\n=== DeLong",
            body, re.DOTALL)
        methods = {}
        if table:
            for line in table.group(1).strip().splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    methods[parts[0]] = float(parts[1])
        delong = {}
        dblock = re.search(r"=== DeLong tests.*?===\n(.*?)(?:\n\n|\Z)", body, re.DOTALL)
        if dblock:
            for line in dblock.group(1).strip().splitlines():
                m = re.search(r"([\w_]+)\s*:\s*z\s*=\s*(-?[\d.]+),\s*p\s*=\s*([\d.eE+-]+)", line)
                if m:
                    delong[m.group(1)] = (float(m.group(2)), float(m.group(3)))
        results[os_name] = {"methods": methods, "delong": delong}
    return results

def fig_bar(results, os_name, filename):
    methods = results[os_name]["methods"]
    names = list(methods.keys())
    aucs = [methods[n] for n in names]
    colors = []
    for n in names:
        if "ZigZag" in n: colors.append("#2ecc71")
        elif "EventRate" in n: colors.append("#e74c3c")
        elif "FisherRao" in n: colors.append("#3498db")
        elif "PathSig" in n: colors.append("#9b59b6")
        else: colors.append("#95a5a6")
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(range(len(names)), aucs, color=colors, alpha=0.85)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    for i, (bar, auc) in enumerate(zip(bars, aucs)):
        ax.text(auc + 0.005, i, f"{auc:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("ROC-AUC")
    ax.set_title(f"Paper 3 Ablation — {os_name.upper()}")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {OUT / filename}")

def fig_delong_heatmap(results):
    methods = ["3b_Plus_FisherRao", "3c_Plus_PathSig", "3d_Plus_Laplacian",
               "3e_Full_Advanced", "3f_Plus_ZigZag", "3g_EventRate_Only"]
    os_names = ["linux", "win10"]
    z_matrix = np.zeros((len(methods), len(os_names)))
    for j, os_name in enumerate(os_names):
        for i, m in enumerate(methods):
            z, _ = results[os_name]["delong"].get(m, (0.0, 1.0))
            z_matrix[i, j] = z
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(z_matrix, cmap="RdYlGn", aspect="auto", vmin=-4, vmax=7)
    ax.set_xticks(range(len(os_names)))
    ax.set_xticklabels([o.upper() for o in os_names])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    for i in range(len(methods)):
        for j in range(len(os_names)):
            ax.text(j, i, f"{z_matrix[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Session-Level DeLong z-score vs baseline\n(green = better, red = worse)")
    fig.colorbar(im, ax=ax, label="z")
    fig.tight_layout()
    fig.savefig(OUT / "fig_p3_3_delong_session.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {OUT / 'fig_p3_3_delong_session.png'}")

def fig_cross_os_gap(results):
    methods = list(results["linux"]["methods"].keys())
    gaps = [results["linux"]["methods"][m] - results["win10"]["methods"].get(m, 0) for m in methods]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(range(len(methods)), gaps, color="#34495e", alpha=0.85)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    for i, (bar, g) in enumerate(zip(bars, gaps)):
        ax.text(i, g + 0.005, f"{g:.3f}", ha="center", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("AUC(Linux) − AUC(Windows)")
    ax.set_title("Cross-OS gap per method")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_p3_4_cross_os_gap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {OUT / 'fig_p3_4_cross_os_gap.png'}")

def main():
    if not LOG.exists():
        raise SystemExit(f"❌ {LOG} not found. Run run_advanced_benchmark.py first.")
    results = parse_log(LOG)
    print(f"Parsed: {list(results.keys())}")
    fig_bar(results, "linux", "fig_p3_1_ablation_linux.png")
    fig_bar(results, "win10", "fig_p3_2_ablation_win.png")
    fig_delong_heatmap(results)
    fig_cross_os_gap(results)
    print(f"\n✅ All Paper 3 figures saved to {OUT}/")

if __name__ == "__main__":
    main()
