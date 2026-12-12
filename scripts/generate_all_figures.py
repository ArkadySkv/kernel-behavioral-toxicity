#!/usr/bin/env python3
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from src.feature_pipeline import build_features
from src.run_benchmark import load_verified_raw_sessions
from src.static_toxicity import attach_static_features

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9, "figure.dpi": 300})

def save_both(fig, filename: str):
    for directory in (Path("paper/figures"), Path("docs/figures")):
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def get_auc_safe(y_true, y_pred):
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return roc_auc_score(y_true, y_pred)

def load_all_data():
    win_dir = Path("data/raw_win")
    lin_dir = Path("data/raw_linux")
    dfs = []
    
    if win_dir.exists():
        g_win, k_win, b_win = load_verified_raw_sessions(win_dir)
        g_win["os_tag"] = "win10"
        df_win = attach_static_features(build_features(g_win, k_win), session_binaries=b_win, is_real_data=True)
        dfs.append(df_win)
        
    if lin_dir.exists():
        g_lin, k_lin, b_lin = load_verified_raw_sessions(lin_dir)
        g_lin["os_tag"] = "linux"
        df_lin = attach_static_features(build_features(g_lin, k_lin), session_binaries=b_lin, is_real_data=True)
        dfs.append(df_lin)
        
    return pd.concat(dfs, ignore_index=True)

def generate_fig1(df):
    """Action-Level vs Session-Level (StratifiedGroupKFold)"""
    lin_df = df[df["os_tag"] == "linux"].copy()
    feature_cols = [c for c in df.columns if c not in ["session_id", "action_ts_ms", "is_toxic", "regime", "os_tag", "workload"]]
    
    if len(np.unique(lin_df["is_toxic"])) < 2:
        print("[SKIP] Fig1: Not enough classes.")
        return

    sgkf = StratifiedGroupKFold(n_splits=3)
    act_aucs = []
    sess_aucs = []

    for tr, te in sgkf.split(lin_df, lin_df["is_toxic"], groups=lin_df["session_id"]):
        tr_df, te_df = lin_df.iloc[tr], lin_df.iloc[te]
        
        clf = lgb.LGBMClassifier(n_estimators=120, num_leaves=15, class_weight="balanced", verbose=-1)
        clf.fit(tr_df[feature_cols], tr_df["is_toxic"])
        
        # Action-Level
        act_preds = clf.predict_proba(te_df[feature_cols])[:, 1]
        act_aucs.append(get_auc_safe(te_df["is_toxic"], act_preds))
        
        # Session-Level (Усредняем предсказания)
        te_df = te_df.copy()
        te_df["pred"] = act_preds
        sess_df = te_df.groupby("session_id").agg(y_true=("is_toxic", "max"), y_pred=("pred", "mean")).reset_index()
        sess_aucs.append(get_auc_safe(sess_df["y_true"], sess_df["y_pred"]))

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Action-Level", "Session-Level"], [np.nanmean(act_aucs), np.nanmean(sess_aucs)], color=["#e67e22", "#2ecc71"], alpha=0.8)
    for bar in bars:
        if not np.isnan(bar.get_height()):
            ax.annotate(f"{bar.get_height():.4f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Action-Level vs Session-Level (Linux eBPF)")
    ax.grid(axis="y", alpha=0.3)
    save_both(fig, "fig1_action_vs_session.png")

def generate_fig2(df):
    """TDA Phase Space (Aggregated by Session)"""
    sess_tda = df.groupby("session_id").agg(
        regime=("regime", "first"),
        h0=("tda_h0_persistence", "mean"),
        h1=("tda_h1_loop_persistence", "mean")
    ).reset_index()
    
    regimes = ["human", "bot_mem", "bot_uinput", "bot_stealth_jitter", "bot_throttled_burst"]
    labels = ["Human", "Bot\n(Mem)", "Bot\n(uinput)", "Bot\n(Jitter)", "Bot\n(Burst)"]
    colors = ["#2ecc71", "#e74c3c", "#e67e22", "#9b59b6", "#34495e"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in [(axes[0], "h0", "Session-Avg H0 Persistence"), (axes[1], "h1", "Session-Avg H1 Persistence")]:
        data = [sess_tda[sess_tda["regime"] == r][col].dropna().to_numpy() for r in regimes]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Topological Persistence: Human vs Bots", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig2_tda_phase_space.png")

def generate_fig3(df):
    """TDA Ablation (StratifiedGroupKFold)"""
    win_df = df[df["os_tag"] == "win10"].copy()
    feature_cols = [c for c in df.columns if c not in ["session_id", "action_ts_ms", "is_toxic", "regime", "os_tag", "workload"]]
    kernel_cols = [c for c in feature_cols if "tda_" not in c]
    
    if len(np.unique(win_df["is_toxic"])) < 2:
        return

    sgkf = StratifiedGroupKFold(n_splits=3)
    k_aucs = []
    t_aucs = []

    for tr, te in sgkf.split(win_df, win_df["is_toxic"], groups=win_df["session_id"]):
        tr_df, te_df = win_df.iloc[tr], win_df.iloc[te]
        
        # Kernel Only
        clf_k = lgb.LGBMClassifier(n_estimators=120, num_leaves=15, class_weight="balanced", verbose=-1).fit(tr_df[kernel_cols], tr_df["is_toxic"])
        preds_k = clf_k.predict_proba(te_df[kernel_cols])[:, 1]
        te_k = te_df.copy(); te_k["pred"] = preds_k
        sess_k = te_k.groupby("session_id").agg(y_true=("is_toxic", "max"), y_pred=("pred", "mean")).reset_index()
        k_aucs.append(get_auc_safe(sess_k["y_true"], sess_k["y_pred"]))
        
        # Kernel + TDA
        clf_t = lgb.LGBMClassifier(n_estimators=120, num_leaves=15, class_weight="balanced", verbose=-1).fit(tr_df[feature_cols], tr_df["is_toxic"])
        preds_t = clf_t.predict_proba(te_df[feature_cols])[:, 1]
        te_t = te_df.copy(); te_t["pred"] = preds_t
        sess_t = te_t.groupby("session_id").agg(y_true=("is_toxic", "max"), y_pred=("pred", "mean")).reset_index()
        t_aucs.append(get_auc_safe(sess_t["y_true"], sess_t["y_pred"]))

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Kernel Only", "Kernel + TDA"], [np.nanmean(k_aucs), np.nanmean(t_aucs)], color=["#e67e22", "#2ecc71"], alpha=0.8)
    for bar in bars:
        if not np.isnan(bar.get_height()):
            ax.annotate(f"{bar.get_height():.4f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Session-Level ROC-AUC")
    ax.set_title("TDA Ablation (Windows ETW)")
    ax.grid(axis="y", alpha=0.3)
    save_both(fig, "fig3_tda_ablation.png")

def main():
    df = load_all_data()
    generate_fig1(df)
    generate_fig2(df)
    generate_fig3(df)
    print("Figures regenerated with StratifiedGroupKFold.")

if __name__ == "__main__":
    main()
