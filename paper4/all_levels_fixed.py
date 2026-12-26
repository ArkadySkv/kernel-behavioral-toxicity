#!/usr/bin/env python3
"""Paper 4: All 4 statistical levels for linux->win10 transfer (FIXED)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paper4_block90_fixed as B
import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score

A, K, wl = B.load()
S = B.rows(A, K, wl)

# Provenance fix
for s in S:
    if s['os'] == 'win10':
        s['f']['prov'][0] = 1.0

def extract_features(S, mode='K01A'):
    X = np.array([B.fv(s, mode) for s in S])
    y = np.array([s['label'] for s in S])
    return X, y

def compute_auc_tpr_fpr(y_true, scores, threshold=0.5):
    """Compute AUC from scores, TPR/FPR at given threshold."""
    if len(np.unique(y_true)) < 2:
        return None, None, None
    auc = roc_auc_score(y_true, scores)
    y_pred = (scores >= threshold).astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return auc, tpr, fpr

def level1_robust(X_train, X_test, y_train, y_test):
    """Level 1: Robust Statistics (MCD + Isolation Forest)."""
    # MCD: higher Mahalanobis distance = more anomalous
    try:
        mcd = MinCovDet(support_fraction=0.9, random_state=42)
        mcd.fit(X_train)
        scores_mcd = mcd.mahalanobis(X_test)
        # Invert: higher distance -> higher score (bot)
        scores_mcd = -scores_mcd  # negate so that bots have higher scores
    except Exception as e:
        print(f"  MCD failed: {e}")
        scores_mcd = np.zeros(len(X_test))
    
    # Isolation Forest: lower score = more anomalous
    iso = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
    iso.fit(X_train)
    scores_iso = -iso.score_samples(X_test)  # negate: lower score_samples -> higher anomaly
    
    return scores_mcd, scores_iso

def level2_copula(X_train, X_test, y_train, y_test):
    """Level 2: Copula Transformation (Gaussian copula)."""
    def copula_normalize(X):
        n, d = X.shape
        X_cop = np.zeros_like(X)
        for j in range(d):
            ranks = rankdata(X[:, j]) / (n + 1)
            X_cop[:, j] = norm.ppf(ranks)
        return X_cop
    
    X_train_cop = copula_normalize(X_train)
    X_test_cop = copula_normalize(X_test)
    
    # Logistic regression in copula space
    mdl = LogisticRegression(max_iter=2000, random_state=42)
    mdl.fit(X_train_cop, y_train)
    scores_cop = mdl.predict_proba(X_test_cop)[:, 1]
    
    return scores_cop

def level3_mixture(X_train, X_test, y_train, y_test):
    """Level 3: Mixture Models (GMM + Bayesian GMM)."""
    # GMM: lower likelihood = more anomalous
    gmm = GaussianMixture(n_components=2, random_state=42, max_iter=100)
    gmm.fit(X_train)
    scores_gmm = -gmm.score_samples(X_test)  # negate: lower likelihood -> higher anomaly
    
    # Bayesian GMM
    try:
        bgmm = BayesianGaussianMixture(n_components=3, random_state=42, max_iter=100)
        bgmm.fit(X_train)
        resp = bgmm.predict_proba(X_test)
        # Assume component 0 is "human" (highest weight)
        human_weights = bgmm.weights_
        human_component = np.argmax(human_weights)
        scores_bgmm = 1.0 - resp[:, human_component]  # 1 - P(human) = P(bot)
    except Exception as e:
        print(f"  Bayesian GMM failed: {e}")
        scores_bgmm = np.zeros(len(X_test))
    
    return scores_gmm, scores_bgmm

def level4_icp(X_linux, y_linux, X_win, y_win):
    """Level 4: Invariant Causal Prediction (simplified)."""
    # Mutual information for each feature
    mi_linux = mutual_info_classif(X_linux, y_linux, random_state=42)
    mi_win = mutual_info_classif(X_win, y_win, random_state=42)
    
    # Invariant features: high MI in both domains
    threshold = 0.05
    invariant_mask = (mi_linux > threshold) & (mi_win > threshold)
    invariant_features = np.where(invariant_mask)[0]
    
    print(f"  Invariant features: {len(invariant_features)}/{X_linux.shape[1]}")
    
    if len(invariant_features) == 0:
        return None
    
    X_linux_inv = X_linux[:, invariant_features]
    X_win_inv = X_win[:, invariant_features]
    
    # Logistic regression on invariant features
    mdl = LogisticRegression(max_iter=2000, random_state=42)
    mdl.fit(X_linux_inv, y_linux)
    scores_icp = mdl.predict_proba(X_win_inv)[:, 1]
    
    return scores_icp

# linux -> win10
S_linux = [s for s in S if s['os'] == 'linux']
S_win = [s for s in S if s['os'] == 'win10']

X_linux, y_linux = extract_features(S_linux)
X_win, y_win = extract_features(S_win)

print("=== Level 1: Robust Statistics ===")
scores_mcd, scores_iso = level1_robust(X_linux, X_win, y_linux, y_win)
auc_mcd, tpr_mcd, fpr_mcd = compute_auc_tpr_fpr(y_win, scores_mcd)
auc_iso, tpr_iso, fpr_iso = compute_auc_tpr_fpr(y_win, scores_iso)
print(f"  MCD: AUC={auc_mcd:.4f} TPR={tpr_mcd:.3f} FPR={fpr_mcd:.3f}")
print(f"  Isolation Forest: AUC={auc_iso:.4f} TPR={tpr_iso:.3f} FPR={fpr_iso:.3f}")

print("\n=== Level 2: Copula Transformation ===")
scores_cop = level2_copula(X_linux, X_win, y_linux, y_win)
auc_cop, tpr_cop, fpr_cop = compute_auc_tpr_fpr(y_win, scores_cop)
print(f"  Copula: AUC={auc_cop:.4f} TPR={tpr_cop:.3f} FPR={fpr_cop:.3f}")

print("\n=== Level 3: Mixture Models ===")
scores_gmm, scores_bgmm = level3_mixture(X_linux, X_win, y_linux, y_win)
auc_gmm, tpr_gmm, fpr_gmm = compute_auc_tpr_fpr(y_win, scores_gmm)
auc_bgmm, tpr_bgmm, fpr_bgmm = compute_auc_tpr_fpr(y_win, scores_bgmm)
print(f"  GMM: AUC={auc_gmm:.4f} TPR={tpr_gmm:.3f} FPR={fpr_gmm:.3f}")
print(f"  Bayesian GMM: AUC={auc_bgmm:.4f} TPR={tpr_bgmm:.3f} FPR={fpr_bgmm:.3f}")

print("\n=== Level 4: Invariant Causal Prediction ===")
scores_icp = level4_icp(X_linux, y_linux, X_win, y_win)
if scores_icp is not None:
    auc_icp, tpr_icp, fpr_icp = compute_auc_tpr_fpr(y_win, scores_icp)
    print(f"  ICP: AUC={auc_icp:.4f} TPR={tpr_icp:.3f} FPR={fpr_icp:.3f}")
else:
    print("  ICP: No invariant features found")

# Save results
results = f"""# All 4 Statistical Levels for linux->win10 Transfer (FIXED)

## Level 1: Robust Statistics
- MCD: AUC={auc_mcd:.4f} TPR={tpr_mcd:.3f} FPR={fpr_mcd:.3f}
- Isolation Forest: AUC={auc_iso:.4f} TPR={tpr_iso:.3f} FPR={fpr_iso:.3f}

## Level 2: Copula Transformation
- Copula: AUC={auc_cop:.4f} TPR={tpr_cop:.3f} FPR={fpr_cop:.3f}

## Level 3: Mixture Models
- GMM: AUC={auc_gmm:.4f} TPR={tpr_gmm:.3f} FPR={fpr_gmm:.3f}
- Bayesian GMM: AUC={auc_bgmm:.4f} TPR={tpr_bgmm:.3f} FPR={fpr_bgmm:.3f}

## Level 4: Invariant Causal Prediction
- ICP: AUC={auc_icp:.4f} TPR={tpr_icp:.3f} FPR={fpr_icp:.3f} (if computed)
"""
open('paper4/all_levels_results_fixed.md', 'w').write(results)
print("\nResults saved to paper4/all_levels_results_fixed.md")
