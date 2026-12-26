#!/usr/bin/env python3
"""Paper 4: All 4 statistical levels for linux->win10 transfer."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paper4_block90_fixed as B
import numpy as np
from sklearn.covariance import MinCovDet, EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import rankdata, norm

A, K, wl = B.load()
S = B.rows(A, K, wl)

# Provenance fix
for s in S:
    if s['os'] == 'win10':
        s['f']['prov'][0] = 1.0

def extract_features(S, mode='K01A'):
    """Extract feature matrix."""
    X = np.array([B.fv(s, mode) for s in S])
    y = np.array([s['label'] for s in S])
    return X, y

def level1_robust(X_train, X_test, y_train, y_test):
    """Level 1: Robust Statistics (MCD + Isolation Forest)."""
    # MCD covariance
    try:
        mcd = MinCovDet(support_fraction=0.9, random_state=42, max_iter=1000)
        mcd.fit(X_train)
        X_train_rob = mcd.mahalanobis(X_train)
        X_test_rob = mcd.mahalanobis(X_test)
        tau = np.quantile(X_train_rob, 0.95)
        y_pred_mcd = (X_test_rob > tau).astype(int)
    except Exception as e:
        print(f"  MCD failed: {e}")
        y_pred_mcd = np.zeros(len(X_test))
    
    # Isolation Forest
    iso = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
    iso.fit(X_train)
    y_pred_iso = (iso.predict(X_test) == -1).astype(int)
    
    return y_pred_mcd, y_pred_iso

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
    from sklearn.linear_model import LogisticRegression
    mdl = LogisticRegression(max_iter=2000, random_state=42)
    mdl.fit(X_train_cop, y_train)
    y_pred_cop = mdl.predict(X_test_cop)
    
    return y_pred_cop

def level3_mixture(X_train, X_test, y_train, y_test):
    """Level 3: Mixture Models (GMM + Bayesian GMM)."""
    # Standard GMM
    gmm = GaussianMixture(n_components=2, random_state=42, max_iter=100)
    gmm.fit(X_train)
    ll_train = gmm.score_samples(X_train)
    ll_test = gmm.score_samples(X_test)
    tau = np.quantile(ll_train, 0.05)
    y_pred_gmm = (ll_test < tau).astype(int)
    
    # Bayesian GMM
    try:
        bgmm = BayesianGaussianMixture(n_components=3, random_state=42, max_iter=100)
        bgmm.fit(X_train)
        resp = bgmm.predict_proba(X_test)
        human_prob = resp[:, 0]
        y_pred_bgmm = (human_prob < 0.5).astype(int)
    except Exception as e:
        print(f"  Bayesian GMM failed: {e}")
        y_pred_bgmm = np.zeros(len(X_test))
    
    return y_pred_gmm, y_pred_bgmm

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
        return None, None
    
    X_linux_inv = X_linux[:, invariant_features]
    X_win_inv = X_win[:, invariant_features]
    
    # Logistic regression on invariant features
    from sklearn.linear_model import LogisticRegression
    mdl = LogisticRegression(max_iter=2000, random_state=42)
    mdl.fit(X_linux_inv, y_linux)
    y_pred_icp = mdl.predict(X_win_inv)
    
    return y_pred_icp, invariant_features

def compute_metrics(y_true, y_pred):
    """Compute AUC, TPR, FPR."""
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return None, None, None
    auc = roc_auc_score(y_true, y_pred)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return auc, tpr, fpr

# linux -> win10
S_linux = [s for s in S if s['os'] == 'linux']
S_win = [s for s in S if s['os'] == 'win10']

X_linux, y_linux = extract_features(S_linux)
X_win, y_win = extract_features(S_win)

print("=== Level 1: Robust Statistics ===")
y_pred_mcd, y_pred_iso = level1_robust(X_linux, X_win, y_linux, y_win)
auc_mcd, tpr_mcd, fpr_mcd = compute_metrics(y_win, y_pred_mcd)
auc_iso, tpr_iso, fpr_iso = compute_metrics(y_win, y_pred_iso)
print(f"  MCD: AUC={auc_mcd:.4f} TPR={tpr_mcd:.3f} FPR={fpr_mcd:.3f}")
print(f"  Isolation Forest: AUC={auc_iso:.4f} TPR={tpr_iso:.3f} FPR={fpr_iso:.3f}")

print("\n=== Level 2: Copula Transformation ===")
y_pred_cop = level2_copula(X_linux, X_win, y_linux, y_win)
auc_cop, tpr_cop, fpr_cop = compute_metrics(y_win, y_pred_cop)
print(f"  Copula: AUC={auc_cop:.4f} TPR={tpr_cop:.3f} FPR={fpr_cop:.3f}")

print("\n=== Level 3: Mixture Models ===")
y_pred_gmm, y_pred_bgmm = level3_mixture(X_linux, X_win, y_linux, y_win)
auc_gmm, tpr_gmm, fpr_gmm = compute_metrics(y_win, y_pred_gmm)
auc_bgmm, tpr_bgmm, fpr_bgmm = compute_metrics(y_win, y_pred_bgmm)
print(f"  GMM: AUC={auc_gmm:.4f} TPR={tpr_gmm:.3f} FPR={fpr_gmm:.3f}")
print(f"  Bayesian GMM: AUC={auc_bgmm:.4f} TPR={tpr_bgmm:.3f} FPR={fpr_bgmm:.3f}")

print("\n=== Level 4: Invariant Causal Prediction ===")
y_pred_icp, inv_features = level4_icp(X_linux, y_linux, X_win, y_win)
if y_pred_icp is not None:
    auc_icp, tpr_icp, fpr_icp = compute_metrics(y_win, y_pred_icp)
    print(f"  ICP: AUC={auc_icp:.4f} TPR={tpr_icp:.3f} FPR={fpr_icp:.3f}")
else:
    print("  ICP: No invariant features found")

# Save results
results = f"""# All 4 Statistical Levels for linux->win10 Transfer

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
- Invariant features: {len(inv_features) if inv_features is not None else 0}/{X_linux.shape[1]}
"""
open('paper4/all_levels_results.md', 'w').write(results)
print("\nResults saved to paper4/all_levels_results.md")
