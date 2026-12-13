"""
src/advanced_topology.py — Advanced topological features for KBM-TDA Paper 2.

Formula provenance (exact sections):
- Fisher-Rao: Amari & Nagaoka (2000), "Methods of Information Geometry",
  §3.4 (Canonical divergence), Example 3.4 (Gaussian case), §3.5 (dualistic structure).
  Formula: d_FR(p1, p2) = sqrt(KL(p1||p2) + KL(p2||p1))
  KL(p1||p2) = 0.5 * [ (mu2-mu1)^T Sigma2^{-1} (mu2-mu1)
                     + tr(Sigma2^{-1} Sigma1) - d
                     + log(det Sigma2 / det Sigma1) ]
  NOTE: Bhattacharyya and Hellinger are NOT Fisher-Rao (Amari §3.2-3.5 does not
  define them). Removed to avoid mislabeling.

- Path Signatures: Chevyrev & Kormilitzin (2016), arXiv:1603.03788v2,
  §2 (definition of iterated integrals), §3 (time-augmentation), §4 (ML pipeline).
  Truncated signature of order N=2: (1, S^(1), S^(2)) with dimensions
  1 + (d+1) + (d+1)^2 when time-augmented.

- ZigZag: Carlsson & de Silva (2010), §2 (zigzag modules), §3 (interval decomposition).
  DEFERRED to Paper 2b. Requires gudhi.

- Persistent Laplacians: Memoli et al. (2022), §2 (0-th Laplacian), §3 (persistent spectrum).
  Our addition: adaptive bandwidth sigma = median(dist_sq > 0), which is NOT
  in Memoli; it is a point-cloud stabilization trick.
"""

import numpy as np


# ============================================================
# Hypothesis 1: Fisher-Rao for Gaussians (Amari & Nagaoka, 2000)
# ============================================================

def _gaussian_kl(mu1, Sigma1, mu2, Sigma2, reg=1e-6):
    """
    KL(N(mu1, Sigma1) || N(mu2, Sigma2)).
    Amari & Nagaoka (2000), §3.4, Example 3.4 (Gaussian case):
      KL(p1||p2) = 0.5 * [ (mu2-mu1)^T Sigma2^{-1} (mu2-mu1)
                         + tr(Sigma2^{-1} Sigma1) - d
                         + log(det Sigma2 / det Sigma1) ]
    """
    d = len(mu1)
    Sigma1 = Sigma1 + reg * np.eye(d)
    Sigma2 = Sigma2 + reg * np.eye(d)
    try:
        Sigma2_inv = np.linalg.inv(Sigma2)
    except np.linalg.LinAlgError:
        return 0.0
    diff = mu2 - mu1
    trace_term = np.trace(Sigma2_inv @ Sigma1)
    mean_term = diff @ Sigma2_inv @ diff
    logdet_term = np.log(max(np.linalg.det(Sigma2), 1e-12)) - np.log(max(np.linalg.det(Sigma1), 1e-12))
    return max(float(0.5 * (trace_term + mean_term - d + logdet_term)), 0.0)


def _fisher_rao_symmetric_kl(mu1, Sigma1, mu2, Sigma2):
    """
    Fisher-Rao distance (symmetric KL approximation).
    Amari & Nagaoka (2000), §3.4: for nearby points, d_FR = sqrt(2 * D[p1:p2]);
    for finite points, use symmetrized: d_FR = sqrt(KL(p1||p2) + KL(p2||p1)).
    """
    return float(np.sqrt(
        _gaussian_kl(mu1, Sigma1, mu2, Sigma2) +
        _gaussian_kl(mu2, Sigma2, mu1, Sigma1)
    ))


def compute_fisher_rao_features(X_ref, X_windows, reg=1e-6):
    """
    Distance from each sliding window to a reference (human) distribution.
    Only symmetric KL (Amari §3.4) — no Bhattacharyya, no Hellinger.
    """
    n_windows, k, d = X_windows.shape
    mu_ref = X_ref.mean(axis=0)
    Sigma_ref = np.cov(X_ref, rowvar=False) if X_ref.shape[0] > 1 else np.eye(d)

    distances = np.zeros(n_windows)
    for i in range(n_windows):
        w = X_windows[i]
        mu_w = w.mean(axis=0)
        Sigma_w = np.cov(w, rowvar=False) if w.shape[0] > 1 else np.eye(d)
        distances[i] = _fisher_rao_symmetric_kl(mu_w, Sigma_w, mu_ref, Sigma_ref)
    return distances


# ============================================================
# Hypothesis 2: Path Signatures (Chevyrev & Kormilitzin, 2016)
# ============================================================

def path_signature_level2(path, augment_time=True):
    """
    Truncated signature of order 2.
    Chevyrev & Kormilitzin (2016), §2 (iterated integrals), §3 (time-augmentation).

    Returns:
      (1.0, sig1 (D,), sig2 (D, D))  where D = d+1 if augment_time else d.
      Chevyrev §2 defines signature as (1, S^(1), S^(2), ...); we include the
      leading 1 for full consistency with S^(0).
    """
    path = np.asarray(path, dtype=float)
    n, d = path.shape
    if augment_time:
        t = np.linspace(0.0, 1.0, n).reshape(-1, 1)
        path = np.hstack([t, path])
        d = d + 1

    dX = np.diff(path, axis=0)
    sig1 = dX.sum(axis=0)               # S^(1): ∫ dX

    sig2 = np.zeros((d, d))             # S^(2): ∫_{t1<t2} dX_{t1} ⊗ dX_{t2}
    cum = np.cumsum(dX, axis=0)
    for t2 in range(1, len(dX)):
        sig2 += np.outer(cum[t2 - 1], dX[t2])

    return 1.0, sig1, sig2


def compute_path_signature_features(X_windows, augment_time=True):
    """
    Returns (n_windows, 1 + D + D^2) features: [1, sig1, sig2.flatten()].
    """
    n_windows, k, d = X_windows.shape
    feats = []
    for i in range(n_windows):
        one, s1, s2 = path_signature_level2(X_windows[i], augment_time=augment_time)
        feats.append(np.concatenate([[one], s1, s2.flatten()]))
    return np.array(feats) if feats else np.zeros((0, 0))


# ============================================================
# Hypothesis 3: ZigZag (stub — requires gudhi)
# ============================================================

def compute_zigzag_features(X_windows):
    """
    ZigZag persistence.
    Carlsson & de Silva (2010), §2 (zigzag modules), §3 (interval decomposition).

    DEFERRED to Paper 2b. Requires gudhi >= 3.10:
      pip install gudhi
    For now returns zeros. Do not use in production.
    """
    n = X_windows.shape[0]
    return np.zeros((n, 2))


# ============================================================
# Hypothesis 4: Persistent Laplacian spectrum (Memoli et al., 2022)
# ============================================================

def compute_laplacian_features(X_windows, n_eigenvalues=3):
    """
    Gaussian-kernel Laplacian eigenvalues per window.

    Memoli et al. (2022), §2 (0-th Laplacian L = D - W),
    §3 (persistent spectrum at filtration t).

    Our addition (NOT in Memoli): adaptive bandwidth sigma = median(dist_sq > 0).
    This is a point-cloud stabilization trick; Memoli uses fixed t.
    """
    n_windows, k, d = X_windows.shape
    feats = np.zeros((n_windows, n_eigenvalues))
    for i in range(n_windows):
        w = X_windows[i]
        diff = w[:, None, :] - w[None, :, :]
        dist_sq = (diff ** 2).sum(axis=-1)
        nonzero = dist_sq[dist_sq > 0]
        sigma = np.median(nonzero) if len(nonzero) > 0 else 1.0
        W = np.exp(-dist_sq / (2 * sigma))
        np.fill_diagonal(W, 0.0)
        D = W.sum(axis=1)
        L = np.diag(D) - W
        D_inv_sqrt = 1.0 / np.sqrt(np.maximum(D, 1e-9))
        L_norm = D_inv_sqrt[:, None] * L * D_inv_sqrt[None, :]
        eigs = np.sort(np.linalg.eigvalsh(L_norm))
        feats[i, :] = eigs[1:n_eigenvalues + 1] if len(eigs) > n_eigenvalues else 0.0
    return feats
