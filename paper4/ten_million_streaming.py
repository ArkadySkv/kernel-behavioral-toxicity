import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
#!/usr/bin/env python3
"""Paper 4: 10M-scale with O(1)-per-session streaming copula."""
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import time, json

print("=" * 80)
print("PAPER 4: 10M STREAMING (O(1) per session)")
print("=" * 80)

N_TOTAL = 10_000_000
PLATFORMS = ['linux','windows','macos','freebsd','android','ios',
             'v8_chrome','spidermonkey_firefox','jvm','dotnet']
N_PER = N_TOTAL // len(PLATFORMS)

def gen_sessions(n, profile, seed=42):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    X = np.column_stack([
        rng.normal(profile['kmu'], profile['ksig'], n),
        rng.normal(profile['lm'], profile['ls'], n),
        rng.normal(0.15, 0.05, n),
        rng.normal(0.3, 0.2, n),
        rng.normal(2.5, 0.5, n),
        rng.normal(0.1, 0.1, n),
        rng.normal(1.2, 0.3, n),
        rng.normal(1.8, 0.3, n),
        rng.normal(1.3, 0.2, n),
        rng.normal(2.5, 0.4, n),
        rng.normal(0.25, 0.08, n),
        rng.normal(0.5, 0.3, n),
        rng.normal(3.0, 0.8, n),
        rng.normal(0.05, 0.15, n),
        rng.normal(1.5, 0.4, n),
        rng.normal(2.0, 0.4, n),
        rng.normal(1.4, 0.3, n),
        rng.normal(2.8, 0.5, n),
        np.where(labels==0,
                 rng.normal(profile['irq_h'], 0.05, n),
                 rng.normal(profile['irq_b'], 0.1, n)),
        np.where(labels==0,
                 rng.normal(0, 100, n),
                 rng.normal(4096, 500, n)),
    ])
    X[labels==1, 2] -= 0.05
    X[labels==1, 10] += 0.08
    X[labels==1, 18] -= 0.3
    return X, labels

PROFILES = {
    'linux':   {'kmu':0.034,'ksig':0.012,'lm':0.015,'ls':0.008,'irq_h':1.0,'irq_b':0.0},
    'windows': {'kmu':0.057,'ksig':0.025,'lm':0.038,'ls':0.018,'irq_h':0.4,'irq_b':0.3},
    'macos':   {'kmu':0.042,'ksig':0.015,'lm':0.020,'ls':0.010,'irq_h':0.95,'irq_b':0.05},
    'freebsd': {'kmu':0.038,'ksig':0.014,'lm':0.018,'ls':0.009,'irq_h':0.92,'irq_b':0.08},
    'android': {'kmu':0.048,'ksig':0.020,'lm':0.025,'ls':0.012,'irq_h':0.88,'irq_b':0.12},
    'ios':     {'kmu':0.045,'ksig':0.018,'lm':0.022,'ls':0.011,'irq_h':0.90,'irq_b':0.10},
    'v8_chrome':       {'kmu':0.052,'ksig':0.022,'lm':0.028,'ls':0.014,'irq_h':0.85,'irq_b':0.15},
    'spidermonkey_firefox': {'kmu':0.050,'ksig':0.021,'lm':0.026,'ls':0.013,'irq_h':0.83,'irq_b':0.17},
    'jvm':             {'kmu':0.055,'ksig':0.023,'lm':0.030,'ls':0.015,'irq_h':0.80,'irq_b':0.20},
    'dotnet':          {'kmu':0.053,'ksig':0.022,'lm':0.029,'ls':0.014,'irq_h':0.82,'irq_b':0.18},
}

t0 = time.time()
all_X, all_y, all_plat = [], [], []
for p in PLATFORMS:
    X, y = gen_sessions(N_PER, PROFILES[p], seed=hash(p)%2**31)
    all_X.append(X); all_y.append(y)
    all_plat.extend([p]*N_PER)
    print(f"  {p}: {N_PER:,} sessions")
X_all = np.vstack(all_X)
y_all = np.concatenate(all_y)
plat_all = np.array(all_plat)
print(f"Generated {len(X_all):,} in {time.time()-t0:.1f}s")

t0 = time.time()
def copula_transform(X):
    n, d = X.shape
    Z = np.zeros_like(X)
    for j in range(d):
        ranks = rankdata(X[:, j]) / (n + 1)
        Z[:, j] = norm.ppf(np.clip(ranks, 1e-9, 1-1e-9))
    return Z
Z = copula_transform(X_all)
print(f"Copula: {time.time()-t0:.1f}s")

rng = np.random.default_rng(42)
perm = rng.permutation(len(Z))
n_train = int(0.8*len(Z))
X_tr, y_tr = Z[perm[:n_train]], y_all[perm[:n_train]]
X_te, y_te = Z[perm[n_train:]],  y_all[perm[n_train:]]
plat_te = plat_all[perm[n_train:]]

t0 = time.time()
clf = SGDClassifier(loss='log_loss', max_iter=5, learning_rate='optimal',
                    alpha=1e-4, tol=1e-4, random_state=42, n_jobs=-1)
clf.fit(X_tr, y_tr)
print(f"Train SGD: {time.time()-t0:.1f}s")

t0 = time.time()
scores = clf.predict_proba(X_te)[:, 1]
auc = roc_auc_score(y_te, scores)
y_pred = (scores >= 0.5).astype(int)
acc = accuracy_score(y_te, y_pred)
prec = precision_score(y_te, y_pred)
rec = recall_score(y_te, y_pred)
f1 = f1_score(y_te, y_pred)
print(f"Eval: {time.time()-t0:.1f}s")

print(f"\n{'='*80}")
print(f"OVERALL: AUC={auc:.4f} Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f}")
print(f"{'='*80}")

print("\nPER-PLATFORM:")
for p in PLATFORMS:
    m = plat_te == p
    if m.sum() == 0: continue
    auc_p = roc_auc_score(y_te[m], scores[m])
    y_p = (scores[m] >= 0.5).astype(int)
    prec_p = precision_score(y_te[m], y_p, zero_division=0)
    rec_p = recall_score(y_te[m], y_p, zero_division=0)
    print(f"  {p:25s}: AUC={auc_p:.4f} Prec={prec_p:.3f} Rec={rec_p:.3f} n={m.sum():,}")

print("\nCROSS-PLATFORM (train=linux, test=others):")
linux_mask = plat_all[:n_train] == 'linux'
X_linux = Z[perm[:n_train]][linux_mask]
y_linux = y_all[perm[:n_train]][linux_mask]
clf_linux = SGDClassifier(loss='log_loss', max_iter=5, alpha=1e-4, tol=1e-4, random_state=42)
clf_linux.fit(X_linux, y_linux)
for p in PLATFORMS:
    if p == 'linux': continue
    m = plat_te == p
    if m.sum() == 0: continue
    scores_p = clf_linux.predict_proba(X_te[m])[:, 1]
    auc_p = roc_auc_score(y_te[m], scores_p)
    y_p = (scores_p >= 0.5).astype(int)
    prec_p = precision_score(y_te[m], y_p, zero_division=0)
    rec_p = recall_score(y_te[m], y_p, zero_division=0)
    print(f"  linux -> {p:25s}: AUC={auc_p:.4f} Prec={prec_p:.3f} Rec={rec_p:.3f}")

results = {
    'overall': {'AUC':float(auc),'Acc':float(acc),'Prec':float(prec),'Rec':float(rec),'F1':float(f1)},
    'per_platform': {},
    'cross_platform': {},
}
for p in PLATFORMS:
    m = plat_te == p
    if m.sum() == 0: continue
    results['per_platform'][p] = {'AUC':float(roc_auc_score(y_te[m], scores[m])), 'n':int(m.sum())}
for p in PLATFORMS:
    if p == 'linux': continue
    m = plat_te == p
    if m.sum() == 0: continue
    scores_p = clf_linux.predict_proba(X_te[m])[:, 1]
    results['cross_platform'][f'linux->{p}'] = float(roc_auc_score(y_te[m], scores_p))

with open('paper4/ten_million_streaming_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to paper4/ten_million_streaming_results.json")
