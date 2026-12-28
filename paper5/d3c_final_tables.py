#!/usr/bin/env python3
"""Paper 5 D3 final tables: per-CWE AUC + binary detection."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import re

# Load features
with open('paper5/d3_features.json') as f:
    data = json.load(f)

X = np.array(data['features'])
y = np.array(data['labels'])
session_ids = data['session_ids']

print(f"Loaded {len(X)} traces")
print(f"Benign: {sum(y==0)}, Adversarial: {sum(y==1)}")

# Extract CWE from session IDs
matches = [re.match(r'cve_cwe(\d+)_', s) for s in session_ids]
cwes = sorted({m.group(1) for m in matches if m})
print(f"CWE classes: {cwes}")

# Binary detection: benign vs adversarial
benign_idx = y == 0
adversarial_idx = y == 1

if len(benign_idx) >= 2 and len(adversarial_idx) >= 2:
    # Simple distance-based score
    from scipy.spatial.distance import cdist
    benign_centroid = X[benign_idx].mean(axis=0)
    adversarial_centroid = X[adversarial_idx].mean(axis=0)
    
    # Distance to centroids
    dist_benign = cdist(X, benign_centroid.reshape(1, -1)).flatten()
    dist_adversarial = cdist(X, adversarial_centroid.reshape(1, -1)).flatten()
    
    # Score: higher = more adversarial
    scores = dist_benign / (dist_benign + dist_adversarial)
    
    # Binary labels
    binary_labels = y
    
    # Metrics
    auc = roc_auc_score(binary_labels, scores)
    preds = (scores > 0.5).astype(int)
    precision = precision_score(binary_labels, preds, zero_division=0)
    recall = recall_score(binary_labels, preds, zero_division=0)
    f1 = f1_score(binary_labels, preds, zero_division=0)
    
    print(f"\nBinary Detection (benign vs adversarial):")
    print(f"  AUC: {auc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1: {f1:.4f}")

# Per-CWE AUC (one-vs-rest)
print(f"\nPer-CWE AUC (one-vs-rest):")
for cwe in cwes:
    # Positive: this CWE
    # Negative: all other CWEs + benign
    pos_idx = np.array([re.match(rf'cve_cwe{cwe}_', s) is not None for s in session_ids])
    neg_idx = ~pos_idx
    
    if pos_idx.sum() >= 2 and neg_idx.sum() >= 2:
        # Distance to CWE centroid
        cwe_centroid = X[pos_idx].mean(axis=0)
        non_cwe_centroid = X[neg_idx].mean(axis=0)
        
        dist_cwe = cdist(X, cwe_centroid.reshape(1, -1)).flatten()
        dist_non_cwe = cdist(X, non_cwe_centroid.reshape(1, -1)).flatten()
        
        scores = dist_non_cwe / (dist_cwe + dist_non_cwe)
        labels = pos_idx.astype(int)
        
        auc = roc_auc_score(labels, scores)
        print(f"  CWE-{cwe}: AUC={auc:.4f} (n={pos_idx.sum()})")

print("\nDone!")
