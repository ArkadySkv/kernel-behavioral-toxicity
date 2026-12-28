#!/usr/bin/env python3
"""Analyze score distribution to understand AUC=1.0 but FPR=0.5."""
import json
import numpy as np
import matplotlib.pyplot as plt

with open('paper5/d3_results.json') as f:
    results = json.load(f)

# Загрузить сырые scores из pipeline
# (нужно модифицировать d3_runtime_pipeline.py чтобы сохранять scores)
print("Need to save raw scores in d3_runtime_pipeline.py")
print("Add: np.savez('paper5/d3_scores.npz', scores=scores, y_test=y_test)")
