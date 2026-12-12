import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut

def evaluate_session_aggregated(y_true, y_pred, session_ids, threshold=0.90):
    """
    Агрегирует предсказания по сессиям (берет средний скор).
    """
    df = pd.DataFrame({
        "session_id": session_ids,
        "y_true": y_true,
        "y_pred": y_pred
    })
    
    # Средний скор и метка для каждой сессии
    sess_df = df.groupby("session_id").agg(
        y_true=("y_true", "max"),  # Если в сессии есть бот, сессия = 1
        y_pred=("y_pred", "mean")  # Средний скор
    ).reset_index()

    # Если в фолде только 1 класс, возвращаем NaN
    if sess_df["y_true"].nunique() < 2:
        return float("nan"), float("nan"), float("nan")

    auc = roc_auc_score(sess_df["y_true"], sess_df["y_pred"])
    
    # Решающее правило: если средний скор сессии > threshold, это бот
    bin_preds = (sess_df["y_pred"] >= threshold).astype(int)
    fpr = (bin_preds[sess_df["y_true"] == 0].mean()) if (sess_df["y_true"] == 0).any() else float("nan")
    tpr = (bin_preds[sess_df["y_true"] == 1].mean()) if (sess_df["y_true"] == 1).any() else float("nan")
    
    return auc, tpr, fpr
