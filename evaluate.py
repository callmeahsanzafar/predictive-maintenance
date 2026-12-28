"""Evaluation metrics, implemented directly (no scikit-learn required)."""
from __future__ import annotations

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
    }


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    c = confusion(y_true, y_pred)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    accuracy = (c["tp"] + c["tn"]) / max(len(y_true), 1)
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "accuracy": round(float(accuracy), 4),
            "confusion": c}


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC-AUC (Mann-Whitney U formulation)."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    # Average ranks for ties.
    all_scores = np.concatenate([pos, neg])
    sorted_scores = all_scores[order]
    i = 0
    rank_of_sorted = np.arange(1, len(order) + 1, dtype=np.float64)
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            rank_of_sorted[i:j + 1] = rank_of_sorted[i:j + 1].mean()
        i = j + 1
    ranks[order] = rank_of_sorted
    rank_sum_pos = ranks[:len(pos)].sum()
    auc = (rank_sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return round(float(auc), 4)


def threshold_baseline(rows: list[dict], kept_indices_note: str = "") -> np.ndarray:
    """Simple rule baseline: alarm if vibration is very high.

    Included so the learned model must beat an interpretable rule, not just
    report a number in isolation.
    """
    return np.array([int(r["vibration_mm_s"] > 5.0) for r in rows])
