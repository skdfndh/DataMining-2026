"""Evaluation metrics shared by the forecasting and anomaly-detection tasks.

The project intentionally keeps its numerical dependencies small.  These
implementations follow the usual definitions used by scikit-learn so that the
reported numbers can be checked without adding another runtime dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _as_1d_float(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float | int | None]:
    """Return common regression metrics in the original target unit."""

    truth = _as_1d_float(y_true, "y_true")
    pred = _as_1d_float(y_pred, "y_pred")
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same length")

    residual = pred - truth
    sse = float(np.dot(residual, residual))
    centered = truth - float(np.mean(truth))
    sst = float(np.dot(centered, centered))
    if sst > 0.0:
        r2 = 1.0 - sse / sst
    else:
        r2 = 1.0 if sse <= 1e-15 else 0.0

    nonzero = np.abs(truth) > 1e-12
    mape = (
        float(np.mean(np.abs(residual[nonzero] / truth[nonzero])) * 100.0)
        if np.any(nonzero)
        else None
    )
    return {
        "n": int(truth.size),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "median_absolute_error": float(np.median(np.abs(residual))),
        "r2": float(r2),
        "mape_percent": mape,
        "max_absolute_error": float(np.max(np.abs(residual))),
    }


def _validate_binary_labels(y_true: Any) -> np.ndarray:
    labels = _as_1d_float(y_true, "y_true")
    unique = set(np.unique(labels).tolist())
    if not unique.issubset({0.0, 1.0}):
        raise ValueError("y_true must only contain binary labels 0 and 1")
    return labels.astype(int)


def roc_auc_score(y_true: Any, scores: Any) -> float:
    """Compute ROC AUC with average ranks for tied scores."""

    labels = _validate_binary_labels(y_true)
    values = _as_1d_float(scores, "scores")
    if labels.shape != values.shape:
        raise ValueError("y_true and scores must have the same length")
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC requires both positive and negative samples")

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = float(ranks[labels == 1].sum())
    u_statistic = positive_rank_sum - positives * (positives + 1) / 2.0
    return float(u_statistic / (positives * negatives))


def average_precision_score(y_true: Any, scores: Any) -> float:
    """Compute threshold average precision (the area under the PR step curve)."""

    labels = _validate_binary_labels(y_true)
    values = _as_1d_float(scores, "scores")
    if labels.shape != values.shape:
        raise ValueError("y_true and scores must have the same length")
    positives = int(labels.sum())
    if positives == 0:
        raise ValueError("Average precision requires at least one positive sample")

    order = np.argsort(-values, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = values[order]
    true_positive = np.cumsum(sorted_labels)
    false_positive = np.cumsum(1 - sorted_labels)
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / positives

    # Score ties are evaluated together at one threshold.
    tie_ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), values.size - 1]
    grouped_recall = recall[tie_ends]
    grouped_precision = precision[tie_ends]
    previous_recall = np.r_[0.0, grouped_recall[:-1]]
    return float(np.sum((grouped_recall - previous_recall) * grouped_precision))


def binary_classification_metrics(
    y_true: Any, scores: Any, threshold: float
) -> dict[str, float | int]:
    """Evaluate anomaly scores at one fixed decision threshold."""

    labels = _validate_binary_labels(y_true)
    values = _as_1d_float(scores, "scores")
    if labels.shape != values.shape:
        raise ValueError("y_true and scores must have the same length")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    predictions = (values >= threshold).astype(int)
    tp = int(np.sum((predictions == 1) & (labels == 1)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / labels.size
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy),
    }


def roc_curve_points(y_true: Any, scores: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return FPR and TPR points for a descending-threshold ROC curve."""

    labels = _validate_binary_labels(y_true)
    values = _as_1d_float(scores, "scores")
    if labels.shape != values.shape:
        raise ValueError("y_true and scores must have the same length")
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("ROC curve requires both positive and negative samples")

    thresholds = np.unique(values)[::-1]
    fpr = [0.0]
    tpr = [0.0]
    positive_scores = values[labels == 1]
    negative_scores = values[labels == 0]
    for threshold in thresholds:
        tpr.append(float(np.mean(positive_scores >= threshold)))
        fpr.append(float(np.mean(negative_scores >= threshold)))
    return np.asarray(fpr, dtype=float), np.asarray(tpr, dtype=float)
