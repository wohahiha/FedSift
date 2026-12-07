"""Binary classification metrics from labels, probabilities, record losses and predictions."""

from __future__ import annotations

import numpy as np


def binary_metrics(labels, probability, losses, prediction):
    """Log loss, Brier score, AUROC (tied scores share their mid-rank), average precision (one step per distinct score),
    and recall, specificity and precision of the given predictions."""
    labels = np.asarray(labels, int)
    probability = np.asarray(probability)
    prediction = np.asarray(prediction, bool)
    positives, negatives = int(labels.sum()), len(labels) - int(labels.sum())
    if positives == 0 or negatives == 0:
        raise ValueError("The metrics require both outcome classes")
    order = np.argsort(probability, kind="stable")
    sorted_probability = probability[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_probability) != 0) + 1, len(labels)]
    starts = np.r_[0, ends[:-1]]
    group_positives = np.add.reduceat(labels[order], starts)
    ranks = (starts + 1 + ends) / 2
    auroc = (float(group_positives @ ranks) - positives * (positives + 1) / 2) / (positives * negatives)
    order = np.argsort(-probability, kind="stable")
    sorted_probability = probability[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_probability) != 0) + 1, len(labels)]
    true_positive = np.cumsum(labels[order])[ends - 1]
    average_precision = float(np.sum(np.diff(np.r_[0, true_positive]) / positives * (true_positive / ends)))
    return {
        "loss": float(np.asarray(losses).mean()),
        "brier": float(np.mean((probability - labels) ** 2)), "auroc": auroc,
        "average_precision": average_precision,
        "recall": float(np.sum(prediction & (labels == 1)) / positives),
        "specificity": float(np.sum((~prediction) & (labels == 0)) / negatives),
        "precision": float(np.sum(prediction & (labels == 1)) / max(1, np.sum(prediction))),
    }

