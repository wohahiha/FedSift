"""Predictions and evaluation metrics of a delivered logistic-regression model.

  lr_logits / lr_probabilities  the logit x w and the probability expit(x w) on prepared features that already hold
                                the intercept column (Section 4.2)
  loss_values                   the log loss of each record with probabilities clipped to [1e-7, 1 - 1e-7]
                                (Section 3.3)
  binary_metrics                log loss, average precision, AUROC (from average ranks), Brier score, recall,
                                false-negative rate, specificity, precision, F1, accuracy and the confusion counts at a
                                threshold; a record is predicted positive when its probability is at least the threshold
  stable_losses / evaluate_lr   the per-record loss log(1 + e^z) - y z computed from the logit z, and its means
                                overall, on negative records and on positive records

The classification threshold itself is chosen in threshold.py.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .threshold import binary_inputs

PROBABILITY_CLIP = 1e-7   # probabilities are clipped to [1e-7, 1 - 1e-7] before the logarithm


def lr_logits(x, w):
    return np.asarray(x, dtype=np.float64) @ np.asarray(w, dtype=np.float64)


def lr_probabilities(x, w):
    return expit(lr_logits(x, w))


def loss_values(labels, probabilities):
    clipped = np.clip(probabilities, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    return -(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped))


def binary_metrics(labels, probabilities, threshold=0.5, predictions=None):
    """Every threshold metric and ranking metric of one set of predictions.

    predictions, when given, replaces the rule probability >= threshold. Average precision sums the precision
    at each distinct score weighted by the recall gained there; AUROC is the Mann-Whitney statistic from
    average ranks, so tied scores count one half."""
    labels, probabilities = binary_inputs(labels, probabilities)
    predicted = probabilities >= threshold if predictions is None else np.asarray(predictions, bool)
    if predicted.shape != labels.shape:
        raise ValueError("Prediction length differs from labels")
    positive = int(labels.sum())
    negative = len(labels) - positive
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn, tn = positive - tp, negative - fp
    order = np.argsort(-probabilities, kind="stable")
    endpoints = np.r_[np.flatnonzero(np.diff(probabilities[order])), len(labels) - 1]
    true_positives = np.cumsum(labels[order])[endpoints]
    increments = np.diff(np.r_[0, true_positives])
    ap = float(np.sum(increments * true_positives / (endpoints + 1)) / positive)
    ranks = rankdata(probabilities, method="average")
    auc = float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))
    return {
        "log_loss": float(loss_values(labels, probabilities).mean()),
        "average_precision": ap, "auroc": auc,
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "recall": tp / positive, "fnr": fn / positive,
        "specificity": tn / negative, "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn), "accuracy": (tp + tn) / len(labels),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
    }


def stable_losses(labels, logits):
    labels = np.asarray(labels)
    return np.logaddexp(0, logits) - labels * logits


def evaluate_lr(x, labels, w, threshold):
    """Probabilities, logits and every metric of one logistic-regression model on one evaluation set."""
    labels = np.asarray(labels, dtype=np.int64)
    logits = lr_logits(x, w)
    probabilities = expit(logits)
    metrics = binary_metrics(labels, probabilities, threshold)
    stable = stable_losses(labels, logits)
    metrics.update(stable_log_loss=float(np.mean(stable)), negative_loss=float(np.mean(stable[labels == 0])),
                   positive_loss=float(np.mean(stable[labels == 1])))
    return {"probabilities": probabilities, "logits": logits, "metrics": metrics}
