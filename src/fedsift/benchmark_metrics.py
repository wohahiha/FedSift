"""Independent operating points and binary metrics."""

import numpy as np
from scipy.stats import rankdata

THRESHOLDS = np.arange(10, 91, 5) / 100


def binary_inputs(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (labels.ndim != 1 or probabilities.shape != labels.shape or
            not np.isfinite(probabilities).all() or
            np.any((probabilities < 0) | (probabilities > 1)) or
            set(np.unique(labels)) != {0, 1}):
        raise ValueError('Expected finite binary probabilities with both classes')
    return labels.astype(np.int64), probabilities


def loss_values(labels, probabilities):
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    return -(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped))


def metrics(labels, probabilities, threshold=0.5, predictions=None):
    labels, probabilities = binary_inputs(labels, probabilities)
    predicted = probabilities >= threshold if predictions is None else np.asarray(predictions, bool)
    if predicted.shape != labels.shape:
        raise ValueError('Prediction length differs from labels')
    positive = int(labels.sum())
    negative = len(labels) - positive
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn, tn = positive - tp, negative - fp
    order = np.argsort(-probabilities, kind='stable')
    endpoints = np.r_[np.flatnonzero(np.diff(probabilities[order])), len(labels) - 1]
    true_positives = np.cumsum(labels[order])[endpoints]
    increments = np.diff(np.r_[0, true_positives])
    ap = float(np.sum(increments * true_positives / (endpoints + 1)) / positive)
    ranks = rankdata(probabilities, method='average')
    auc = float((ranks[labels == 1].sum() - positive * (positive + 1) / 2) /
                (positive * negative))
    return {
        'log_loss': float(loss_values(labels, probabilities).mean()),
        'average_precision': ap, 'auroc': auc,
        'brier': float(np.mean((probabilities - labels) ** 2)),
        'recall': tp / positive, 'fnr': fn / positive,
        'specificity': tn / negative, 'precision': tp / (tp + fp) if tp + fp else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn), 'accuracy': (tp + tn) / len(labels),
        'tp': tp, 'fn': fn, 'tn': tn, 'fp': fp,
    }


def sensitivity_threshold(labels, probabilities):
    labels, probabilities = binary_inputs(labels, probabilities)
    predicted = probabilities[:, None] >= THRESHOLDS
    positives = int(labels.sum())
    negatives = len(labels) - positives
    tp = np.sum(predicted[labels == 1], axis=0)
    fp = np.sum(predicted[labels == 0], axis=0)
    table = []
    for i, threshold in enumerate(THRESHOLDS):
        table.append({'threshold': float(threshold), 'tp': int(tp[i]), 'fp': int(fp[i]),
                      'fn': int(positives - tp[i]), 'tn': int(negatives - fp[i]),
                      'recall': float(tp[i] / positives),
                      'specificity': float((negatives - fp[i]) / negatives),
                      'precision': float(tp[i] / (tp[i] + fp[i])) if tp[i] + fp[i] else 0.0,
                      'feasible': bool(20 * tp[i] >= 17 * positives)})
    feasible = [row for row in table if row['feasible']]
    keys = ('specificity', 'precision', 'threshold') if feasible else (
        'recall', 'specificity', 'precision', 'threshold')
    chosen = max(feasible or table, key=lambda row: tuple(row[key] for key in keys))
    return {'threshold': chosen['threshold'], 'feasible': bool(feasible),
            'selected': chosen, 'candidates': table}
