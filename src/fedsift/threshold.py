"""Selection of the classification threshold on V_sel (paper Section 4.5, Algorithm 5).

Among thresholds whose recall on V_sel is at least 0.85, the rule takes the one with the highest specificity; ties go
to the higher precision, then to the larger threshold. When no threshold reaches recall 0.85, it takes the highest
recall, then the highest specificity, precision and threshold in that order. A record is predicted positive when its
probability is at least the threshold.

The configuration field threshold_selection.candidate_set names one of three candidate sets:

  observed_scores  every distinct probability the delivered model assigns to a V_sel record; this is the set the
                   evaluation uses on all four datasets. Recall 0.85 is always reachable here, because the smallest
                   observed score predicts every record positive.
  grid17           the 17-point grid 0.10, 0.15, ..., 0.90, the sensitivity analysis on Pima and Debrecen.
  grid101          Uniform Sift's 101-bin rule: the exact V_sel histogram that Uniform Sift's calibration message
                   would carry, passed to its select_histogram_threshold; the sensitivity analysis on Clinical, Survey
                   and BRFSS 2025.

Feasibility is tested in the integer form 20 tp >= 17 P of recall >= 0.85, so no rounding enters it; the comparisons
over observed_scores use exact fractions for the same reason.
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

THRESHOLDS_17 = np.arange(10, 91, 5) / 100      # 0.10, 0.15, ..., 0.90
CANDIDATE_SETS = ("observed_scores", "grid17", "grid101")


class ThresholdError(ValueError):
    """Invalid labels or scores for a threshold selection."""


def binary_inputs(labels, probabilities):
    """Check and convert one set of predictions: a 1-D label vector holding both classes and finite probabilities in
    [0, 1] of the same shape."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (labels.ndim != 1 or probabilities.shape != labels.shape or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1)) or set(np.unique(labels).tolist()) != {0, 1}):
        raise ThresholdError("Expected finite binary probabilities with both classes")
    return labels.astype(np.int64), probabilities


def _feasible(tp, positives):
    return 20 * tp >= 17 * positives


def observed_score_threshold(labels, probabilities):
    """The threshold rule over every distinct probability observed on V_sel (the evaluation's candidate set)."""
    labels, probabilities = binary_inputs(labels, probabilities)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    order = np.argsort(-probabilities, kind="stable")
    sorted_scores = probabilities[order]
    sorted_labels = labels[order]
    # the last index of each run of equal scores: the rule p >= score predicts the whole run positive
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(sorted_scores) - 1]
    tp_cum = np.cumsum(sorted_labels)[ends]
    fp_cum = (ends + 1) - tp_cum
    candidates = []
    for score, tp, fp in zip(sorted_scores[ends].tolist(), tp_cum.tolist(), fp_cum.tolist()):
        tn = negatives - fp
        candidates.append({
            "threshold": float(score), "tp": int(tp), "fp": int(fp), "fn": int(positives - tp), "tn": int(tn),
            "recall_exact": Fraction(tp, positives), "specificity_exact": Fraction(tn, negatives),
            "precision_exact": Fraction(tp, tp + fp) if tp + fp else Fraction(0),
            "feasible": _feasible(tp, positives),
        })
    feasible = [row for row in candidates if row["feasible"]]
    if feasible:
        chosen = max(feasible, key=lambda r: (r["specificity_exact"], r["precision_exact"], r["threshold"]))
    else:  # the smallest observed score gives recall 1; this branch completes the stated rule
        chosen = max(candidates, key=lambda r: (r["recall_exact"], r["specificity_exact"], r["precision_exact"],
                                                r["threshold"]))
    return _result("observed_scores", chosen, bool(feasible), len(candidates), positives, negatives)


def grid17_threshold(labels, probabilities):
    """The threshold rule over the 17-point grid 0.10, ..., 0.90, with the full candidate table."""
    labels, probabilities = binary_inputs(labels, probabilities)
    predicted = probabilities[:, None] >= THRESHOLDS_17
    positives = int(labels.sum())
    negatives = len(labels) - positives
    tp = np.sum(predicted[labels == 1], axis=0)
    fp = np.sum(predicted[labels == 0], axis=0)
    table = []
    for i, threshold in enumerate(THRESHOLDS_17):
        table.append({"threshold": float(threshold), "tp": int(tp[i]), "fp": int(fp[i]),
                      "fn": int(positives - tp[i]), "tn": int(negatives - fp[i]),
                      "recall": float(tp[i] / positives),
                      "specificity": float((negatives - fp[i]) / negatives),
                      "precision": float(tp[i] / (tp[i] + fp[i])) if tp[i] + fp[i] else 0.0,
                      "feasible": bool(20 * tp[i] >= 17 * positives)})
    feasible = [row for row in table if row["feasible"]]
    keys = ("specificity", "precision", "threshold") if feasible else ("recall", "specificity", "precision", "threshold")
    chosen = max(feasible or table, key=lambda row: tuple(row[key] for key in keys))
    return {"candidate_set": "grid17", "threshold": chosen["threshold"], "feasible": bool(feasible),
            "selected": chosen, "candidates": table, "candidate_count": len(table),
            "positives": positives, "negatives": negatives}


def histogram_101(labels, probabilities):
    """The exact 2 x 101 histogram of V_sel predictions in the layout of Uniform Sift's calibration message, without
    noise: bin min(floor(100 p), 100), negative records in the first 101 entries."""
    labels, probabilities = binary_inputs(labels, probabilities)
    bins = np.minimum(np.floor(probabilities * 100).astype(int), 100)
    return np.bincount(labels.astype(int) * 101 + bins, minlength=202).astype(np.float64)


def grid101_threshold(labels, probabilities):
    """Uniform Sift's 101-bin threshold rule (uniformsift.selection.select_histogram_threshold) on the exact V_sel
    histogram, with the counts at the chosen bin."""
    from uniformsift.selection import select_histogram_threshold
    histogram = histogram_101(labels, probabilities)
    threshold = float(select_histogram_threshold(histogram))
    labels, probabilities = binary_inputs(labels, probabilities)
    index = int(math.ceil(threshold * 100 - 1e-9))
    counts = histogram.reshape(2, 101)
    tp, fp = int(counts[1, index:].sum()), int(counts[0, index:].sum())
    positives, negatives = int(labels.sum()), int(len(labels) - labels.sum())
    return {"candidate_set": "grid101", "threshold": threshold, "feasible": bool(_feasible(tp, positives)),
            "selected": {"threshold": threshold, "tp": tp, "fp": fp, "fn": positives - tp, "tn": negatives - fp,
                         "bin_index": index},
            "candidate_count": 101, "positives": positives, "negatives": negatives,
            "histogram": histogram.tolist()}


def _result(name, chosen, feasible, count, positives, negatives):
    selected = {k: v for k, v in chosen.items() if not k.endswith("_exact")}
    selected.update(recall=float(chosen["recall_exact"]), specificity=float(chosen["specificity_exact"]),
                    precision=float(chosen["precision_exact"]))
    return {"candidate_set": name, "threshold": float(chosen["threshold"]), "feasible": feasible,
            "selected": selected, "candidate_count": count, "positives": positives, "negatives": negatives}


def select_threshold(labels, probabilities, candidate_set="observed_scores"):
    """The threshold rule on V_sel over the named candidate set (observed_scores in the evaluation)."""
    if candidate_set == "observed_scores":
        return observed_score_threshold(labels, probabilities)
    if candidate_set == "grid17":
        return grid17_threshold(labels, probabilities)
    if candidate_set == "grid101":
        return grid101_threshold(labels, probabilities)
    raise ThresholdError(f"unknown threshold candidate set {candidate_set}")


def threshold_from_config(config, labels, probabilities, candidate_set=None):
    """threshold_selection for one configuration: the set named by threshold_selection.candidate_set, or the
    sensitivity set passed as candidate_set."""
    if config["threshold_selection"]["records"] != "V_sel":
        raise ThresholdError("the classification threshold is selected on V_sel")
    return select_threshold(labels, probabilities, candidate_set or config["threshold_selection"]["candidate_set"])


def operating_point(labels, probabilities, threshold):
    """Counts at a threshold (p >= threshold is positive), for reporting."""
    labels, probabilities = binary_inputs(labels, probabilities)
    predicted = probabilities >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    positives = int(labels.sum())
    negatives = len(labels) - positives
    return {"tp": tp, "fp": fp, "fn": positives - tp, "tn": negatives - fp,
            "recall": tp / positives, "specificity": (negatives - fp) / negatives}
