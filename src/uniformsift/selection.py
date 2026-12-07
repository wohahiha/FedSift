"""Private paired-loss selection and threshold selection from protected counts."""

from __future__ import annotations

import math

import numpy as np

from .models import unpack_parameters
from .privacy import FIXED_POINT_SCALE

# The candidate scaling coefficients Omega of the screening step (Section 4.4); index 4 is the full step.
STEP_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
LOSS_DIFFERENCE_BOUND = -math.log(1e-7)
STEP_METHODS = ("full_step", "private_argmin", "paired_se")


def method_name(method):
    """Check that the step-selection method is one of STEP_METHODS and return it."""
    if method not in STEP_METHODS:
        raise ValueError("Unknown step-selection method")
    return method


def contrast_radii(parameters, direction, model, feature_count, *, tight=False):
    """Radii that bound each record's loss difference between the full step and step alpha: a Lipschitz bound of the
    loss along the direction, capped at the loss range -log(1e-7). With tight=True, the smaller of that and a bound from
    the change of the logit, using the feature norm bound sqrt(24) and the bias coordinate."""
    if model == "lr":
        lipschitz = 5.0
    else:
        _, current_output, _ = unpack_parameters(parameters, model, feature_count)
        _, full_output, _ = unpack_parameters(parameters + direction, model, feature_count)
        lipschitz = math.sqrt(17 + 25 * max(float(current_output @ current_output),
                                         float(full_output @ full_output)))
    radii = np.minimum(
        LOSS_DIFFERENCE_BOUND,
        (1 - STEP_GRID[:4]) * np.linalg.norm(direction) * lipschitz,
    )
    if not tight:
        return radii
    if model == "lr":
        bound = (1 - STEP_GRID[:4]) * (
            math.sqrt(24) * np.linalg.norm(direction[:-1]) + abs(direction[-1])
        )
    else:
        hidden, output, _ = unpack_parameters(parameters, model, feature_count)
        hidden_delta, output_delta, intercept_delta = unpack_parameters(direction, model, feature_count)
        full_hidden = hidden + hidden_delta
        activation_bound = np.tanh(
            math.sqrt(24) * np.linalg.norm(full_hidden[:, :-1], axis=1)
            + np.abs(full_hidden[:, -1])
        )
        row_change = math.sqrt(24) * np.linalg.norm(hidden_delta[:, :-1], axis=1) + np.abs(hidden_delta[:, -1])
        operator = math.sqrt(24) * np.linalg.norm(hidden_delta[:, :-1], ord=2) + np.linalg.norm(hidden_delta[:, -1])
        bound = []
        for alpha in STEP_GRID[:4]:
            reduced_output = output + alpha * output_delta
            output_change = (1 - alpha) * (np.abs(output_delta) @ activation_bound + abs(intercept_delta))
            hidden_change = min(
                np.abs(reduced_output) @ np.minimum(2.0, (1 - alpha) * row_change),
                np.linalg.norm(reduced_output) * (1 - alpha) * operator,
            )
            bound.append(output_change + hidden_change + 1e-12)
        bound = np.array(bound)
    return np.minimum(radii, bound)


def select_private_step(protected_sum, capacity, radii, sigma, sensitivity, method):
    """Choose the step from the noisy screening sums. For each shorter step the mean improvement over the full step gets
    a standard error that combines the empirical variance, the privacy noise and the fixed-point rounding; 'paired_se'
    penalizes each candidate by half its standard error and 'private_argmin' by nothing. The lowest objective wins, ties
    go to the larger step, and the full step has objective 0."""
    method = method_name(method)
    if method == "full_step" or capacity <= 1:
        raise ValueError("Paired selection requires a screening capacity above one")
    mean = radii * protected_sum[:4] / capacity
    second = radii * radii * protected_sum[4:] / capacity
    empirical_variance = np.maximum(second - mean * mean, 0) / (capacity - 1)
    private_mean_sd = radii * math.sqrt(5) * sigma * sensitivity / capacity
    rounding = radii * (1 / (2 * FIXED_POINT_SCALE) + 5 / (2 * FIXED_POINT_SCALE * capacity))
    standard_error = np.sqrt(empirical_variance + private_mean_sd * private_mean_sd) + rounding
    penalty = np.zeros(4) if method == "private_argmin" else 0.5 * standard_error
    objectives = np.r_[-mean + penalty, 0.0]
    winner = min(range(5), key=lambda index: (objectives[index], -STEP_GRID[index]))
    return int(winner), {
        "mean_improvement": mean.tolist(), "second_moment": second.tolist(),
        "empirical_se": np.sqrt(empirical_variance).tolist(),
        "privacy_mean_sd": private_mean_sd.tolist(), "combined_se": standard_error.tolist(),
        "rounding_bound": rounding.tolist(), "penalty": penalty.tolist(),
        "objectives": objectives.tolist(), "alpha": float(STEP_GRID[winner]),
    }


def select_histogram_threshold(histogram):
    """Threshold selection from a noisy 2 x 101 histogram of predicted probabilities by class: among the thresholds
    0.005, 0.01, ..., 1.00 with recall at least 0.85, the one with the highest specificity, then precision, then
    threshold; when none reaches that recall, the one with the highest recall (Section 4.5)."""
    counts = np.maximum(histogram.reshape(2, 101), 0.0)
    negative, positive = counts
    positives, negatives = positive.sum(), negative.sum()
    candidates = []
    for threshold in np.r_[np.arange(1, 101) / 100, 0.005]:
        index = int(math.ceil(threshold * 100 - 1e-9))
        true_positive, false_positive = positive[index:].sum(), negative[index:].sum()
        recall = true_positive / positives if positives else 0.0
        specificity = 1 - false_positive / negatives if negatives else 0.0
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        candidates.append((float(threshold), float(recall), float(specificity), float(precision)))
    feasible = [row for row in candidates if row[1] >= 0.85]
    if feasible:
        return max(feasible, key=lambda row: (row[2], row[3], row[0]))[0]
    return max(candidates, key=lambda row: (row[1], row[2], row[3], row[0]))[0]
