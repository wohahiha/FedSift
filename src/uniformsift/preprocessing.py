"""Bounded standardization of client features with an appended bias column."""

from __future__ import annotations

import math

import numpy as np


def transform_features(raw, numeric_count, mean, standard_deviation, norm_bound=5.0):
    """Standardize the numeric columns with the control-set means and standard deviations, clip them to [-5, 5], scale
    each row to norm at most sqrt(norm_bound^2 - 1) and append the bias column, so every augmented record has norm at
    most norm_bound."""
    features = raw.astype(np.float64, copy=True)
    features[:, :numeric_count] = np.clip(
        (features[:, :numeric_count] - mean) / standard_deviation, -5.0, 5.0
    )
    features *= np.minimum(
        1.0, math.sqrt(norm_bound ** 2 - 1) / np.maximum(np.linalg.norm(features, axis=1), 1e-300)
    )[:, None]
    return np.c_[features, np.ones(len(features))]

