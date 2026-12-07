"""Logistic and sixteen-unit tanh models with clipped per-record gradients."""

from __future__ import annotations

import math

import numpy as np

HIDDEN_UNITS = 16
PROBABILITY_FLOOR = 1e-7
LOGIT_BOUND = math.log((1 - PROBABILITY_FLOOR) / PROBABILITY_FLOOR)


def sigmoid(logits):
    """The logistic function, computed stably for large logits."""
    logits = np.asarray(logits)
    return np.exp(-np.logaddexp(0.0, -logits))


def unpack_parameters(parameters, model, feature_count):
    """Split a flat network parameter vector into the hidden-layer weights (16 x features, bias column last), the output
    weights and the output intercept (Eq. (5)); logistic regression keeps the flat vector."""
    if model == "lr":
        return parameters
    if model != "mlp16_tanh":
        raise ValueError("Model must be lr or mlp16_tanh")
    hidden_end = HIDDEN_UNITS * feature_count
    return (
        parameters[:hidden_end].reshape(HIDDEN_UNITS, feature_count),
        parameters[hidden_end:hidden_end + HIDDEN_UNITS],
        parameters[-1],
    )


def model_logits(parameters, features, model):
    """The logit of every record: w^T x for logistic regression, o^T tanh(W x) + o_0 for the network."""
    if model == "lr":
        return features @ parameters
    hidden_weights, output_weights, intercept = unpack_parameters(
        parameters, model, features.shape[1]
    )
    return np.tanh(features @ hidden_weights.T) @ output_weights + intercept


def predict_probability(parameters, features, model):
    """The positive-class probability of every record."""
    return sigmoid(model_logits(parameters, features, model))


def record_losses(parameters, features, labels, model):
    """The log loss of every record computed from its logit (Eq. (4)), with the logit clipped so that no probability
    falls below 1e-7."""
    logits = np.clip(model_logits(parameters, features, model), -LOGIT_BOUND, LOGIT_BOUND)
    return np.logaddexp(0.0, logits) - labels * logits


def initialize_parameters(feature_count, model, prior, seed, style="zero_output"):
    """Starting parameters. Logistic regression starts from zero weights with the intercept at the log-odds of the
    prior. The network draws its hidden weights from a seeded generator, with zero output weights ('zero_output') or
    mirrored pairs of hidden units and output weights ('paired_nonzero'), and the same intercept."""
    intercept = math.log(prior / (1 - prior))
    if model == "lr":
        parameters = np.zeros(feature_count)
        parameters[-1] = intercept
        return parameters
    generator = np.random.default_rng(seed)
    if style == "zero_output":
        hidden = generator.normal(0, 0.05, (HIDDEN_UNITS, feature_count))
        return np.r_[hidden.ravel(), np.zeros(HIDDEN_UNITS), intercept]
    if style != "paired_nonzero":
        raise ValueError("Unknown output initialization")
    half = generator.normal(0, 1 / math.sqrt(feature_count), (8, feature_count))
    hidden = np.r_[half, -half]
    output = generator.normal(0, 1 / math.sqrt(HIDDEN_UNITS), 8)
    return np.r_[hidden.ravel(), np.r_[output, output], intercept]


def clipped_gradient_sum(parameters, features, labels, model, clip_norm, batch_size=1024):
    """The sum of the record gradients (Eq. (4) or (5)), each clipped to L2 norm clip_norm over all parameters
    (Eq. (1)). Records are processed in batches of batch_size in their stored order."""
    total = np.zeros_like(parameters)
    for start in range(0, len(labels), batch_size):
        batch = features[start:start + batch_size]
        target = labels[start:start + batch_size]
        if model == "lr":
            error = predict_probability(parameters, batch, model) - target
            norms = np.abs(error) * np.linalg.norm(batch, axis=1)
            scaled = error * np.minimum(1.0, clip_norm / np.maximum(norms, 1e-300))
            total += batch.T @ scaled
        else:
            hidden_weights, output_weights, intercept = unpack_parameters(
                parameters, model, batch.shape[1]
            )
            hidden = np.tanh(batch @ hidden_weights.T)
            error = sigmoid(hidden @ output_weights + intercept) - target
            backprop = (1 - hidden * hidden) * output_weights
            norms = np.abs(error) * np.sqrt(
                np.sum(backprop * backprop, axis=1) * np.sum(batch * batch, axis=1)
                + np.sum(hidden * hidden, axis=1) + 1
            )
            scaled = error * np.minimum(1.0, clip_norm / np.maximum(norms, 1e-300))
            total += np.r_[
                (backprop * scaled[:, None]).T.dot(batch).ravel(),
                hidden.T @ scaled,
                np.sum(scaled),
            ]
    return total


def fedadam_direction(parameters, first_moment, second_moment, delta, backend):
    """The FedAdam moments (Eq. (9)) and the server direction eta_s m / (sqrt(v) + tau) (Eq. (10))."""
    first = backend["beta1"] * first_moment + (1 - backend["beta1"]) * delta
    second = backend["beta2"] * second_moment + (1 - backend["beta2"]) * delta * delta
    direction = backend["server_learning_rate"] * first / (np.sqrt(second) + backend["tau"])
    return first, second, direction
