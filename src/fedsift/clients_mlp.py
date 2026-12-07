"""Neural-network clients (paper Section 4.2).

On Clinical and Survey each client trains the network with one hidden layer of 16 tanh units (Eq. (5)). Each client is
a subclass of uniformsift.clients.FederatedClient, so record clipping, the Gaussian noise, the fixed-point encoding and
the masked message of secure aggregation are Uniform Sift's code. This module adds:

  output_weight_scaling
      output-weight gradient scaling: block scales computed from the current output weights divide each record
      gradient so that its norm is at most one (certify_floating_scales, isotropic_geometry,
      normalized_gradient_sum); the noise is then added with C = 1 and the server multiplies each block of the noisy
      sum by its scale (restore_gradient). The bound needs every prepared input to have norm at most 5, and the
      client refuses any input above it.
  MLPClient.from_arrays
      a client built from in-memory arrays. The data layer hands each client its private records T_k only; the client
      prepares them with Uniform Sift's transform_features exactly as FederatedClient.configure does.
  query limits as a constructor argument
      the defaults are Uniform Sift's limits: 50 training and 50 screening queries per client and one query of every
      other purpose; the accounting passes the limits of each fit.
  training_round, released_delta, released_noise_sd
      one protected training round over all clients, the released increment cast to float32, and the public
      per-coordinate standard deviation of the noise in that increment, which the server-learning-rate calibration
      needs for Eq. (14).
  mlp_settings
      the client values of one configuration (config.py): mechanism, clipping threshold, local learning rate, private
      flag and noise source.

Noise objects. A noise object passed as ``noise`` implements ``normal(dimensions)`` and is called exactly once per
protected message, in query order (uniformsift.secure_aggregation.privatize_sum). With output-weight gradient scaling a
message draws the full model dimension and keeps the active block. A message at sigma 0 (a non-private fit such as
FedAvg) draws nothing: nonprivate_sum gives privatize_sum's integers at sigma 0 without the 1 / (2 sigma^2) entry of its
receipt. ``None`` gives a stream that raises on any draw (MissingNoise). The keyed, replayable noise streams are
supplied by the caller.
"""

from __future__ import annotations

import math

import numpy as np
from uniformsift import models
from uniformsift.artifacts import array_sha256
from uniformsift.clients import FederatedClient
from uniformsift.preprocessing import transform_features
from uniformsift.privacy import FIXED_POINT_SCALE, fixed_point_sensitivity
from uniformsift.secure_aggregation import ClientMaskKey, MissingNoise, privatize_sum

MODEL = "mlp16_tanh"
HIDDEN_UNITS = 16
INPUT_BOUND = 5.0            # norm bound of a prepared input; fixed in advance, never estimated from records
INPUT_BOUND_TOLERANCE = 1e-12  # floating-point slack on the input bound
CERTIFICATE_MARGIN = 1e-10   # the scaled gradient bound must stay below 1 - CERTIFICATE_MARGIN in floating point
UNIFORMSIFT_QUERY_LIMITS = {"training": 50, "screening": 50}  # Uniform Sift's limits; every other purpose 1
DEFAULT_OTHER_LIMIT = 1
MECHANISMS = ("clip", "structural_isotropic")


# --- Output-weight gradient scaling (output_weight_scaling) ---
# For inputs of norm at most 5, block scales computed from the output weights bound every scaled record gradient
# of the tanh network by one, so the Gaussian mechanism runs with C = 1.

def certify_floating_scales(output, shape):
    h = shape["hidden_scale"]
    o = shape["head_scale"]
    steps = 0
    for attempt in range(9):
        inverse = 1 / o
        head_term = inverse * inverse
        bound = 17 * head_term if h == 0 else math.fsum([head_term, *np.maximum((5 * (output / h)) ** 2, head_term).tolist()])
        if math.isfinite(bound) and bound <= 1 - CERTIFICATE_MARGIN:
            break
        if not math.isfinite(bound):
            raise FloatingPointError("Nonfinite covariance certificate")
        if attempt == 8:
            raise FloatingPointError("Covariance certificate could not be restored")
        factor = math.sqrt(max(1.0, bound)) * (1 + CERTIFICATE_MARGIN)
        if h > 0:
            h = float(np.nextafter(h * factor, math.inf))
        o = float(np.nextafter(o * factor, math.inf))
        steps += 1
    shape.update(hidden_scale=h, head_scale=o, floating_certificate=bound,
                 certificate_adjustment_steps=steps)
    return shape


def isotropic_geometry(parameters, feature_count):
    _, output, _ = models.unpack_parameters(parameters, MODEL, feature_count)
    hidden_dimension = 16 * feature_count
    maximum = float(np.max(np.abs(output)))
    if maximum == 0:
        shape = {"hidden_dimension": hidden_dimension, "active_dimension": 17, "hidden_scale": 0.0,
                 "head_scale": math.sqrt(17), "maximum_output": 0.0}
    else:
        scale = math.sqrt(1 + np.maximum(25 * output * output, 1).sum())
        shape = {"hidden_dimension": hidden_dimension, "active_dimension": hidden_dimension + 17,
                 "hidden_scale": scale, "head_scale": scale, "maximum_output": maximum}
    shape["state_sha256"] = array_sha256(parameters)
    shape["whitened_radius"] = 1.0
    return certify_floating_scales(output, shape)


def normalized_gradient_sum(parameters, features, labels, shape, batch_size=1024):
    if array_sha256(parameters) != shape["state_sha256"]:
        raise ValueError("Geometry belongs to another model state")
    hidden, output, bias = models.unpack_parameters(parameters, MODEL, features.shape[1])
    total = np.zeros(shape["active_dimension"])
    for start in range(0, len(labels), batch_size):
        x = features[start:start + batch_size]
        y = labels[start:start + batch_size]
        activation = np.tanh(x @ hidden.T)
        error = models.sigmoid(activation @ output + bias) - y
        head = error[:, None] * np.column_stack([activation, np.ones(len(x))]) / shape["head_scale"]
        if shape["hidden_scale"] == 0:
            total += head.sum(axis=0)
        else:
            relative = output / shape["hidden_scale"]
            back = (1 - activation * activation) * relative * error[:, None]
            norm_squared = np.sum(back * back, axis=1) * np.sum(x * x, axis=1) + np.sum(head * head, axis=1)
            if np.max(norm_squared, initial=0) > 1 + 1e-10:
                raise ValueError("Architecture gradient certificate exceeded")
            total += np.r_[(back.T @ x).ravel(), head.sum(axis=0)]
    return total


def restore_gradient(normalized, shape):
    if shape["hidden_scale"] == 0:
        return np.r_[np.zeros(shape["hidden_dimension"]), np.asarray(normalized) * shape["head_scale"]]
    hidden = shape["hidden_dimension"]
    normalized = np.asarray(normalized)
    return np.r_[normalized[:hidden] * shape["hidden_scale"], normalized[hidden:] * shape["head_scale"]]


class FullDimensionNoise:
    """Draw a noise vector of the full model dimension and keep the active block (the whole vector when the
    active block is the full model)."""

    def __init__(self, source, dimension, active):
        self.source, self.dimension, self.active = source, dimension, active

    def normal(self, dimensions):
        if dimensions != self.active:
            raise ValueError("Structural noise shape differs")
        full = np.asarray(self.source.normal(self.dimension))
        return full[-17:] if self.active == 17 else full


# --- Clients ---

class MLPClient(FederatedClient):
    """A Uniform Sift client with FedSift's output-weight gradient scaling message and configurable query limits.

    Built either from a Uniform Sift client archive (the parent constructor) or from arrays with ``from_arrays``,
    which the data layer uses to give the client its private records T_k only."""

    def __init__(self, path, client_id, session, preparation=None, inner_exclusion=None, *,
                 noise=None, query_limits=None):
        self._query_limits = _limits(query_limits)
        super().__init__(path, client_id, session, preparation, inner_exclusion, noise=noise)

    @classmethod
    def from_arrays(cls, client_id, session, x, y, roles, *, inner=None, present=None, preparation=None,
                    inner_exclusion=None, noise=None, query_limits=None):
        """A client over in-memory arrays laid out as a Uniform Sift client archive: raw bounded features x (rows by
        raw columns), labels y, role ids (1 = private training records), inner-fold ids and the present flags (all
        present when None)."""
        x = np.asarray(x)
        y = np.asarray(y)
        roles = np.asarray(roles)
        n = len(y)
        if x.ndim != 2 or len(x) != n or roles.shape != (n,):
            raise ValueError("Client arrays must have one row, one label and one role per record")
        inner = np.full(n, -1, dtype=np.int8) if inner is None else np.asarray(inner)
        present = np.ones(n, dtype=bool) if present is None else np.asarray(present).astype(bool)
        if inner.shape != (n,) or present.shape != (n,):
            raise ValueError("Inner-fold ids and present flags need one value per record")
        self = cls.__new__(cls)
        # The same attributes, in the same form, as FederatedClient.__init__ sets from an archive.
        self._path = None
        self._raw_features = x
        self._labels = y.astype(np.float64)
        self._role_ids = roles
        self._inner_folds = inner
        self._present = present
        self.mask_key = ClientMaskKey(client_id, session)
        self._noise = MissingNoise() if noise is None else noise
        self._query_counts = {}
        self._receipts = []
        self._inner_exclusion = inner_exclusion
        self._role_data = {}
        self._query_limits = _limits(query_limits)
        if preparation is not None:
            self.configure(preparation)
        return self

    def configure(self, preparation):
        if self._path is not None:
            return super().configure(preparation)
        # The same preparation as FederatedClient.configure: there the preparation passes through JSON, which keeps
        # every float and yields float64 arrays.
        features = transform_features(self._raw_features, int(preparation["numeric_count"]),
                                      np.array([float(v) for v in preparation["mean"]]),
                                      np.array([float(v) for v in preparation["sd"]]))
        for role in range(1, 5):
            mask = (self._role_ids == role) & self._present
            if role == 1 and self._inner_exclusion is not None:
                mask &= self._inner_folds != self._inner_exclusion
            self._role_data[role] = features[mask], self._labels[mask]

    def _protected_message(self, value, radius, sigma, query, purpose):
        # FederatedClient's protected message, with the query limit taken from the constructor.
        self._query_counts[purpose] = self._query_counts.get(purpose, 0) + 1
        if self._query_counts[purpose] > self._query_limits.get(purpose, DEFAULT_OTHER_LIMIT):
            raise ValueError("Client query limit exceeded")
        if sigma == 0:   # a non-private fit; privatize_sum's receipt would divide by zero
            integer, receipt = nonprivate_sum(value, radius)
        else:
            integer, receipt = privatize_sum(value, radius, sigma, self._noise)
        self._receipts.append({"query": query, "purpose": purpose, **receipt})
        return self.mask_key.seal(integer, query, purpose)

    def query_counts(self):
        return dict(self._query_counts)

    def input_norms(self, role=1):
        features, _ = self._role_data[role]
        return np.linalg.norm(features, axis=1)

    def check_input_bound(self, role=1):
        """Raise unless every prepared input of the role is finite with norm at most 5, the condition of the
        output-weight gradient scaling bound."""
        features, _ = self._role_data[role]
        if not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=1) > INPUT_BOUND + INPUT_BOUND_TOLERANCE):
            raise ValueError("Structural certificate requires bounded prepared inputs")

    def structural_training_message(self, parameters, shape, sigma, query):
        # The training message under output-weight gradient scaling: the scaled gradient sum, released with C = 1.
        self.check_input_bound(1)
        features, labels = self._role_data[1]
        value = normalized_gradient_sum(parameters, features, labels, shape)
        previous = self._noise
        self._noise = FullDimensionNoise(previous, len(parameters), shape["active_dimension"])
        try:
            return self._protected_message(value, 1.0, sigma, query, "training")
        finally:
            self._noise = previous


def nonprivate_sum(value, radius):
    """privatize_sum at sigma 0: the same checks and fixed-point integers, which its noise term np.rint(normal * 0)
    leaves unchanged, without a noise draw. The receipt carries gaussian_sd 0 and rho_per_query None, since a
    non-private message has no privacy parameter."""
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or not np.all(np.isfinite(vector)):
        raise ValueError("A finite vector is required")
    sensitivity = fixed_point_sensitivity(radius, len(vector))
    encoded = np.rint(FIXED_POINT_SCALE * vector)
    if np.max(np.abs(encoded), initial=0) >= 2 ** 62:
        raise OverflowError("Signed fixed-point range exceeded")
    return encoded.astype(np.int64), {"sensitivity": sensitivity, "gaussian_sd": 0.0, "rho_per_query": None,
                                      "quantum": 1 / FIXED_POINT_SCALE}


def _limits(query_limits):
    limits = dict(UNIFORMSIFT_QUERY_LIMITS)
    if query_limits is not None:
        for purpose, limit in query_limits.items():
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError("Query limits must be non-negative integers")
            limits[purpose] = limit
    return limits


# --- One protected round and the released delta ---

def released_delta(gradient, learning_rate, capacity):
    """The released increment -eta_l * gradient / capacity, cast to float32."""
    return np.asarray(-learning_rate * gradient / capacity, dtype=np.float32)


def training_round(clients, server, parameters, mechanism, clip_norm, sigma, query, learning_rate, capacity,
                   feature_count):
    """One protected training round over all clients, combined by secure aggregation.

    Returns (delta float32, gradient float64, shape); shape holds the block scales of output-weight gradient scaling,
    or None under plain record clipping."""
    if mechanism == "structural_isotropic":
        shape = isotropic_geometry(parameters, feature_count)
        protected = server.aggregate([
            client.structural_training_message(parameters, shape, sigma, query) for client in clients
        ], query, "training")
        gradient = restore_gradient(protected, shape)
    elif mechanism == "clip":
        shape = None
        gradient = server.aggregate([
            client.training_message(parameters, MODEL, clip_norm, sigma, query) for client in clients
        ], query, "training")
    else:
        raise ValueError("Unknown training mechanism")
    return released_delta(gradient, learning_rate, capacity), gradient, shape


def released_noise_sd(mechanism, learning_rate, clip_norm, sigma, shape, parameter_count, client_count, capacity):
    """Public per-coordinate standard deviation of the noise in the released increment.

    Every client adds Gaussian noise of standard deviation sigma * sensitivity to its own message, so the secure sum
    carries sqrt(client_count) times that. Under output-weight gradient scaling the noise is added to the scaled
    gradient, and restore_gradient multiplies the hidden-layer and output blocks by their scales."""
    if mechanism == "clip":
        sensitivity = fixed_point_sensitivity(clip_norm, parameter_count)
        return learning_rate * math.sqrt(client_count) * sigma * sensitivity / capacity
    if mechanism != "structural_isotropic":
        raise ValueError("Unknown training mechanism")
    sensitivity = fixed_point_sensitivity(1.0, shape["active_dimension"])
    base = learning_rate * math.sqrt(client_count) * sigma * sensitivity / capacity
    hidden = np.full(shape["hidden_dimension"], base * shape["hidden_scale"])
    return np.r_[hidden, np.full(17, base * shape["head_scale"])]


# --- Configuration interface ---

def mlp_settings(config):
    """Client values of one neural-network configuration. Every value comes from a field:
    output_weight_scaling.on picks the mechanism, record_clipping.clip_norm (unused under output_weight_scaling), record_clipping.local_learning_rate,
    record_clipping.private and record_clipping.noise_source."""
    if config["model"]["kind"] != "mlp":
        raise ValueError("mlp_settings needs an MLP configuration")
    mechanism = "structural_isotropic" if config["output_weight_scaling"]["on"] else "clip"
    clip = config["record_clipping"]["clip_norm"]
    if mechanism == "clip" and clip is None:
        raise ValueError("The clip mechanism needs record_clipping.clip_norm")
    rate = config["record_clipping"]["local_learning_rate"]
    if rate is None:
        raise ValueError("The client update needs record_clipping.local_learning_rate")
    return {"mechanism": mechanism, "clip_norm": None if mechanism == "structural_isotropic" else float(clip),
            "local_learning_rate": float(rate), "private": bool(config["record_clipping"]["private"]),
            "noise_source": config["record_clipping"]["noise_source"], "noise_stream": config["record_clipping"]["noise_stream"],
            "feature_count": int(config["model"]["inputs"]), "dimension": int(config["model"]["d"])}
