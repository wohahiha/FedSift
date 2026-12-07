"""Logistic-regression clients (paper Section 4.2, Algorithm 2).

On Pima and Debrecen each client runs one full-batch DP-SGD step per round: per-record logistic gradients, clipped at
C, summed, perturbed with Gaussian noise of standard deviation sigma_t * C, divided by the declared record count n_k
and scaled by -eta_l. Every value is read from the configuration.

  noise keys (record_clipping.noise_source)
      scoped            [study, dataset, repeat, fold, inner, seed, k, t, LR_NOISE_TAG]
      unscoped          [dataset, fold, inner, seed, k, t, UNSCOPED_LR_NOISE_TAG]
      uniformsift_pima  the unscoped key, with Uniform Sift's arithmetic order for the client message
      injected          a given array of standard normal draws (rounds x clients x d)
      Each key is hashed with SHA-256 over canonical JSON; the first 16 hex digits seed numpy.random.default_rng,
      whose normal(size=d) is the standard draw of client k (0-based) in round t (1-based). All private methods of one
      block use the same standard draws and scale them by their own sigma, so their comparison is paired.
  client update (record_clipping, aggregation_weights)
      per-record logistic gradient, clipped at C, noise z * sigma * C, divided by the declared count n_k and scaled
      by -eta_l; the server weights are p_k = n_k / sum n.
  weight decay (client_weight_decay)
      the regularization term of Eq. (8): delta -= eta_l * lambda_2 * R w, where R zeroes the intercept.

Arithmetic order. FedSift and the other methods compute -eta_l * (sum + noise) / n_k; the Uniform Sift comparator
follows its own code, -eta_l * ((sum + noise) / n_k), and has no weight decay term. The two orders differ in the last
bit, so each method keeps its own. The weight decay term is applied in every round, also when lambda_2 = 0; adding the
zero term can turn a -0.0 coordinate into +0.0, and the published results include that step.

The malicious-client behaviours of the attack evaluation (label flip; sign flip scaled by -3, Section 5.3) act inside
the client step, so attacked and honest fits share this code.

Query limits. LRClient(..., query_limits={"training": n}) refuses the (n + 1)-th update before it touches the records;
the default None leaves the client without a limit.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.special import expit

from .constants import LR_NOISE_TAG, UNSCOPED_LR_NOISE_TAG

NOISE_SOURCES = ("scoped", "unscoped", "uniformsift_pima", "injected")
ATTACKS = ("label_flip", "sign_flip")
SIGN_FLIP_FACTOR = -3.0  # a sign-flipping client sends -3 times its honest message


def digest(value):
    """SHA-256 of canonical JSON (sorted keys, no spaces). The noise seeds are taken from these digests, so the
    serialization must keep its exact bytes."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def features_with_bias(features):
    """Feature matrix with the intercept column of ones appended (x_bar in Eq. (4))."""
    matrix = np.asarray(features, dtype=np.float64)
    return np.column_stack((matrix, np.ones(len(matrix))))


# --- Noise keys ---

def noise_key(source, scope, client, server_round):
    """The key list of one client's standard draw in one round (round 1-based, client 0-based).

    scope holds dataset, fold, inner and seed, and for the scoped key also study and repeat."""
    t, k = int(server_round), int(client)
    if source == "scoped":
        return [scope["study"], scope["dataset"], scope["repeat"], scope["fold"], scope["inner"], scope["seed"],
                k, t, LR_NOISE_TAG]
    if source in ("unscoped", "uniformsift_pima"):
        return [scope["dataset"], scope["fold"], scope["inner"], scope["seed"], k, t, UNSCOPED_LR_NOISE_TAG]
    raise ValueError(f"No key for noise source {source}")


def standard_normal(key, dimension):
    return np.random.default_rng(int(digest(key)[:16], 16)).normal(size=dimension)


@lru_cache(maxsize=256)
def _keyed_table(source, scope_items, dimension, rounds, clients):
    scope = dict(scope_items)
    result = np.empty((rounds, clients, dimension))
    for t in range(1, rounds + 1):
        for k in range(clients):
            result[t - 1, k] = standard_normal(noise_key(source, scope, k, t), dimension)
    result.flags.writeable = False
    return result


class LRNoise:
    """Standard normal draws per (round, client) under one noise source.

    standard(t, k) returns the draw for round t (1-based) and client k (0-based); the noise added
    by client k is standard(t, k) * sigma_t * C."""

    def __init__(self, source, *, dimension, rounds, clients, scope=None, injected=None):
        if source not in NOISE_SOURCES:
            raise ValueError(f"Unknown LR noise source {source}")
        self.source, self.dimension, self.rounds, self.clients = source, int(dimension), int(rounds), int(clients)
        if source == "injected":
            table = np.asarray(injected, dtype=np.float64)
            if table.shape != (self.rounds, self.clients, self.dimension):
                raise ValueError("Injected noise must have shape rounds x clients x dimension")
            self._table = table
        else:
            required = ("dataset", "fold", "inner", "seed") + (("study", "repeat") if source == "scoped" else ())
            missing = [name for name in required if scope is None or name not in scope]
            if missing:
                raise ValueError(f"Noise scope lacks {missing}")
            items = tuple(sorted((name, scope[name]) for name in required))
            self._table = _keyed_table(source, items, self.dimension, self.rounds, self.clients)

    def table(self):
        return self._table

    def standard(self, server_round, client):
        if not 1 <= server_round <= self.rounds or not 0 <= client < self.clients:
            raise ValueError("Round or client outside the noise table")
        return self._table[server_round - 1, client]


# --- Client step ---

class QueryLimitError(ValueError):
    """A client was asked for more training messages than its query limit allows."""


def _lr_limits(query_limits):
    """The logistic-regression client's query limits. None: no limit. Otherwise a dict purpose -> non-negative int;
    the client answers training queries only, so any other purpose it names must have limit 0
    (zcdp.query_limits(rounds) is accepted as it is)."""
    if query_limits is None:
        return None
    limits = {}
    for purpose, limit in dict(query_limits).items():
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("Query limits must be non-negative integers")
        if purpose != "training" and limit != 0:
            raise ValueError(f"The LR client answers training queries only; purpose {purpose!r} must be capped at 0")
        limits[purpose] = limit
    if "training" not in limits:
        raise ValueError("LR query limits need a training cap")
    return limits


class LRClient:
    """One client's private records T_k with the declared count n_k (aggregation_weights).

    query_limits: None (default) leaves the client without a limit. A dict such as {"training": 50} limits the number
    of update() calls; the call beyond the limit raises QueryLimitError before any gradient, noise or message is
    formed. In the evaluation the limit of a Pima or Debrecen fit is the number of rounds of its PRV schedule."""

    def __init__(self, client_id, features, labels, reference_count, *, has_bias=True, query_limits=None):
        x = np.asarray(features, dtype=np.float64) if has_bias else features_with_bias(features)
        y = np.asarray(labels, dtype=np.int64)
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("One feature row per label is required")
        if not set(np.unique(y).tolist()) <= {0, 1}:
            raise ValueError("Labels must be 0 or 1")
        if isinstance(reference_count, bool) or int(reference_count) != reference_count or reference_count <= 0 \
                or reference_count < len(y):
            raise ValueError("The declared count must be a positive integer at least the number of records")
        self.client_id = int(client_id)
        self.x, self.y = x, y
        self.reference_count = int(reference_count)
        self._query_limits = _lr_limits(query_limits)
        self._query_counts = {}

    def query_counts(self):
        return dict(self._query_counts)

    def _count_query(self, purpose="training"):
        used = self._query_counts.get(purpose, 0) + 1
        if self._query_limits is not None and used > self._query_limits.get(purpose, 0):
            raise QueryLimitError(f"Client {self.client_id} query limit exceeded for {purpose}")
        self._query_counts[purpose] = used

    def update(self, w, settings, sigma, standard_draw, attack=None):
        """The client's released update and its diagnostic sums.

        Algorithm 2 in the order -eta_l * (sum + noise) / n_k, or in Uniform Sift's order when
        settings['arithmetic'] is 'uniformsift_pima'. Each call is one training query."""
        self._count_query("training")
        x, y = self.x, self.y
        if attack and attack["kind"] == "label_flip" and self.client_id == attack["client"]:
            y = 1 - y
        local, clip, private = settings["local_learning_rate"], settings["clip_norm"], settings["private"]
        count = self.reference_count
        grad = (expit(x @ w) - y)[:, None] * x
        norms = np.linalg.norm(grad, axis=1)
        do_clip = private
        clipped = grad / np.maximum(1, norms / clip)[:, None] if do_clip else grad
        if settings["arithmetic"] == "uniformsift_pima":
            if private:
                noise = standard_draw * sigma * clip
                message = -local * ((clipped.sum(axis=0) + noise) / count)
            else:
                message = -local * grad.sum(axis=0) / count
        else:
            noise = standard_draw * sigma * clip if private else 0.
            message = -local * (clipped.sum(axis=0) + noise) / count
        if attack and attack["kind"] == "sign_flip" and self.client_id == attack["client"]:
            message = SIGN_FLIP_FACTOR * message
        nclass = np.asarray([np.sum(y == label) for label in (0, 1)], dtype=float)
        nclip = np.asarray([np.sum((y == label) & (norms > clip)) if do_clip else 0 for label in (0, 1)], dtype=float)
        return message, {"gradient_sum": grad.sum(axis=0), "clipped_sum": clipped.sum(axis=0),
                         "count": count, "nclass": nclass, "nclip": nclip}


def aggregation_weights(clients):
    """p_k = n_k / sum n from the declared record counts."""
    counts = np.asarray([client.reference_count for client in clients])
    return counts, counts / counts.sum()


def weight_decay(delta, w, local, lam):
    """client_weight_decay: delta -= eta_l * lambda_2 * R w, with R w the weights and a zero intercept (Eq. (8)).
    Returns delta, modified in place."""
    regularizer = w.copy()
    regularizer[-1] = 0.
    delta -= local * lam * regularizer
    return delta


def aggregate_round(clients, w, settings, sigma, server_round, noise, *, attack=None):
    """The combined increment of Eq. (8): the sum of p_k times every client's update, then the client_weight_decay
    term.

    Returns (delta, diagnostics). The diagnostics hold the weighted mean gradients before and after clipping, the
    per-class counts of records and of clipped records, and the released noise variance."""
    counts, weights = aggregation_weights(clients)
    delta = np.zeros_like(w)
    clean = np.zeros_like(w)
    clipped_mean = np.zeros_like(w)
    nclip = np.zeros(2)
    nclass = np.zeros(2)
    private = settings["private"]
    for k, (client, count, weight) in enumerate(zip(clients, counts, weights)):
        if client.client_id != k:
            raise ValueError("Clients must be ordered by id 0..K-1")
        draw = noise.standard(server_round, k) if private else None
        message, diagnostic = client.update(w, settings, sigma, draw, attack)
        delta += weight * message
        clean += weight * diagnostic["gradient_sum"] / count
        clipped_mean += weight * diagnostic["clipped_sum"] / count
        nclass += diagnostic["nclass"]
        nclip += diagnostic["nclip"]
    if settings["arithmetic"] == "proposal":
        weight_decay(delta, w, settings["local_learning_rate"], settings["lam"])
    elif settings["lam"] != 0.0:
        raise ValueError("UniformSift's Pima client step has no weight decay")
    variance = released_noise_variance(counts, weights, settings, sigma)
    return delta, {"clean": clean, "clipped_mean": clipped_mean, "nclip": nclip, "nclass": nclass,
                   "noise_variance": variance}


def released_noise_variance(counts, weights, settings, sigma):
    """Per-coordinate variance of the noise in the combined increment, sum_k (p_k eta_l C sigma / n_k)^2 (Eq. (14))."""
    if not settings["private"]:
        return 0.
    return float(np.sum((weights * settings["local_learning_rate"] * settings["clip_norm"] * sigma / counts) ** 2))


# --- Configuration interface ---

def lr_settings(config):
    """Client values of one logistic-regression configuration. Every value comes from a field:
    record_clipping.clip_norm, record_clipping.local_learning_rate, record_clipping.private,
    record_clipping.noise_source and client_weight_decay.lam (0 when off)."""
    if config["model"]["kind"] != "lr":
        raise ValueError("lr_settings needs an LR configuration")
    clipping_cfg, decay = config["record_clipping"], config["client_weight_decay"]
    if clipping_cfg["clip_norm"] is None or clipping_cfg["local_learning_rate"] is None:
        raise ValueError("The LR client update needs record_clipping.clip_norm and record_clipping.local_learning_rate")
    source = clipping_cfg["noise_source"]
    if source not in NOISE_SOURCES:
        raise ValueError(f"Noise source {source} is not an LR source")
    lam = float(decay["lam"]) if decay["on"] else 0.0
    return {"clip_norm": float(clipping_cfg["clip_norm"]), "local_learning_rate": float(clipping_cfg["local_learning_rate"]),
            "private": bool(clipping_cfg["private"]), "noise_source": source,
            "arithmetic": "uniformsift_pima" if source == "uniformsift_pima" else "proposal",
            "lam": lam}


