"""Client-owned data and the protected training and screening messages."""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from . import models
from .artifacts import load_arrays
from .preprocessing import transform_features
from .secure_aggregation import ClientMaskKey, MissingNoise, privatize_sum
from .selection import STEP_GRID


@lru_cache(maxsize=10)
def load_client_arrays(path):
    """One client's array file, loaded once per process; a file without a 'present' array marks every record present."""
    arrays = load_arrays(path)
    arrays["present"] = arrays["present"].astype(bool) if "present" in arrays else np.ones(len(arrays["y"]), dtype=bool)
    return arrays


@lru_cache(maxsize=10)
def prepared_features(path, preparation_json):
    """The client's features after bounded standardization with the given control-set statistics, cached per
    preparation."""
    preparation = json.loads(preparation_json)
    return transform_features(
        load_client_arrays(path)["x"], preparation["numeric_count"],
        np.array(preparation["mean"]), np.array(preparation["sd"]),
    )


class FederatedClient:
    """One client. It keeps its records by role (role 1 trains, role 2 answers the screening queries), and every message
    it sends is a noisy fixed-point sum masked for secure aggregation, so the server sees only the sum over the five
    clients."""

    def __init__(self, path, client_id, session, preparation=None, inner_exclusion=None, *, noise=None):
        self._path = str(Path(path))
        arrays = load_client_arrays(self._path)
        self._raw_features = arrays["x"]
        self._labels = arrays["y"].astype(np.float64)
        self._role_ids = arrays["roles"]
        self._inner_folds = arrays["inner"]
        self._present = arrays["present"]
        self.mask_key = ClientMaskKey(client_id, session)
        self._noise = MissingNoise() if noise is None else noise
        self._query_counts = {}
        self._receipts = []
        self._inner_exclusion = inner_exclusion
        self._role_data = {}
        if preparation is not None:
            self.configure(preparation)

    def configure(self, preparation):
        """Prepare the features of every role with the given control-set statistics; role 1 leaves out the excluded
        inner fold."""
        parameters = {name: preparation[name] for name in ("numeric_count", "mean", "sd")}
        features = prepared_features(self._path, json.dumps(parameters, sort_keys=True))
        for role in range(1, 5):
            mask = (self._role_ids == role) & self._present
            if role == 1 and self._inner_exclusion is not None:
                mask &= self._inner_folds != self._inner_exclusion
            self._role_data[role] = features[mask], self._labels[mask]

    def role_capacity(self, role):
        """The number of record slots of a role, counting enrolled empty slots as well as present records; it is the
        normalizing count of the role's messages."""
        mask = self._role_ids == role
        if role == 1 and self._inner_exclusion is not None:
            mask &= self._inner_folds != self._inner_exclusion
        return int(mask.sum())

    def _protected_message(self, value, radius, sigma, query, purpose):
        """Privatize a vector sum with Gaussian noise in fixed point, keep its receipt and mask it for the secure sum. A
        client answers at most 50 training and 50 screening queries per run and one query of any other purpose."""
        self._query_counts[purpose] = self._query_counts.get(purpose, 0) + 1
        limit = 50 if purpose in ("training", "screening") else 1
        if self._query_counts[purpose] > limit:
            raise ValueError("Client query limit exceeded")
        integer, receipt = privatize_sum(value, radius, sigma, self._noise)
        self._receipts.append({"query": query, "purpose": purpose, **receipt})
        return self.mask_key.seal(integer, query, purpose)

    def training_message(self, parameters, model, clip_norm, sigma, query):
        """The noisy sum of the clipped record gradients of the training records (record clipping, Eq. (1)), masked for
        the secure sum."""
        features, labels = self._role_data[1]
        value = models.clipped_gradient_sum(parameters, features, labels, model, clip_norm)
        return self._protected_message(value, clip_norm, sigma, query, "training")

    def screening_message(self, parameters, direction, model, radii, sigma, query):
        """Paired loss differences between the full step and each shorter step alpha in {0, 0.25, 0.5, 0.75} along the
        update direction, divided by their radii so that each lies in [-1, 1]. The client releases their sums and sums
        of squares with noise; one record changes these eight values by at most sqrt(8) in L2 norm."""
        features, labels = self._role_data[2]
        full_loss = models.record_losses(parameters + direction, features, labels, model)
        differences = np.column_stack([
            (full_loss - models.record_losses(parameters + alpha * direction, features, labels, model)) / radius
            for alpha, radius in zip(STEP_GRID[:4], radii)
        ])
        if np.max(np.abs(differences), initial=0) > 1 + 1e-8:
            raise ValueError("Paired sensitivity bound exceeded")
        differences = np.clip(differences, -1, 1)
        value = np.r_[differences.sum(axis=0), (differences * differences).sum(axis=0)]
        return self._protected_message(value, math.sqrt(8), sigma, query, "screening")

    def mechanism_receipts(self):
        """The receipt of every privatized message: query, purpose, sensitivity, noise standard deviation and rho per
        query."""
        return self._receipts
