"""Shared pieces of the dataset loaders: the data folder, the input hash checks and the record container.

The six dataset files live in one data folder (package_files.data_dir): the folder given by the --data-dir option,
else the folder named by the environment variable FEDSIFT_DATA_DIR, else the files packaged under
fedsift/resources/data. Every loader takes the folder as an argument and checks each input file against its SHA-256
in constants.INPUT_SHA256 before it reads it.

The record container ``DatasetRecords`` holds one dataset in a fixed record order with the model inputs before
preprocessing, the labels, the source row ids, the record-group ids that consent and partitions keep whole, and the
covariate of consent scenario B2.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ..constants import FEATURE_GROUP_DOMAIN, INPUT_SHA256
from ..package_files import DATA_DIR_ENV, RESOURCES, data_dir, resource  # noqa: F401

DATASETS = ("clinical", "survey", "pima", "debrecen")

# the exact-feature group id of Pima and Debrecen records (feature_group_id)
EXACT_FEATURE_GROUP_DOMAIN = FEATURE_GROUP_DOMAIN
_CANON_NAN = bytes.fromhex("7ff8000000000000")


class DataIdentityError(ValueError):
    """An input file differs from its recorded identity."""


def sha256_file(path):
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_sha256(path, expected):
    """The file's SHA-256; raises DataIdentityError when it differs from the expected value."""
    actual = sha256_file(path)
    if actual != expected:
        raise DataIdentityError(f"{Path(path).name}: SHA-256 {actual} differs from the recorded {expected}")
    return actual


def canonical_json(value):
    """Canonical JSON text: sorted keys, compact separators, no NaN."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def key64(namespace, *values):
    """First 8 bytes, big-endian, of SHA-256 of the compact JSON list [namespace, *values] (the key layout of
    UniformSift's role keys)."""
    payload = json.dumps([namespace, *values], separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def round_half_up_share(n, numerator=2, denominator=10):
    """floor(n * numerator / denominator + 1/2) in exact integer arithmetic (20% by default)."""
    return (numerator * 2 * n + denominator) // (2 * denominator)


def _canon(value):
    """Canonical big-endian float64 bytes of a predictor: one NaN pattern, -0.0 written as 0.0."""
    number = float(value)
    if math.isnan(number):
        return _CANON_NAN
    if number == 0.0:
        number = 0.0
    return struct.pack(">d", number)


def feature_group_id(features):
    """Exact-feature group id: SHA-256 over the domain string, the predictor count and the canonical big-endian
    float64 predictors, so records with identical predictors share a group."""
    digest = hashlib.sha256(EXACT_FEATURE_GROUP_DOMAIN.encode("utf-8"))
    digest.update(struct.pack(">I", len(features)))
    for value in features:
        digest.update(_canon(value))
    return digest.hexdigest()


def parse_numeric(token):
    """A numeric token as float; empty and missing-value tokens become NaN."""
    token = token.strip()
    if token in {"", "?", "NA", "NaN", "nan", "NULL", "null"}:
        return float("nan")
    return float(token)


@dataclass
class DatasetRecords:
    """One dataset in a fixed record order.

    x          model inputs before preprocessing: UniformSift's bounded raw encoding (float32) on Clinical and
               Survey; the raw predictors (float64, NaN where missing, Pima zeros kept) on Pima/Debrecen
    y          labels (int8)
    row_ids    source row index of each record (int64)
    groups     record-group id of each record (str): patient, identical-feature group or exact-feature id
    covariate  covariate of consent scenario B2 per record (float, or None when missing)
    """

    dataset: str
    x: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    groups: list
    covariate: list
    schema: dict
    inputs_sha256: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.y)
        if self.x.shape[0] != n or self.row_ids.shape != (n,) or len(self.groups) != n or len(self.covariate) != n:
            raise ValueError("record arrays have inconsistent lengths")
        if len(np.unique(self.row_ids)) != n:
            raise ValueError("row ids must be unique")
        if not set(np.unique(self.y).tolist()) <= {0, 1}:
            raise ValueError("labels must be binary")

    @property
    def n(self):
        return len(self.y)

    def group_table(self):
        """Group id -> (record indices, size, positives), in first-appearance order of the groups."""
        table = {}
        for index, group in enumerate(self.groups):
            table.setdefault(group, []).append(index)
        return {g: (idx, len(idx), int(self.y[idx].sum())) for g, idx in table.items()}
