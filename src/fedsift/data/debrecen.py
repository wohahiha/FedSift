"""Debrecen records: Diabetic Retinopathy Debrecen (UCI 329), signs of diabetic retinopathy (paper Section 5.1).

Input: ``debrecen.arff`` (SHA-256 b83485dd...). The model inputs are the 19 predictors ``0``-``18`` as float64, NaN
for missing tokens. Record groups are exact-feature group ids (1,146 groups; five of them hold two records). The
covariate of consent scenario B2 is predictor ``2``, the microaneurysm count at confidence 0.5.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .common import INPUT_SHA256, DatasetRecords, data_dir, feature_group_id, parse_numeric, require_sha256

DATASET = "debrecen"
PREDICTORS = tuple(str(i) for i in range(19))
TARGET = "Class"
B2_COVARIATE = "2"


def load(folder=None):
    """The Debrecen records from the data folder, after checking the input hash."""
    path = data_dir(folder) / "debrecen.arff"
    hashes = {path.name: require_sha256(path, INPUT_SHA256[path.name])}
    attributes, rows, in_data = [], [], False
    with open(path, encoding="utf-8", newline="") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            if not in_data:
                low = line.lower()
                if low.startswith("@attribute"):
                    attributes.append(line[len("@attribute"):].strip().split(None, 1)[0])
                elif low == "@data":
                    in_data = True
                continue
            rows.append(next(csv.reader([line])))
    index = [attributes.index(p) for p in PREDICTORS]
    target = attributes.index(TARGET)
    xs, ys, groups, cov = [], [], [], []
    for row in rows:
        x = [parse_numeric(row[i]) for i in index]
        xs.append(x)
        ys.append(int(parse_numeric(row[target])))
        groups.append(feature_group_id(x))
        value = x[PREDICTORS.index(B2_COVARIATE)]
        cov.append(None if math.isnan(value) else value)
    return DatasetRecords(dataset=DATASET, x=np.array(xs, dtype=np.float64), y=np.array(ys, dtype=np.int8),
                          row_ids=np.arange(len(ys), dtype=np.int64), groups=groups, covariate=cov,
                          schema={"dataset": DATASET, "predictors": list(PREDICTORS), "b2_covariate": B2_COVARIATE},
                          inputs_sha256=hashes)
