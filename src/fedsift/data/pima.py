"""Pima records: Pima Indians Diabetes Database (OpenML dataset 37), diabetes (paper Section 5.1).

Input: ``pima.csv`` (SHA-256 b7802944..., the same file UniformSift uses). The model inputs are the 8 predictors as
float64 in OpenML order, NaN for missing tokens, zeros kept as they are: preprocessing treats zeros in five
diagnostic variables as missing and imputes them with V_ctrl medians. Record groups are exact-feature group ids (all
768 are singletons). The covariate of consent scenario B2 is ``BMI``, with its 11 zeros treated as missing.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .common import INPUT_SHA256, DatasetRecords, data_dir, feature_group_id, parse_numeric, require_sha256

DATASET = "pima"
PREDICTORS = ("Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
              "DiabetesPedigreeFunction", "Age")
TARGET = "Outcome"
ZERO_AS_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")  # a zero here is a missing value
B2_COVARIATE = "BMI"


def load(folder=None):
    """The Pima records from the data folder, after checking the input hash."""
    path = data_dir(folder) / "pima.csv"
    hashes = {path.name: require_sha256(path, INPUT_SHA256[path.name])}
    xs, ys, groups, cov = [], [], [], []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            x = [parse_numeric(row[p]) for p in PREDICTORS]
            bmi = x[PREDICTORS.index("BMI")]
            xs.append(x)
            ys.append(int(parse_numeric(row[TARGET])))
            groups.append(feature_group_id(x))
            cov.append(None if (math.isnan(bmi) or bmi == 0.0) else bmi)
    return DatasetRecords(dataset=DATASET, x=np.array(xs, dtype=np.float64), y=np.array(ys, dtype=np.int8),
                          row_ids=np.arange(len(ys), dtype=np.int64), groups=groups, covariate=cov,
                          schema={"dataset": DATASET, "predictors": list(PREDICTORS),
                                  "zero_as_missing": list(ZERO_AS_MISSING), "b2_covariate": B2_COVARIATE},
                          inputs_sha256=hashes)
