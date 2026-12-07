"""Survey records: CDC Diabetes Health Indicators (UCI 891) from BRFSS 2015, prediabetes or diabetes (paper
Section 5.1).

Inputs are UniformSift's raw zip and membership file. The model inputs are UniformSift's bounded encoding
(``uniformsift.raw_inputs.encode_raw_inputs``, called unchanged): 7 numeric columns scaled by fixed bounds and 14
binary columns, 21 columns before the bias. Record groups are UniformSift's identical-feature ``row_groups``. The
covariate of consent scenario B2 is the raw ``BMI``.

``encode_columns`` is the same encoding written for named columns; the 2025 survey scorer applies it to the rebuilt
2025 table, and the tests check it against ``encode_raw_inputs`` bit for bit on all 253,680 records.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from uniformsift.raw_inputs import encode_raw_inputs

from .common import INPUT_SHA256, DatasetRecords, data_dir, require_sha256

DATASET = "survey"
B2_COVARIATE = "BMI"
# UCI 891 column order after ID and the label (the raw CSV header).
FEATURES = ("HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
            "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth", "MentHlth",
            "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income")
LABEL = "Diabetes_binary"
# UniformSift's numeric Survey columns and their fixed bounds.
NUMERIC = ("BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income")
NUMERIC_BOUNDS = ((0, 100), (1, 5), (0, 30), (0, 30), (1, 13), (1, 6), (1, 8))
BINARY = tuple(c for c in FEATURES if c not in NUMERIC)


def encode_columns(columns):
    """UniformSift's Survey encoding of named columns (dict name -> float64 array) as float32 (n, 21):
    numeric columns clip((v - low) / (high - low), 0, 1) in the order of ``NUMERIC``, then the 14 binary
    columns clip(v, 0, 1) in CSV order."""
    parts = []
    for name, (low, high) in zip(NUMERIC, NUMERIC_BOUNDS):
        value = np.asarray(columns[name], dtype=np.float64)
        parts.append(np.clip((value - low) / (high - low), 0, 1))
    for name in BINARY:
        parts.append(np.clip(np.asarray(columns[name], dtype=np.float64), 0, 1))
    return np.stack(parts, axis=1).astype(np.float32)


def read_raw_columns(data=None):
    """The 21 predictors and the label of the UCI 891 file as float64 columns (CSV order)."""
    raw = data_dir(data) / "raw" / "uci891_cdc_health_indicators.zip"
    require_sha256(raw, INPUT_SHA256[raw.name])
    with zipfile.ZipFile(raw) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        reader = csv.reader(io.StringIO(archive.read(name).decode("utf-8-sig")))
        header = next(reader)
        rows = list(reader)
    return {c: np.array([float(r[header.index(c)]) for r in rows]) for c in (*FEATURES, LABEL)}


def load(data=None):
    """The Survey records from the data folder, after checking the input hashes."""
    data = data_dir(data)
    raw = data / "raw" / "uci891_cdc_health_indicators.zip"
    split = data / "splits" / "survey_membership.json.gz"
    hashes = {raw.name: require_sha256(raw, INPUT_SHA256[raw.name]),
              split.name: require_sha256(split, INPUT_SHA256[split.name])}
    features, labels, groups, _, row_ids, schema = encode_raw_inputs(data, DATASET)
    with zipfile.ZipFile(raw) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        reader = csv.reader(io.StringIO(archive.read(name).decode("utf-8-sig")))
        header = next(reader)
        column = header.index(B2_COVARIATE)
        covariate = [float(row[column]) for row in reader]
    return DatasetRecords(dataset=DATASET, x=features, y=np.asarray(labels, dtype=np.int8),
                          row_ids=np.asarray(row_ids, dtype=np.int64), groups=[str(g) for g in groups],
                          covariate=covariate,
                          schema=dict(schema, b2_covariate=B2_COVARIATE), inputs_sha256=hashes)
