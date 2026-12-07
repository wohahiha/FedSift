"""Bounded encoding of the Clinical and Survey records."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from .artifacts import file_sha256


SOURCE_FILES = {
    "clinical": {
        "raw": "uci296_diabetes130.zip",
        "raw_sha256": "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a",
        "split": "clinical_cohort.json.gz",
        "split_sha256": "08b32fe3cdaf80031c83582109b129b67e79c7b00784b25efcb106bb5b168f7b",
        "rows": 69980,
    },
    "survey": {
        "raw": "uci891_cdc_health_indicators.zip",
        "raw_sha256": "5aa16ee30878e0161f3c62d67d2f9ca4f9f99f97b7d518c45b884f49488bdfe7",
        "split": "survey_membership.json.gz",
        "split_sha256": "c73424664762169b96c8bd45aabcfc7c46e9249b0b45160d9623a9b80ddb73db",
        "rows": 253680,
    },
}


def encode_raw_inputs(data, dataset):
    """Encode the Clinical or Survey records into bounded features; return features, labels, record groups, outer
    folds, row ids and the encoding schema."""
    if dataset not in SOURCE_FILES:
        raise ValueError("Dataset must be clinical or survey")
    data = Path(data)
    specification = SOURCE_FILES[dataset]
    raw = data / "raw" / specification["raw"]
    split = data / "splits" / specification["split"]
    for path, expected in ((raw, specification["raw_sha256"]),
                           (split, specification["split_sha256"])):
        if file_sha256(path) != expected:
            raise ValueError(f"Input file SHA-256 differs: {path.name}")
    with gzip.open(split, "rt", encoding="utf-8") as stream:
        membership = json.load(stream)
    with zipfile.ZipFile(raw) as archive:
        name = "diabetic_data.csv" if dataset == "clinical" else next(
            name for name in archive.namelist() if name.endswith(".csv")
        )
        rows = list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))

    if dataset == "clinical":
        cohort = membership["records"]
        rows = [rows[record["row_id"]] for record in cohort]
        groups = [record["patient_nbr"] for record in cohort]
        outer = np.array([record["outer_fold"] for record in cohort])
        row_ids = np.array([record["row_id"] for record in cohort], dtype=np.int64)
        labels = np.array([int(row["readmitted"] == "<30") for row in rows], np.int8)
        columns = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
                   "num_medications", "number_outpatient", "number_emergency",
                   "number_inpatient", "number_diagnoses"]
        bounds = [[0, 100], [0, 30], [0, 200], [0, 20], [0, 100],
                  [0, 50], [0, 50], [0, 50], [0, 30]]
        excluded = set(columns + ["encounter_id", "patient_nbr", "readmitted", "weight"])
        categories = [column for column in rows[0] if column not in excluded]
        features = np.zeros((len(rows), 2 * len(columns) + 256), dtype=np.float32)
        for index, row in enumerate(rows):
            for column_index, (column, (low, high)) in enumerate(zip(columns, bounds)):
                value = row[column]
                if column == "age" and value not in ("", "?"):
                    value = (float(value.split("-")[0][1:]) + float(value.split("-")[1][:-1])) / 2
                missing = value in ("", "?")
                features[index, len(columns) + column_index] = missing
                features[index, column_index] = 0 if missing else np.clip(
                    (float(value) - low) / (high - low), 0, 1
                )
            # signed feature hashing: the SHA-256 of 'column NUL value' picks one of 256 buckets and a sign
            for column in categories:
                digest = hashlib.sha256((column + "\0" + row[column]).encode()).digest()
                bucket = int.from_bytes(digest[:8], "little") % 256
                sign = 1 if digest[8] & 1 else -1
                features[index, 2 * len(columns) + bucket] += sign
        schema = {"dataset": dataset, "numeric_columns": columns, "numeric_bounds": bounds,
                  "hash_bins": 256, "categorical_fields": categories,
                  "dimensions_before_bias": features.shape[1], "numeric_count": len(columns)}
    else:
        groups = membership["row_groups"]
        row_ids = np.arange(len(rows), dtype=np.int64)
        outer = np.full(len(rows), -1, dtype=np.int8)
        for fold, partition in membership["partitions"].items():
            outer[partition["roles"]["test"]] = int(fold)
        if np.any(outer < 0):
            raise ValueError("The survey test folds do not cover all rows")
        columns = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]
        bounds = [[0, 100], [1, 5], [0, 30], [0, 30], [1, 13], [1, 6], [1, 8]]
        binary = [column for column in rows[0] if column not in columns + ["Diabetes_binary", "ID"]]
        if len(binary) != 14:
            raise ValueError("The survey must have fourteen binary predictors")
        features = np.array([
            [np.clip((float(row[column]) - low) / (high - low), 0, 1)
             for column, (low, high) in zip(columns, bounds)]
            + [np.clip(float(row[column]), 0, 1) for column in binary]
            for row in rows
        ], dtype=np.float32)
        labels = np.array([int(float(row["Diabetes_binary"])) for row in rows], np.int8)
        schema = {"dataset": dataset, "numeric_columns": columns, "numeric_bounds": bounds,
                  "binary_columns": binary, "dimensions_before_bias": features.shape[1],
                  "numeric_count": len(columns)}

    if len(rows) != specification["rows"]:
        raise ValueError("The cohort size differs")
    return features, labels, groups, outer, row_ids, schema

