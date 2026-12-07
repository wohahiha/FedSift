"""Clinical records: Diabetes 130-US Hospitals (UCI 296), readmission within 30 days (paper Section 5.1).

Inputs are UniformSift's raw zip and cohort file (one encounter per patient). The model inputs are UniformSift's
bounded encoding (``uniformsift.raw_inputs.encode_raw_inputs``, called unchanged): 9 numeric columns scaled to [0, 1]
by fixed bounds, their 9 missing-value indicators and 256 signed hash bins of the categorical fields, 274 columns
before the bias. Record groups are patients (``patient_nbr``; one record each). The covariate of consent scenario B2
is the raw ``number_inpatient`` count (inpatient visits).
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from uniformsift.raw_inputs import encode_raw_inputs

from .common import INPUT_SHA256, DatasetRecords, data_dir, require_sha256

DATASET = "clinical"
B2_COVARIATE = "number_inpatient"


def load(data=None):
    """The Clinical records from the data folder, after checking the input hashes."""
    data = data_dir(data)
    raw = data / "raw" / "uci296_diabetes130.zip"
    split = data / "splits" / "clinical_cohort.json.gz"
    hashes = {raw.name: require_sha256(raw, INPUT_SHA256[raw.name]),
              split.name: require_sha256(split, INPUT_SHA256[split.name])}
    features, labels, groups, _, row_ids, schema = encode_raw_inputs(data, DATASET)
    with zipfile.ZipFile(raw) as archive:
        reader = csv.reader(io.StringIO(archive.read("diabetic_data.csv").decode("utf-8-sig")))
        header = next(reader)
        column = header.index(B2_COVARIATE)
        values = [row[column] for row in reader]
    covariate = [float(values[int(r)]) for r in row_ids]
    return DatasetRecords(dataset=DATASET, x=features, y=np.asarray(labels, dtype=np.int8),
                          row_ids=np.asarray(row_ids, dtype=np.int64), groups=[str(g) for g in groups],
                          covariate=covariate,
                          schema=dict(schema, b2_covariate=B2_COVARIATE), inputs_sha256=hashes)
