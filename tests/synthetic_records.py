"""Synthetic DatasetRecords for the evaluation data path: reads no record.

records(dataset) builds, for each of the four datasets, records with the real column layout (Clinical 274 raw MLP inputs
with 9 numeric, Survey 21 with 7, Pima's 8 named predictors, Debrecen's 19), small record counts, record groups of one
to three records (Clinical and Survey patients; identical-feature groups on Pima/Debrecen are single records here), and
a consent-scenario B2 covariate per record that is constant within its group. Labels follow a logistic model of the
inputs. The fit entries accept this module through FEDSIFT_ENTRIES_TEST_RECORDS (= "synthetic_records:records") only because it lies in the package's
tests folder; every split built from it names the source 'test:records:synthetic_records:records'.

The evaluation partitions (partitions.evaluation_partitions), the consent draw (consent.draw), the consent intake and the preparation
then run their real code on these records.
"""


import hashlib
from functools import lru_cache


import numpy as np
from scipy.special import expit

from fedsift.data.common import DatasetRecords

HOOK = "synthetic_records:records"
PIMA_PREDICTORS = ("Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
                   "DiabetesPedigreeFunction", "Age")   # data.pima.PREDICTORS (names only)
SHAPES = {
    "clinical": dict(model="mlp", raw=274, numeric=9, groups=700, prevalence=0.3, seed=1),
    "survey": dict(model="mlp", raw=21, numeric=7, groups=800, prevalence=0.3, seed=2),
    "pima": dict(model="lr", predictors=PIMA_PREDICTORS, records=768, prevalence=0.349, seed=3),
    "debrecen": dict(model="lr", predictors=tuple(str(i) for i in range(19)), records=1151, prevalence=0.531, seed=4),
}


def _mlp(dataset, shape):
    rng = np.random.default_rng([20261121, shape["seed"]])
    sizes = rng.integers(1, 4, shape["groups"])
    n = int(sizes.sum())
    group_of = np.repeat(np.arange(shape["groups"]), sizes)
    raw = np.zeros((n, shape["raw"]), dtype=np.float64)
    k = shape["numeric"]
    raw[:, :k] = rng.uniform(0, 1, (n, k))
    if shape["raw"] == 274:   # Clinical layout: 9 numeric, 9 missing flags, 256 signed hash bins
        raw[:, k:2 * k] = rng.random((n, k)) < 0.05
        bins = rng.integers(0, 256, (n, 12))
        np.add.at(raw, (np.repeat(np.arange(n), 12), 2 * k + bins.ravel()), np.where(rng.random(n * 12) < 0.5, -1.0, 1.0))
    else:
        raw[:, k:] = rng.random((n, shape["raw"] - k)) < 0.3
    logit = 2.0 * (raw[:, 0] - 0.5) + 1.2 * raw[:, k] - 0.8 * np.sin(4 * raw[:, 1])
    bias = np.log(shape["prevalence"] / (1 - shape["prevalence"]))
    y = (rng.random(n) < expit(logit + bias)).astype(np.int8)
    group_cov = rng.integers(0, 6, shape["groups"]).astype(float)
    groups = [f"{dataset}-p{g}" for g in group_of]
    return DatasetRecords(dataset=dataset, x=raw.astype(np.float32), y=y, row_ids=np.arange(n, dtype=np.int64) * 3 + 7,
                          groups=groups, covariate=[float(group_cov[g]) for g in group_of],
                          schema={"dataset": dataset, "numeric_count": k, "b2_covariate": "synthetic"},
                          inputs_sha256={f"synthetic_{dataset}": hashlib.sha256(dataset.encode()).hexdigest()})


def _lr(dataset, shape):
    rng = np.random.default_rng([20261121, shape["seed"]])
    n, d = shape["records"], len(shape["predictors"])
    x = np.abs(rng.normal(2.0, 1.0, (n, d))) + 0.1
    beta = rng.normal(0, 0.8, d)
    bias = np.log(shape["prevalence"] / (1 - shape["prevalence"]))
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    y = (rng.random(n) < expit(z @ beta + bias)).astype(np.int8)
    cov_column = 5 if dataset == "pima" else 2
    return DatasetRecords(dataset=dataset, x=x, y=y, row_ids=np.arange(n, dtype=np.int64), groups=[f"r{i}" for i in range(n)],
                          covariate=[float(v) for v in x[:, cov_column]],
                          schema={"dataset": dataset, "predictors": list(shape["predictors"]), "b2_covariate": "synthetic"},
                          inputs_sha256={f"synthetic_{dataset}": hashlib.sha256(dataset.encode()).hexdigest()})


@lru_cache(maxsize=None)
def records(dataset):
    shape = SHAPES[dataset]
    return _mlp(dataset, shape) if shape["model"] == "mlp" else _lr(dataset, shape)
