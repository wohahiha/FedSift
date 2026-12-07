"""2025 BRFSS external test of the Survey models: table builder and model scoring (paper Section 5.1).

The coding maps each 2025 variable to the coding of the 2015 Survey file (UCI 891), following the 2025 codebook and
the construction of the 2015 file:

  label    DIABETE4: 1 and 4 -> 1; 2 and 3 -> 0; 7, 9 and blank excluded
  features each 2025 variable mapped to the UCI 891 coding in UCI 891 column order (``survey.FEATURES``);
           BMI = _BMI5 / 100 rounded to a whole number, MentHlth and PhysHlth 88 -> 0, Income 8-11 -> 8
  exclusion a respondent is kept when the label and all 21 features take a mapped value; every other value
           (refused, don't know, the variable's missing code, a SAS missing value) excludes the respondent, as the
           2015 construction kept complete cases
  weight   _LLCPWT, carried for the descriptive survey-weighted column; it excludes no respondent

``BMI_ROUNDING`` is round half to even; round half up is selectable. The tests run this module on synthetic XPT
files.

Scoring applies each delivered Survey model's own preparation and threshold: the 2025 table is encoded with
UniformSift's fixed Survey bounds (``survey.encode_columns``), prepared with the model's V_ctrl statistics
(``transform_features``), and scored with UniformSift's model and metric code. Nothing is refitted or recalibrated on
2025 data.
"""

from __future__ import annotations

import math

import numpy as np
from uniformsift.evaluation import binary_metrics
from uniformsift.models import LOGIT_BOUND, predict_probability, record_losses
from uniformsift.preprocessing import transform_features

from . import survey
from .xport import read_xport

LABEL_VARIABLE = "DIABETE4"
WEIGHT_VARIABLE = "_LLCPWT"
BMI_VARIABLE = "_BMI5"
BMI_ROUNDING = "half_even"
LABEL_MAP = {1: 1, 4: 1, 2: 0, 3: 0}


def _days():
    """Day counts 1-30 kept, 88 (none) mapped to 0."""
    out = {float(d): float(d) for d in range(1, 31)}
    out[88.0] = 0.0
    return out


def _codes(mapping):
    """A code mapping with float keys and values."""
    return {float(k): float(v) for k, v in mapping.items()}


# feature -> (2025 variable, mapping of accepted codes to the 2015 value); BMI is handled by ``bmi_values``.
CODING = {
    "HighBP": ("_RFHYPE6", _codes({2: 1, 1: 0})),
    "HighChol": ("TOLDHI3", _codes({1: 1, 2: 0})),
    "CholCheck": ("_CHOLCH3", _codes({1: 1, 2: 0, 3: 0})),
    "BMI": (BMI_VARIABLE, None),
    "Smoker": ("SMOKE100", _codes({1: 1, 2: 0})),
    "Stroke": ("CVDSTRK3", _codes({1: 1, 2: 0})),
    "HeartDiseaseorAttack": ("_MICHD", _codes({1: 1, 2: 0})),
    "PhysActivity": ("_TOTINDA", _codes({1: 1, 2: 0})),
    "Fruits": ("_FRTLT1A", _codes({1: 1, 2: 0})),
    "Veggies": ("_VEGLT1A", _codes({1: 1, 2: 0})),
    "HvyAlcoholConsump": ("_RFDRHV9", _codes({2: 1, 1: 0})),
    "AnyHealthcare": ("_HLTHPL2", _codes({1: 1, 2: 0})),
    "NoDocbcCost": ("MEDCOST1", _codes({1: 1, 2: 0})),
    "GenHlth": ("GENHLTH", _codes({k: k for k in range(1, 6)})),
    "MentHlth": ("MENTHLTH", _days()),
    "PhysHlth": ("PHYSHLTH", _days()),
    "DiffWalk": ("DIFFWALK", _codes({1: 1, 2: 0})),
    "Sex": ("_SEX", _codes({1: 1, 2: 0})),
    "Age": ("_AGEG5YR", _codes({k: k for k in range(1, 14)})),
    "Education": ("EDUCA", _codes({k: k for k in range(1, 7)})),
    "Income": ("INCOME3", _codes({**{k: k for k in range(1, 8)}, 8: 8, 9: 8, 10: 8, 11: 8})),
}
assert tuple(CODING) == survey.FEATURES
REQUIRED_VARIABLES = (LABEL_VARIABLE, *[v for v, _ in CODING.values()], WEIGHT_VARIABLE)


def bmi_values(raw, rounding=BMI_ROUNDING):
    """_BMI5 / 100 rounded to a whole number; NaN stays NaN (excluded)."""
    value = np.asarray(raw, dtype=np.float64) / 100.0
    if rounding == "half_even":
        return np.round(value)
    if rounding == "half_up":
        return np.floor(value + 0.5)
    raise ValueError("BMI rounding is 'half_even' or 'half_up'")


def _mapped(raw, mapping):
    """Mapped values of raw codes; every unmapped code becomes NaN (excluded)."""
    raw = np.asarray(raw, dtype=np.float64)
    out = np.full(raw.shape, np.nan)
    for code, value in mapping.items():
        out[raw == code] = value
    return out


def build_table(columns, bmi_rounding=BMI_ROUNDING):
    """Build the 21-feature table and label from 2025 columns (dict variable -> float64 array, NaN for SAS
    missing). Returns dict(features (n, 21) float64 in UCI 891 order, label int8, weight, kept (indices of
    kept respondents), counts)."""
    missing = [v for v in REQUIRED_VARIABLES if v not in columns]
    if missing:
        raise KeyError(f"BRFSS 2025 variables absent: {missing}")
    n = len(columns[LABEL_VARIABLE])
    label = _mapped(columns[LABEL_VARIABLE], _codes(LABEL_MAP))
    features = np.empty((n, len(survey.FEATURES)))
    for j, (feature, (variable, mapping)) in enumerate(CODING.items()):
        if mapping is None:
            features[:, j] = bmi_values(columns[variable], bmi_rounding)
        else:
            features[:, j] = _mapped(columns[variable], mapping)
    valid = ~np.isnan(features)
    keep = ~np.isnan(label) & valid.all(axis=1)
    counts = {"respondents": int(n), "kept": int(keep.sum()), "excluded": int(n - keep.sum()),
              "unmapped_label": int(np.isnan(label).sum()),
              "unmapped_by_feature": {f: int((~valid[:, j]).sum()) for j, f in enumerate(survey.FEATURES)},
              "bmi_rounding": bmi_rounding}
    weight = np.asarray(columns[WEIGHT_VARIABLE], dtype=np.float64)
    kept = np.flatnonzero(keep)
    counts["kept_prevalence"] = float(label[kept].mean()) if len(kept) else None
    counts["kept_weight_missing"] = int(np.isnan(weight[kept]).sum())
    return {"features": features[kept], "label": label[kept].astype(np.int8), "weight": weight[kept],
            "kept": kept, "counts": counts}


def read_columns(xpt_path):
    """The required 2025 variables of an XPT file as float64 columns."""
    data = read_xport(xpt_path, columns=REQUIRED_VARIABLES)
    return {name: data.numeric[name] for name in REQUIRED_VARIABLES}


def encode(table):
    """UniformSift's Survey bounded encoding of the rebuilt table (float32, 21 raw columns)."""
    return survey.encode_columns({f: table["features"][:, j] for j, f in enumerate(survey.FEATURES)})


# ----------------------------------------------------------------------------- scoring

def _logistic_fit(z, y, offset=None, slope=True, iterations=100):
    """Maximum-likelihood logistic regression of y on (1, z) (slope=True) or on 1 with offset z
    (slope=False), by Newton's method; returns (intercept, slope or None)."""
    offset = np.zeros_like(z) if offset is None else offset
    design = np.c_[np.ones_like(z), z] if slope else np.ones((len(z), 1))
    beta = np.zeros(design.shape[1])
    for _ in range(iterations):
        eta = design @ beta + offset
        p = np.exp(-np.logaddexp(0.0, -eta))
        gradient = design.T @ (y - p)
        hessian = (design * (p * (1 - p))[:, None]).T @ design
        step = np.linalg.solve(hessian, gradient)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    return float(beta[0]), (float(beta[1]) if slope else None)


def calibration(labels, probability):
    """Observed-to-expected ratio, calibration intercept (offset logit p, slope fixed at 1) and slope
    (logistic regression of y on logit p); logits are bounded as in ``record_losses``."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    logit = np.clip(np.log(p) - np.log1p(-p), -LOGIT_BOUND, LOGIT_BOUND)
    intercept, _ = _logistic_fit(np.zeros_like(logit), y, offset=logit, slope=False)
    _, slope_value = _logistic_fit(logit, y)
    return {"observed_to_expected": float(y.sum() / p.sum()), "calibration_intercept": intercept,
            "calibration_slope": slope_value}


def score_model(table, encoded, model):
    """Metrics of one delivered model on the rebuilt table. ``model`` holds ``model`` (e.g. mlp16_tanh),
    ``parameters`` (float64 array), ``preprocessing`` (numeric_count, mean, sd) and ``threshold``."""
    prep = model["preprocessing"]
    features = transform_features(encoded, int(prep["numeric_count"]), np.array([float(v) for v in prep["mean"]]),
                                  np.array([float(v) for v in prep["sd"]]))
    parameters = np.asarray(model["parameters"], dtype=np.float64)
    labels = table["label"].astype(np.float64)
    probability = predict_probability(parameters, features, model["model"])
    losses = record_losses(parameters, features, labels, model["model"])
    prediction = probability >= float(model["threshold"])
    metrics = binary_metrics(table["label"], probability, losses, prediction)
    metrics.update(calibration(table["label"], probability))
    weight = table["weight"]
    ok = np.isfinite(weight)
    metrics["weighted_log_loss"] = (float(np.sum(weight[ok] * losses[ok]) / np.sum(weight[ok]))
                                    if ok.any() else math.nan)
    metrics["respondents_scored"] = int(len(labels))
    return metrics, probability
