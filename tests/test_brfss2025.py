"""test_brfss2025: the BRFSS 2025 table builder and scorer on a synthetic XPT file.

The synthetic XPT is written by ``data.xport`` from the variable list and codes of the 2025 codebook, transcribed
below independently of the module; no BRFSS 2025 download is opened. The 2015 Survey file (UCI 891) is read by the
real_data test alone, to check that the scorer's encoder equals UniformSift's encoding.

Pass conditions:
  table    the builder returns the 21 features in UCI 891 order and the label, equal to an independent
           row-by-row application of the coding map below, with every respondent that has a refused,
           don't-know, missing-code or SAS-missing value in the label or a feature excluded, and the
           exclusion counts equal; BMI = _BMI5 / 100 rounded to a whole number (half to even by
           default; half up differs exactly on the .5 ties); _LLCPWT carried and excluding no one
  encoder  survey.encode_columns equals uniformsift encode_raw_inputs bit for bit on all 253,680
           UCI 891 records
"""

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest
from uniformsift.raw_inputs import encode_raw_inputs

from fedsift.data import brfss2025, common, survey, xport

# Transcribed from the 2025 codebook: 2025 variable, accepted codes -> 2015 value, and codes that exclude a
# respondent.
YES_NO = ({1: 1, 2: 0}, [7, 9])
SPEC = {
    "Diabetes_binary": ("DIABETE4", {1: 1, 4: 1, 2: 0, 3: 0}, [7, 9]),
    "HighBP": ("_RFHYPE6", {2: 1, 1: 0}, [9]),
    "HighChol": ("TOLDHI3", {1: 1, 2: 0}, [7, 9]),
    "CholCheck": ("_CHOLCH3", {1: 1, 2: 0, 3: 0}, [9]),
    "Smoker": ("SMOKE100",) + YES_NO,
    "Stroke": ("CVDSTRK3",) + YES_NO,
    "HeartDiseaseorAttack": ("_MICHD", {1: 1, 2: 0}, []),
    "PhysActivity": ("_TOTINDA", {1: 1, 2: 0}, [9]),
    "Fruits": ("_FRTLT1A", {1: 1, 2: 0}, [9]),
    "Veggies": ("_VEGLT1A", {1: 1, 2: 0}, [9]),
    "HvyAlcoholConsump": ("_RFDRHV9", {2: 1, 1: 0}, [9]),
    "AnyHealthcare": ("_HLTHPL2", {1: 1, 2: 0}, [9]),
    "NoDocbcCost": ("MEDCOST1",) + YES_NO,
    "GenHlth": ("GENHLTH", {k: k for k in range(1, 6)}, [7, 9]),
    "MentHlth": ("MENTHLTH", {**{k: k for k in range(1, 31)}, 88: 0}, [77, 99]),
    "PhysHlth": ("PHYSHLTH", {**{k: k for k in range(1, 31)}, 88: 0}, [77, 99]),
    "DiffWalk": ("DIFFWALK",) + YES_NO,
    "Sex": ("_SEX", {1: 1, 2: 0}, [7, 9]),
    "Age": ("_AGEG5YR", {k: k for k in range(1, 14)}, [14]),
    "Education": ("EDUCA", {k: k for k in range(1, 7)}, [9]),
    "Income": ("INCOME3", {**{k: k for k in range(1, 8)}, 8: 8, 9: 8, 10: 8, 11: 8}, [77, 99]),
}
N = 4000


def make_columns(rng):
    cols, missing = {}, {}
    for _feature, (variable, mapping, exclude) in SPEC.items():
        accepted = list(mapping)
        values, codes = [], []
        for _ in range(N):
            r = rng.random()
            if r < 0.025 and exclude:
                values.append(float(rng.choice(exclude)))
                codes.append("")
            elif r < 0.035:
                values.append(math.nan)
                codes.append(str(rng.choice([".", "A", "_"])))
            else:
                values.append(float(rng.choice(accepted)))
                codes.append("")
        cols[variable], missing[variable] = values, codes
    bmi = rng.integers(1200, 6000, N).astype(float)
    bmi[::37] = (np.round(bmi[::37] / 100) * 100 + 50)       # exact .50 ties
    bmi_codes = [""] * N
    for i in range(5, N, 211):
        bmi[i], bmi_codes[i] = math.nan, "."
    cols["_BMI5"], missing["_BMI5"] = bmi.tolist(), bmi_codes
    weight = rng.uniform(10, 5000, N)
    w_codes = [""] * N
    for i in range(11, N, 503):
        weight[i], w_codes[i] = math.nan, "."
    cols["_LLCPWT"], missing["_LLCPWT"] = weight.tolist(), w_codes
    return cols, missing


def expected_table(cols, rounding):
    rows, labels, weights, excluded = [], [], [], 0
    for i in range(N):
        row, ok = {}, True
        for feature, (variable, mapping, _exclude) in SPEC.items():
            v = cols[variable][i]
            if math.isnan(v) or int(v) not in mapping or v != int(v):
                ok = False
                continue
            row[feature] = float(mapping[int(v)])
        b = cols["_BMI5"][i]
        if math.isnan(b):
            ok = False
        else:
            q = b / 100.0
            row["BMI"] = float(round(q)) if rounding == "half_even" else float(math.floor(q + 0.5))
        if not ok:
            excluded += 1
            continue
        labels.append(row.pop("Diabetes_binary"))
        rows.append([row[f] for f in survey.FEATURES])
        weights.append(cols["_LLCPWT"][i])
    return np.array(rows), np.array(labels), np.array(weights), excluded


def write_dummy(path, rng):
    cols, missing = make_columns(rng)
    columns = [xport.Column("_STATE", [float(rng.integers(1, 57)) for _ in range(N)]),
               xport.Column("SEQNO", [f"2025{i:06d}" for i in range(N)], kind="char", length=10)]
    for name in brfss2025.REQUIRED_VARIABLES:
        columns.append(xport.Column(name, cols[name], missing=missing[name]))
    xport.write_xport(path, columns, member="LLCP2025", label="synthetic BRFSS-shaped test member")
    return cols


def own_probability(params, x, prep):
    numeric = prep["numeric_count"]
    f = x.astype(np.float64).copy()
    f[:, :numeric] = np.clip((f[:, :numeric] - np.array(prep["mean"])) / np.array(prep["sd"]), -5, 5)
    norms = np.linalg.norm(f, axis=1)
    f = f * np.minimum(1.0, math.sqrt(24) / np.maximum(norms, 1e-300))[:, None]
    f = np.c_[f, np.ones(len(f))]
    d = f.shape[1]
    w = params[:16 * d].reshape(16, d)
    v = params[16 * d:16 * d + 16]
    b = params[-1]
    z = np.tanh(f @ w.T) @ v + b
    return z


class BrfssDummy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.xpt = self.dir / "LLCP2025_dummy.xpt"
        self.cols = write_dummy(self.xpt, np.random.default_rng(2025))

    def tearDown(self):
        self.tmp.cleanup()

    def test_table(self):
        columns = brfss2025.read_columns(self.xpt)
        for rounding in ("half_even", "half_up"):
            table = brfss2025.build_table(columns, bmi_rounding=rounding)
            x, y, w, excluded = expected_table(self.cols, rounding)
            self.assertEqual(table["features"].shape[1], 21)
            np.testing.assert_array_equal(table["features"], x)
            np.testing.assert_array_equal(table["label"], y)
            np.testing.assert_array_equal(table["weight"], w)
            self.assertEqual(table["counts"]["excluded"], excluded)
            self.assertEqual(table["counts"]["kept"] + excluded, N)
            self.assertGreater(excluded, 0)
            self.assertGreater(table["counts"]["kept_weight_missing"], 0)
        even = brfss2025.build_table(columns, "half_even")
        up = brfss2025.build_table(columns, "half_up")
        np.testing.assert_array_equal(even["kept"], up["kept"])
        j = survey.FEATURES.index("BMI")
        diff = even["features"][:, j] != up["features"][:, j]
        raw = np.asarray(self.cols["_BMI5"])[even["kept"]] / 100
        self.assertTrue(np.all(raw[diff] % 1 == 0.5))
        self.assertGreater(int(diff.sum()), 0)

    @pytest.mark.real_data
    def test_encoder_equals_uniformsift(self):
        features, *_ = encode_raw_inputs(common.data_dir(), "survey")
        raw = survey.read_raw_columns()
        mine = survey.encode_columns({c: raw[c] for c in survey.FEATURES})
        self.assertEqual(mine.dtype, features.dtype)
        self.assertEqual(hashlib.sha256(mine.tobytes()).hexdigest(), hashlib.sha256(features.tobytes()).hexdigest())

