"""Two-phase noise schedule, structural gradient certificate and the threshold tie rules.

Inputs. Synthetic arrays only.

What the tests check:
  * two-phase schedule: for the Survey configuration with the noise schedule on, at epsilon 8 the formal schedule
    has 50 sigmas, factor 1.35 in rounds 1-20 and 0.85 in rounds 21-50 (sigma_t = base * factor_t exactly), its
    exact spend is at most the formal budget, the formal spend equals rho(8) - rho(4)/2 to 12 decimal places, and
    the first and last sigmas equal the recorded 7.289329163476919 and 4.58957762144843 to 12 decimal places; the
    float schedule (schedule.zcdp_two_phase_sigmas) gives the same recorded values; a search fit has one constant
    sigma.
  * structural certificate: for parameter scales 0.01, 0.3 and 3.0 on Survey's 22 inputs (500 records) and
    Clinical's 275 inputs (200 records), inputs scaled to norm sqrt(24) plus a bias 1 (so |x| <= 5), every
    record's normalized gradient has squared norm <= 1 + 1e-10 (normalized_gradient_sum raises otherwise; the
    norms are also recomputed here), and a crafted record with |x| = 50 under large output and small hidden
    weights is refused.
  * threshold tie rules (threshold.py):
      - specificity is the first key: a feasible threshold with higher precision but lower
        specificity loses (observed_scores);
      - ties in specificity go to the higher precision, even when that threshold is smaller
        (observed_scores and grid17);
      - ties in specificity and precision go to the larger threshold (grid17, and observed_scores
        where two feasible scores both have no false positive);
      - when recall 0.85 is unreachable, the highest recall wins, then specificity, precision and the
        larger threshold (grid17; observed_scores with its feasibility test forced false, since the
        smallest observed score always reaches recall 1);
      - grid17 equals an exhaustive Fraction search with the same order over the 17 grid points in 400
        random cases with heavy ties at the grid points.
"""

import math
import unittest
from fractions import Fraction

import numpy as np

from fedsift import config as C, schedule as SCH, threshold as TH
from fedsift import clients_mlp as MLP
from fedsift.accounting import zcdp as Z
from uniformsift import models
from uniformsift.privacy import rho_for_epsilon


def bounded_records(rng, n, features):
    """Records as preprocessing delivers them: n x (features - 1) inputs with row norm <= sqrt(24), then bias 1."""
    x = rng.normal(0, 1, (n, features - 1))
    x *= np.minimum(1, math.sqrt(24) / np.linalg.norm(x, axis=1))[:, None]
    return np.c_[x, np.ones(n)], rng.integers(0, 2, n).astype(float)


def record_norms_squared(parameters, x, y, shape):
    """Per-record squared norm of the normalized gradient, recomputed from the model's formulas."""
    hidden, output, bias = models.unpack_parameters(parameters, MLP.MODEL, x.shape[1])
    activation = np.tanh(x @ hidden.T)
    error = models.sigmoid(activation @ output + bias) - y
    head = error[:, None] * np.column_stack([activation, np.ones(len(x))]) / shape["head_scale"]
    if shape["hidden_scale"] == 0:
        return np.sum(head * head, axis=1)
    back = (1 - activation * activation) * (output / shape["hidden_scale"]) * error[:, None]
    return np.sum(back * back, axis=1) * np.sum(x * x, axis=1) + np.sum(head * head, axis=1)


def brute_threshold_rule(y, p, grid):
    """The threshold rule over the given candidate thresholds in exact fractions (predict p >= t)."""
    P = int(y.sum())
    N = len(y) - P
    rows = []
    for t in grid:
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        rows.append((float(t), Fraction(tp, P), Fraction(N - fp, N), Fraction(tp, tp + fp) if tp + fp else Fraction(0)))
    feasible = [r for r in rows if r[1] >= Fraction(17, 20)]
    if feasible:
        return max(feasible, key=lambda r: (r[2], r[3], r[0]))[0], True
    return max(rows, key=lambda r: (r[1], r[2], r[3], r[0]))[0], False


class TwoPhaseSchedule(unittest.TestCase):
    REFERENCE_FIRST = 7.289329163476919     # recorded first sigma
    REFERENCE_LAST = 4.58957762144843       # recorded last sigma

    def survey_u(self, epsilon=8.0):
        cfg = C.dataset_config("survey")
        cfg["accounting"]["epsilon"] = float(epsilon)
        cfg["noise_schedule"]["on"] = True
        return cfg

    def test_formal_two_phase_spends_formal_budget(self):
        plan = Z.fit_plan(self.survey_u())
        b = plan["budget"]
        sigmas, base = plan["sigmas"], b["formal_base_sigma"]
        self.assertEqual(len(sigmas), 50)
        self.assertEqual(b["formal_factors"], [1.35] * 20 + [0.85] * 30)
        self.assertEqual(sigmas, [base * c for c in b["formal_factors"]])
        spend = Z.exact_spend(sigmas)
        self.assertEqual(spend, plan["spend"])
        self.assertLessEqual(spend, b["formal_budget"])
        self.assertAlmostEqual(float(spend), rho_for_epsilon(8) - rho_for_epsilon(4) / 2, places=12)
        self.assertAlmostEqual(sigmas[0], self.REFERENCE_FIRST, places=12)
        self.assertAlmostEqual(sigmas[-1], self.REFERENCE_LAST, places=12)

    def test_float_two_phase_schedule_pinned_values(self):
        budget = rho_for_epsilon(8) - 0.5 * rho_for_epsilon(4)
        sigmas = SCH.zcdp_two_phase_sigmas(50, budget, 0.4, 1.35, 0.85)
        self.assertEqual(len(sigmas), 50)
        self.assertLessEqual(SCH.rho_spent(sigmas), budget + 1e-12)
        self.assertAlmostEqual(sigmas[0], self.REFERENCE_FIRST, places=12)
        self.assertAlmostEqual(sigmas[-1], self.REFERENCE_LAST, places=12)

    def test_search_keeps_constant_sigma(self):
        for dataset in ("clinical", "survey"):
            cfg = C.arm_config(dataset, "fedsift")
            cfg["accounting"]["epsilon"] = 4.0
            plan = Z.fit_plan(C.for_stage(cfg, "search"))
            self.assertEqual(len(set(plan["sigmas"])), 1, dataset)
            self.assertEqual(len(plan["sigmas"]), cfg["configuration_search"]["search_rounds"])


class StructuralCertificate(unittest.TestCase):
    SHAPES = ((22, 500), (275, 200))      # Survey 21 inputs + bias, Clinical 274 + bias

    def test_certificate_bounds_every_record(self):
        rng = np.random.default_rng(7)
        checked = 0
        largest = 0.0
        for features, n in self.SHAPES:
            for scale in (0.01, 0.3, 3.0):
                parameters = rng.normal(0, scale, 16 * features + 17)
                x, y = bounded_records(rng, n, features)
                self.assertLessEqual(float(np.max(np.linalg.norm(x, axis=1))), 5 + 1e-12)
                shape = MLP.isotropic_geometry(parameters, features)
                MLP.normalized_gradient_sum(parameters, x, y, shape)   # raises if a record exceeds 1
                norms = record_norms_squared(parameters, x, y, shape)
                self.assertLessEqual(float(norms.max()), 1 + 1e-10, (features, scale))
                largest = max(largest, float(norms.max()))
                checked += n

    def test_crafted_violation_refused(self):
        features = 22
        hidden = np.full((16, features), 1e-4)
        output = np.full(16, 3.0)
        parameters = np.r_[hidden.ravel(), output, 0.0]
        self.assertEqual(len(parameters), 16 * features + 17)
        shape = MLP.isotropic_geometry(parameters, features)
        x = np.zeros((1, features))
        x[0, 0] = 50.0
        x[0, -1] = 1.0
        y = np.array([0.0])
        self.assertGreater(float(record_norms_squared(parameters, x, y, shape)[0]), 1 + 1e-10)
        with self.assertRaises(ValueError):
            MLP.normalized_gradient_sum(parameters, x, y, shape)


class ThresholdTieRules(unittest.TestCase):
    def test_specificity_before_precision(self):
        # 0.9: tp 17, fp 6 (spec 14/20, precision 17/23); 0.5: tp 20, fp 7 (spec 13/20, precision 20/27 higher)
        y = np.r_[np.ones(17), np.ones(3), np.zeros(6), np.zeros(1), np.zeros(13)].astype(int)
        p = np.r_[np.full(17, 0.9), np.full(3, 0.5), np.full(6, 0.95), np.full(1, 0.5), np.full(13, 0.1)]
        got = TH.observed_score_threshold(y, p)
        self.assertEqual(got["threshold"], 0.9)
        self.assertEqual(got["threshold"], brute_threshold_rule(y, p, sorted(set(p.tolist())))[0])

    def test_precision_before_larger_threshold(self):
        # 0.9: tp 17, fp 1; 0.5: tp 20, fp 1 -> same specificity, precision 20/21 > 17/18: the smaller 0.5 wins
        y = np.r_[np.ones(17), np.ones(3), np.zeros(1), np.zeros(9)].astype(int)
        p = np.r_[np.full(17, 0.9), np.full(3, 0.5), np.full(1, 0.95), np.full(9, 0.05)]
        self.assertEqual(TH.observed_score_threshold(y, p)["threshold"], 0.5)
        got = TH.grid17_threshold(y, p)
        # grid points 0.10-0.50 tie with tp 20, fp 1; 0.55-0.90 have tp 17, fp 1: precision, then larger -> 0.50
        self.assertEqual(got["threshold"], 0.5)
        self.assertEqual(got["threshold"], brute_threshold_rule(y, p, TH.THRESHOLDS_17)[0])

    def test_larger_threshold_last(self):
        y = np.r_[np.ones(10), np.zeros(10)].astype(int)
        p = np.r_[np.full(10, 0.92), np.full(10, 0.05)]
        got = TH.grid17_threshold(y, p)      # every grid point: recall 1, specificity 1, precision 1
        self.assertTrue(got["feasible"])
        self.assertEqual(got["threshold"], 0.9)
        # observed scores: 0.9 (recall 18/20) and 0.8 (recall 1) both have specificity 1 and precision 1
        y2 = np.r_[np.ones(18), np.ones(2), np.zeros(10)].astype(int)
        p2 = np.r_[np.full(18, 0.9), np.full(2, 0.8), np.full(10, 0.1)]
        got2 = TH.observed_score_threshold(y2, p2)
        self.assertEqual(got2["threshold"], 0.9)
        self.assertEqual(got2["threshold"], brute_threshold_rule(y2, p2, sorted(set(p2.tolist())))[0])

    def test_highest_recall_when_unreachable(self):
        # positives: 3 at 0.95, 2 at 0.3, 5 at 0.02; negatives: 5 at 0.5, 5 at 0.01.
        # grid 0.10-0.30: recall 1/2, spec 1/2; 0.35-0.50: recall 3/10, spec 1/2; 0.55-0.90: recall 3/10, spec 1.
        y = np.r_[np.ones(3), np.ones(2), np.ones(5), np.zeros(5), np.zeros(5)].astype(int)
        p = np.r_[np.full(3, 0.95), np.full(2, 0.3), np.full(5, 0.02), np.full(5, 0.5), np.full(5, 0.01)]
        got = TH.grid17_threshold(y, p)
        self.assertFalse(got["feasible"])
        self.assertEqual(got["threshold"], 0.3)
        self.assertEqual((got["threshold"], False), brute_threshold_rule(y, p, TH.THRESHOLDS_17))
        # observed scores always reach recall 1 at the smallest score ...
        self.assertTrue(TH.observed_score_threshold(y, p)["feasible"])
        # ... so the fallback branch is exercised with feasibility forced false
        previous = TH._feasible
        try:
            TH._feasible = lambda tp, positives: False
            forced = TH.observed_score_threshold(y, p)
        finally:
            TH._feasible = previous
        self.assertFalse(forced["feasible"])
        # recall 1 at 0.02 (specificity 1/2) and 0.01 (specificity 0): the higher specificity wins
        self.assertEqual(forced["threshold"], 0.02)
        y2 = np.r_[np.ones(4), np.zeros(4)].astype(int)
        p2 = np.r_[0.9, 0.8, 0.8, 0.7, 0.6, 0.3, 0.3, 0.2]
        try:
            TH._feasible = lambda tp, positives: False
            forced2 = TH.observed_score_threshold(y2, p2)
        finally:
            TH._feasible = previous
        # recall 1 from 0.7 down; among 0.7, 0.6, 0.3, 0.2 specificity is highest at 0.7
        self.assertEqual(forced2["threshold"], 0.7)

    def test_grid17_exhaustive(self):
        rng = np.random.default_rng(20261111)
        infeasible = 0
        for trial in range(400):
            n = int(rng.integers(8, 200))
            y = (rng.random(n) < rng.uniform(0.05, 0.7)).astype(int)
            y[0], y[1] = 0, 1
            p = np.clip(rng.normal(0.35, 0.25, n) + 0.25 * y, 0, 1)
            if trial % 2 == 0:
                p = np.round(p * 20) / 20      # many scores exactly at grid points
            got = TH.grid17_threshold(y, p)
            want, feasible = brute_threshold_rule(y, p, TH.THRESHOLDS_17)
            self.assertEqual(got["threshold"], want, trial)
            self.assertEqual(got["feasible"], feasible, trial)
            infeasible += not feasible
        self.assertGreater(infeasible, 0)

