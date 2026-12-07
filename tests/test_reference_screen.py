"""test_reference_screen: the consented reference layer, the loss-difference screen and the threshold selection.

Inputs. The consent-intake tests (marked real_data) read the four consent tables built from the datasets' consent
draws (row ids, group ids, labels and statuses only; no feature), with synthetic folds and client assignments built
from the group and row ids. Every other test uses synthetic arrays; temporary files go to the system's temporary
folder.

Pass conditions:
  * consent intake: for B0, B1+, B1-, B2 and B3 on every dataset, V_ctrl, V_sel and the private sets partition the
    training part, statuses equal the consent table, every private client set passes assert_private and no consented
    row reaches private_client_arrays, the B3 client has no consented record, the class-wise consented share of the
    training part lies within 0.2 +- 0.03 on Clinical and Survey and 0.2 +- 0.06 on Pima and Debrecen under B0, and
    a training part that splits a group and a table file whose CSV differs from constants.CONSENT_TABLE_SHA256 are
    refused;
  * preparation: the MLP preparation fitted on V_ctrl equals its closed form and every prepared row has norm <= 5;
  * public initialization: the MLP objective gradient matches central differences (rel. 1e-6), the MLP fit lowers the
    objective and falls back on a failed fit;
  * curvature: the MLP Gauss-Newton matrix (paper Eq. (12), Gauss-Newton form) equals J^T diag(s) J / n with J from
    central differences of the logits (rel. 1e-6), its diag mode equals the diagonal of the full matrix, and the
    metric has mean 1 (eigen spectrum, diag vector) and condition <= the bound;
  * screen receipts: every query round of a screened fit writes per-candidate gains, SEs, lower margins, pass flags,
    the accepted set and the chosen alpha, queries fall on rounds h, 2h, ..., and the kernel's accepted_below_one
    equals the receipts with alpha < 1;
  * calibration: repeatable from its key, shares noise across server rates, chooses the grid rate with the lowest
    mean V_sel score (ties to the smaller rate), each run's final iterate equals an independent run's, and the
    resolved configuration validates with resolved=True;
  * threshold: the observed-score rule equals an exhaustive Fraction search with the recall-target order (recall at
    least 0.85, then specificity, precision and the larger threshold; ties included), grid101 equals UniformSift's
    select_histogram_threshold, and grid17 falls back to the highest recall when 0.85 is unreachable.
"""

import copy
import gzip
import hashlib
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from fedsift import config as C, kernel as K, public_reference as R, screen as SC, server as S
from fedsift import threshold as TH
from fedsift.schedule import scaled_sigmas
from uniformsift import models as uniformsift_models
from uniformsift.artifacts import array_sha256



def h8(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def mlp_raw(rng, n, raw_columns=21, numeric=7):
    """UniformSift-style raw encoding: numeric columns in [0, 1], the rest binary."""
    x = np.c_[rng.uniform(0, 1, (n, numeric)), (rng.random((n, raw_columns - numeric)) < 0.3).astype(float)]
    logit = 2.5 * (x[:, 0] - 0.5) + 1.5 * x[:, 7] - 1.0 * x[:, 8] + 0.8 * np.sin(4 * x[:, 1]) - 1.2
    y = (rng.random(n) < expit(logit)).astype(np.int64)
    y[0], y[1] = 0, 1
    return x, y


def mlp_reference(seed=3, n_ctrl=400, n_sel=400):
    rng = np.random.default_rng(seed)
    raw_c, y_c = mlp_raw(rng, n_ctrl)
    raw_s, y_s = mlp_raw(rng, n_sel)
    prep = R.fit_mlp_preprocessing(raw_c, y_c, 7)
    return R.ReferenceArrays("mlp", R.transform_mlp(raw_c, prep), y_c, R.transform_mlp(raw_s, prep), y_s,
                             np.arange(n_ctrl), np.arange(n_ctrl, n_ctrl + n_sel), prep)


def fedsift_with(dataset, values):
    """FedSift's configuration on a dataset with the given values."""
    config = C.dataset_config(dataset)
    for path, value in values.items():
        C.set_value(config, path, copy.deepcopy(value))
    return config


def survey_fedsift(**over):
    values = {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 1.0, "public_initialization.public_l2": 0.01, "curvature_transformation.zeta": 0.5,
              "loss_difference_screening.query_every_rounds": 5}
    values.update(over)
    return fedsift_with("survey", values)


def lr_reference(seed=5, n=61, d=8):
    rng = np.random.default_rng(seed)
    beta = np.r_[rng.normal(0, 0.8, d), -0.6]

    def role(m):
        x = np.c_[rng.normal(0, 1, (m, d)), np.ones(m)]
        y = (rng.random(m) < expit(x @ beta)).astype(np.int64)
        y[0], y[1] = 0, 1
        return x, y
    xc, yc = role(n)
    xs, ys = role(n)
    return R.ReferenceArrays("lr", xc, yc, xs, ys, np.arange(n), np.arange(n, 2 * n))


def pima_fedsift(**over):
    values = {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.8, "public_initialization.public_l2": 0.01, "curvature_transformation.zeta": 0.1,
              "server_moments.server_learning_rate": 0.3}
    values.update(over)
    return fedsift_with("pima", values)


SIGMAS = scaled_sigmas(1.0, 50, 0.4, 1.35, 0.85, rule="round")


OMEGA = (0.0, 0.25, 0.5, 0.75, 1.0)   # the screen's step candidates

class Recorder:
    """Wraps a screen hook and keeps every candidate list it sees."""

    def __init__(self, hook):
        self.hook, self.seen = hook, []

    def __call__(self, t, raw, candidates):
        self.seen.append((t, raw.copy(), [dict(c) for c in candidates]))
        return self.hook(t, raw, candidates)


# ---------------------------------------------------------------------------
# consent intake on the four datasets' consent tables
# ---------------------------------------------------------------------------

@pytest.mark.real_data
class ConsentIntake(unittest.TestCase):
    tables = {}

    @classmethod
    def table(cls, dataset):
        if dataset not in cls.tables:
            from fedsift.constants import CONSENT_TABLE_SHA256
            from fedsift.data import clinical, consent, debrecen, pima, survey
            records = {"clinical": clinical, "survey": survey, "pima": pima, "debrecen": debrecen}[dataset].load()
            cls.tables[dataset] = R.consent_table_from_draw(records, consent.draw(records))
            assert cls.tables[dataset].sha256 == CONSENT_TABLE_SHA256[dataset]
            cls.records = getattr(cls, "records", {})
            cls.records[dataset] = records
        return cls.tables[dataset]

    def partition(self, table, fold=0):
        test = np.asarray([h8("fold|" + g) % 5 == fold for g in table.group_ids])
        rows = table.row_ids[~test]
        clients = np.asarray([h8(f"client|{fold}|{r}") % 5 for r in rows.tolist()])
        return rows, clients

    def check_dataset(self, dataset, tolerance):
        table = self.table(dataset)
        rows, clients = self.partition(table)
        position = table.index_of(rows)
        labels = table.labels[position].astype(int)
        for scenario in ("B0", "B1+", "B1-", "B2", "B3"):
            b3 = 2 if scenario == "B3" else None
            intake = R.consent_intake(table, scenario, rows, clients, b3_client=b3)
            union = np.concatenate([intake.v_ctrl, intake.v_sel] + list(intake.private_by_client))
            self.assertEqual(len(union), len(rows))
            self.assertTrue(np.array_equal(np.sort(union), np.sort(rows)))
            status = table.status[R.SCENARIO_COLUMN[scenario]][position].copy()
            if b3 is not None:
                status[clients == b3] = "private"
                self.assertEqual(len(intake.consented_by_client[b3]), 0)
            self.assertTrue(np.array_equal(intake.v_ctrl, np.sort(rows[status == "ctrl"])))
            self.assertTrue(np.array_equal(intake.v_sel, np.sort(rows[status == "sel"])))
            for k in range(5):
                self.assertTrue(np.array_equal(intake.private_by_client[k],
                                               np.sort(rows[(status == "private") & (clients == k)])))
                intake.assert_private(intake.private_by_client[k])
            if scenario == "B0":
                consented = status != "private"
                for label in (0, 1):
                    share = consented[labels == label].mean()
                    self.assertLess(abs(share - 0.2), tolerance, f"{dataset} class {label} share {share}")
                # no consented row reaches a client array
                store = R.RowStore(rows, rows.astype(float)[:, None], labels)
                for k in range(5):
                    _, _, got = R.private_client_arrays(intake, store, k)
                    self.assertEqual(len(np.intersect1d(got, intake.v_ref)), 0)
                with self.assertRaises(R.ReferenceLayerError):
                    intake.assert_private(np.r_[intake.private_by_client[0], intake.v_ctrl[:1]])
        return table, rows, clients

    def test_clinical(self):
        self.check_dataset("clinical", 0.03)

    def test_survey(self):
        table, rows, clients = self.check_dataset("survey", 0.03)
        # a development part that cuts a multi-record group is refused
        sizes = {}
        for g in table.group_ids:
            sizes[g] = sizes.get(g, 0) + 1
        position = table.index_of(rows)
        cut = next(i for i, p in enumerate(position) if sizes[table.group_ids[p]] > 1)
        with self.assertRaises(R.ReferenceLayerError):
            R.consent_intake(table, "B0", np.delete(rows, cut), np.delete(clients, cut))

    def test_pima(self):
        self.check_dataset("pima", 0.06)

    def test_debrecen(self):
        self.check_dataset("debrecen", 0.06)

    def test_tampered_file_refused(self):
        with tempfile.TemporaryDirectory(prefix="fedsift_consent_") as tmp:
            from fedsift.data import consent
            self.table("pima")
            records = self.records["pima"]
            plain = consent.table_csv(records, consent.draw(records))
            source = Path(tmp) / "consent_pima.csv"
            source.write_bytes(plain)
            self.assertEqual(R.load_consent("pima", source).sha256, self.table("pima").sha256)
            text = plain.decode("utf-8").replace(",private,", ",ctrl,", 1)
            target = Path(tmp) / "consent_pima.csv.gz"
            target.write_bytes(gzip.compress(text.encode("utf-8")))
            with self.assertRaises(R.ReferenceLayerError):
                R.load_consent("pima", target)
            self.assertIsNotNone(R.load_consent("pima", target, verify=False))

    def test_b3_needs_client(self):
        table = self.table("pima")
        rows, clients = self.partition(table)
        with self.assertRaises(R.ReferenceLayerError):
            R.consent_intake(table, "B3", rows, clients)
        with self.assertRaises(R.ReferenceLayerError):
            R.consent_intake(table, "B0", rows, clients, b3_client=1)


# ---------------------------------------------------------------------------
# Preparation, public initialization and curvature
# ---------------------------------------------------------------------------

class _Rows:
    def __init__(self, names, features):
        self.feature_names, self.features = tuple(names), features


class MLPReference(unittest.TestCase):
    def test_preparation(self):
        rng = np.random.default_rng(2)
        raw, y = mlp_raw(rng, 300)
        prep = R.fit_mlp_preprocessing(raw, y, 7)
        x = raw[:, :7]
        mean = np.clip(x.sum(0) / 300, 0, 1)
        sd = np.sqrt(np.maximum(np.clip((x * x).sum(0) / 300, 0, 1) - mean * mean, 0.01))
        self.assertEqual(prep["mean"], mean.tolist())
        self.assertEqual(prep["sd"], sd.tolist())
        self.assertEqual(prep["prior"], float(np.clip(y.mean(), 0.005, 0.995)))
        extreme = raw.copy()
        extreme[:, 7:] = 1.0
        prepared = R.transform_mlp(extreme, prep)
        self.assertEqual(prepared.shape, (300, 22))
        self.assertLessEqual(float(np.max(np.linalg.norm(prepared, axis=1))), 5 + 1e-12)
        with self.assertRaises(R.ReferenceLayerError):
            R.fit_mlp_preprocessing(raw * 2, y, 7)

    def test_objective_gradient(self):
        arrays = mlp_reference(4, 120, 10)
        rng = np.random.default_rng(5)
        w = rng.normal(0, 0.3, 369)
        f, g = R.mlp_objective(w, arrays.x_ctrl, arrays.y_ctrl, 0.01)
        for i in rng.choice(369, 25, replace=False).tolist() + [368, 352]:
            e = np.zeros(369)
            e[i] = 1e-6
            numeric = (R.mlp_objective(w + e, arrays.x_ctrl, arrays.y_ctrl, 0.01)[0]
                       - R.mlp_objective(w - e, arrays.x_ctrl, arrays.y_ctrl, 0.01)[0]) / 2e-6
            self.assertAlmostEqual(g[i], numeric, delta=1e-6 * max(1.0, abs(numeric)))

    def test_public_init_mlp(self):
        arrays = mlp_reference(6, 300, 10)
        config = survey_fedsift()
        for style in ("mlp_paired_nonzero", "mlp_zero_output"):
            config["public_initialization"]["off_init"] = style
            start = R.off_init_mlp(22, arrays.preparation["prior"], 99, style)
            w, info = R.initial_parameters(config, arrays, seed=99)
            self.assertEqual(info["status"], "complete")
            self.assertLessEqual(info["objective"], info["start_objective"])
            self.assertLess(info["objective"], info["start_objective"])
            self.assertFalse(np.array_equal(w, start))
            off = dict(config, public_initialization=dict(config["public_initialization"], on=False))
            w_off, _ = R.initial_parameters(off, arrays, seed=99)
            self.assertEqual(array_sha256(w_off), array_sha256(start))
        bad = np.full(369, np.nan)
        with np.errstate(invalid="ignore"):   # a start of NaN values gives NaN losses, which the fallback handles
            w, info = R.public_init_mlp(arrays.x_ctrl, arrays.y_ctrl, 0.01, bad)
        self.assertEqual(info["status"], "fallback")

    def test_eq17b(self):
        arrays = mlp_reference(8, 60, 10)
        x = arrays.x_ctrl
        rng = np.random.default_rng(3)
        w = rng.normal(0, 0.4, 369)
        h = R.mlp_gauss_newton(x, w, "eigen", batch_size=17)
        jac = np.zeros((len(x), 369))
        for i in range(369):
            e = np.zeros(369)
            e[i] = 1e-6
            jac[:, i] = (uniformsift_models.model_logits(w + e, x, "mlp16_tanh") - uniformsift_models.model_logits(w - e, x, "mlp16_tanh")) / 2e-6
        p = expit(uniformsift_models.model_logits(w, x, "mlp16_tanh"))
        want = (jac * (p * (1 - p))[:, None]).T @ jac / len(x)
        self.assertLess(float(np.max(np.abs(h - want))), 1e-6 * float(np.max(np.abs(want))))
        diag = R.mlp_gauss_newton(x, w, "diag", batch_size=23)
        self.assertTrue(np.allclose(diag, np.diag(h), rtol=1e-12, atol=1e-15))
        for mode, hh in (("eigen", h), ("diag", diag)):
            metric, info = R.metric_from_matrix(hh, 0.5, 10.0, mode)
            spectrum = np.linalg.eigvalsh(metric) if mode == "eigen" else metric
            self.assertAlmostEqual(float(np.mean(spectrum)), 1.0, places=10)
            self.assertLessEqual(info["condition"], 10.0 * (1 + 1e-12))
            self.assertEqual(metric.ndim, 2 if mode == "eigen" else 1)
        ones, info = R.metric_from_matrix(np.zeros(369), 0.5, 10.0, "diag")
        self.assertTrue(info["zero_curvature"] and np.all(ones == 1.0))
        hook = R.CurvatureHook("mlp", x, mode="diag", zeta=0.5, condition_bound=10.0)
        metric, _ = hook(w)
        self.assertEqual(metric.shape, (369,))


# ---------------------------------------------------------------------------
# Screened fits: receipts and calibration
# ---------------------------------------------------------------------------

def mlp_fit(config, arrays, private, seed=17, screen_every=None, record=False, z=None):
    """A screened MLP fit through the reference hooks; private = (x, y, counts) of synthetic clients."""
    cfg = C.copy.deepcopy(config)
    if screen_every is not None:
        cfg["loss_difference_screening"]["query_every_rounds"] = screen_every
    if z is not None:
        cfg["loss_difference_screening"]["z"] = z
    w0, _ = R.initial_parameters(cfg, arrays, seed=seed)
    hooks = R.reference_hooks(cfg, arrays)
    if record:
        hooks["screen_hook"] = Recorder(hooks["screen_hook"])
    source = R.CalibrationSource(cfg, private[0], private[1], private[2], ["t4-private-sim", seed])
    states = []
    trace = K.run_rounds(cfg, w0, SIGMAS, source, observer=lambda t, s, r: states.append((s.raw.copy(), s.ema.copy())),
                         **hooks)
    return trace, hooks, states, cfg, w0


class ScreenedFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays = mlp_reference(3, 400, 400)
        rng = np.random.default_rng(31)
        raw, y = mlp_raw(rng, 2000)
        cls.private = (R.transform_mlp(raw, cls.arrays.preparation), y, np.array([400] * 5))
        cls.config = survey_fedsift(**{"server_moments.server_learning_rate": 1.6, "server_moments.server_learning_rate_source": "declared",
                                 "server_moments.server_learning_rate_grid": None})

    def test_screen_receipts(self):
        trace, hooks, _, cfg, _ = mlp_fit(self.config, self.arrays, self.private, z=0.5)
        h = cfg["loss_difference_screening"]["query_every_rounds"]
        self.assertEqual(h, 5)
        self.assertEqual([e["round"] for e in trace.screen_receipts], list(range(h, 51, h)))
        for entry in trace.screen_receipts:
            r = entry["receipt"]
            self.assertEqual(len(r["candidates"]), 5)
            for row in r["candidates"]:
                for key in ("alpha", "mean_log_loss", "paired_improvement_vs_full", "paired_standard_error",
                            "lower_margin", "passes", "losses_sha256"):
                    self.assertIn(key, row)
            self.assertIn(r["selected"], range(5))
            self.assertEqual(r["alpha"], OMEGA[r["selected"]])
            self.assertEqual(entry["alpha"], r["alpha"])
            self.assertEqual(r["accepted"], [i for i, row in enumerate(r["candidates"]) if row["passes"]])
            self.assertEqual(r["control_row_count"], 400)
        below = sum(1 for e in trace.screen_receipts if e["receipt"]["alpha"] < 1)
        self.assertEqual(trace.summary()["accepted_below_one"], below)
        self.assertEqual(trace.summary()["screen_queries"], 10)
        self.assertGreater(below, 0, "the synthetic fit must accept a partial step")
        self.assertEqual(hooks["curvature_hook"].calls, 10)

    def test_calibration(self):
        arrays, private = self.arrays, self.private
        config = survey_fedsift(**{"loss_difference_screening.query_every_rounds": C.FEDSIFT_QUERY_EVERY})
        w0, _ = R.initial_parameters(config, arrays, seed=17)
        first = R.run_calibration(config, arrays, w0, SIGMAS, private[2], ["t4-calibration", 0])
        second = R.run_calibration(config, arrays, w0, SIGMAS, private[2], ["t4-calibration", 0])
        self.assertEqual(first.runs, second.runs)
        self.assertEqual(first.server_learning_rate, second.server_learning_rate)
        grid = config["server_moments"]["server_learning_rate_grid"]
        self.assertEqual(len(first.runs), 3 * len(grid))
        means = {float(k): v for k, v in first.eta_scores.items()}
        self.assertEqual(first.server_learning_rate, min(grid, key=lambda e: (means[e], e)))
        chosen = [r for r in first.runs if r["eta"] == first.server_learning_rate]
        # run 0 at the chosen rate, run independently, ends at the recorded iterate
        cfg = R.calibration_config(config, first.server_learning_rate)
        trace = K.run_rounds(cfg, w0, SIGMAS, R.CalibrationSource(cfg, arrays.x_ctrl, arrays.y_ctrl, private[2],
                                                            [["t4-calibration", 0], 0]),
                             settings=S.ServerSettings.from_config(cfg),
                             curvature_hook=R.curvature_hook_from_config(config, arrays))
        run0 = next(r for r in chosen if r["run"] == 0)
        self.assertEqual(trace.raw_hashes[-1], run0["final_raw_sha256"])
        # common random numbers across server rates
        a = R.CalibrationSource(R.calibration_config(config, 0.2), arrays.x_ctrl, arrays.y_ctrl, private[2], ["k", 0])
        b = R.CalibrationSource(R.calibration_config(config, 1.6), arrays.x_ctrl, arrays.y_ctrl, private[2], ["k", 0])
        self.assertEqual(array_sha256(a.noise.normal(369)), array_sha256(b.noise.normal(369)))
        resolved = first.resolve(config)
        C.validate(resolved, resolved=True)


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------

def brute_recall_target(y, p):
    P = int(y.sum())
    N = len(y) - P
    rows = []
    for t in sorted(set(p.tolist())):
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        rows.append((t, Fraction(tp, P), Fraction(N - fp, N), Fraction(tp, tp + fp) if tp + fp else Fraction(0)))
    feasible = [r for r in rows if r[1] >= Fraction(17, 20)]
    if feasible:
        return max(feasible, key=lambda r: (r[2], r[3], r[0]))[0]
    return max(rows, key=lambda r: (r[1], r[2], r[3], r[0]))[0]


class Threshold(unittest.TestCase):
    def test_observed_scores_exhaustive(self):
        rng = np.random.default_rng(42)
        for trial in range(60):
            n = int(rng.integers(20, 300))
            y = (rng.random(n) < rng.uniform(0.05, 0.6)).astype(int)
            y[0], y[1] = 0, 1
            p = expit(rng.normal(-1.5, 1.2, n) + 1.2 * y)
            if trial % 3 == 0:
                p = np.round(p, 2)       # many ties
            got = TH.select_threshold(y, p)
            self.assertEqual(got["threshold"], brute_recall_target(y, p))
            self.assertTrue(got["feasible"])
            self.assertEqual(got["candidate_count"], len(set(p.tolist())))
            self.assertGreaterEqual(20 * got["selected"]["tp"], 17 * int(y.sum()))

    def test_tie_order(self):
        # thresholds 0.3 and 0.4 have the same specificity and precision (no record between them)
        y = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0])
        p = np.array([.9, .8, .8, .7, .6, .5, .4, .45, .2, .1, .1, .05, .3, .95, .3])
        got = TH.observed_score_threshold(y, p)
        self.assertEqual(got["threshold"], brute_recall_target(y, p))
        y2 = np.array([1, 1, 0, 0])
        p2 = np.array([0.6, 0.6, 0.2, 0.1])
        self.assertEqual(TH.observed_score_threshold(y2, p2)["threshold"], 0.6)

    def test_grid101_matches_uniformsift(self):
        from uniformsift.selection import select_histogram_threshold
        rng = np.random.default_rng(7)
        for _ in range(30):
            n = int(rng.integers(50, 500))
            y = (rng.random(n) < 0.15).astype(int)
            y[0], y[1] = 0, 1
            p = expit(rng.normal(-2.5, 1.0, n) + y)
            hist = np.zeros(202)
            for label, prob in zip(y, p):
                hist[label * 101 + min(int(math.floor(prob * 100)), 100)] += 1
            got = TH.select_threshold(y, p, "grid101")
            self.assertEqual(got["threshold"], float(select_histogram_threshold(hist)))
            self.assertEqual(got["histogram"], hist.tolist())

    def test_grid17_unreachable_falls_back(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0])
        p = np.array([0.05, 0.06, 0.5, 0.01, 0.02, 0.6, 0.03])
        got = TH.grid17_threshold(y, p)
        self.assertFalse(got["feasible"])
        # 0.10 to 0.50 tie on recall 1/3, specificity 3/4 and precision 1/2, so the larger threshold wins
        self.assertEqual(got["threshold"], 0.5)
        self.assertTrue(TH.observed_score_threshold(y, p)["feasible"])

    def test_config_dispatch(self):
        config = C.arm_config("pima", "fedsift", validate_result=False)
        y = np.array([1, 0, 1, 0, 0, 1])
        p = np.array([0.7, 0.2, 0.4, 0.5, 0.1, 0.9])
        self.assertEqual(TH.threshold_from_config(config, y, p)["candidate_set"], "observed_scores")
        self.assertEqual(TH.threshold_from_config(config, y, p, "grid17")["candidate_set"], "grid17")
        with self.assertRaises(TH.ThresholdError):
            TH.select_threshold(y, p, "grid33")

