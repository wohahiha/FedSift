"""test_fits: the fit and calibration entries return the run contract on synthetic data.

Every fit and calibration run below runs the real entry code (fedsift.fits fit_on / calibration_on, or fit / calibration
through FEDSIFT_ENTRIES_TEST_SOURCE) on tests/synthetic_source.py, which reads no record.

Pass conditions:
  * contract, every evaluation arm: on Pima and Debrecen, for each arm of protocol.evaluation_arms, candidate 0 (as
    execution.candidate_list builds it) gives, where the arm calibrates its server learning rate (source "calibration"), an
    inner calibration run and a formal one with server_learning_rate and run_count, three inner
    fits that runner.run_inner_fit records without failure (receipts digest, finite score fields) and whose rows the
    combine (search.pooled_oof_metrics) turns into finite candidate fields, and a formal fit whose metadata holds the
    test metrics at both thresholds and whose arrays hold the test and V_sel predictions; on Survey and Clinical,
    FedSift and the comparators give a calibration run, a search fit with the selection fields (log loss, AP, AUROC, Brier,
    communication) and receipts, and a
    formal fit; every result is plain JSON without non-finite values and the fit arrays are one-dimensional where the
    runner reads them;
  * stage rules: a fit entry refuses a calibration task, the calibration entry a fit task and a configuration whose
    stage is not "formal", a split of another role or dataset is refused, a test source outside the tests folder is
    refused, and the inner fit reads only its inner-validation records (row ids of inner fold i);
  * keys: the LR scope of an inner fit carries its inner fold;
  * runner: runner.execute_inner_search over 2 candidates x 3 inner folds with fedsift.fits:fit and the test source
    selects a candidate and records no failure;
  * workers: a worker process imports fedsift.fits and resolves both entry names.
"""

import json
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


import numpy as np

from fedsift import execution as CA
from fedsift import config as C
from fedsift import protocol as P
from fedsift import fits as E
from fedsift import runner as RU
from fedsift import search as SE
from fedsift.constants import CALIBRATION_STAGE
from fedsift.public_reference import CalibrationResult
import synthetic_source as SRC

TAG = "test-synthetic-fits"
SOURCE_NAME = "synthetic_source:split"
FIT, CALIBRATION = "fedsift.fits:fit", "fedsift.fits:calibration"
MLP_ARMS = (P.CLAIMANT,) + P.NATIVE_ARMS + ("full-step-control", "min-public-loss-control", "fedavg")
N_CTRL = {"clinical": 50, "survey": 60}
ITEM_SPEC = dict(epsilon=8.0, scenario="B0")   # the candidate list of one evaluation item at epsilon 8


def calibrates(config):
    return config["server_moments"]["server_learning_rate_source"] == "calibration"


def make_task(dataset, arm, stage, config, run_tag=TAG, **extra):
    t = dict(dict(run_tag=run_tag, dataset=dataset, arm=arm, stage=stage, scenario="B0", fold=0, block=0, candidate=0,
                  epsilon=config["accounting"]["epsilon"] if config["record_clipping"]["private"] else None), **extra)
    if C.DATASETS[dataset]["model"] == "lr":
        t.setdefault("rep", 0)
    return RU.normalize_task(t)


def synthetic_fit(t, config, seeds):
    return E.fit_on(t, config, seeds, SRC.split(t, config, E.role_of(t)))


def synthetic_calibration(t, config):
    return E.calibration_on(t, config, RU.task_seeds(t), SRC.split(t, config, E.role_of(t)))


def resolved_by(calibration, config):
    return CalibrationResult(calibration["server_learning_rate"]).resolve(config)


def _resolve_entry(name):
    function = RU.resolve_fit(name)
    return f"{function.__module__}.{function.__qualname__}"


class Contract(unittest.TestCase):
    def check_plain(self, value):
        return json.dumps(value, allow_nan=False, sort_keys=True)

    def check_calibration(self, calibration):
        for key in ("server_learning_rate", "run_count"):
            self.assertIn(key, calibration)
        self.assertGreater(calibration["run_count"], 0)
        self.assertTrue(calibration["data_source"].startswith("test:"))
        self.check_plain(RU.plain_value(dict(node="n", config_sha256="0" * 64, record=calibration)))

    def check_fit(self, arrays, metadata, stage):
        self.check_plain(dict(task_id="t", metadata=metadata))
        self.assertIn("receipts", metadata)
        for key in ("initial", "final", "raw_final", "ema_final", "noisy_deltas", "alphas"):
            self.assertIn(key, arrays)
        self.assertTrue(np.all(np.isfinite(arrays["final"])))
        if stage == "formal":
            test = metadata["test"]
            for key in ("log_loss", "brier", "auroc", "average_precision", "at_primary_threshold",
                        "at_sensitivity_threshold"):
                self.assertIn(key, test)
            self.assertTrue(np.isfinite(test["log_loss"]))
            for key in ("test_row_ids", "test_labels", "test_probabilities", "vsel_row_ids", "vsel_probabilities"):
                self.assertEqual(np.asarray(arrays[key]).ndim, 1, key)
            self.assertNotIn("score", metadata)
        else:
            for key in SE.SCORE_FIELDS:
                self.assertIn(key, metadata)
            self.assertTrue(np.isfinite(metadata["score"]))
            self.assertIsNone(metadata["communication"])

    def test_pima_debrecen_every_arm(self):
        for ds in ("pima", "debrecen"):
            for arm in P.evaluation_arms(ds):
                with self.subTest(dataset=ds, arm=arm):
                    formal = CA.candidate_list(ITEM_SPEC, ds, arm, 0)[0]["config"]
                    view = SE.search_view(formal)
                    if calibrates(formal):   # an inner calibration run uses the formal view
                        p = synthetic_calibration(make_task(ds, arm, CALIBRATION_STAGE, formal, inner=0), formal)
                        self.check_calibration(p)
                        self.assertEqual(p["sigma_stage"], "formal")
                        view = resolved_by(p, view)
                    rows = []
                    for i in CA.INNER_FOLDS:
                        t = make_task(ds, arm, "search", view, inner=i)
                        row = RU.run_inner_fit(t, view, synthetic_fit)
                        self.assertIsNone(row["failure"], row["failure"])
                        self.assertTrue(row["receipts_digest"])
                        expected = SRC.split(t, view, "inner_validation").evaluation[2].tolist()
                        self.assertEqual(row["validation"][0], expected)
                        rows.append(row)
                    pooled = SE.pooled_oof_metrics(rows)
                    self.assertTrue(all(v is None or np.isfinite(v) for v in pooled.values()))
                    arrays, metadata = synthetic_fit(make_task(ds, arm, "search", view, inner=1), view,
                                                     RU.task_seeds(make_task(ds, arm, "search", view, inner=1)))
                    self.check_fit(arrays, metadata, "search")
                    if calibrates(formal):
                        p = synthetic_calibration(make_task(ds, arm, CALIBRATION_STAGE, formal), formal)
                        self.check_calibration(p)
                        formal = resolved_by(p, formal)
                    t = make_task(ds, arm, "formal", formal)
                    arrays, metadata = synthetic_fit(t, formal, RU.task_seeds(t))
                    self.check_fit(arrays, metadata, "formal")
                    self.assertEqual(metadata["noise"]["scope"]["inner"], E.LR_FORMAL_INNER)
                    self.assertEqual(metadata["test"]["log_loss"], metadata["test"]["log_loss_probability_clip"])

    def mlp_arm(self, ds, arm):
        formal = SE.candidate_configs(ds, arm, epsilon=8.0, scenario="B0")[0]["config"]
        p = synthetic_calibration(make_task(ds, arm, CALIBRATION_STAGE, formal), formal)
        self.check_calibration(p)
        self.assertEqual(p["run_count"], len(formal["server_moments"]["server_learning_rate_grid"]) * formal["calibration"]["runs"])
        resolved = resolved_by(p, formal)
        view = SE.search_view(resolved)
        t = make_task(ds, arm, "search", view)
        arrays, metadata = synthetic_fit(t, view, RU.task_seeds(t))
        self.check_fit(arrays, metadata, "search")
        self.assertEqual(metadata["score_name"], C.DATASETS[ds]["search_score"])
        self.assertEqual(metadata["score_record_count"], N_CTRL[ds] * 2)
        t = make_task(ds, arm, "formal", resolved)
        arrays, metadata = synthetic_fit(t, resolved, RU.task_seeds(t))
        self.check_fit(arrays, metadata, "formal")
        self.assertEqual(metadata["test"]["log_loss"], metadata["test"]["log_loss_uniformsift"])
        self.assertEqual(metadata["init"]["seed_kind"], "init")

    def test_survey_every_arm(self):
        for arm in MLP_ARMS:
            with self.subTest(arm=arm):
                self.mlp_arm("survey", arm)

    def test_clinical_fedsift(self):
        self.mlp_arm("clinical", P.CLAIMANT)

    def test_stage_rules(self):
        formal = SE.candidate_configs("pima", "dp-fedadam", epsilon=8.0, scenario="B0")[0]["config"]
        view = SE.search_view(formal)
        calibration_task = make_task("pima", "dp-fedadam", CALIBRATION_STAGE, formal)
        with self.assertRaises(E.EntryError):
            E.fit_on(calibration_task, formal, RU.task_seeds(calibration_task), SRC.split(calibration_task, formal, "none"))
        fit_task = make_task("pima", "dp-fedadam", "formal", formal)
        with self.assertRaises(E.EntryError):
            E.calibration_on(fit_task, formal, RU.task_seeds(fit_task), SRC.split(fit_task, formal, "outer_test"))
        fedsift_formal = SE.candidate_configs("pima", P.CLAIMANT, epsilon=8.0, scenario="B0")[0]["config"]
        fedsift_view = SE.search_view(fedsift_formal)
        fedsift_calibration = make_task("pima", P.CLAIMANT, CALIBRATION_STAGE, fedsift_view, inner=0)
        with self.assertRaises(E.EntryError):   # a calibration run on the search view is refused
            E.calibration_on(fedsift_calibration, fedsift_view, RU.task_seeds(fedsift_calibration), SRC.split(fedsift_calibration, fedsift_view, E.role_of(fedsift_calibration)))
        inner_task = make_task("pima", "dp-fedadam", "search", view, inner=0)
        with self.assertRaises(E.EntryError):   # a split of another role
            E.fit_on(inner_task, view, RU.task_seeds(inner_task), SRC.split(inner_task, view, "outer_test"))
        with self.assertRaises(E.EntryError):   # a Pima search fit without an inner fold
            E.fit_on(make_task("pima", "dp-fedadam", "search", view), view, RU.task_seeds(inner_task),
                     SRC.split(inner_task, view, "none"))
        with self.assertRaises(E.EntryError):
            E._test_source("fedsift.search:roster")
        self.assertIs(E._test_source(SOURCE_NAME), SRC.split)
        self.assertEqual([E.role_of(make_task("pima", "x", s, formal, **kw)) for s, kw in
                          (("search", dict(inner=1)), (CALIBRATION_STAGE, dict(inner=1)), (CALIBRATION_STAGE, {}), ("formal", {}))],
                         ["inner_validation", "none", "none", "outer_test"])

    def test_keys(self):
        lr = make_task("pima", P.CLAIMANT, "search", SE.search_view(CA.candidate_list(
            ITEM_SPEC, "pima", P.CLAIMANT, 0)[0]["config"]), inner=2)
        self.assertEqual(E.lr_noise_scope(lr), {"study": TAG, "dataset": "pima", "repeat": 0, "fold": 0, "inner": 2,
                                                "seed": 0})

    def test_execute_inner_search_with_entry(self):
        out = Path(tempfile.mkdtemp(prefix="fedsift_inner_search_"))
        os.environ[E.TEST_SOURCE_ENV] = SOURCE_NAME
        try:
            cands = CA.candidate_list(ITEM_SPEC, "pima", "dp-fedadam", 0)[:2]
            jobs = []
            for c, cand in enumerate(cands):
                view = SE.search_view(cand["config"])
                for i in CA.INNER_FOLDS:
                    jobs.append((make_task("pima", "dp-fedadam", "search", view, candidate=c, inner=i), view))
            result = RU.execute_inner_search(jobs, out / "run", RU.resolve_fit(FIT), SE.pooled_oof_metrics)
            self.assertEqual((result["fits"], result["failed"], result["search_failed"]), (6, 0, False))
            record = json.loads((out / "run" / "inner_searches" / f"{result['search']}.json").read_text(encoding="utf-8"))
            self.assertIn(record["selected"], (0, 1))
        finally:
            os.environ.pop(E.TEST_SOURCE_ENV, None)
            shutil.rmtree(out, ignore_errors=True)

    def test_worker_imports_entries(self):
        with ProcessPoolExecutor(max_workers=1) as pool:
            names = list(pool.map(_resolve_entry, (FIT, CALIBRATION)))
        self.assertEqual(names, ["fedsift.fits.fit", "fedsift.fits.calibration"])

