"""test_inner_search: recording inner fits by their scores alone changes no computation.

Pass conditions:
  * equality: on synthetic arrays of the Pima and Debrecen shapes (tests/inner_search_fit.py), for FedSift and
    DP-FedAdam over all 48 roster candidates x 3 inner folds (144 real logistic-regression fits per search), the same
    search run twice, once with every inner fit written as a full result through runner.execute_task and once
    through runner.execute_inner_search (scores only), gives bitwise equal inner score fields (score, AP, AUROC,
    Brier, communication; compared by float.hex) for every fit, bitwise equal combined candidate rows, the same
    selected candidate and configuration SHA-256, and receipts digests equal to receipts_digest of the receipts the
    full results stored;
  * recording: the scores-only search writes no results folder; under its output it writes one task-status file
    (state completed, holding the record's SHA-256, counts and the selection and none of the score fields) and one
    search record; a second call reports the search as reused; a task-status file without its record is refused
    (never retried);
  * failures: an inner fit that raises, or reports a non-finite score, is recorded with its error in the record and
    failures/<id>.json and named in the status file's failed_task_ids, its candidate gets no score, and the search
    makes no selection (search_failed, selected None);
  * the combine is search.pooled_oof_metrics: pooled inner-validation predictions, which the full recording reads
    back from its .npz and the scores-only recording keeps in memory only;
  * checks before access: a formal-stage task, a Clinical task, a duplicated cell, a missing inner fold or a
    configuration that differs between a candidate's inner folds raises ConfigError before any file is written.
"""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fedsift import config as C, runner as RU, search as SE
import inner_search_fit as P

ROSTER = 48


def hexed(row):
    return {k: (None if row[k] is None else float(row[k]).hex()) for k in SE.SCORE_FIELDS}


def full_recording_search(jobs, out):
    """The search with every inner fit written as a full result file (the recording before measure B)."""
    grid = {(t["candidate"], t["inner"]): (t, c) for t, c in jobs}
    candidates = sorted({c for c, _ in grid})
    folds = sorted({i for _, i in grid})
    stored = {}

    def run_inner(index, inner):
        import numpy as np
        task, config = grid[(index, inner)]
        result = RU.execute_task(task, config, out, P.inner_fit)
        assert "seconds" in result, result
        paths = RU.paths(out, task)
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        stored[(index, inner)] = meta
        with np.load(paths["arrays"], allow_pickle=False) as z:
            validation = tuple(z[k].tolist() for k in RU.VALIDATION_ARRAYS)
        return dict(meta, validation=validation, failure=None)

    selected, rows, inner_rows = SE.run_inner_cv_search(len(candidates), folds, run_inner, P.combine)
    return selected, rows, inner_rows, stored


class Equality(unittest.TestCase):
    def check(self, dataset, arm):
        jobs = P.search_jobs(dataset, arm, ROSTER)
        self.assertEqual(len(jobs), ROSTER * 3)
        root = Path(tempfile.mkdtemp(prefix="fedsift_inner_"))
        try:
            full_out, scores_out = root / "full", root / "scores"
            selected_full, rows_full, inner_full, stored = full_recording_search(jobs, full_out)
            self.assertEqual(len(list((full_out / "results" / "search").glob("*.npz"))), ROSTER * 3)

            result = RU.execute_inner_search(jobs, scores_out, P.inner_fit, P.combine)
            self.assertEqual(result["fits"], ROSTER * 3)
            self.assertEqual(result["failed"], 0)
            self.assertFalse(result["search_failed"])
            for key in SE.SCORE_FIELDS + ("selected",):
                self.assertNotIn(key, result)
            p = RU.inner_search_paths(scores_out, jobs)
            record = json.loads(p["record"].read_text(encoding="utf-8"))
            task_status = json.loads(p["task_status"].read_text(encoding="utf-8"))

            # bitwise equal inner scores, candidate rows and selection
            fits = {(r["candidate"], r["inner"]): r for r in record["inner_fits"]}
            self.assertEqual(len(fits), ROSTER * 3)
            for row in inner_full:
                self.assertEqual(hexed(fits[(row["index"], row["inner"])]), hexed(row))
            self.assertEqual([hexed(r) for r in record["candidate_rows"]], [hexed(r) for r in rows_full])
            self.assertEqual(record["selected"], selected_full)
            self.assertEqual(task_status["selected"], selected_full)
            self.assertEqual(record["selected_config_sha256"], C.config_sha256(jobs[selected_full * 3][1]))
            self.assertEqual(task_status["selected_config_sha256"], record["selected_config_sha256"])
            for cell, meta in stored.items():
                self.assertEqual(fits[cell]["receipts_digest"], RU.receipts_digest(meta["receipts"]))
                self.assertEqual(fits[cell]["task_id"], meta["task_id"])
                self.assertEqual(fits[cell]["config_sha256"], meta["config_sha256"])

            # what the scores-only search wrote
            self.assertFalse((scores_out / "results").exists())
            self.assertEqual(sorted(x.relative_to(scores_out).as_posix() for x in scores_out.rglob("*") if x.is_file()),
                             [f"inner_searches/{p['identity']}.json", f"task_status/{p['identity']}.json"])
            self.assertEqual(task_status["state"], "completed")
            self.assertEqual(task_status["record_sha256"], RU.file_sha256(p["record"]))
            self.assertEqual(task_status["failed_task_ids"], [])
            for key in SE.SCORE_FIELDS + ("inner_fits", "candidate_rows"):
                self.assertNotIn(key, task_status)

            # reuse and refusal
            self.assertEqual(RU.execute_inner_search(jobs, scores_out, P.inner_fit, P.combine),
                             {"search": p["identity"], "reused": True})
            p["record"].unlink()
            with self.assertRaises(RU.TaskRefused):
                RU.execute_inner_search(jobs, scores_out, P.inner_fit, P.combine)
            self.assertNotIn("validation", json.dumps(record))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_pima_fedsift(self):
        self.check("pima", "fedsift")

    def test_pima_dp_fedadam(self):
        self.check("pima", "dp-fedadam")

    def test_debrecen_fedsift(self):
        self.check("debrecen", "fedsift")

    def test_debrecen_dp_fedadam(self):
        self.check("debrecen", "dp-fedadam")


class Contract(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="fedsift_inner_contract_"))
        self.jobs = P.search_jobs("pima", "dp-fedadam", 3)

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def check_failed(self, fit, cell, text):
        out = self.out / fit.__name__
        result = RU.execute_inner_search(self.jobs, out, fit, P.combine)
        self.assertEqual((result["fits"], result["failed"], result["search_failed"]), (9, 1, True))
        p = RU.inner_search_paths(out, self.jobs)
        record = json.loads(p["record"].read_text(encoding="utf-8"))
        task_status = json.loads(p["task_status"].read_text(encoding="utf-8"))
        failure = json.loads(p["failure"].read_text(encoding="utf-8"))
        bad = RU.task_id(self.jobs[cell[0] * 3 + cell[1]][0])
        self.assertEqual(task_status["failed_task_ids"], [bad])
        self.assertEqual(record["failed_task_ids"], [bad])
        self.assertEqual([f["task_id"] for f in failure["failed_fits"]], [bad])
        self.assertIn(text, failure["failed_fits"][0]["error"])
        self.assertIsNone(record["candidate_rows"][cell[0]]["score"])
        self.assertIsNone(record["selected"])
        self.assertIsNone(task_status["selected"])
        self.assertTrue(task_status["search_failed"])

    def test_failed_fit_is_recorded_and_stops_selection(self):
        self.check_failed(P.failing_inner_fit, (1, 2), "probe failure")

    def test_nonfinite_score_is_a_failed_fit(self):
        self.check_failed(P.nonfinite_inner_fit, (2, 0), "non-finite")

    def test_checks_before_any_file(self):
        def bad(change):
            jobs = copy.deepcopy(self.jobs)
            change(jobs)
            with self.assertRaises(C.ConfigError):
                RU.execute_inner_search(jobs, self.out, P.inner_fit, P.combine)

        bad(lambda j: j[0][0].update(stage="formal"))
        bad(lambda j: j[0][0].pop("inner"))
        bad(lambda j: j.append(j[0]))
        bad(lambda j: j.pop(4))
        def other_clip(j):   # the inner folds of one candidate share one config object; change one fold's copy
            config = copy.deepcopy(j[1][1])
            config["record_clipping"]["clip_norm"] *= 2
            j[1] = (j[1][0], config)
        bad(other_clip)
        bad(lambda j: j[0][0].update(dataset="clinical"))
        self.assertEqual([x for x in self.out.rglob("*")], [])

    def test_digest_of_numpy_receipts(self):
        import numpy as np
        receipts = [{"alpha": np.float64(0.5), "d": np.arange(3.0), "nan": float("nan"), "k": (1, 2)}]
        plain = RU.plain_value(receipts)
        json.dumps(plain, allow_nan=False)
        self.assertEqual(RU.receipts_digest(receipts), RU.receipts_digest(plain))
        self.assertEqual(RU.receipts_digest(receipts), RU.receipts_digest(json.loads(json.dumps(plain))))

