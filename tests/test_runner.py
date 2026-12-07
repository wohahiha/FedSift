"""test_runner: the runner's task contract on synthetic fits.

Pass conditions:
  * execute_task writes the exclusive "started" task-status file before the fit, then results and a "completed"
    status whose hashes match the files; a second call reports the task as reused;
  * a failing fit leaves failures/<id>.json and a "failed_after_start" status, and any later call for that task is
    refused (never retried); a status file or arrays without metadata are refused;
  * an unresolved or mismatched configuration raises ConfigError before any task-status file exists;
  * task identities are distinct for distinct tasks and stable for equal ones.

The fits are synthetic (tests/runner_fits.py) and read no record.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path


from fedsift import config as C, runner as R
import runner_fits

RESOLVED = {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.1, "public_initialization.public_l2": 0.01,
            "server_moments.server_learning_rate": 0.1, "curvature_transformation.zeta": 0.1}


def pima_task(block=0, **extra):
    task = dict(run_tag="test-run", dataset="pima", arm="fedsift", stage="formal", scenario="B0",
                fold=0, rep=0, block=block, candidate=0, epsilon=8.0)
    task.update(extra)
    return task


class Contract(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="fedsift_runner_"))
        self.config = C.arm_config("pima", "fedsift", RESOLVED)

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def test_completed_and_reused(self):
        task = pima_task()
        result = R.execute_task(task, self.config, self.out, runner_fits.ok_fit)
        p = R.paths(self.out, task)
        self.assertEqual(result["task"], p["identity"])
        task_status = json.loads(p["task_status"].read_text(encoding="utf-8"))
        meta = json.loads(p["meta"].read_text(encoding="utf-8"))
        self.assertEqual(task_status["state"], "completed")
        self.assertEqual(task_status["metadata_sha256"], R.file_sha256(p["meta"]))
        self.assertEqual(task_status["array_sha256"], R.file_sha256(p["arrays"]))
        self.assertEqual(meta["config_sha256"], C.config_sha256(self.config))
        self.assertEqual(meta["seeds"]["init_string"], "fedsift-init|test-run|pima|fold0|block0")
        self.assertEqual(meta["seeds"]["search_string"], "fedsift-search|test-run|pima|rep0|fold0|block0")
        self.assertEqual(R.execute_task(task, self.config, self.out, runner_fits.ok_fit),
                         {"task": p["identity"], "reused": True})

    def test_failure_is_recorded_and_never_retried(self):
        task = pima_task(block=1)
        result = R.execute_task(task, self.config, self.out, runner_fits.failing_fit)
        p = R.paths(self.out, task)
        self.assertTrue(result["failed"])
        self.assertIn("FloatingPointError", json.loads(p["failure"].read_text(encoding="utf-8"))["error"])
        self.assertEqual(json.loads(p["task_status"].read_text(encoding="utf-8"))["state"], "failed_after_start")
        self.assertFalse(p["arrays"].exists() or p["meta"].exists())
        with self.assertRaises(R.TaskRefused):
            R.execute_task(task, self.config, self.out, runner_fits.ok_fit)

    def test_partial_task_refused(self):
        task = pima_task(block=2)
        p = R.paths(self.out, task)
        R.create_exclusive_json(p["task_status"], {"state": "started"})
        with self.assertRaises(R.TaskRefused):
            R.execute_task(task, self.config, self.out, runner_fits.ok_fit)
        task = pima_task(block=3)
        p = R.paths(self.out, task)
        R.write_bytes_atomic(p["arrays"], b"partial")
        with self.assertRaises(R.TaskRefused):
            R.execute_task(task, self.config, self.out, runner_fits.ok_fit)
        with self.assertRaises(FileExistsError):
            R.create_exclusive_json(R.paths(self.out, pima_task(block=2))["task_status"], {"state": "started"})

    def test_config_checked_before_task_status(self):
        cases = [
            (pima_task(block=4), C.arm_config("pima", "fedsift")),  # unresolved values
            (pima_task(block=5, arm="dp-fedadam"), self.config),  # arm mismatch
            (pima_task(block=6, epsilon=4.0), self.config),  # budget mismatch
            (pima_task(block=7, stage="search"), self.config),  # stage mismatch
            (pima_task(block=8, scenario="B2"), self.config),  # scenario mismatch
        ]
        for task, config in cases:
            with self.assertRaises(C.ConfigError):
                R.execute_task(task, config, self.out, runner_fits.ok_fit)
            self.assertFalse(R.paths(self.out, task)["task_status"].exists())
        with self.assertRaises(C.ConfigError):
            R.normalize_task({k: v for k, v in pima_task().items() if k != "rep"})
        with self.assertRaises(C.ConfigError):
            R.normalize_task(dict(pima_task(), colour="red"))

    def test_task_identity(self):
        a, b = R.task_id(pima_task()), R.task_id(pima_task())
        self.assertEqual(a, b)
        ids = {R.task_id(pima_task(block=k)) for k in range(50)}
        ids |= {R.task_id(pima_task(scenario=s)) for s in C.SCENARIOS}
        self.assertEqual(len(ids), 50 + len(C.SCENARIOS) - 1)
        self.assertEqual(R.task_id(pima_task(epsilon=8)), R.task_id(pima_task(epsilon=8.0)))

