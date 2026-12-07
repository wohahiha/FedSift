"""test_data_path: the evaluation data path, the records test hook, the noise owner in fit and calibration records
and the common start of the fixed comparators, on synthetic records only.

Every split below is built by the real fit-entry code from tests/synthetic_records.py (through
FEDSIFT_ENTRIES_TEST_RECORDS) or tests/synthetic_source.py (through FEDSIFT_ENTRIES_TEST_SOURCE); no data record and
no consent file is read, and every seed root is a dummy.

Pass conditions:
  * evaluation partitions: for each of the four datasets, dataset_state(dataset, H) holds the partitions that
    partitions.evaluation_partitions(records, H) gives (same fingerprints; 5 on Clinical/Survey, 15 on Pima/Debrecen;
    stage "evaluation"), and its consent table is the one built from the draw (SHA-256 of consent.table_csv);
  * roles: for an evaluation task of every dataset, under B0, B3 and B1+ and for the outer test fold and one inner
    fold, load_split gives V_ctrl, V_sel, every client's private rows and the evaluation rows equal to this test's own
    recomputation from assemble.record_status on the evaluation partition; the split identity records the partition
    "evaluation", the partition name and the seed root, and the source names the records hook;
  * refusals: a task without the evaluation seed root, a dataset state without it and a hook module outside the tests
    folder are refused; a draw or attack task loads the same split as its clean task;
  * noise owner: a FedSift calibration run and formal fit on synthetic Survey record the arm's noise owner (the
    calibration noise key and the formal noise.owner);
  * common start: with a synthetic common-initial file, a fixed comparator's formal fit on a Pima-shaped evaluation
    task (rep 2, fold 3) starts from vector (2, 3) and its init record carries the mapping field; FedSift on the same
    task has none.
"""

import copy
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from fedsift import fits as E
from fedsift import public_reference as R
from fedsift import runner as RU
from fedsift import protocol as P
from fedsift import seeds as SS
from fedsift import search as SE
from fedsift.config import canonical_json
from fedsift.constants import CALIBRATION_STAGE, NOISE_OWNER
from fedsift.data import assemble, consent as CO, partitions as PA
from fedsift.public_reference import CalibrationResult
import synthetic_source as SRC
import synthetic_records as SYN

H = "5a" * 32
FEDSIFT_ARM = "fedsift"
FEDSIFT_OWNER = NOISE_OWNER[FEDSIFT_ARM]
ZEROS = {"preprocessing": {"zeros_as_missing": False}}


def evaluation_task(dataset, arm="dp-fedavg", *, kind="b0", scenario="B0", rep=0, fold=0, inner=None, stage="formal",
            epsilon=8.0, **extra):
    root = SS.root_tag(H)
    if scenario != "B0" and kind == "b0":
        kind = "scenario"
    t = dict(run_tag=P.campaign_tag(root, dataset, kind, epsilon, None if scenario == "B0" else scenario),
             seed_tag=root, dataset=dataset, arm=arm, stage=stage, scenario=scenario, fold=fold, block=1, candidate=0,
             epsilon=epsilon)
    if dataset in P.LR_DATASETS:
        t["rep"] = rep
    if inner is not None:
        t["inner"] = inner
    t.update(extra)
    return t


class RecordsHook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = {k: os.environ.pop(k) for k in SS.TEST_HOOK_ENVS if k in os.environ}
        os.environ[E.TEST_RECORDS_ENV] = SYN.HOOK

    @classmethod
    def tearDownClass(cls):
        os.environ.pop(E.TEST_RECORDS_ENV, None)
        os.environ.update(cls.saved)

    def test_evaluation_partitions_and_consent_table(self):
        for dataset in P.DATASETS:
            records = SYN.records(dataset)
            state = E.dataset_state(dataset, H)
            expected = PA.evaluation_partitions(records, H)
            self.assertEqual(len(state["partitions"]), 5 if dataset in P.MLP_DATASETS else 15)
            self.assertEqual([PA.partition_fingerprint(p, records) for p in state["partitions"]],
                             [PA.partition_fingerprint(p, records) for p in expected])
            self.assertTrue(all(p.stage == "evaluation" for p in state["partitions"]))
            self.assertEqual(state["seed_root"], H)
            self.assertEqual(state["source"], E.TEST_RECORDS_SOURCE + SYN.HOOK)
            draw = CO.draw(records)
            self.assertEqual(state["table"].sha256, hashlib.sha256(CO.table_csv(records, draw)).hexdigest())
            self.assertEqual(state["consent_rows_checked"], 0)

    def check_roles(self, dataset, scenario, rep, fold, inner):
        t = evaluation_task(dataset, scenario=scenario, rep=rep, fold=fold, inner=inner, stage="search" if inner is not None
                    else "formal")
        role = E.role_of(t)
        split = E.load_split(t, ZEROS)
        records = SYN.records(dataset)
        partition = [p for p in PA.evaluation_partitions(records, H) if p.fold == fold and
                     p.rep == (rep if dataset in P.LR_DATASETS else None)][0]
        status = assemble.record_status(records, partition, CO.draw(records), scenario)
        development = ~partition.test
        train = development & (partition.inner != inner) if inner is not None else development
        ids = records.row_ids
        np.testing.assert_array_equal(split.reference.ctrl_rows, ids[train & (status == "ctrl")])
        np.testing.assert_array_equal(split.reference.sel_rows, ids[train & (status == "sel")])
        for k in range(5):
            np.testing.assert_array_equal(split.clients[k][2], ids[train & (status == "private") & (partition.client == k)])
        evaluation = partition.test if role == "outer_test" else development & (partition.inner == inner)
        np.testing.assert_array_equal(split.evaluation[2], ids[evaluation])
        self.assertEqual(split.identity["partition"], "evaluation")
        self.assertEqual(split.identity["partition_name"], partition.name)
        self.assertEqual(split.identity["seed_root"], H)
        self.assertEqual(split.source, E.TEST_RECORDS_SOURCE + SYN.HOOK)
        self.assertEqual(split.identity["b3_client"], partition.b3_client if scenario == "B3" else None)
        self.assertGreater(len(split.reference.ctrl_rows), 0)
        return split

    @pytest.mark.slow
    def test_roles(self):
        for dataset in P.DATASETS:
            for scenario in ("B0", "B3", "B1+"):
                rep = 2 if dataset in P.LR_DATASETS else None
                self.check_roles(dataset, scenario, rep, 3, None)
                self.check_roles(dataset, scenario, rep, 3, 1)

    def test_refusals(self):
        for dataset in P.MLP_DATASETS:
            t = dict(run_tag="no-seed-root", dataset=dataset, arm="dp-fedavg", stage="formal", scenario="B0",
                     fold=2, block=0, candidate=0, epsilon=8.0)
            with self.assertRaises(E.EntryError):
                E.load_split(t, ZEROS)
        with self.assertRaises(TypeError):
            E.dataset_state("pima")
        os.environ[E.TEST_RECORDS_ENV] = "json:loads"
        try:
            with self.assertRaises(E.EntryError):
                E.dataset_state("survey", H)
        finally:
            os.environ[E.TEST_RECORDS_ENV] = SYN.HOOK

    def test_draw_and_attack_share_the_clean_split(self):
        clean = E.load_split(evaluation_task("survey", "min-public-loss-control", kind="controls", fold=4), ZEROS)
        drawn = E.load_split(evaluation_task("survey", "min-public-loss-control", kind="controls", fold=4, draw=2), ZEROS)
        self.assertIs(clean, drawn)
        clean = E.load_split(evaluation_task("pima", P.CLAIMANT, rep=1, fold=4), ZEROS)
        attacked = E.load_split(evaluation_task("pima", P.CLAIMANT, kind="attack", rep=1, fold=4, attack="sign_flip/1"), ZEROS)
        self.assertIs(clean, attacked)


def resolved_by(calibration, config):
    return CalibrationResult(calibration["server_learning_rate"]).resolve(config)


class FitRecords(unittest.TestCase):
    """Fits on synthetic_source SplitData (fit_on and calibration_on take the split directly)."""

    def test_noise_owner_in_records(self):
        config = copy.deepcopy(SE.candidate_configs("survey", FEDSIFT_ARM, epsilon=8.0)[0]["config"])
        owners = {}
        for name, base in (("evaluation", evaluation_task("survey", FEDSIFT_ARM, fold=0)),):
            calibration_task = RU.normalize_task(dict(base, stage=CALIBRATION_STAGE))
            calibration = E.calibration_on(calibration_task, config, RU.task_seeds(calibration_task), SRC.split(calibration_task, config, "none"))
            formal = resolved_by(calibration, config)
            t = RU.normalize_task(base)
            arrays, metadata = E.fit_on(t, formal, RU.task_seeds(t), SRC.split(t, formal, "outer_test"))
            owners[name] = (calibration["noise_key"][1], metadata["noise"]["owner"])
            self.assertTrue(np.all(np.isfinite(arrays["final"])))
        self.assertEqual(owners["evaluation"], (FEDSIFT_OWNER, FEDSIFT_OWNER))

    def test_common_start_mapping(self):
        folder = Path(tempfile.mkdtemp(prefix="fedsift_common_start_"))
        saved_file, saved_cache = R.COMMON_INIT_FILE, dict(R._COMMON_INIT)
        try:
            vectors = {d: {f"rep{r}_fold{f}": [round(0.01 * (100 * r + 10 * f + i), 6) for i in range(9 if d == "pima" else 20)]
                           for r in range(3) for f in range(5)} for d in ("pima", "debrecen")}
            record = {"schema": R.COMMON_INIT_SCHEMA, "vectors": vectors,
                      "vectors_sha256": hashlib.sha256(canonical_json(vectors).encode("utf-8")).hexdigest()}
            path = folder / "common_initial_synthetic.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            R.COMMON_INIT_FILE = path
            R._COMMON_INIT.clear()
            native = copy.deepcopy(SE.candidate_configs("pima", "dp-fedadam", epsilon=8.0)[0]["config"])
            self.assertEqual(native["public_initialization"]["off_init"], "lr_common_random")
            t = RU.normalize_task(evaluation_task("pima", "dp-fedadam", rep=2, fold=3))
            arrays, metadata = E.fit_on(t, native, RU.task_seeds(t), SRC.split(t, native, "outer_test"))
            np.testing.assert_array_equal(arrays["initial"], np.asarray(vectors["pima"]["rep2_fold3"]))
            self.assertEqual(metadata["init"]["split"], "pima/rep2/fold3")
            self.assertEqual(metadata["init"]["mapping"], E.NATIVE_START_MAPPING)
            fedsift = copy.deepcopy(SE.candidate_configs("pima", FEDSIFT_ARM, epsilon=8.0)[0]["config"])
            t = RU.normalize_task(evaluation_task("pima", FEDSIFT_ARM, rep=2, fold=3))
            _, metadata = E.fit_on(t, fedsift, RU.task_seeds(t), SRC.split(t, fedsift, "outer_test"))
            self.assertNotIn("mapping", metadata["init"])
        finally:
            R.COMMON_INIT_FILE = saved_file
            R._COMMON_INIT.clear()
            R._COMMON_INIT.update(saved_cache)
            shutil.rmtree(folder, ignore_errors=True)

