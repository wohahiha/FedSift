"""Seeds, task fields, per-arm MLP noise and the hashed-input checks of the evaluation.

No data record is read: every seed-root hash below is a dummy (tests/test_fixed_streams.py pins the evaluation's own
seeds).

What the tests check:
  * seed strings: for two dummy hashes the initialization, search, bootstrap and attack-study strings equal hand-written
    strings, and each seed equals this test's own first-8-bytes-big-endian SHA-256; changing only the last hex digit of
    the hash changes every seed; root_tag refuses an uppercase, 63- or 65-character or non-hex hash, and seed_root_of
    returns None for a campaign tag, a truncated root and a search tag;
  * sharing: for one (dataset, rep, fold, block) the tasks of the b0 campaigns at epsilon 4, 8 and 12, the controls,
    reference, ablations, scenario, curvature-Full and attack campaigns (an attacked unit included) get one initialization
    seed and one search seed, and every seed string holds the seed root and never a campaign tag;
  * Pima/Debrecen: the three repetitions of fold f share block b's initialization seed, search seeds differ across
    repetitions and blocks; Clinical/Survey search seeds carry no block;
  * bootstrap: one seed per (dataset, purpose), its string free of arm, block, repetition and fold; record_group and
    attack differ; brfss2025 takes record_group only;
  * task fields: 'draw' changes the MLP noise key and the identity and leaves both seeds unchanged; 'attack' changes the
    identity only (seeds, MLP noise keys, LR scope and calibration key equal the clean task's); draw is refused on a
    one-draw arm, out of range, on a search task and on a task outside the evaluation; attack is refused on a task outside
    the evaluation and for an unknown unit; a campaign tag without its root as seed_tag, a truncated root and a foreign
    root are refused; a task without the new fields normalizes to the same keys as before;
  * noise owner: FedSift and FedSift without screening get different MLP client keys and calibration keys (the owner is
    the arm); every arm of a dataset draws its own stream;
  * scenarios: on an MLP scenario task the initialization seed equals B0's and the noise key differs from B0's only in
    the scenario field; on an LR scenario task the noise scope equals B0's;
  * hashed inputs: design_checked returns the design file only when its SHA-256 equals the expected one
    (constants.DESIGN_SHA256 by default) and its schema is DESIGN_SCHEMA; refuse_test_hooks raises while either entries
    hook is set;
  * scripts/make_seed_table.py: writes the seed rows (blocks up to max(N, scenario N)) and the bootstrap rows of the
    evaluation seed root, equal to seed_rows; refuses a second write, an output inside the repository, a changed design
    file and a set test hook; its command line refuses a design file other than the evaluation's.
"""

import copy
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fedsift import constants as K
from fedsift import attacks as A
from fedsift import fits as E
from fedsift import noise as N
from fedsift import runner as RU
from fedsift import protocol as P
from fedsift import seeds as SS
from fedsift import search as SE
from fedsift.config import ConfigError
from fedsift.constants import EVALUATION_SEED_ROOT
import make_seed_table as ST

REPO = Path(__file__).resolve().parents[1]

H1 = "0123456789abcdef" * 4
H2 = "f" * 63 + "0"
H1_LAST = H1[:-1] + "e"
R1, R2 = K.SEED_ROOT_PREFIX + H1, K.SEED_ROOT_PREFIX + H2   # the seed roots of H1 and H2
FEDSIFT_ARM = "fedsift"
NO_SCREENING_ARM = "fedsift-no-screening"


def own_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def evaluation_task(seed_root, dataset, kind, arm, *, epsilon=8.0, scenario=None, rep=None, fold=0, block=0, stage="formal",
            candidate=0, **extra):
    root = SS.root_tag(seed_root)
    run_tag = P.campaign_tag(root, dataset, kind, None if kind.endswith("reference") else epsilon, scenario)
    t = dict(run_tag=run_tag, seed_tag=root, dataset=dataset, arm=arm, stage=stage, scenario=scenario or "B0",
             fold=fold, block=block, candidate=candidate, epsilon=None if kind.endswith("reference") else epsilon)
    if dataset in P.LR_DATASETS:
        t["rep"] = 0 if rep is None else rep
    t.update(extra)
    return t


def other_task(dataset, arm, *, run_tag="test-search-tag", stage="formal", rep=None, **extra):
    t = dict(run_tag=run_tag, dataset=dataset, arm=arm, stage=stage, scenario="B0", fold=1, block=2, candidate=0,
             epsilon=8.0)
    if dataset in P.LR_DATASETS:
        t["rep"] = 0 if rep is None else rep
    t.update(extra)
    return t


def config_of(dataset, arm, scenario="B0", stage="formal"):
    return copy.deepcopy(SE.candidate_configs(dataset, arm, epsilon=8.0, scenario=scenario, stage=stage)[0]["config"])


class SeedStrings(unittest.TestCase):
    def test_hand_written_strings(self):
        self.assertEqual(SS.root_tag(H1), R1)
        self.assertEqual(SS.root_tag(H2), R2)
        t = evaluation_task(H1, "clinical", "b0", FEDSIFT_ARM, fold=3, block=17)
        seeds = RU.task_seeds(t)
        self.assertEqual(seeds["init_string"],
                         f"fedsift-init|{R1}|clinical|fold3|block17")
        self.assertEqual(seeds["search_string"],
                         f"fedsift-search|{R1}|clinical|fold3")
        t = evaluation_task(H2, "pima", "ablations", P.ABLATION_ARMS[0], rep=2, fold=4, block=9)
        seeds = RU.task_seeds(t)
        self.assertEqual(seeds["init_string"],
                         f"fedsift-init|{R2}|pima|fold4|block9")
        self.assertEqual(seeds["search_string"],
                         f"fedsift-search|{R2}|pima|rep2|fold4|block9")
        for kind in ("init", "search"):
            self.assertEqual(seeds[kind], own_seed(seeds[f"{kind}_string"]))
        self.assertEqual(SS.bootstrap_seed_string(H1, "survey", "record_group"),
                         f"fedsift-bootstrap|{R1}|survey|record_group")
        self.assertEqual(SS.bootstrap_seed_string(H2, "brfss2025", "record_group"),
                         f"fedsift-bootstrap|{R2}|brfss2025|record_group")
        self.assertEqual(SS.bootstrap_seed_string(H2, "debrecen", "attack"),
                         f"fedsift-bootstrap|{R2}|debrecen|attack")
        self.assertEqual(SS.bootstrap_seed(H2, "debrecen", "attack"), own_seed(SS.bootstrap_seed_string(H2, "debrecen", "attack")))
        self.assertEqual(SS.attack_study(H1), f"fedsift-attack|{R1}")

    def test_last_digit_changes_every_seed(self):
        for dataset in P.DATASETS:
            a = RU.task_seeds(evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, fold=2, block=5))
            b = RU.task_seeds(evaluation_task(H1_LAST, dataset, "b0", FEDSIFT_ARM, fold=2, block=5))
            self.assertNotEqual(a["init"], b["init"])
            self.assertNotEqual(a["search"], b["search"])
            for purpose in P.BOOTSTRAP_PURPOSES:
                self.assertNotEqual(SS.bootstrap_seed(H1, dataset, purpose), SS.bootstrap_seed(H1_LAST, dataset, purpose))
            rows_a, digest_a = SS.seed_rows(SS.root_tag(H1), dataset, P.OUTER_FOLDS, 3)
            rows_b, digest_b = SS.seed_rows(SS.root_tag(H1_LAST), dataset, P.OUTER_FOLDS, 3)
            self.assertTrue(all(x["seed_uint64"] != y["seed_uint64"] for x, y in zip(rows_a, rows_b)))
            self.assertNotEqual(digest_a, digest_b)
        self.assertNotEqual(SS.attack_study(H1), SS.attack_study(H1_LAST))

    def test_bad_hashes_refused(self):
        for bad in (H1.upper(), H1[:-1], H1 + "0", "g" * 64, "", None, 7):
            with self.assertRaises(SS.SeedInputError):
                SS.root_tag(bad)
        self.assertEqual(SS.seed_root_of(SS.root_tag(H1)), H1)
        for tag in (P.campaign_tag(SS.root_tag(H1), "clinical", "b0", 8.0), K.SEED_ROOT_PREFIX + H1[:-1], K.SEED_ROOT_PREFIX + H1.upper(),
                    "test-search-tag", K.SEED_ROOT_PREFIX, None):
            self.assertIsNone(SS.seed_root_of(tag))


class Sharing(unittest.TestCase):
    def tasks(self, dataset, rep, fold, block):
        out = []
        for eps in P.BUDGETS:
            out.append(evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, epsilon=eps, rep=rep, fold=fold, block=block))
            out.append(evaluation_task(H1, dataset, "b0", "dp-fedavg", epsilon=eps, rep=rep, fold=fold, block=block))
            out.append(evaluation_task(H1, dataset, "controls", "min-public-loss-control", epsilon=eps, rep=rep, fold=fold, block=block,
                               **({"draw": 1} if dataset in P.MLP_DATASETS else {})))
            out.append(evaluation_task(H1, dataset, "ablations", P.ABLATION_ARMS[1], epsilon=eps, rep=rep, fold=fold, block=block))
            out.append(evaluation_task(H1, dataset, "scenario", FEDSIFT_ARM, epsilon=eps, scenario="B2", rep=rep, fold=fold, block=block))
            out.append(evaluation_task(H1, dataset, "attack", FEDSIFT_ARM, epsilon=eps, rep=rep, fold=fold, block=block,
                               attack="sign_flip/3"))
            if dataset in P.CURVATURE_FULL_DATASETS:
                out.append(evaluation_task(H1, dataset, "curvfull", P.CURVATURE_FULL, epsilon=eps, rep=rep, fold=fold,
                                   block=block))
        out.append(evaluation_task(H1, dataset, "reference", P.FEDAVG, rep=rep, fold=fold, block=block))
        out.append(evaluation_task(H1, dataset, "scenario_reference", P.FEDAVG, scenario="B3", rep=rep, fold=fold, block=block))
        out.append(evaluation_task(H1, dataset, "attack_reference", P.FEDAVG, rep=rep, fold=fold, block=block,
                           attack="label_flip/0"))
        return out

    def test_one_seed_set_per_block(self):
        root = SS.root_tag(H1)
        for dataset in P.DATASETS:
            rep = 1 if dataset in P.LR_DATASETS else None
            tasks = self.tasks(dataset, rep, 2, 6)
            seeds = [RU.task_seeds(t) for t in tasks]
            self.assertEqual(len({s["init"] for s in seeds}), 1, dataset)
            self.assertEqual(len({s["search"] for s in seeds}), 1, dataset)
            for t, s in zip(tasks, seeds):
                self.assertTrue(SS.is_evaluation_task(t))
                for kind in ("init_string", "search_string"):
                    self.assertEqual(s[kind].split("|")[1], root)
                    self.assertNotIn(t["run_tag"], s[kind])
            self.assertEqual(len({RU.task_id(t) for t in tasks}), len(tasks))
            self.assertGreaterEqual(len({t["run_tag"] for t in tasks}), 9)

    def test_repetitions_and_blocks(self):
        for dataset in P.LR_DATASETS:
            init = {RU.task_seeds(evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, rep=r, fold=3, block=4))["init"] for r in P.LR_REPS}
            self.assertEqual(len(init), 1)
            search = {RU.task_seeds(evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, rep=r, fold=3, block=b))["search"]
                      for r in P.LR_REPS for b in range(4)}
            self.assertEqual(len(search), 12)
        for dataset in P.MLP_DATASETS:
            search = {RU.task_seeds(evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, fold=3, block=b))["search"] for b in range(6)}
            self.assertEqual(len(search), 1)
            self.assertNotIn("block", RU.task_seeds(evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, fold=3, block=5))["search_string"])
            folds = {RU.task_seeds(evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, fold=f, block=0))["search"] for f in P.OUTER_FOLDS}
            self.assertEqual(len(folds), 5)

    def test_bootstrap(self):
        seen = {}
        for purpose in P.BOOTSTRAP_PURPOSES:
            for dataset in SS.BOOTSTRAP_DATASETS[purpose]:
                text = SS.bootstrap_seed_string(H1, dataset, purpose)
                self.assertEqual(text.split("|"), ["fedsift-bootstrap", SS.root_tag(H1), dataset, purpose])
                for word in ("fold", "block", "rep", "arm", "fedsift", "native"):
                    self.assertNotIn(word, text.replace("fedsift-bootstrap", ""))
                seen[(dataset, purpose)] = SS.bootstrap_seed(H1, dataset, purpose)
        self.assertEqual(len(set(seen.values())), len(seen))
        self.assertEqual(len(seen), 9)
        for dataset in P.DATASETS:
            self.assertNotEqual(seen[(dataset, "record_group")], seen[(dataset, "attack")])
        for bad in (("brfss2025", "attack"), ("pima", "membership"), ("mars", "record_group")):
            with self.assertRaises(SS.SeedInputError):
                SS.bootstrap_seed(H1, *bad)

    def test_attack_study_feeds_attack_seed(self):
        study = SS.attack_study(H1)
        data = {"dataset": "pima", "outer_repeat": 1, "outer_fold": 2}
        a = A.attack_seed(data, "membership", study)
        self.assertEqual(a, A.attack_seed(dict(data), "membership", study))
        self.assertNotEqual(a, A.attack_seed(data, "membership", SS.attack_study(H1_LAST)))


class TaskFields(unittest.TestCase):
    def test_draw(self):
        cfg = config_of("clinical", "uniform-sift")
        base = evaluation_task(H1, "clinical", "b0", "uniform-sift", draw=0)
        keys, ids = set(), set()
        for d in range(3):
            t = dict(base, draw=d)
            self.assertEqual(RU.task_seeds(t), RU.task_seeds(base))
            self.assertEqual(RU.seed_view(t)["draw"], d)
            keys.add(json.dumps(N.noise_key(t, cfg, 0), sort_keys=True))
            ids.add(RU.task_id(t))
        self.assertEqual(len(keys), 3)
        self.assertEqual(len(ids), 3)
        nodraw = {k: v for k, v in base.items() if k != "draw"}
        self.assertNotIn(json.dumps(N.noise_key(nodraw, cfg, 0), sort_keys=True), keys)
        refused = [dict(base, draw=3), dict(base, draw=-1), dict(base, draw=True), dict(base, draw="1"),
                   dict(base, arm="dp-fedavg"),
                   dict(base, stage="search"),
                   other_task("clinical", "uniform-sift", draw=0),
                   evaluation_task(H1, "pima", "b0", "uniform-sift", draw=0),
                   evaluation_task(H1, "clinical", "controls", "full-step-control", draw=1)]
        for t in refused:
            with self.assertRaises(ConfigError, msg=str(t)):
                RU.normalize_task(t)
        RU.normalize_task(evaluation_task(H1, "survey", "controls", "min-public-loss-control", draw=2))

    def test_attack(self):
        for dataset, arm in (("survey", FEDSIFT_ARM), ("pima", "dp-fedavg")):
            cfg = config_of(dataset, arm)
            clean = evaluation_task(H1, dataset, "b0", arm, block=3)
            for unit in P.attack_units():
                t = evaluation_task(H1, dataset, "attack", arm, block=3, attack=unit)
                self.assertNotEqual(RU.task_id(t), RU.task_id(clean))
                self.assertNotIn("attack", RU.seed_view(t))
                self.assertEqual(RU.task_seeds(t), RU.task_seeds(clean))
                self.assertEqual(E.lr_noise_scope(t), E.lr_noise_scope(clean))
                if dataset in P.MLP_DATASETS:
                    self.assertEqual(N.noise_key(t, cfg, 2), N.noise_key(clean, cfg, 2))
            self.assertEqual(len({RU.task_id(evaluation_task(H1, dataset, "attack", arm, attack=u)) for u in P.attack_units()}), 10)
        for t in (other_task("survey", FEDSIFT_ARM, attack="label_flip/0"),
                  evaluation_task(H1, "survey", "attack", FEDSIFT_ARM, attack="label_flip/5"),
                  evaluation_task(H1, "survey", "attack", FEDSIFT_ARM, attack="noise/0"),
                  evaluation_task(H1, "survey", "attack", FEDSIFT_ARM, attack=3),
                  evaluation_task(H1, "survey", "attack", FEDSIFT_ARM, attack="label_flip/0", stage="search")):
            with self.assertRaises(ConfigError, msg=str(t)):
                RU.normalize_task(t)

    def test_tags(self):
        good = evaluation_task(H1, "clinical", "b0", FEDSIFT_ARM)
        RU.normalize_task(good)
        RU.normalize_task(dict(good, run_tag=SS.root_tag(H1), seed_tag=None))   # the root itself
        bad = [dict(good, seed_tag=None),                                          # campaign tag without its root
               dict(good, seed_tag=SS.root_tag(H2)),                               # a foreign root
               dict(good, seed_tag="test-search-tag"),
               dict(good, seed_tag=K.SEED_ROOT_PREFIX + H1[:-1]),                               # truncated root
               dict(good, run_tag=K.SEED_ROOT_PREFIX + H1[:-1] + "-clinical-b0-eps8", seed_tag=K.SEED_ROOT_PREFIX + H1[:-1]),
               dict(good, run_tag=K.SEED_ROOT_PREFIX + H1.upper() + "-clinical-b0-eps8"),
               dict(good, run_tag=K.SEED_ROOT_PREFIX + "tag", seed_tag=None),
               dict(good, run_tag="test-other-tag")]                                 # a search tag under a seed root
        for t in bad:
            with self.assertRaises(ConfigError, msg=str(t)):
                RU.normalize_task(t)

    def test_other_tasks_keep_their_keys(self):
        for dataset in P.DATASETS:
            t = other_task(dataset, "dp-fedavg")
            n = RU.normalize_task(t)
            self.assertEqual(set(n), set(t))
            self.assertFalse(SS.is_evaluation_task(t))
            self.assertEqual(RU.seed_view(dict(t, seed_tag="test-calibration-tag"))["run_tag"], "test-calibration-tag")
        self.assertEqual(RU.SEED_ROOT_PREFIX, SS.SEED_ROOT_PREFIX)
        self.assertEqual(SS.TEST_HOOK_ENVS, (E.TEST_SOURCE_ENV, E.TEST_RECORDS_ENV))


class NoiseOwner(unittest.TestCase):
    def test_each_arm_owns_its_streams(self):
        for dataset in P.MLP_DATASETS:
            cfg_f, cfg_n = config_of(dataset, FEDSIFT_ARM), config_of(dataset, NO_SCREENING_ARM)
            evaluation_f, evaluation_n = evaluation_task(H1, dataset, "b0", FEDSIFT_ARM), evaluation_task(H1, dataset, "ablations", NO_SCREENING_ARM)
            self.assertEqual(N.task_stream_owner(evaluation_f, cfg_f), K.NOISE_OWNER[FEDSIFT_ARM])
            self.assertEqual(N.task_stream_owner(evaluation_n, cfg_n), K.NOISE_OWNER[NO_SCREENING_ARM])
            for k in range(5):
                self.assertNotEqual(N.noise_key(evaluation_f, cfg_f, k), N.noise_key(evaluation_n, cfg_n, k))
            p_f = E.calibration_noise_key(dict(evaluation_f, stage=K.CALIBRATION_STAGE), cfg_f)
            p_n = E.calibration_noise_key(dict(evaluation_n, stage=K.CALIBRATION_STAGE), cfg_n)
            self.assertNotEqual(p_f, p_n)
            self.assertEqual(p_f[0], p_n[0])   # the same task fields; only the owner differs
            # every arm of the dataset draws its own stream for the same task fields
            owners = {N.task_stream_owner(evaluation_task(H1, dataset, "b0", a), dict(cfg_f, arm=a)) for a in P.evaluation_arms(dataset)}
            self.assertEqual(owners, {K.NOISE_OWNER[a] for a in P.evaluation_arms(dataset)})
            self.assertEqual(len(owners), len(P.evaluation_arms(dataset)))
        with self.assertRaises(ValueError):
            N.task_stream_owner(evaluation_task(H1, "clinical", "b0", FEDSIFT_ARM), config_of("clinical", NO_SCREENING_ARM))

    def test_scenarios(self):
        for dataset in P.MLP_DATASETS:
            b0 = evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, fold=1, block=4)
            cfg_b0 = config_of(dataset, FEDSIFT_ARM)
            for scenario in P.SCENARIOS:
                sc = evaluation_task(H1, dataset, "scenario", FEDSIFT_ARM, scenario=scenario, fold=1, block=4)
                cfg_sc = config_of(dataset, FEDSIFT_ARM, scenario=scenario)
                self.assertEqual(RU.task_seeds(sc)["init"], RU.task_seeds(b0)["init"])
                kb, ks = N.noise_key(b0, cfg_b0, 0), N.noise_key(sc, cfg_sc, 0)
                self.assertEqual(kb[1:], ks[1:])
                diff = {k for k in set(kb[0]) | set(ks[0]) if kb[0].get(k) != ks[0].get(k)}
                self.assertEqual(diff, {"scenario"})
        for dataset in P.LR_DATASETS:
            b0 = evaluation_task(H1, dataset, "b0", FEDSIFT_ARM, rep=2, fold=1, block=4)
            for scenario in P.SCENARIOS:
                sc = evaluation_task(H1, dataset, "scenario", FEDSIFT_ARM, scenario=scenario, rep=2, fold=1, block=4)
                self.assertEqual(E.lr_noise_scope(sc), E.lr_noise_scope(b0))
                self.assertEqual(E.lr_noise_scope(sc)["study"], SS.root_tag(H1))
                self.assertEqual(E.lr_noise_scope(sc)["seed"], 4)
                self.assertEqual(RU.task_seeds(sc), RU.task_seeds(b0))


def write_inputs(folder, *, design_file=None):
    """A synthetic evaluation design file. Returns (design path, its SHA-256)."""
    folder = Path(folder)
    design_file = design_file if design_file is not None else {"schema": P.DESIGN_SCHEMA, "datasets": {
        "pima": {"n": {"value": 90}}, "debrecen": {"n": {"value": 15}}, "clinical": {"scenario_n": {"value": 10}}}}
    design_path = folder / "design.json"
    design_path.write_bytes((json.dumps(design_file, sort_keys=True) + "\n").encode("utf-8"))
    return design_path, hashlib.sha256(design_path.read_bytes()).hexdigest()


class HashedInputs(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fedsift_seeds_"))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def sub(self, name):
        p = self.dir / name
        p.mkdir()
        return p

    def test_design_checked(self):
        design_path, sha = write_inputs(self.sub("ok"))
        design_file = SS.design_checked(design_path, sha)
        self.assertEqual(P.n_blocks("pima", design_file), 90)
        with self.assertRaises(SS.SeedInputError):
            SS.design_checked(design_path)   # the synthetic file is not the evaluation's design file
        design_path.write_bytes(design_path.read_bytes().replace(b"90", b"91"))
        with self.assertRaises(SS.SeedInputError):
            SS.design_checked(design_path, sha)
        design_path, sha = write_inputs(self.sub("schema"), design_file={"schema": "other", "datasets": {}})
        with self.assertRaises(SS.SeedInputError):
            SS.design_checked(design_path, sha)

    def test_refuse_test_hooks(self):
        saved = {k: os.environ.pop(k) for k in SS.TEST_HOOK_ENVS if k in os.environ}
        try:
            SS.refuse_test_hooks()
            for name in SS.TEST_HOOK_ENVS:
                os.environ[name] = "x:y"
                with self.assertRaises(SS.SeedInputError):
                    SS.refuse_test_hooks()
                del os.environ[name]
        finally:
            os.environ.update(saved)


class SeedTableScript(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fedsift_seed_table_"))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_write_once(self):
        design_path, sha = write_inputs(self.dir)
        h = EVALUATION_SEED_ROOT
        out = self.dir / "run" / "make_seed_table.csv"
        result = ST.write_table(design_path, out, sha)
        with open(out, encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        root = SS.root_tag(h)
        design_file = SS.design_checked(design_path, sha)
        expected = []
        for dataset in P.DATASETS:
            blocks = max(P.n_blocks(dataset, design_file), P.scenario_n(dataset, design_file))
            expected += SS.seed_rows(root, dataset, P.OUTER_FOLDS, blocks)[0]
        boot = [r for r in rows if r["kind"].startswith("bootstrap_")]
        self.assertEqual(rows[:len(expected)], expected)
        self.assertEqual(len(boot), 9)
        self.assertEqual(len(rows), len(expected) + 9)
        self.assertEqual(result["rows"], len(rows))
        self.assertEqual(result["file_sha256"], hashlib.sha256(out.read_bytes()).hexdigest())
        blocks = {d: max(int(r["block"]) for r in rows if r["dataset"] == d and r["block"] != "") + 1 for d in P.DATASETS}
        self.assertEqual(blocks, {"clinical": 40, "survey": 20, "pima": 90, "debrecen": 20})
        for r in boot:
            self.assertEqual(int(r["seed_uint64"]), SS.bootstrap_seed(h, r["dataset"], r["kind"][len("bootstrap_"):]))
        with self.assertRaises(FileExistsError):
            ST.write_table(design_path, out, sha)
        with self.assertRaises(SS.SeedInputError):
            ST.write_table(design_path, REPO / "seed_table_test.csv", sha)
        self.assertFalse((REPO / "seed_table_test.csv").exists())
        os.environ[E.TEST_RECORDS_ENV] = "synthetic_records:records"
        try:
            with self.assertRaises(SS.SeedInputError):
                ST.write_table(design_path, self.dir / "hooked.csv", sha)
        finally:
            del os.environ[E.TEST_RECORDS_ENV]
        design_path.write_bytes(design_path.read_bytes().replace(b"15", b"16"))
        with self.assertRaises(SS.SeedInputError):
            ST.write_table(design_path, self.dir / "other.csv", sha)

    def test_command_line(self):
        """The command line checks the design file against constants.DESIGN_SHA256: a synthetic file is refused."""
        design_path, _ = write_inputs(self.dir)
        out = self.dir / "cli.csv"
        env = {k: v for k, v in os.environ.items() if k not in SS.TEST_HOOK_ENVS}
        env["PYTHONPATH"] = str(REPO / "src")
        done = subprocess.run([sys.executable, str(REPO / "scripts" / "make_seed_table.py"), "--design",
                               str(design_path), "--out", str(out)],
                              capture_output=True, text=True, env=env, cwd=str(REPO))
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("differs from", done.stderr)
        self.assertFalse(out.exists())

