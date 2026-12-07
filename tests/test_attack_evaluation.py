"""test_attack_evaluation: the attack runner and the attack analysis (paper Section 5.4) on synthetic data.

Every fit runs the real fit-entry code on tests/synthetic_source.py, which reads no record; the seed root is a dummy
hash ("ab" * 32).

Pass conditions:
  * attacked fit path: with attack None, attack_evaluation.attacked_fit_on equals fits.fit_on bit for bit (every
    array; the metadata with timing fields removed) on synthetic LR splits (Pima: FedSift, DP-FedAvg, the full-step
    control, FedAvg) and MLP splits (Survey: FedSift, DP-FedAvg; Clinical: FedSift); an attacked unit under the attack
    campaign's run tag with attack None equals the clean fit under the B0 run tag when both carry the same seed tag
    (seeds and noise follow the seed view; the MLP secure-sum session follows the attack run tag and its masks
    cancel), and a unit of another root (built under that root's own campaign tag) gets other noise; the runner
    entry attack_evaluation:fit (through the test source of the fit entries) equals attacked_fit_on; seeds other
    than the clean task's, a non-formal task, an unknown unit and a node without a unit are refused;
    fits.client_source is restored after every call;
  * one client changed: on LR, every client's message of an attacked source equals the clean source's except the
    attacked client's, whose message equals a clean client's on labels 1 - y (label flip) or -3 times the clean
    message (sign flip), and the noise draws are equal; on the MLP, the attacked position holds an AttackedMLPClient
    of the unit's kind, every client keeps the clean noise key, the sign-flip client's training message is -3 times
    the clean one and the label-flip client's role-1 labels are 1 - y while its features stay;
  * threshold: an attacked fit's primary threshold is threshold.threshold_from_config on its own V_sel
    probabilities; the attacked model differs from the clean model;
  * attack data: members are the private client records, non-members the test fold, no row or group on both sides,
    the public pool is V_ctrl; LR features are the split's features without the bias column; MLP features equal the
    inputs an MLPClient trains on (its role-1 features after configure); a group on both sides is refused;
    reconstruction refuses an MLP target; every target of a split is attacked on the same membership sample, and
    another fold gives another sample;
  * loss increase: equals attacks.paired_loss_increase on completed pairs; a failed attacked fit is scored at the
    loss cap; an attacked unit and a clean fit of another block, of another seed root or with another configuration
    SHA-256 are refused; run_attack_reads.attack_targets refuses an attack node of another seed root even when a
    clean fit with the same other fields exists, and accepts the same node under the run's root;
  * attribution: Holm's adjusted p-values on a known case; on planted block increases the rule marks exactly the
    planted positions (larger, smaller, significant below Delta_m/2), and a significant member with
    Delta_m/2 <= |d| < Delta_m counts as larger (the size rule is Delta_m/2, not Delta_m); a planted member with
    p about 0.004 passes Holm over the 5 positions of its budget and fails Holm over the 15 (position, budget)
    pairs; a missing budget is refused; the summary sentence counts smaller and larger cells and names every larger
    cell;
  * plan: attack_plan covers every attacked arm at every budget (FedAvg once, uncharged), each unit charged at its
    target's epsilon, and its row count equals protocol.design_rows' attack fits at indicative design values and
    after a design reduction; the clean item of each attacked arm is read from the protocol table;
  * campaign layout: run_attack_reads.load_fit reads what runner.execute_task writes (arrays, configuration and test
    metrics equal the fit's), reports a fit with a failure record as failed, and refuses a node that never started;
  * pooled metrics: PooledROC with unit weights equals attacks.roc_auc_score, the harness's TPR at FPR 1% and 5%
    and its maximum advantage (max TPR - FPR) on scores with ties; integer weights equal the duplicated sample;
    zero weights equal dropping the records; GroupBootstrap repeats its draws for one seed and keeps every
    stratum's size;
  * scripts end to end (Pima, 2 blocks, fold 0, repetition 0): run_attack_reads.run_reads writes one sample, 20
    membership and 20 reconstruction reads; analyze_attacks.run_analysis pairs 200 units (one failed attacked
    unit scored at the cap), writes 2 attribution and 2 control families of 15, 20 membership rows, 36 pairwise
    contrasts and 10 reconstruction rows; a second run into the same folder is refused; a missing budget is refused.
"""

import copy
import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path


import numpy as np

from fedsift import attacks as A
from fedsift import fits as E
from fedsift import runner as RU
from fedsift import attack_evaluation as SA
from fedsift import protocol as P
from fedsift import search as SE
from fedsift.constants import CALIBRATION_STAGE, SEED_ROOT_PREFIX
from fedsift.public_reference import CalibrationResult
import synthetic_source as SRC

ROOT = SEED_ROOT_PREFIX + "ab" * 32
OTHER_ROOT = SEED_ROOT_PREFIX + "cd" * 32   # a second dummy seed root
INDICATIVE = {"datasets": {"pima": {"n": {"value": 90}}, "debrecen": {"n": {"value": 15}},
                           "clinical": {"scenario_n": {"value": 10}}}}


def strip_timing(value):
    if isinstance(value, dict):
        return {k: strip_timing(v) for k, v in value.items() if "seconds" not in k}
    if isinstance(value, list):
        return [strip_timing(v) for v in value]
    return value


def make_task(dataset, arm, config, item="b0", block=0, fold=0, rep=0, attack=None, root=ROOT):
    eps = config["accounting"]["epsilon"] if config["record_clipping"]["private"] else None
    t = dict(run_tag=P.campaign_tag(root, dataset, item, eps), seed_tag=root, dataset=dataset, arm=arm,
             stage="formal", scenario="B0", fold=fold, block=block, candidate=0, epsilon=eps)
    if dataset in P.LR_DATASETS:
        t["rep"] = rep
    t = RU.normalize_task(t)
    if attack is not None:
        t["attack"] = attack
    return t


_CONFIGS = {}


def formal_config(dataset, arm, eps=8.0):
    key = (dataset, arm, eps)
    if key not in _CONFIGS:
        cfg = SE.candidate_configs(dataset, arm, epsilon=None if arm == P.FEDAVG else eps, scenario="B0")[0]["config"]
        if cfg["server_moments"]["server_learning_rate_source"] == "calibration":
            pt = dict(make_task(dataset, arm, cfg), stage=CALIBRATION_STAGE)
            p = E.calibration_on(pt, cfg, RU.task_seeds(pt), SRC.split(pt, cfg, "none"))
            cfg = CalibrationResult(p["server_learning_rate"]).resolve(cfg)
        _CONFIGS[key] = cfg
    return copy.deepcopy(_CONFIGS[key])


def clean_fit(task, config):
    return E.fit_on(task, config, RU.task_seeds(task), SRC.split(task, config, "outer_test"))


def attacked(task, config, unit):
    clean = SA.clean_task(task)
    return SA.attacked_fit_on(task, config, RU.task_seeds(clean), SRC.split(clean, config, "outer_test"), unit)


def groups_for(dataset, rep=0, folds=(0,)):
    out = {}
    for f in folds:
        d = SRC.development(dataset, rep, f)
        out.update({int(r): f"d{int(r) // 2}" for r in d["rows"]})
        out.update({int(r): f"t{int(r) // 2}" for r in d["test_rows"]})
    return out


def view(task, config, arrays, metadata, status="completed"):
    return dict(task=task, task_id=RU.task_id(SA.clean_task(task)), status=status, config=config,
                config_sha256=RU.config_sha256(config), metadata=metadata, arrays=arrays)


class AttackedFitPath(unittest.TestCase):
    def assert_same_fit(self, a, b):
        (arr_a, meta_a), (arr_b, meta_b) = a, b
        self.assertEqual(sorted(arr_a), sorted(arr_b))
        for k in arr_a:
            x, y = np.asarray(arr_a[k]), np.asarray(arr_b[k])
            self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), k)
            self.assertTrue(np.array_equal(x, y), k)
        self.assertEqual(json.dumps(strip_timing(meta_a), sort_keys=True),
                         json.dumps(strip_timing(meta_b), sort_keys=True))

    def test_attack_none_equals_clean_fit(self):
        cases = [("pima", a) for a in (P.CLAIMANT, P.NATIVE_DP_FEDAVG, "full-step-control", P.FEDAVG)] + \
                [("survey", P.CLAIMANT), ("survey", P.NATIVE_DP_FEDAVG), ("clinical", P.CLAIMANT)]
        for dataset, arm in cases:
            with self.subTest(dataset=dataset, arm=arm):
                cfg = formal_config(dataset, arm)
                t = make_task(dataset, arm, cfg, item=SA.TARGET_ITEM[arm])
                previous = E.client_source
                self.assert_same_fit(attacked(t, cfg, None), clean_fit(t, cfg))
                self.assertIs(E.client_source, previous)

    def test_campaign_tag_does_not_enter_the_fit(self):
        for dataset in ("pima", "survey"):
            cfg = formal_config(dataset, P.CLAIMANT)
            b0 = make_task(dataset, P.CLAIMANT, cfg, item="b0")
            unit_task = make_task(dataset, P.CLAIMANT, cfg, item="attack")
            self.assertNotEqual(b0["run_tag"], unit_task["run_tag"])
            arrays_a, _ = attacked(unit_task, cfg, None)
            arrays_b, _ = clean_fit(b0, cfg)
            for k in ("initial", "final", "noisy_deltas", "test_probabilities"):
                self.assertTrue(np.array_equal(arrays_a[k], arrays_b[k]), (dataset, k))
            other = make_task(dataset, P.CLAIMANT, cfg, item="attack", root=OTHER_ROOT)
            arrays_c, _ = attacked(other, cfg, None)
            self.assertFalse(np.array_equal(arrays_c["noisy_deltas"], arrays_b["noisy_deltas"]))

    def test_runner_entry_and_refusals(self):
        cfg = formal_config("pima", P.NATIVE_DP_FEDAVG)
        t = make_task("pima", P.NATIVE_DP_FEDAVG, cfg, item="attack", attack="sign_flip/2")
        os.environ[E.TEST_SOURCE_ENV] = "synthetic_source:split"
        try:
            got = SA.fit(t, cfg, RU.task_seeds(SA.clean_task(t)))
            with self.assertRaises(A.AttackError):
                SA.fit(SA.clean_task(t), cfg, RU.task_seeds(SA.clean_task(t)))
        finally:
            del os.environ[E.TEST_SOURCE_ENV]
        self.assertEqual(got[1]["data_source"], SRC.SOURCE)
        self.assert_same_fit(got, attacked(t, cfg, "sign_flip/2"))
        self.assertEqual(got[1]["attack"]["unit"], "sign_flip/2")
        self.assertEqual(got[1]["attack"]["sign_flip_factor"], -3.0)
        split = SRC.split(SA.clean_task(t), cfg, "outer_test")
        wrong = dict(RU.task_seeds(SA.clean_task(t)), init=1)
        for bad in (lambda: SA.attacked_fit_on(t, cfg, wrong, split, "label_flip/0"),
                    lambda: SA.attacked_fit_on(dict(t, stage="search", inner=0), cfg,
                                               RU.task_seeds(SA.clean_task(t)), split, "label_flip/0"),
                    lambda: SA.attacked_fit_on(t, cfg, RU.task_seeds(SA.clean_task(t)), split, "label_flip/5"),
                    lambda: SA.attacked_fit_on(t, cfg, RU.task_seeds(SA.clean_task(t)), split, "scale/1")):
            with self.assertRaises(A.AttackError):
                bad()
        self.assertEqual([SA.parse_attack(u)["client"] for u in P.attack_units()], [0, 1, 2, 3, 4] * 2)
        self.assertIsNone(SA.parse_attack(None))

    def test_lr_one_client_changed(self):
        cfg = formal_config("pima", P.CLAIMANT)
        t = make_task("pima", P.CLAIMANT, cfg)
        split = SRC.split(t, cfg, "outer_test")
        sigmas, accounting = E.fit_sigmas(cfg)
        rng = np.random.default_rng(5)
        w = rng.normal(0, 0.3, cfg["model"]["d"])
        for kind in ("label_flip", "sign_flip"):
            clean = E.client_source(t, cfg, split, accounting["query_limits"])
            unit = SA.parse_attack(f"{kind}/3")
            source = SA.attacked_client_source(E.client_source, t, cfg, split, accounting["query_limits"], unit)
            self.assertEqual(source.attack, {"kind": kind, "client": 3})
            settings = source.settings
            for k, (a, c) in enumerate(zip(source.clients, clean.clients)):
                draw_a, draw_c = source.noise.standard(1, k), clean.noise.standard(1, k)
                self.assertTrue(np.array_equal(draw_a, draw_c))
                got, _ = a.update(w, settings, sigmas[0], draw_a, source.attack)
                want, _ = c.update(w, settings, sigmas[0], draw_c, None)
                if k != 3:
                    self.assertTrue(np.array_equal(got, want), k)
                elif kind == "sign_flip":
                    self.assertTrue(np.array_equal(got, -3.0 * want))
                else:
                    from fedsift.clients_lr import LRClient
                    flipped = LRClient(k, c.x, 1 - c.y, c.reference_count)
                    self.assertTrue(np.array_equal(got, flipped.update(w, settings, sigmas[0], draw_c)[0]))

    def test_mlp_one_client_changed(self):
        from fedsift.clients_mlp import MLPClient

        class Capture:
            def __init__(self, client_id):
                self.client_id = client_id

            def seal(self, integer_value, query, purpose):
                return np.asarray(integer_value).copy()

        cfg = formal_config("survey", P.CLAIMANT)
        t = make_task("survey", P.CLAIMANT, cfg)
        split = SRC.split(t, cfg, "outer_test")
        _, accounting = E.fit_sigmas(cfg)
        clean = E.client_source(t, cfg, split, accounting["query_limits"])
        rng = np.random.default_rng(3)
        params = np.r_[rng.normal(0, 0.05, 16 * 22), rng.normal(0, 0.25, 16), -1.0]   # mlp16_tanh on 21 inputs
        for kind in ("label_flip", "sign_flip"):
            unit = SA.parse_attack(f"{kind}/1")
            source = SA.attacked_client_source(E.client_source, t, cfg, split, accounting["query_limits"], unit)
            for k, (a, c) in enumerate(zip(source.clients, clean.clients)):
                self.assertEqual(a._noise.key, c._noise.key, k)
                self.assertEqual(type(a) is MLPClient, k != 1, k)
            attacked_client = source.clients[1]
            self.assertEqual(attacked_client.attack_kind, kind)
            plain = clean.clients[1]
            np.testing.assert_array_equal(attacked_client._role_data[1][0], plain._role_data[1][0])
            if kind == "label_flip":
                np.testing.assert_array_equal(attacked_client._role_data[1][1], 1.0 - plain._role_data[1][1])
            else:
                np.testing.assert_array_equal(attacked_client._role_data[1][1], plain._role_data[1][1])
                fresh = SA.attacked_client_source(E.client_source, t, cfg, split, accounting["query_limits"], None)
                honest, flipped = fresh.clients[1], source.clients[1]
                honest.mask_key, flipped.mask_key = Capture(1), Capture(1)
                a = honest.training_message(params, A.MLP_MODEL, 8.0, 2.0, "q0")
                b = flipped.training_message(params, A.MLP_MODEL, 8.0, 2.0, "q0")
                self.assertTrue(np.any(a != 0))
                np.testing.assert_array_equal(b, -3 * a)

    def test_threshold_on_own_vsel(self):
        from fedsift import threshold as TH
        from fedsift.screen import probabilities
        for dataset in ("pima", "survey"):
            cfg = formal_config(dataset, P.NATIVE_DP_FEDAVG)
            t = make_task(dataset, P.NATIVE_DP_FEDAVG, cfg, item="attack", attack="label_flip/0")
            arrays, metadata = attacked(t, cfg, "label_flip/0")
            clean_arrays, _ = clean_fit(SA.clean_task(t), cfg)
            self.assertFalse(np.array_equal(arrays["final"], clean_arrays["final"]))
            split = SRC.split(SA.clean_task(t), cfg, "outer_test")
            p_sel = np.asarray(probabilities(np.asarray(arrays["final"]), split.reference.x_sel, cfg["model"]["kind"]))
            want = TH.threshold_from_config(cfg, split.reference.y_sel, p_sel)["threshold"]
            self.assertEqual(metadata["thresholds"]["primary"]["threshold"], want)
            self.assertTrue(np.array_equal(arrays["vsel_probabilities"], p_sel))
            self.assertEqual(metadata["attack"]["kind"], "label_flip")


class AttackDataAndReads(unittest.TestCase):
    def data_for(self, dataset, arm, fold=0, block=0):
        cfg = formal_config(dataset, arm)
        t = make_task(dataset, arm, cfg, block=block, fold=fold)
        arrays, metadata = clean_fit(t, cfg)
        split = SRC.split(t, cfg, "outer_test")
        data = SA.attack_data(split, groups_for(dataset, folds=(fold,)),
                              dict(dataset=dataset, rep=t.get("rep"), fold=fold))
        return t, cfg, split, data, view(t, cfg, arrays, metadata)

    def test_roles_and_feature_form(self):
        from fedsift.clients_mlp import MLPClient
        for dataset in ("pima", "survey"):
            t, cfg, split, data, _ = self.data_for(dataset, P.CLAIMANT)
            members = set()
            for k, (x, y, rows) in enumerate(split.clients):
                role = data["roles"][f"client_{k}"]
                self.assertEqual(role["row_ids"], rows.tolist())
                members.update(role["row_ids"])
                if dataset == "pima":
                    np.testing.assert_array_equal(role["features"], np.asarray(x)[:, :-1])
                else:
                    c = MLPClient.from_arrays(k, "s", x, y, np.ones(len(y), dtype=np.int8),
                                              preparation=split.reference.preparation)
                    np.testing.assert_array_equal(role["features"], c._role_data[1][0])
            test = data["roles"]["outer_test"]
            self.assertEqual(test["row_ids"], split.evaluation[2].tolist())
            self.assertFalse(members & set(test["row_ids"]))
            self.assertEqual(data["public_pool"]["row_ids"], split.reference.ctrl_rows.tolist())
            self.assertEqual(data["model"], "lr" if dataset == "pima" else A.MLP_MODEL)
            bad = dict(groups_for(dataset))
            bad[test["row_ids"][0]] = data["roles"]["client_0"]["group_ids"][0]
            with self.assertRaises(A.AttackError):
                SA.attack_data(split, bad, dict(dataset=dataset, rep=t.get("rep"), fold=0))

    def test_shared_sample_and_reconstruction_scope(self):
        study = "fedsift-attack|" + ROOT
        _, _, _, data_a, target_a = self.data_for("pima", P.CLAIMANT, block=0)
        _, _, _, data_b, target_b = self.data_for("pima", P.NATIVE_DP_FEDAVG, block=1)
        ra, rb = SA.membership_read(target_a, data_a, study), SA.membership_read(target_b, data_b, study)
        self.assertEqual(ra["sample_sha256"], rb["sample_sha256"])
        self.assertNotEqual(ra["variants"]["loss_threshold"]["metrics"], rb["variants"]["loss_threshold"]["metrics"])
        _, _, _, data_c, target_c = self.data_for("pima", P.CLAIMANT, fold=1)
        self.assertNotEqual(SA.membership_read(target_c, data_c, study)["sample_sha256"], ra["sample_sha256"])
        with self.assertRaises(A.AttackError):
            SA.membership_read(target_a, data_c, study)
        rec = SA.reconstruction_read(target_a, data_a, study)
        self.assertEqual(len(rec["per_record"]["record_ids"]), 32)
        self.assertEqual(rec["metrics"]["optimization_failure_rate"], float(np.mean(rec["per_record"]["failure"])))
        _, _, _, data_m, target_m = self.data_for("survey", P.CLAIMANT)
        m = SA.membership_read(target_m, data_m, study)
        self.assertEqual(m["model"], A.MLP_MODEL)
        with self.assertRaises(A.AttackError):
            SA.reconstruction_read(target_m, data_m, study)

    def test_loss_increase(self):
        cfg = formal_config("pima", P.CLAIMANT)
        clean_t = make_task("pima", P.CLAIMANT, cfg)
        unit_t = make_task("pima", P.CLAIMANT, cfg, item="attack", attack="sign_flip/4")
        clean = view(clean_t, cfg, *clean_fit(clean_t, cfg))
        att = view(unit_t, cfg, *attacked(unit_t, cfg, "sign_flip/4"))
        groups = groups_for("pima")
        got = SA.loss_increase(att, clean, groups)
        want = A.paired_loss_increase(clean["arrays"]["test_labels"], att["arrays"]["test_probabilities"],
                                      clean["arrays"]["test_probabilities"],
                                      [groups[int(r)] for r in clean["arrays"]["test_row_ids"]])
        self.assertEqual(got["mean"], want["mean"])
        failed = dict(att, status="failed", arrays=None)
        capped = SA.loss_increase(failed, clean, groups)
        losses = A.record_log_losses(clean["arrays"]["test_labels"], clean["arrays"]["test_probabilities"])
        by_group = {}
        for r, value in zip(clean["arrays"]["test_row_ids"], P.FAILED_FIT_LOG_LOSS - losses):
            by_group.setdefault(groups[int(r)], []).append(value)
        self.assertAlmostEqual(capped["mean"], float(np.mean([np.mean(v) for v in by_group.values()])), places=12)
        self.assertEqual(capped["scored"], "attacked_failed_at_cap")
        other = dict(clean, task=make_task("pima", P.CLAIMANT, cfg, block=1))
        with self.assertRaises(A.AttackError):
            SA.loss_increase(att, other, groups)
        # a clean fit of another seed root with every other field equal (a target key must include the root)
        other_root_task = make_task("pima", P.CLAIMANT, cfg, root=OTHER_ROOT)
        self.assertEqual({k: v for k, v in other_root_task.items() if k not in ("run_tag", "seed_tag")},
                         {k: v for k, v in clean_t.items() if k not in ("run_tag", "seed_tag")})
        with self.assertRaises(A.AttackError):
            SA.loss_increase(att, dict(clean, task=other_root_task), groups)
        # the same task with another configuration SHA-256
        other_cfg_sha = RU.config_sha256(formal_config("pima", P.CLAIMANT, 4.0))
        self.assertNotEqual(other_cfg_sha, clean["config_sha256"])
        with self.assertRaises(A.AttackError):
            SA.loss_increase(att, dict(clean, config_sha256=other_cfg_sha), groups)
        with self.assertRaises(A.AttackError):
            SA.loss_increase(dict(att, config_sha256=other_cfg_sha), clean, groups)

    def test_attack_targets_root(self):
        """run_attack_reads.attack_targets: an attack node of another seed root is refused although a clean target
        with every other field equal exists; the same node under the run's root finds that target."""
        import run_attack_reads as RD
        cfg = formal_config("pima", P.CLAIMANT)
        target = make_task("pima", P.CLAIMANT, cfg)
        tmp = Path(tempfile.mkdtemp(prefix="fedsift_targets_"))

        def campaign(name, nodes):
            path = tmp / name
            path.mkdir()
            manifest = dict(run_tag=name, definition={}, nodes=nodes)
            (path / "CAMPAIGN_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            return path

        try:
            clean_dir = campaign("clean", [dict(node=RU.task_id(target), kind="formal", task=target)])
            for root, refused in ((OTHER_ROOT, True), (ROOT, False)):
                unit = make_task("pima", P.CLAIMANT, cfg, item="attack", attack="sign_flip/0", root=root)
                attack_dir = campaign(f"attack_{root[3:7]}", [dict(node=RU.task_id(SA.clean_task(unit)) + "-sf0",
                                                                   kind="attack_fit", task=unit)])
                if refused:
                    with self.assertRaises(A.AttackError):
                        RD.attack_targets([clean_dir], [attack_dir], ROOT)
                else:
                    found, attacks = RD.attack_targets([clean_dir], [attack_dir], ROOT)
                    self.assertEqual(list(found), [SA.target_key(target)])
                    self.assertEqual(len(attacks), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def planted_increases(dataset, attack, plants, blocks=12, size=1.0):
    """Block increases with FedSift - comparator = planted mean m + z_b (z standardized, SD 1) per member."""
    z = np.linspace(-1, 1, blocks)
    z = (z - z.mean()) / z.std(ddof=1)
    out = {}
    for eps in P.BUDGETS:
        for position in P.MALICIOUS_POSITIONS:
            base = {b: 0.5 + 0.01 * b for b in range(blocks)}
            mean = plants.get((position, eps), 0.0)
            out[(dataset, P.NATIVE_DP_FEDAVG, eps, attack, position)] = base
            out[(dataset, "full-step-control", eps, attack, position)] = dict(base)
            out[(dataset, P.CLAIMANT, eps, attack, position)] = {b: base[b] + mean + size * z[b] for b in base}
    return out


class Attribution(unittest.TestCase):
    def test_holm_known_answer(self):
        got = SA.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
        self.assertEqual({k: round(v["adjusted"], 12) for k, v in got.items()},
                         {"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02})
        self.assertEqual({k for k, v in got.items() if v["reject"]}, {"a", "d"})
        from scipy import stats
        d = np.random.default_rng(1).normal(0.2, 1, 15)
        self.assertAlmostEqual(SA.paired_t_two_sided(d)["p"], float(stats.ttest_1samp(d, 0).pvalue), places=12)

    def test_planted_positions(self):
        n = 12
        big = 20 / math.sqrt(n)
        plants = {(1, 4.0): big, (3, 12.0): -big, (0, 8.0): 0.04 * big}
        inc = planted_increases("pima", "label_flip", plants, n, size=1.0)
        r = SA.attribution(inc, "pima", "label_flip", delta_m=2 * 0.5, comparator=P.NATIVE_DP_FEDAVG)
        self.assertEqual(r["k"], 15)
        outcomes = {(m["position"], m["epsilon"]): m["outcome"] for m in r["members"]}
        self.assertEqual(outcomes[(1, 4.0)], "FedSift larger")
        self.assertEqual(outcomes[(3, 12.0)], "FedSift smaller")
        self.assertEqual(r["counted_larger"], [[1, 4.0]])
        self.assertEqual(r["counted_smaller"], [[3, 12.0]])
        small = SA.attribution(planted_increases("pima", "label_flip", {(2, 8.0): big}, n, size=1.0), "pima",
                               "label_flip", delta_m=2 * 10.0)
        self.assertEqual({(m["position"], m["epsilon"]): m["outcome"] for m in small["members"]}[(2, 8.0)],
                         "significant, below Delta_m/2")
        self.assertEqual(small["counted_larger"], [])
        # a significant member with Delta_m/2 <= |d| < Delta_m counts as larger
        delta_mid = 1.5 * big
        mid = SA.attribution(planted_increases("pima", "label_flip", {(4, 8.0): big}, n, size=1.0), "pima",
                             "label_flip", delta_m=delta_mid)
        member = [m for m in mid["members"] if (m["position"], m["epsilon"]) == (4, 8.0)][0]
        self.assertTrue(member["reject"])
        self.assertTrue(delta_mid / 2 <= abs(member["mean"]) < delta_mid)
        self.assertEqual(mid["size"], P.ATTACK_SIZE_SHARE * delta_mid)
        self.assertEqual(member["outcome"], "FedSift larger")
        self.assertEqual(mid["counted_larger"], [[4, 8.0]])
        control = SA.attribution(inc, "pima", "label_flip", delta_m=1.0, comparator="full-step-control")
        self.assertEqual(control["role"], "control (supplement)")

    def test_family_of_15_not_5(self):
        n = 12
        t = 3.6
        plant = {(2, 8.0): t / math.sqrt(n)}
        r = SA.attribution(planted_increases("debrecen", "sign_flip", plant, n), "debrecen", "sign_flip",
                           delta_m=0.1)
        member = [m for m in r["members"] if (m["position"], m["epsilon"]) == (2, 8.0)][0]
        self.assertLess(member["p"], 0.0045)
        self.assertFalse(member["reject"])
        self.assertEqual(member["outcome"], "not significant")
        per_budget = SA.holm({m["position"]: m["p"] for m in r["members"] if m["epsilon"] == 8.0})
        self.assertTrue(per_budget[2]["reject"], "a per-budget family of 5 would pass this position")
        incomplete = planted_increases("debrecen", "sign_flip", plant, n)
        del incomplete[("debrecen", P.CLAIMANT, 12.0, "sign_flip", 4)]
        with self.assertRaises(A.AttackError):
            SA.attribution(incomplete, "debrecen", "sign_flip", delta_m=0.1)

    def test_setting_summary_sentence(self):
        inc = {}
        for d in ("pima", "survey"):
            for attack in P.MALICIOUS_ATTACKS:
                sign = 1.0 if (d, attack) == ("survey", "sign_flip") else -1.0
                inc.update(planted_increases(d, attack, {(p, e): sign for p in range(5) for e in P.BUDGETS}, 4,
                                             size=0.0))
        r = SA.setting_summary_cells(inc, P.NATIVE_DP_FEDAVG, datasets=("pima", "survey"))
        self.assertEqual((r["smaller"], r["larger"], r["total"]), (9, 3, 12))
        self.assertIn("smaller than DP-FedAvg in 9 of 12", r["sentence"])
        for eps in P.BUDGETS:
            self.assertIn(f"survey sign_flip epsilon {eps:g}", r["sentence"])


class PlanAndPooled(unittest.TestCase):
    def test_attack_plan(self):
        for dataset in P.DATASETS:
            for reduction in (None, 0.75):
                rows = SA.attack_plan(dataset, INDICATIVE, reduction)
                want = sum(r["formal_fits"] for r in P.design_rows(dataset, INDICATIVE, reduction)
                           if r["item"] in ("attack", "attack_reference"))
                self.assertEqual(len(rows), want, (dataset, reduction))
                pairs = {(r["arm"], r["epsilon"]) for r in rows}
                self.assertEqual(pairs, {(a, e) for e in P.BUDGETS for a in P.attacked_arms_all() if a != P.FEDAVG}
                                 | {(P.FEDAVG, None)})
                self.assertTrue(all(r["charge_epsilon"] == r["epsilon"] for r in rows))
                n_a = P.item_blocks("attack", dataset, INDICATIVE, reduction)
                self.assertEqual({r["block"] for r in rows}, set(range(n_a)))
                self.assertEqual({r["target_item"] for r in rows if r["arm"] == "full-step-control"}, {"controls"})

    def test_pooled_roc_equals_harness(self):
        rng = np.random.default_rng(11)
        n = 3000
        y = (rng.random(n) < 0.5).astype(int)
        s = np.round(rng.normal(0, 1, n) + 0.4 * y, 2)          # ties
        roc = SA.PooledROC(y, s, np.arange(n), np.arange(n))
        got = roc.metrics()
        fpr, tpr, _ = A.roc_curve(y, s)
        self.assertEqual(got["auroc"], A.roc_auc_score(y, s))
        self.assertEqual(got["tpr_at_fpr_001"], float(np.max(tpr[fpr <= .01])))
        self.assertEqual(got["tpr_at_fpr_005"], float(np.max(tpr[fpr <= .05])))
        self.assertEqual(got["maximum_advantage"], float(np.max(tpr - fpr)))
        self.assertIn("maximum_advantage", SA.MEMBERSHIP_METRICS)
        w = rng.integers(0, 4, n)
        weighted = roc.metrics(w[np.argsort(s, kind="mergesort")[::-1]])
        keep = np.repeat(np.arange(n), w)
        expanded = SA.PooledROC(y[keep], s[keep], np.arange(len(keep)), np.arange(len(keep))).metrics()
        for k in ("auroc", "tpr_at_fpr_001", "tpr_at_fpr_005", "maximum_advantage"):
            self.assertAlmostEqual(weighted[k], expanded[k], places=12)
        counts = np.r_[np.zeros(10, dtype=int), np.ones(n - 10, dtype=int)]
        replicate = roc.replicate(counts)
        dropped = SA.PooledROC(y[10:], s[10:], np.arange(n - 10), np.arange(n - 10)).metrics()
        for k in ("auroc", "maximum_advantage"):
            self.assertAlmostEqual(replicate[k], dropped[k], places=12)

    def test_target_items_from_protocol(self):
        self.assertEqual(SA.TARGET_ITEM, {**{a: "b0" for a in P.ATTACKED_PRIVATE_ARMS},
                                          **{a: "controls" for a in P.ATTACK_CONTROL_ARMS}, P.FEDAVG: "reference"})

    def test_load_fit_on_runner_layout(self):
        """run_attack_reads.load_fit reads what runner.execute_task writes: a completed fit, a failed fit (failure
        record) and a node that never started (refused)."""
        import run_attack_reads as RD
        cfg = formal_config("pima", P.CLAIMANT)
        tasks = [make_task("pima", P.CLAIMANT, cfg, block=b) for b in range(3)]
        arrays, metadata = clean_fit(tasks[0], cfg)

        def failing(task, config, seeds):
            raise FloatingPointError("synthetic failure")

        tmp = Path(tempfile.mkdtemp(prefix="fedsift_layout_"))
        try:
            RU.execute_task(tasks[0], cfg, tmp / "run", lambda t, c, s: (arrays, metadata))
            RU.execute_task(tasks[1], cfg, tmp / "run", failing)
            nodes = [dict(node=RU.task_id(t), kind="formal", task=t) for t in tasks]
            got = RD.load_fit(tmp, nodes[0])
            self.assertEqual(got["status"], "completed")
            self.assertEqual(got["config_sha256"], RU.config_sha256(cfg))
            self.assertEqual(sorted(got["arrays"]), sorted(arrays))
            for k in arrays:
                self.assertTrue(np.array_equal(got["arrays"][k], arrays[k]), k)
            self.assertEqual(got["metadata"]["test"], metadata["test"])
            self.assertEqual(RD.load_fit(tmp, nodes[1])["status"], "failed")
            with self.assertRaises(A.AttackError):
                RD.load_fit(tmp, nodes[2])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_group_bootstrap(self):
        strata = {f"g{i}": ("pos1" if i % 3 == 0 else "pos0") for i in range(50)}
        b1, b2 = SA.GroupBootstrap(strata, 99, 5), SA.GroupBootstrap(strata, 99, 5)
        draws1, draws2 = list(b1.draws()), list(b2.draws())
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(draws1, draws2)))
        pos = np.asarray([strata[g] == "pos1" for g in b1.groups])
        for counts in draws1:
            self.assertEqual((int(counts[pos].sum()), int(counts[~pos].sum())), (int(pos.sum()), int((~pos).sum())))
        self.assertFalse(np.array_equal(draws1[0], list(SA.GroupBootstrap(strata, 100, 1).draws())[0]))


class ScriptsEndToEnd(unittest.TestCase):
    """Pima, blocks 0-1, fold 0, repetition 0: targets in b0/controls/reference campaigns, 200 attacked units."""

    BLOCKS = 2

    @classmethod
    def setUpClass(cls):
        import analyze_attacks as AN
        import run_attack_reads as RD
        cls.AN, cls.RD = AN, RD
        cls.tmp = Path(tempfile.mkdtemp(prefix="fedsift_attack_scripts_"))
        cls.targets, cls.attacks = [], []
        campaigns = {}

        def campaign(tag):
            if tag not in campaigns:
                campaigns[tag] = dict(path=cls.tmp / "campaigns" / tag, nodes=[])
            return campaigns[tag]

        def write(c, node, arrays, metadata, config, failed=False):
            run = c["path"] / "run"
            c["nodes"].append(node)
            if failed:
                (run / "failures").mkdir(parents=True, exist_ok=True)
                (run / "failures" / f"{node['node']}.json").write_text("{}", encoding="utf-8")
                return
            (run / "results" / "formal").mkdir(parents=True, exist_ok=True)
            record = dict(metadata, task=node["task"], task_id=node["node"], config=config,
                          config_sha256=RU.config_sha256(config))
            (run / "results" / "formal" / f"{node['node']}.json").write_text(json.dumps(record), encoding="utf-8")
            np.savez(run / "results" / "formal" / f"{node['node']}.npz", **arrays)

        failed_unit = None
        for eps in P.BUDGETS + (None,):
            arms = (P.FEDAVG,) if eps is None else P.item_arms("attack", "pima", eps)
            for arm in arms:
                cfg = formal_config("pima", arm, eps)
                for block in range(cls.BLOCKS):
                    item = SA.TARGET_ITEM[arm]
                    t = make_task("pima", arm, cfg, item=item, block=block)
                    arrays, metadata = clean_fit(t, cfg)
                    write(campaign(t["run_tag"]), dict(node=RU.task_id(t), kind="formal", task=t, dataset="pima",
                                                       arm=arm), arrays, metadata, cfg)
                    attack_item = "attack_reference" if arm == P.FEDAVG else "attack"
                    for unit in P.attack_units():
                        ut = make_task("pima", arm, cfg, item=attack_item, block=block, attack=unit)
                        node = dict(node=RU.task_id(SA.clean_task(ut)) + "-" + unit.replace("/", "-"),
                                    kind="attack_fit", task=ut, dataset="pima", arm=arm)
                        fail = failed_unit is None and arm == P.CLAIMANT and eps == 4.0 and block == 1
                        if fail:
                            failed_unit = node["node"]
                            write(campaign(ut["run_tag"]), node, None, None, cfg, failed=True)
                            continue
                        write(campaign(ut["run_tag"]), node, *attacked(ut, cfg, unit), cfg)
        for tag, c in campaigns.items():
            c["path"].mkdir(parents=True, exist_ok=True)
            manifest = dict(run_tag=tag, definition={}, nodes=c["nodes"])
            (c["path"] / "CAMPAIGN_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            (cls.attacks if "-attack" in tag else cls.targets).append(c["path"])
        cls.failed_unit = failed_unit
        cls.groups = groups_for("pima")
        cls.study = "fedsift-attack|" + ROOT
        cls.index, _ = RD.run_reads(cls.targets, cls.attacks, cls.tmp / "reads", seed_root="ab" * 32, root=ROOT,
                                    study=cls.study, split_loader=lambda t, c: SRC.split(t, c, "outer_test"),
                                    groups_of=lambda d: cls.groups)
        cls.design = {"pima": SA.unit_design("pima", cls.BLOCKS, reps=(0,), folds=(0,))}
        cls.result, _ = AN.run_analysis(cls.tmp / "reads", cls.targets, cls.attacks, cls.tmp / "analysis",
                                        seed_root="ab" * 32, root=ROOT, delta_m={"pima": 0.002809}, design=cls.design,
                                        groups_of=lambda d: cls.groups, bootstrap_seeds={"pima": 2026}, datasets=("pima",),
                                        resamples=40)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_reads(self):
        c = self.index["counts"]
        self.assertEqual((c["targets"], c["completed"], c["membership"], c["reconstruction"]), (20, 20, 20, 20))
        self.assertEqual(list(self.index["samples"]), ["pima/rep0_fold0"])
        self.assertTrue(all(e["test_records_read"] == 150 for e in self.index["targets"]))
        with self.assertRaises(SystemExit):
            self.RD.run_reads(self.targets, self.attacks, self.tmp / "reads", seed_root="ab" * 32, root=ROOT,
                              study=self.study, split_loader=None, groups_of=None)

    def test_analysis(self):
        r = self.result
        self.assertEqual(r["units"], dict(count=200, failed_attacked=1, failed_clean=0))
        self.assertEqual(len(r["malicious"]["attribution"]), 2)
        self.assertEqual(len(r["malicious"]["control_supplement"]), 2)
        self.assertTrue(all(f["k"] == 15 and len(f["members"]) == 15 for f in r["malicious"]["attribution"]))
        self.assertEqual(len(r["membership"]["rows"]), 20)
        self.assertEqual(len(r["membership"]["pairwise_contrasts"]), 36)
        self.assertEqual(len(r["reconstruction"]["rows"]), 10)
        self.assertEqual(r["malicious"]["setting_summary"]["total"], 6)
        row = [x for x in r["membership"]["rows"] if x["arm"] == P.FEDAVG and x["variant"] == "loss_threshold"][0]
        self.assertEqual(row["targets"], self.BLOCKS)
        self.assertEqual(row["intervals"]["auroc"]["resamples_used"], 40)
        lo, hi = row["intervals"]["auroc"]["ci95"]
        self.assertLessEqual(lo, hi)
        with self.assertRaises(SystemExit):
            self.AN.run_analysis(self.tmp / "reads", self.targets, self.attacks, self.tmp / "analysis",
                                 seed_root="ab" * 32, root=ROOT, delta_m={"pima": 0.002809}, design=self.design,
                                 groups_of=lambda d: self.groups, bootstrap_seeds={"pima": 2026}, datasets=("pima",))

    def test_units_and_equal_status(self):
        rows = self.AN.unit_rows(self.targets, self.attacks, ROOT, lambda d: self.groups)
        capped = [x for x in rows if x["attacked_task_id"] == self.failed_unit]
        self.assertEqual(capped[0]["scored"], "attacked_failed_at_cap")
        self.assertGreater(capped[0]["mean"], 10)
        without = [x for x in rows if x["target"]["epsilon"] != 12.0]
        with self.assertRaises(A.AttackError):
            self.AN.malicious_tables(without, self.design, {"pima": 0.002809}, ("pima",))
        design_file = {"datasets": {d: {"delta_m": {"value": P.DELTA_M_KEPT.get(d, 0.01)}} for d in P.DATASETS}}
        self.assertEqual(self.AN.delta_m_from_design(design_file, P.DATASETS)["clinical"], P.DELTA_M_KEPT["clinical"])
        design_file["datasets"]["survey"]["delta_m"]["value"] = 0.002
        with self.assertRaises(A.AttackError):
            self.AN.delta_m_from_design(design_file, P.DATASETS)
        self.assertEqual(self.AN.protocol_design("pima", INDICATIVE)["blocks"], tuple(range(90)))

