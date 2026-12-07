"""test_experiment_plan: evaluation campaign definitions, plans, the server-learning-rate grid rule and the run hooks,
on synthetic inputs only (dummy seed roots, a synthetic design file, synthetic rate-grid reports and stub fit entries;
no data record is read).

Pass conditions:
  * plans built twice from the same inputs are byte-identical; another dummy seed root changes every seed of every node
    and nothing else (kinds, arms, folds, blocks, candidates and candidate SHA-256s equal);
  * per Clinical block and fold at each epsilon, the b0 and controls campaigns plan 11 private formal fits (FedSift 1,
    DP-FedAvg, DP-FedAdam and DP-FedYogi 3, Uniform Sift 3 draws, the full-step control 1, the minimum-public-loss
    control 3 draws);
  * the planned formal and attack fits equal protocol.design_rows row by row on Clinical and Survey (every item, every
    budget, every scenario) and on Pima for every item but the consent scenarios, which are checked on one scenario
    campaign per kind; every private item appears at epsilon 4, 8 and 12 with the same blocks; Pima plans hold
    repetitions 0-2 at epsilon 4 and 12; FedAvg appears once per block (reference, each scenario_reference), with
    epsilon None, and in no budgeted campaign; a design reduction factor scales every non-B0 item at every budget and
    leaves none empty;
  * the server-learning-rate grid rule on synthetic reports: the Survey FedAdam top stops at 12.8; the Survey DP-FedAvg
    top extends to 200 and 400 and stops; an edge that did not fire stays; a round beyond the first and two more is
    refused; FedSift and the four fixed comparators vote (an ablation, the full-step or the minimum-public-loss control
    firing leaves the grid; one comparator firing extends it); a round after a private node started is refused; an
    incomplete read (a failed voting calibration run) stops its own tag's pass without an exception: no later round,
    the tag's campaigns pending with the reason, every other tag defined as before, and a report after it refused; the
    report helper lists the round's unfinished calibration runs (not run or started) until each has completed or
    failed, and the calibration listing accepts a rate-grid round campaign only; while a tag's rate-grid pass is open
    the definitions hold its round campaigns and no b0, controls, ablations, scenario or attack campaign of that tag;
    scenario re-searches take their own epsilon tag's grid; the report script's report of a synthetic round campaign
    feeds rate_grid_steps;
  * one fit per seed-view identity: the Clinical plans share no fit identity; a copied plan under another tag and a
    definition sharing a fit class are refused; the ablations and attack plans hold no FedSift formal node; an edited
    definition is refused;
  * a Pima scenario node resolves the selected candidate xi* from a stub B0 campaign of the same repetition, fold and
    block and refuses a B0 manifest with another SHA-256;
  * packaged design: with resources/design.json, a dummy seed root, synthetic rate-grid reports and synthetic source
    manifests, evaluation_definitions defines every one of the 126 campaign tags of the four datasets and the six
    rate-grid round-1 tags and nothing else, evaluation_pending is empty, the Debrecen scenario and scenario_reference
    campaigns have 15 blocks and Pima's 20, each with its xi* source; at a synthetic Debrecen N of 15 the scenario
    campaigns are defined with 15 blocks;
  * stub run: on Clinical, FedSift's fold-0 calibration runs, search fits and block-0 formal fit run with stub entries;
    attack units are not ready before their clean fit and run after it, with the clean fit's configuration; a failed
    unit is never rerun (an --only naming it is refused); the manifests rebuild from their definitions after
    registration (execution.plan_problems); every MLP task's noise owner is its arm's;
  * scripts/plan_experiments.py refuses to start with either fit-entry test variable set; it uses the evaluation seed
    root, reads the design file only after its SHA-256 check (a synthetic or edited file is refused), and a rate-grid
    report file only when its bytes are the report's canonical JSON.
"""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]

from fedsift import execution as CA
from fedsift import config as C
from fedsift import experiment_plan as EP
from fedsift import runner as RU
from fedsift import protocol as P
from fedsift import seeds as SS
from fedsift.constants import CALIBRATION_STAGE, EVALUATION_SEED_ROOT, NOISE_OWNER, SEED_ROOT_PREFIX

SEED_ROOT_1 = hashlib.sha256(b"dummy seed root 1").hexdigest()
SEED_ROOT_2 = hashlib.sha256(b"dummy seed root 2").hexdigest()


def other_seed_root(name):
    """A dummy seed root of its own for a test that registers definitions from other inputs (a run tag keeps the
    definition it was first registered with in a process)."""
    return hashlib.sha256(f"dummy seed root {name}".encode("utf-8")).hexdigest()


FAKE_SHA = "ab" * 32
FIT, CALIBRATION, ATTACK = "test_experiment_plan:probe_fit", "test_experiment_plan:probe_calibration", "test_experiment_plan:attack_probe"


# ---------------------------------------------------------------------------
# Stub entries (importable by worker processes)
# ---------------------------------------------------------------------------

def probe_fit(task, config, seeds):
    import campaign_fits as PROBE
    return PROBE.probe_fit(task, config, seeds)


def probe_calibration(task, config, seeds):
    import campaign_fits as PROBE
    return PROBE.probe_calibration(task, config, seeds)


def attack_probe(task, config, seeds):
    if "attack" not in task:
        raise ValueError("an attack unit carries its attack")
    if task["attack"] == "sign_flip/4":
        raise ValueError("planted failure of one attack unit")
    arrays, meta = probe_fit(task, config, seeds)
    return arrays, dict(meta, attack=task["attack"])


# ---------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------

def synthetic_design(pima=2, debrecen=2, clinical_scenario=2):
    return {"schema": P.DESIGN_SCHEMA, "datasets": {"pima": {"n": {"value": pima}}, "debrecen": {"n": {"value": debrecen}},
                                                "clinical": {"scenario_n": {"value": clinical_scenario}}}}


def make_report(seed_root, dataset, epsilon, number, steps, fires=(), extra_arms=(), incomplete=()):
    """A synthetic rate-grid report: fires = ((arm, side), ...) firing edges; extra_arms are non-voting arms that fire high."""
    reads = {}
    for arm in tuple(P.RATE_GRID_VOTING_ARMS) + tuple(extra_arms):
        family = "fedavg" if arm == P.NATIVE_DP_FEDAVG else "fedadam"
        grid = CA.mlp_family_grid(dataset, family, steps[family])
        edges = {}
        for side, edge, inner in (("low", grid[0], grid[1]), ("high", grid[-1], grid[-2])):
            fire = (arm, side) in fires or (arm in extra_arms and side == "high")
            edges[side] = dict(edge=edge, inner=inner, picks=20 if fire else 0, mean_score_edge=0.3,
                               mean_score_inner=0.31 if fire else 0.3, beats_inner_by_min_gain=fire,
                               fires=None if (arm, side) in incomplete else fire)
        reads[arm] = dict(family=family, calibrations=20, completed=20, grid=grid, edges=edges)
    return dict(schema=EP.RATE_GRID_REPORT_SCHEMA, seed_root=seed_root, dataset=dataset, epsilon=float(epsilon), round=number,
                run_tag=EP.rate_grid_round_tag(SEED_ROOT_PREFIX + seed_root, dataset, epsilon, number), manifest_sha256=FAKE_SHA,
                server_rate_steps={f: list(s) for f, s in steps.items()}, reads=reads)


def start_steps(dataset):
    return {f: tuple(P.RATE_GRID_START_STEPS[dataset][f]) for f in P.RATE_FAMILIES}


def final_reports(seed_root, override=None):
    """One quiet round per MLP epsilon tag (final at the starting grid), with override {key: [reports]}."""
    out = {EP.rate_grid_key(d, e): [make_report(seed_root, d, e, 1, start_steps(d))] for d in P.MLP_DATASETS for e in P.BUDGETS}
    out.update(override or {})
    return out


def all_sources(seed_root):
    root = SEED_ROOT_PREFIX + seed_root
    out = {}
    for d in P.DATASETS:
        for kind in ("b0", "controls"):
            for e in P.BUDGETS:
                out[P.campaign_tag(root, d, kind, e)] = FAKE_SHA
        out[P.campaign_tag(root, d, "reference")] = FAKE_SHA
    return out


def definitions(seed_root=SEED_ROOT_1, design_file=None, reports=None, reduction=None, sources=None, register=True):
    defs = EP.evaluation_definitions(seed_root, design_file or synthetic_design(), final_reports(seed_root) if reports is None else reports,
                              reduction, None, all_sources(seed_root) if sources is None else sources)
    if register:
        EP.register_evaluation(defs)
    return defs


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="fedsift_campaigns_"))
        cls.defs = definitions()
        cls.root = SEED_ROOT_PREFIX + SEED_ROOT_1

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def tags(self, dataset, kind=None):
        return [t for t, s in self.defs.items() if s["datasets"][0] == dataset and (kind is None or s["kind"] == kind)]


class Plans(Base):
    def test_identical_plans_and_seed_root_changes_only_seeds(self):
        tag = P.campaign_tag(self.root, "clinical", "b0", 8.0)
        a, _ = CA.build_plan(tag)
        b, _ = CA.build_plan(tag)
        self.assertEqual(CA.json_bytes(a), CA.json_bytes(b))
        definitions(SEED_ROOT_2)
        other, _ = CA.build_plan(P.campaign_tag(SEED_ROOT_PREFIX + SEED_ROOT_2, "clinical", "b0", 8.0))
        self.assertEqual(len(a["nodes"]), len(other["nodes"]))
        self.assertEqual(a["candidate_config_sha256"], other["candidate_config_sha256"])
        for x, y in zip(a["nodes"], other["nodes"]):
            self.assertEqual([x[k] for k in ("kind", "arm", "fold", "block", "candidates_key")],
                             [y[k] for k in ("kind", "arm", "fold", "block", "candidates_key")])
            sx, sy = RU.task_seeds(x["task"]), RU.task_seeds(y["task"])
            self.assertNotEqual(sx["init"], sy["init"])
            self.assertNotEqual(sx["search"], sy["search"])
            self.assertIn(self.root + "|", sx["init_string"])   # the root, never the campaign tag
            self.assertNotIn(tag, sx["init_string"])

    def test_clinical_eleven_private_formal_fits_per_block_and_fold(self):
        for eps in P.BUDGETS:
            n = 0
            for kind in ("b0", "controls"):
                plan, _ = CA.build_plan(P.campaign_tag(self.root, "clinical", kind, eps))
                n += sum(1 for x in plan["nodes"] if x["kind"] == "formal" and x["fold"] == 0 and x["block"] == 0)
            self.assertEqual(n, 11, eps)

    @pytest.mark.slow
    def test_design_equals_protocol(self):
        design_file = synthetic_design()
        for dataset in ("clinical", "survey"):
            plans = [CA.build_plan(t)[0] for t in self.tags(dataset)]
            total = EP.check_design([p for p in plans if p["definition"]["kind"] != EP.RATE_GRID_ROUND_KIND], dataset, design_file)
            self.assertGreater(total, 0)
            self.assertEqual(EP.refuse_duplicate_fits({p["run_tag"]: p for p in plans}),
                             sum(1 for p in plans for x in p["nodes"] if x["kind"] in EP.FIT_KINDS))
            self._fedavg_once(plans, dataset, design_file)
        # Pima at N 10 with the reduction factor 1/2 (scenario N 10, every other non-B0 item 5 blocks): the B0 campaigns at all
        # three budgets and every other kind once (epsilon 8; the other budgets differ only in epsilon and tag)
        f, design_file = other_seed_root("design"), synthetic_design(pima=10)
        defs = EP.evaluation_definitions(f, design_file, final_reports(f), 0.5, None, all_sources(f))
        EP.register_evaluation(defs)
        keep = [t for t, s in defs.items() if s["datasets"] == ("pima",) and (
            s["kind"] == "b0" or s["epsilon"] in (None, 8.0) and s["scenario"] in ("B0", "B1+"))]
        self.assertEqual(len(keep), 11)
        plans = [CA.build_plan(t)[0] for t in keep]
        expected = {(r["item"], r["epsilon"], r["scenario"], r["arm"]): r["formal_fits"]
                    for r in P.design_rows("pima", design_file, 0.5)}
        groups = {(p["definition"]["kind"], p["definition"]["epsilon"], p["definition"]["scenario"]) for p in plans}
        got = EP.design_counts(plans)
        self.assertEqual(got, {k: v for k, v in expected.items() if k[:3] in groups})
        for p in plans:
            spec = p["definition"]
            if spec["epsilon"] in (4.0, 12.0) and spec["kind"] == "b0":
                self.assertEqual({x["task"]["rep"] for x in p["nodes"] if x["kind"] == "formal"}, {0, 1, 2})
        self._fedavg_once(plans, "pima", design_file, 0.5)
        self.assertEqual(EP.refuse_duplicate_fits({p["run_tag"]: p for p in plans}),
                         sum(1 for p in plans for x in p["nodes"] if x["kind"] in EP.FIT_KINDS))
        # Debrecen at its indicative N 15: the scenario campaigns take the B0 N, 15 blocks; none is pending
        d15 = synthetic_design(debrecen=15)
        pending = EP.evaluation_pending(f, d15, final_reports(f), None, None, all_sources(f))
        self.assertEqual(pending, {})
        d15_defs = EP.evaluation_definitions(f, d15, final_reports(f), None, None, all_sources(f))
        for scenario in P.SCENARIOS:
            self.assertEqual(d15_defs[P.campaign_tag(SEED_ROOT_PREFIX + f, "debrecen", "scenario", 8.0, scenario)]["blocks"], 15)
            self.assertEqual(d15_defs[P.campaign_tag(SEED_ROOT_PREFIX + f, "debrecen", "scenario_reference",
                                                     scenario=scenario)]["blocks"], 15)
        for item, spec in P.ITEMS.items():   # every private item at the three budgets with one block count
            if None in spec["budgets"]:
                continue
            for dataset in spec["datasets"]:
                source = defs if dataset == "pima" else self.defs
                tags = [t for t, s in source.items() if s["datasets"] == (dataset,) and s["kind"] == item]
                self.assertEqual({source[t]["epsilon"] for t in tags}, set(P.BUDGETS), (item, dataset))
                self.assertEqual(len({source[t]["blocks"] for t in tags}), 1, (item, dataset))

    def _fedavg_once(self, plans, dataset, design_file, reduction=None):
        for p in plans:
            fedavg = [x for x in p["nodes"] if x["arm"] == P.FEDAVG and x["kind"] in ("formal", "attack_fit")]
            kind = p["definition"]["kind"]
            if kind not in ("reference", "scenario_reference", "attack_reference"):
                self.assertEqual(fedavg, [], p["run_tag"])
                continue
            self.assertIsNone(p["definition"]["epsilon"])
            self.assertTrue(all(x["task"]["epsilon"] is None for x in fedavg))
            if kind != "attack_reference":
                reps = len(P.LR_REPS) if dataset in P.LR_DATASETS else 1
                self.assertEqual(len(fedavg), P.item_blocks(kind, dataset, design_file, reduction) * len(P.OUTER_FOLDS) * reps)

    def test_reduction_scales_every_non_b0_item(self):
        design_file = synthetic_design(pima=90, debrecen=15, clinical_scenario=10)
        plain = definitions(design_file=design_file, register=False)
        reduced = definitions(design_file=design_file, reduction=0.75, register=False)
        root = self.root
        for tag, spec in plain.items():
            if spec["kind"] == EP.RATE_GRID_ROUND_KIND:
                continue
            other = reduced[tag]
            n = spec["blocks"]
            dataset = spec["datasets"][0]
            if spec["kind"] in P.XI_SOURCE_ITEMS and not P.SCENARIO_RESEARCH[dataset]:
                # min(scaled scenario N, the xi* source's blocks)
                self.assertEqual(other["blocks"], min(-(-P.scenario_n(dataset, design_file) * 3 // 4), P.n_blocks(dataset, design_file)),
                                 tag)
            elif P.ITEMS[spec["kind"]]["reducible"]:
                self.assertEqual(other["blocks"], -(-n * 3 // 4), tag)
            else:
                self.assertEqual(other["blocks"], n, tag)
            self.assertGreater(other["blocks"], 0)
            self.assertEqual(other["reduction"], 0.75)
        self.assertEqual(reduced[P.campaign_tag(root, "pima", "scenario", 4.0, "B2")]["blocks"], 15)
        # Debrecen's scenario items stay at the B0 N 15 under the factor 3/4 (min(15, 15))
        self.assertEqual(plain[P.campaign_tag(root, "debrecen", "scenario", 4.0, "B2")]["blocks"], 15)
        self.assertEqual(reduced[P.campaign_tag(root, "debrecen", "scenario", 4.0, "B2")]["blocks"], 15)
        self.assertEqual(reduced[P.campaign_tag(root, "debrecen", "scenario_reference", scenario="B2")]["blocks"], 15)


class PackagedDesign(unittest.TestCase):
    """The packaged design file (resources/design.json) with a dummy seed-root hash and synthetic inputs defines every
    evaluation campaign of the four datasets."""

    def test_every_campaign_defined_with_packaged_design(self):
        design_file = SS.design_checked()
        f = other_seed_root("packaged design")
        root = SEED_ROOT_PREFIX + f
        reports, sources = final_reports(f), all_sources(f)
        defs = EP.evaluation_definitions(f, design_file, reports, None, None, sources)
        self.assertEqual(EP.evaluation_pending(f, design_file, reports, None, None, sources), {})
        tags = [t for d in P.DATASETS for t in P.campaign_tags(root, d)]
        self.assertEqual(len(tags), 126)
        rounds = {EP.rate_grid_round_tag(root, d, e, 1) for d in P.MLP_DATASETS for e in P.BUDGETS}
        self.assertEqual(len(rounds), 6)
        self.assertEqual(set(defs), set(tags) | rounds)
        for d, n in (("pima", 20), ("debrecen", 15)):
            for scenario in P.SCENARIOS:
                for tag, source_kind, source_eps in (
                        [(P.campaign_tag(root, d, "scenario", e, scenario), "b0", e) for e in P.BUDGETS]
                        + [(P.campaign_tag(root, d, "scenario_reference", scenario=scenario), "reference", None)]):
                    spec = defs[tag]
                    self.assertEqual(spec["blocks"], n, tag)
                    self.assertEqual(spec["xi_source"]["run_tag"], P.campaign_tag(root, d, source_kind, source_eps))
            self.assertEqual(defs[P.campaign_tag(root, d, "b0", 8.0)]["blocks"], P.n_blocks(d, design_file))
        self.assertEqual(P.n_blocks("pima", design_file), 90)
        self.assertEqual(P.n_blocks("debrecen", design_file), 15)
        for d, n in (("clinical", 10), ("survey", 5)):   # Clinical/Survey re-search: unchanged
            self.assertEqual(defs[P.campaign_tag(root, d, "scenario", 4.0, "B1+")]["blocks"], n)
            self.assertNotIn("xi_source", defs[P.campaign_tag(root, d, "scenario", 4.0, "B1+")])


class RateGrid(Base):
    def steps_after(self, dataset, reports):
        return EP.rate_grid_state(dataset, 8.0, reports, SEED_ROOT_1)

    def test_survey_tops(self):
        s = start_steps("survey")
        r1 = make_report(SEED_ROOT_1, "survey", 8.0, 1, s, fires=((P.CLAIMANT, "high"), (P.NATIVE_DP_FEDAVG, "high")))
        state = self.steps_after("survey", [r1])
        self.assertFalse(state["final"])
        steps_2 = state["steps"]
        self.assertEqual(steps_2, {"fedadam": (2, 3), "fedavg": (0, 1)})
        self.assertEqual(CA.mlp_family_grid("survey", "fedadam", steps_2["fedadam"])[-1], 12.8)
        self.assertEqual(CA.mlp_family_grid("survey", "fedavg", steps_2["fedavg"])[-1], 200.0)
        r2 = make_report(SEED_ROOT_1, "survey", 8.0, 2, steps_2, fires=((P.CLAIMANT, "high"), (P.NATIVE_DP_FEDAVG, "high")))
        steps_3 = self.steps_after("survey", [r1, r2])["steps"]
        self.assertEqual(steps_3, {"fedadam": (2, 3), "fedavg": (0, 2)})   # FedAdam top capped at 12.8; DP-FedAvg 400
        self.assertEqual(CA.mlp_family_grid("survey", "fedavg", steps_3["fedavg"])[-1], 400.0)
        r3 = make_report(SEED_ROOT_1, "survey", 8.0, 3, steps_3, fires=((P.NATIVE_DP_FEDAVG, "high"),))
        state = self.steps_after("survey", [r1, r2, r3])
        self.assertTrue(state["final"])
        self.assertEqual(state["steps"], steps_3)   # 400 stops: no extension left, no round left
        self.assertEqual(state["history"][-1]["decisions"]["fedavg"]["high"]["decision"], "extension due but capped")
        with self.assertRaises(CA.CampaignError):
            EP.rate_grid_steps("survey", 8.0, [r1, r2, r3])
        r4 = make_report(SEED_ROOT_1, "survey", 8.0, 4, steps_3)
        with self.assertRaises(CA.CampaignError):
            EP.rate_grid_state("survey", 8.0, [r1, r2, r3, r4])
        self.assertEqual(steps_3["fedadam"][0], 2)   # the low edge never fired and stays

    def test_round_limit_and_voting(self):
        s = start_steps("clinical")
        r1 = make_report(SEED_ROOT_1, "clinical", 8.0, 1, s, fires=((P.NATIVE_DP_FEDADAM, "low"),))
        steps_2 = EP.rate_grid_steps("clinical", 8.0, [r1])
        self.assertEqual(steps_2, {"fedadam": (4, 0), "fedavg": (3, 0)})
        r2 = make_report(SEED_ROOT_1, "clinical", 8.0, 2, steps_2, fires=((P.NATIVE_UNIFORMSIFT, "high"),))
        steps_3 = EP.rate_grid_steps("clinical", 8.0, [r1, r2])
        r3 = make_report(SEED_ROOT_1, "clinical", 8.0, 3, steps_3, fires=((P.NATIVE_UNIFORMSIFT, "high"),))
        state = EP.rate_grid_state("clinical", 8.0, [r1, r2, r3])
        self.assertTrue(state["final"])   # a third extension round is refused
        self.assertEqual(state["steps"], steps_3)
        self.assertEqual(state["history"][-1]["decisions"]["fedadam"]["high"]["decision"],
                         "extension due but no round left")
        extras = (P.ablation_arm("public_initialization"), "full-step-control", "min-public-loss-control")
        quiet = make_report(SEED_ROOT_1, "clinical", 8.0, 1, s, extra_arms=extras)
        self.assertEqual(EP.rate_grid_state("clinical", 8.0, [quiet])["steps"], s)
        self.assertTrue(EP.rate_grid_state("clinical", 8.0, [quiet])["final"])
        with self.assertRaises(CA.CampaignError):
            EP.rate_grid_steps("clinical", 8.0, [r1], private_started=True)
        with self.assertRaises(CA.CampaignError):   # a report of the wrong steps
            EP.rate_grid_state("clinical", 8.0, [r1, make_report(SEED_ROOT_1, "clinical", 8.0, 2, s)])

    def test_incomplete_read_stops_its_own_tag_only(self):
        """A voting arm's incomplete edge read (a failed calibration run) stops that tag's
        pass without an exception; only that tag's campaigns wait, with the reason, and no later round exists."""
        f = other_seed_root("incomplete")
        root = SEED_ROOT_PREFIX + f
        s = start_steps("survey")
        bad = make_report(f, "survey", 4.0, 1, s, fires=((P.NATIVE_DP_FEDAVG, "high"),),
                          incomplete=((P.NATIVE_DP_FEDADAM, "low"),))
        state = EP.rate_grid_state("survey", 4.0, [bad], f)
        self.assertEqual((state["incomplete"], state["final"], state["next_round"]), (1, False, None))
        self.assertEqual(state["steps"], s)   # the DP-FedAvg top fired but is not extended
        decisions = state["history"][0]["decisions"]
        self.assertEqual(decisions["fedadam"]["low"]["decision"], "incomplete")
        self.assertEqual(decisions["fedavg"]["high"]["decision"], "extension due but the round's read is incomplete")
        with self.assertRaisesRegex(CA.CampaignError, "incomplete"):
            EP.rate_grid_steps("survey", 4.0, [bad], seed_root=f)
        self.assertIsNone(EP.rate_grid_final("survey", 4.0, [bad], f))
        with self.assertRaises(CA.CampaignError):   # no round follows an incomplete one
            EP.rate_grid_state("survey", 4.0, [bad, make_report(f, "survey", 4.0, 2, s)], f)
        reports = final_reports(f, {EP.rate_grid_key("survey", 4.0): [bad]})
        defs = EP.evaluation_definitions(f, synthetic_design(), reports, sources=all_sources(f))
        pending = EP.evaluation_pending(f, synthetic_design(), reports, sources=all_sources(f))
        self.assertIn(EP.rate_grid_round_tag(root, "survey", 4.0, 1), defs)
        self.assertNotIn(EP.rate_grid_round_tag(root, "survey", 4.0, 2), defs)
        for kind in ("b0", "controls", "ablations", "attack"):
            self.assertIn("incomplete", pending[P.campaign_tag(root, "survey", kind, 4.0)])
            self.assertNotIn(P.campaign_tag(root, "survey", kind, 4.0), defs)
        self.assertIn("incomplete", pending[P.campaign_tag(root, "survey", "scenario", 4.0, "B2")])
        for other in (P.campaign_tag(root, "survey", "b0", 8.0), P.campaign_tag(root, "clinical", "b0", 4.0),
                      P.campaign_tag(root, "pima", "b0", 4.0), P.campaign_tag(root, "survey", "reference")):
            self.assertIn(other, defs)   # every other tag is defined as before
        quiet = EP.evaluation_pending(f, synthetic_design(), final_reports(f), sources=all_sources(f))
        added = set(pending) - set(quiet)
        self.assertTrue(added)
        self.assertFalse([t for t in added if not (t.startswith(root + "-survey-") and t.endswith("-eps4"))])
        self.assertEqual(set(defs) | set(pending), set(EP.evaluation_definitions(f, synthetic_design(), final_reports(f),
                                                                           sources=all_sources(f))) | set(quiet))

    def test_open_rate_grid_pass_defines_rounds_only(self):
        f = other_seed_root("open")
        s = start_steps("survey")
        r1 = make_report(f, "survey", 12.0, 1, s, fires=((P.NATIVE_DP_FEDAVG, "high"),))
        reports = final_reports(f, {EP.rate_grid_key("survey", 12.0): [r1]})
        defs = EP.evaluation_definitions(f, synthetic_design(), reports, sources=all_sources(f))
        pending = EP.evaluation_pending(f, synthetic_design(), reports, sources=all_sources(f))
        root = SEED_ROOT_PREFIX + f
        at12 = [t for t, x in defs.items() if x["datasets"] == ("survey",) and x["epsilon"] == 12.0]
        self.assertEqual(sorted(at12), sorted([EP.rate_grid_round_tag(root, "survey", 12.0, 1),
                                               EP.rate_grid_round_tag(root, "survey", 12.0, 2)]))
        self.assertEqual(defs[EP.rate_grid_round_tag(root, "survey", 12.0, 2)]["server_rate_steps"],
                         {"fedadam": (2, 2), "fedavg": (0, 1)})
        for kind in ("b0", "controls", "ablations", "attack"):
            self.assertIn(P.campaign_tag(root, "survey", kind, 12.0), pending)
        self.assertIn(P.campaign_tag(root, "survey", "scenario", 12.0, "B3"), pending)
        # the closed pass: scenario re-searches take their own epsilon tag's grid
        r2 = make_report(f, "survey", 12.0, 2, {"fedadam": (2, 2), "fedavg": (0, 1)})
        reports[EP.rate_grid_key("survey", 12.0)] = [r1, r2]
        defs = EP.evaluation_definitions(f, synthetic_design(), reports, sources=all_sources(f))
        EP.register_evaluation(defs)
        for scenario in P.SCENARIOS:
            self.assertEqual(defs[P.campaign_tag(root, "survey", "scenario", 12.0, scenario)]["server_rate_steps"],
                             {"fedadam": (2, 2), "fedavg": (0, 1)})
            self.assertEqual(defs[P.campaign_tag(root, "survey", "scenario", 4.0, scenario)]["server_rate_steps"],
                             {"fedadam": (2, 2), "fedavg": (0, 0)})
        plan, cands = CA.build_plan(P.campaign_tag(root, "survey", "scenario", 12.0, "B1-"))
        grids = {k: c[0]["config"]["server_moments"]["server_learning_rate_grid"] for k, c in cands.items()}
        self.assertEqual(grids[f"survey|{P.NATIVE_DP_FEDAVG}|repNone|fold0"][-1], 200.0)
        self.assertEqual(grids[f"survey|{P.CLAIMANT}|repNone|fold0"][-1], 6.4)
        rounds = [CA.build_plan(EP.rate_grid_round_tag(root, "survey", 12.0, k))[0] for k in (1, 2)]
        for p in rounds:
            self.assertTrue(p["nodes"] and all(x["kind"] == CA.CALIBRATION_NODE for x in p["nodes"]))
            self.assertEqual({x["arm"] for x in p["nodes"]}, set(P.RATE_GRID_VOTING_ARMS))

    def test_rate_grid_report_script(self):
        import rate_edge_report as REPORT
        f = other_seed_root("report")
        tag = EP.rate_grid_round_tag(SEED_ROOT_PREFIX + f, "clinical", 4.0, 2)
        reports = final_reports(f, {EP.rate_grid_key("clinical", 4.0): [
            make_report(f, "clinical", 4.0, 1, start_steps("clinical"), fires=((P.CLAIMANT, "low"),))]})
        defs = EP.evaluation_definitions(f, synthetic_design(), reports, sources=all_sources(f))
        EP.register_evaluation(defs)
        plan, cands = CA.build_plan(tag)
        out = self.tmp / tag
        CA.write_manifest(out, plan, cands)
        # the calibration listing names this campaign's calibration runs only; the report waits until every run has
        # completed or failed
        self.assertEqual(EP.rate_grid_round_calibration_ids(out), [n["node"] for n in plan["nodes"]])
        self.assertEqual(EP.rate_grid_round_unfinished(out), sorted(n["node"] for n in plan["nodes"]))
        for n in plan["nodes"]:
            grid = cands[n["candidates_key"]][n["candidate_index"]]["config"]["server_moments"]["server_learning_rate_grid"]
            best = grid[-1] if n["arm"] == P.NATIVE_DP_FEDYOGI else grid[len(grid) // 2]
            scores = {repr(float(g)): 0.30 if g == best else 0.32 for g in grid}
            RU.write_json_atomic(out / "calibrations" / f"{n['node']}.json",
                                 dict(node=n["node"], server_learning_rate=float(best), eta_scores=scores))
        self.assertEqual(EP.rate_grid_round_unfinished(out), [])
        # a failed calibration run of a voting arm: the report can be written, its arm's reads are incomplete, the tag waits
        failed_dir = self.tmp / (tag + "-failed")
        shutil.copytree(out, failed_dir)
        lost = next(n for n in plan["nodes"] if n["arm"] == P.NATIVE_DP_FEDADAM)
        (failed_dir / "calibrations" / f"{lost['node']}.json").unlink()
        self.assertEqual(EP.rate_grid_round_unfinished(failed_dir), [lost["node"]])
        RU.write_json_atomic(failed_dir / "run" / "failures" / f"{lost['node']}.json", dict(node=lost["node"]))
        self.assertEqual(EP.rate_grid_round_unfinished(failed_dir), [])
        partial = REPORT.build_report(failed_dir)
        self.assertIsNone(partial["reads"][P.NATIVE_DP_FEDADAM]["edges"]["low"]["fires"])
        state = EP.rate_grid_state("clinical", 4.0, reports[EP.rate_grid_key("clinical", 4.0)] + [partial], f)
        self.assertEqual(state["incomplete"], 2)
        report = REPORT.build_report(out)
        self.assertTrue(report["reads"][P.NATIVE_DP_FEDYOGI]["edges"]["high"]["fires"])
        self.assertFalse(report["reads"][P.CLAIMANT]["edges"]["high"]["fires"])
        data = REPORT.report_bytes(report)
        self.assertEqual(hashlib.sha256(data).hexdigest(), EP.rate_grid_report_sha256(json.loads(data)))
        chain = reports[EP.rate_grid_key("clinical", 4.0)] + [report]
        self.assertEqual(EP.rate_grid_steps("clinical", 4.0, chain, seed_root=f), {"fedadam": (4, 1), "fedavg": (3, 0)})


class Uniqueness(Base):
    def test_shared_fits_refused(self):
        tag = P.campaign_tag(self.root, "clinical", "b0", 4.0)
        plan, _ = CA.build_plan(tag)
        copied = copy.deepcopy(plan)
        for n in copied["nodes"]:
            n["task"]["run_tag"] = tag + "-copy"   # a run tag under the seed root (any other is refused)
        with self.assertRaises(CA.CampaignError):
            EP.refuse_duplicate_fits({tag: plan, tag + "-copy": copied})
        outside = copy.deepcopy(next(n for n in plan["nodes"] if n["kind"] in EP.FIT_KINDS
                                     and n["kind"] != "inner_search"))
        outside["task"]["run_tag"] = "another-tag"   # a run tag outside the seed root is refused before any check
        with self.assertRaises(Exception):
            EP.fit_identity(outside)
        forged = dict(self.defs)
        ablations = P.campaign_tag(self.root, "clinical", "ablations", 4.0)
        forged["forged"] = dict(self.defs[ablations], arms=(P.CLAIMANT,))
        with self.assertRaises(CA.CampaignError):
            EP.refuse_shared_fits(forged)
        for kind in ("ablations", "attack"):
            p, _ = CA.build_plan(P.campaign_tag(self.root, "clinical", kind, 4.0))
            self.assertFalse([x for x in p["nodes"] if x["arm"] == P.CLAIMANT and x["kind"] == "formal"])
        attack, _ = CA.build_plan(P.campaign_tag(self.root, "clinical", "attack", 4.0))
        self.assertTrue(all(x["kind"] == "attack_fit" for x in attack["nodes"]))
        self.assertEqual(EP.refuse_duplicate_fits({tag: plan, attack["run_tag"]: attack}),
                         len(plan["nodes"]) - sum(1 for x in plan["nodes"] if x["kind"] == CA.CALIBRATION_NODE)
                         + len(attack["nodes"]))

    def test_edited_definition_refused(self):
        tag = P.campaign_tag(self.root, "survey", "controls", 8.0)
        spec = CA.CAMPAIGNS[tag]
        try:
            CA.CAMPAIGNS[tag] = dict(spec, blocks=spec["blocks"] + 1)
            with self.assertRaises(CA.CampaignError):
                CA.build_plan(tag)
            CA.CAMPAIGNS[tag] = dict(spec, arms=spec["arms"] + ("fedsift",))
            with self.assertRaises(CA.CampaignError):
                CA.build_plan(tag)
        finally:
            CA.CAMPAIGNS[tag] = spec
        with self.assertRaises(CA.CampaignError):
            EP.register_evaluation({tag + "-x": dict(spec)})


class XiReuse(Base):
    @pytest.mark.slow
    def test_pima_scenario_resolves_b0_selection(self):
        design_file, f = synthetic_design(pima=10), other_seed_root("xi")
        root = SEED_ROOT_PREFIX + f
        EP.register_evaluation(EP.evaluation_definitions(f, design_file, final_reports(f), 0.5, None, {}))
        b0 = P.campaign_tag(root, "pima", "b0", 8.0)
        plan, cands = CA.build_plan(b0)
        b0_dir = self.tmp / b0
        CA.write_manifest(b0_dir, plan, cands)
        sources = {b0: RU.file_sha256(b0_dir / CA.MANIFEST_NAME)}
        defs = EP.evaluation_definitions(f, design_file, final_reports(f), 0.5, None, sources)
        tag = P.campaign_tag(root, "pima", "scenario", 8.0, "B3")
        EP.register_evaluation({tag: defs[tag]})
        splan, scands = CA.build_plan(tag)
        self.assertEqual(defs[tag]["blocks"], 10)
        node = next(x for x in splan["nodes"] if x["arm"] == P.NATIVE_DP_FEDADAM and x["task"]["rep"] == 1
                    and x["fold"] == 2 and x["block"] == 1)
        source = next(x for x in plan["nodes"] if x["node"] == node["source"]["node"])
        self.assertEqual((source["kind"], source["arm"], source["task"]["rep"], source["fold"], source["block"]),
                         ("inner_search", P.NATIVE_DP_FEDADAM, 1, 2, 1))
        self.assertEqual(node["depends"], [])
        s_dir = self.tmp / tag
        CA.write_manifest(s_dir, splan, scands)
        RU.write_json_atomic(b0_dir / "run" / "task_status" / f"{source['node']}.json",
                             dict(state="completed", selected=7, search_failed=False))
        config = CA.materialize(s_dir, node)
        self.assertEqual(C.config_sha256(config), scands[node["candidates_key"]][7]["config_sha256"])
        self.assertEqual(config["consent"]["scenario"] if config["consent"]["on"] else "B3", "B3")
        data = (b0_dir / CA.MANIFEST_NAME).read_bytes()
        (b0_dir / CA.MANIFEST_NAME).write_bytes(data + b" ")
        try:
            with self.assertRaises(CA.CampaignError):
                CA.materialize(s_dir, node)
        finally:
            (b0_dir / CA.MANIFEST_NAME).write_bytes(data)


class StubRun(Base):
    def test_clinical_b0_and_attack_units(self):
        f = other_seed_root("run")
        root = SEED_ROOT_PREFIX + f
        EP.register_evaluation(EP.evaluation_definitions(f, synthetic_design(), final_reports(f), None, None, {}))
        b0 = P.campaign_tag(root, "clinical", "b0", 8.0)
        plan, cands = CA.build_plan(b0)
        b0_dir = self.tmp / b0
        CA.write_manifest(b0_dir, plan, cands)
        with self.assertRaises(CA.CampaignError):   # the calibration listing refuses a b0 campaign
            EP.rate_grid_round_calibration_ids(b0_dir)
        sources = {b0: RU.file_sha256(b0_dir / CA.MANIFEST_NAME),
                   P.campaign_tag(root, "clinical", "controls", 8.0): FAKE_SHA}
        defs = EP.evaluation_definitions(f, synthetic_design(), final_reports(f), None, None, sources)
        attack = P.campaign_tag(root, "clinical", "attack", 8.0)
        EP.register_evaluation({attack: defs[attack]})
        aplan, acands = CA.build_plan(attack)
        a_dir = self.tmp / attack
        CA.write_manifest(a_dir, aplan, acands)
        units = [x for x in aplan["nodes"] if x["arm"] == P.CLAIMANT and x["fold"] == 0 and x["block"] == 0]
        self.assertEqual(sorted(x["task"]["attack"] for x in units), sorted(P.attack_units()))
        clean = next(x for x in plan["nodes"] if x["arm"] == P.CLAIMANT and x["kind"] == "formal" and x["fold"] == 0
                     and x["block"] == 0)
        self.assertTrue(all(x["source"]["node"] == clean["node"] for x in units))
        self.assertTrue(all(RU.task_seeds(x["task"]) == RU.task_seeds(clean["task"]) for x in units))
        ids = [x["node"] for x in units]
        # not ready before the clean fit
        out = CA.run_campaign(a_dir, FIT, CALIBRATION, 2, only=ids, memory_pause_gib=0, log=lambda s: None,
                              attack_entry=ATTACK)
        self.assertEqual(out, {})
        mine = [x for x in plan["nodes"] if x["arm"] == P.CLAIMANT and x["fold"] == 0
                and (x["kind"] != "formal" or x["block"] == 0)]
        self.assertEqual(len(mine), 9)
        out = CA.run_campaign(b0_dir, FIT, CALIBRATION, 2, only=[x["node"] for x in mine],
                              memory_pause_gib=0, log=lambda s: None)
        self.assertEqual({CA.node_state(b0_dir, x) for x in mine}, {"completed"})
        self.assertTrue(EP.private_started([b0_dir]))
        with self.assertRaises(CA.CampaignError):
            EP.rate_grid_steps("clinical", 8.0, [], private_started=EP.private_started([b0_dir]))
        out = CA.run_campaign(a_dir, FIT, CALIBRATION, 2, only=ids, memory_pause_gib=0, log=lambda s: None,
                              attack_entry=ATTACK)
        states = {x["task"]["attack"]: CA.node_state(a_dir, x) for x in units}
        self.assertEqual(states.pop("sign_flip/4"), "failed")
        self.assertEqual(set(states.values()), {"completed"})
        clean_config = CA.read_json(b0_dir / "configs" / "nodes" / f"{clean['node']}.json")
        for x in units:
            self.assertEqual(CA.read_json(a_dir / "configs" / "nodes" / f"{x['node']}.json"), clean_config)
        failed = next(x["node"] for x in units if x["task"]["attack"] == "sign_flip/4")
        with self.assertRaises(CA.CampaignError):
            CA.run_campaign(a_dir, FIT, CALIBRATION, 1, only=[failed], memory_pause_gib=0,
                            log=lambda s: None, attack_entry=ATTACK)
        for folder in (b0_dir, a_dir):
            problems = CA.plan_problems(folder)
            self.assertEqual(problems, [], folder.name)
        report = CA.collect(a_dir)
        self.assertEqual(report["states"]["completed"], 9)
        self.assertEqual(report["states"]["failed"], 1)

    def test_noise_owner_is_the_arm(self):
        from fedsift import noise
        for dataset in P.MLP_DATASETS:
            for tag in self.tags(dataset):
                plan, cands = CA.build_plan(tag)
                for x in plan["nodes"][:200]:
                    if x["kind"] == "inner_search":
                        continue
                    config = cands[x["candidates_key"]][0]["config"]
                    self.assertEqual(noise.task_stream_owner(x["task"], config), NOISE_OWNER[x["arm"]])


class Command(unittest.TestCase):
    def test_design_gate(self):
        """The command line uses the evaluation seed root and reads the design file only after its SHA-256 check."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("evaluation_campaign_cli", PKG / "scripts" / "plan_experiments.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        tmp = Path(tempfile.mkdtemp(prefix="fedsift_design_gate_"))
        try:
            design_path = tmp / "design.json"
            design_path.write_bytes(C.canonical_json(synthetic_design()).encode("utf-8"))
            design_sha = hashlib.sha256(design_path.read_bytes()).hexdigest()
            seed_root = EVALUATION_SEED_ROOT
            reports = []
            for key, chain in final_reports(seed_root).items():
                path = tmp / f"rate_grid_{key.replace('|', '_')}.json"
                path.write_bytes(C.canonical_json(chain[0]).encode("utf-8"))
                reports.append(str(path))

            def args(rate_grid=None):
                return types.SimpleNamespace(design=str(design_path), rate_grid_report=reports if rate_grid is None else rate_grid,
                                             root=str(tmp / "campaigns"), reduction=None, b0_cap=None)
            with self.assertRaisesRegex(Exception, "(?i)sha-256"):   # a synthetic file is not the evaluation design
                cli.load_inputs(args())
            bad = tmp / "rate_grid_bad.json"
            bad.write_bytes(C.canonical_json(final_reports(seed_root)[EP.rate_grid_key("survey", 8.0)][0]).encode("utf-8")
                            + b"\n")
            with self.assertRaises(SystemExit):   # a report file that is not its report's canonical JSON
                cli.load_inputs(args(reports + [str(bad)]), design_sha)
            inputs = cli.load_inputs(args(), design_sha)
            self.assertEqual(inputs["seed_root"], seed_root)
            self.assertIn(P.campaign_tag(SEED_ROOT_PREFIX + seed_root, "clinical", "b0", 4.0), inputs["definitions"])
            design_path.write_bytes(design_path.read_bytes() + b" ")
            with self.assertRaisesRegex(Exception, "(?i)sha-256"):   # an edited design file
                cli.load_inputs(args(), design_sha)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_refuses_test_hooks(self):
        for name in EP.TEST_HOOK_VARIABLES:
            env = dict(os.environ, **{name: "tests.synthetic_source:records"})
            env["PYTHONPATH"] = os.pathsep.join([str(PKG / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
            run = subprocess.run([sys.executable, str(PKG / "scripts" / "plan_experiments.py"), "run",
                                  "--design", "z", "--root", "r",
                                  "--run-tag", "t", "--fit", "a:b", "--calibration", "a:b", "--workers", "1"],
                                 capture_output=True, text=True, env=env, cwd=str(PKG))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("refused", run.stdout + run.stderr)
        os.environ.pop("FEDSIFT_ENTRIES_TEST_RECORDS", None)
        old = os.environ.get("FEDSIFT_ENTRIES_TEST_SOURCE")
        os.environ["FEDSIFT_ENTRIES_TEST_SOURCE"] = "x:y"
        try:
            with self.assertRaises(CA.CampaignError):
                EP.refuse_test_hooks()
        finally:
            if old is None:
                os.environ.pop("FEDSIFT_ENTRIES_TEST_SOURCE")
            else:
                os.environ["FEDSIFT_ENTRIES_TEST_SOURCE"] = old

