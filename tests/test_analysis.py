"""test_analysis: the evaluation analysis (paper Section 5.2) on synthetic rows.

No data record is read: every row, prediction, design value and dataset file is synthetic, and the seed root is a fixed
dummy string. The rows carry planted effects with known answers; the expected values are computed by hand or by a
short independent implementation inside this file, never by the module under test.

  families   the Clinical+Survey family is exactly {4 fixed comparators} x {clinical, survey} x {4, 8, 12}, read from
             protocol; other arms in the rows (the full-step and minimum-public-loss controls, FedAvg, the full step
             with curvature, the ablations) never enter; planted p-values give a different verdict under Holm over 24
             than under Holm over 8 per budget, 12 per dataset and 4 per cell (set A), than under Bonferroni over 24
             (set B), and Holm differs from Hochberg (set C); on Pima planted p-values separate 12 per dataset from 4
             per budget; a comparator near the ceiling stays in the 24 on Clinical/Survey, leaves its cell on Pima
             (Holm over the remaining 11) and is judged by the non-inferiority bound; the Brier family mirrors the
             membership; the BRFSS 2025 family has 12 members; the ablation test is two-sided over K = 60 (a one-sided
             0.03 fails at two-sided 0.06); the attack family has 15 (position, budget) pairs per (attack, dataset)
             and a planted position changes verdict when two attacks are pooled; the simultaneous max-|t| interval
             runs over exactly the dataset's 12 contrasts.
  conditions the per-cell failure condition (pooled passes, one cell fails); the per-cell consent-scenario sentences
             (one passing and one failing sentence; 47 of 48 bounds holding gives two passing cells and one failing,
             no dataset verdict); Holm on ties and on a family whose first step fails; a failed fit scored at
             16.118...; a divergent fit counted; a three-draw arm averaged per draw (predictions never averaged) with
             a failed draw scored and averaged; a comparator near the ceiling judged by the non-inferiority bound;
             Brier disagreeing with log loss flagged; the bootstrap's quantiles equal the closed form on a two-group
             toy; the ablation contribute, trade-off, not-supported, small-harm and failure-route cases.
  run        a full synthetic study (all four datasets, every item at every budget) runs end to end; a rows file
             missing one budget of a three-budget item is refused; two runs write byte-identical outputs; the rows
             file round-trips through the extract's writer and reader; the extract builds completed, failed and
             stopped-after-start rows from synthetic record files and refuses a foreign data source; the BRFSS 2025
             analysis runs on synthetic 2025 scores with its family of 12.
"""

import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]

import numpy as np
from scipy import stats

import fedsift
from fedsift import protocol as P
from fedsift import statistics as ST
from fedsift.constants import BOOTSTRAP_SEED_FORMAT, SEED_ROOT_PREFIX


def _script(name):
    spec = importlib.util.spec_from_file_location(name, PKG / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EX = _script("extract_results")
AN = _script("analyze_results")
BR = _script("analyze_brfss2025")

F = P.CLAIMANT
DUMMY_SEED_ROOT = "0" * 63 + "1"   # never a record's hash; used only as a label in synthetic rows
ROOT = SEED_ROOT_PREFIX + DUMMY_SEED_ROOT
NATIVES = P.NATIVE_ARMS
N_SYN = 6                         # synthetic N on every dataset (the protocol's N patched for the run test)
SCEN_N_SYN = 3
def _tmp():
    return tempfile.TemporaryDirectory(prefix="fedsift_analysis_")


# ---------------------------------------------------------------------------
# Independent helpers (not the module's code)
# ---------------------------------------------------------------------------

def holm_ref(p, alpha=0.05):
    """Holm by its definition: reject the i-th smallest while p_(j) <= alpha/(m-j+1) for every j <= i."""
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, out, going = len(items), {}, True
    for i, (k, v) in enumerate(items):
        going = going and v <= alpha / (m - i)
        out[k] = going
    return out


def hochberg_ref(p, alpha=0.05):
    items = sorted(p.items(), key=lambda kv: kv[1])
    m = len(items)
    cut = -1
    for i in range(m - 1, -1, -1):
        if items[i][1] <= alpha / (m - i):
            cut = i
            break
    return {k: i <= cut for i, (k, _) in enumerate(items)}


Z = np.array([1.2, -0.7, 0.3, -1.1, 0.9, -0.6, 0.4, -0.2, 0.15, -0.35])
Z = (Z - Z.mean()) / Z.std(ddof=1)   # mean 0, SD 1


def diffs_for_p(p, n=10, sd=0.001, alternative="less"):
    """Block differences whose one-sided paired t-test p-value is p (t = t_{n-1}^{-1}(p))."""
    t = stats.t.ppf(p, n - 1) if alternative == "less" else stats.t.isf(p, n - 1)
    return list(t * sd / math.sqrt(n) + sd * Z[:n])


def contrast_input(p, nc=False, brier_p=None, cf=0, cd=0, comp_d=0, auroc=0.0, recall=0.0, checks=(True, True)):
    return dict(log_loss=diffs_for_p(p), brier=diffs_for_p(brier_p if brier_p is not None else p, sd=0.0005),
                nc=nc, claimant_failed=cf, claimant_divergent=cd, comparator_divergent=comp_d, comparator_failed=0,
                auroc=auroc, recall=recall, checks={"auroc": checks[0], "recall": checks[1]})


# ---------------------------------------------------------------------------
# Families and Holm
# ---------------------------------------------------------------------------

class Families(unittest.TestCase):
    def test_primary_cs_membership(self):
        fam = P.family("primary_cs")
        want = {(d, float(e), F, c) for d in ("clinical", "survey") for e in (4, 8, 12) for c in NATIVES}
        self.assertEqual(set(fam["members"]), want)
        self.assertEqual(len(fam["members"]), 24)
        for name, d in (("primary_pima", "pima"), ("primary_debrecen", "debrecen"), ("external", "brfss2025")):
            self.assertEqual(set(P.family(name)["members"]),
                             {(d, float(e), F, c) for e in (4, 8, 12) for c in NATIVES})
        for name in ("primary_cs", "primary_pima", "primary_debrecen", "external"):
            mirror = "brier_" + name.replace("primary_", "")
            self.assertEqual(P.family(mirror)["members"], P.family(name)["members"])
            self.assertEqual(P.family(mirror)["rules"], P.LOG_LOSS_RULES[:1])
        # distractors never enter: an extra member is refused
        rows = {c: contrast_input(0.5) for c in fam["members"]}
        for extra in ("full-step-control", "min-public-loss-control", "fedavg", P.CURVATURE_FULL, P.ABLATION_ARMS[0], "native_dp_fedadam_aug"):
            bad = dict(rows)
            bad[("clinical", 8.0, F, extra)] = contrast_input(0.001)
            self.assertRaises(ValueError, ST.pass_conditions, bad, 0.00046, fam)
        short = dict(rows)
        short.pop(next(iter(short)))
        self.assertRaises(ValueError, ST.pass_conditions, short, 0.00046, fam)

    def _cs_planted(self, p_of):
        fam = P.family("primary_cs")
        rows = {c: contrast_input(p_of.get(c, 0.5)) for c in fam["members"]}
        res = ST.pass_conditions(rows, {"clinical": 0.00046, "survey": 0.000644}, fam)
        return res, {c: res["members"][c]["test"]["p"] for c in fam["members"]}

    def test_set_a_holm24_against_smaller_families(self):
        x = ("clinical", 4.0, F, "dp-fedavg")
        tiny = [("survey", e, F, c) for e in (8.0, 12.0) for c in NATIVES][:5]
        p_of = {x: 0.003, **{t: 1e-6 for t in tiny}}
        res, p = self._cs_planted(p_of)
        for c, v in p.items():
            self.assertAlmostEqual(v, p_of.get(c, 0.5), places=9)
        self.assertFalse(res["members"][x]["significant"])                       # Holm over 24: 6th step, 0.05/19 < 0.003
        self.assertEqual(len(res["holm_members"]), 24)
        per_budget = {c: v for c, v in p.items() if c[1] == 4.0}
        per_dataset = {c: v for c, v in p.items() if c[0] == "clinical"}
        per_cell = {c: v for c, v in p.items() if c[0] == "clinical" and c[1] == 4.0}
        for sub in (per_budget, per_dataset, per_cell):
            self.assertTrue(holm_ref(sub)[x])                             # each smaller family would pass it
        self.assertEqual({c: v["significant"] for c, v in res["members"].items()}, holm_ref(p))

    def test_set_b_holm_against_bonferroni(self):
        y = ("survey", 12.0, F, "uniform-sift")
        tiny = [("clinical", e, F, c) for e in (4.0, 8.0) for c in NATIVES][:5]
        p_of = {y: 0.0025, **{t: 1e-6 for t in tiny}}
        res, p = self._cs_planted(p_of)
        self.assertTrue(res["members"][y]["significant"])                        # 0.0025 <= 0.05/19
        self.assertFalse(p[y] <= 0.05 / 24)                              # Bonferroni over 24 fails it

    def test_set_c_holm_against_hochberg(self):
        fam = P.family("primary_cs")
        p_of = {c: 0.04 for c in fam["members"]}
        res, p = self._cs_planted(p_of)
        self.assertFalse(any(v["significant"] for v in res["members"].values()))
        self.assertTrue(all(hochberg_ref(p).values()))

    def test_pima_12_against_4_per_budget(self):
        fam = P.family("primary_pima")
        x = ("pima", 4.0, F, "dp-fedyogi")
        rows = {c: contrast_input(0.006 if c == x else 0.5) for c in fam["members"]}
        res = ST.pass_conditions(rows, 0.0014, fam)
        self.assertFalse(res["members"][x]["significant"])                       # 0.006 > 0.05/12
        self.assertTrue(holm_ref({c: (0.006 if c == x else 0.5) for c in fam["members"] if c[1] == 4.0})[x])

    def test_near_ceiling_stays_on_cs_and_leaves_on_pima(self):
        fam = P.family("primary_cs")
        nc = ("clinical", 8.0, F, "dp-fedavg")
        rows = {c: contrast_input(0.5 if c == nc else 1e-7, nc=(c == nc)) for c in fam["members"]}
        res = ST.pass_conditions(rows, {"clinical": 0.00046, "survey": 0.000644}, fam)
        self.assertEqual(len(res["holm_members"]), 24)
        self.assertTrue(res["members"][nc]["in_holm_family"])
        self.assertFalse(res["members"][nc]["meets_rule"])               # a near-ceiling comparator adds statements only
        self.assertFalse(res["cells"][("clinical", 8.0)])
        pf = P.family("primary_pima")
        ncp = ("pima", 8.0, F, "dp-fedavg")
        x = ("pima", 4.0, F, "dp-fedadam")
        rows = {}
        for c in pf["members"]:
            if c == ncp:
                inp = contrast_input(0.5, nc=True)
                inp["log_loss"] = [0.0001 + 0.0002 * z for z in Z]      # upper bound far below +Delta_m/2
            else:
                inp = contrast_input(0.0044 if c == x else 0.5)
            rows[c] = inp
        res = ST.pass_conditions(rows, 0.0014, pf)
        self.assertEqual(len(res["holm_members"]), 11)
        self.assertNotIn(ncp, res["holm_members"])
        self.assertTrue(res["members"][x]["significant"])                        # 0.0044 <= 0.05/11, > 0.05/12
        self.assertFalse(0.0044 <= 0.05 / 12)
        v = res["members"][ncp]
        self.assertIsNone(v["significant"])
        t = stats.t.ppf(0.95, 9)
        upper = np.mean(rows[ncp]["log_loss"]) + t * np.std(rows[ncp]["log_loss"], ddof=1) / math.sqrt(10)
        self.assertAlmostEqual(v["ni"]["upper_one_sided"], upper, places=12)
        self.assertTrue(v["ni"]["holds"] and v["meets_rule"])            # judged by the non-inferiority bound

    def test_brier_mirror_disagreement(self):
        fam, bfam = P.family("primary_pima"), P.family("brier_pima")
        rows = {c: contrast_input(1e-8, brier_p=1e-8) for c in fam["members"]}
        x = ("pima", 12.0, F, "uniform-sift")
        rows[x] = contrast_input(1e-8, brier_p=0.4)
        ll = ST.pass_conditions(rows, 0.0001, fam)
        br = ST.pass_conditions(rows, 0.0001, bfam)
        self.assertEqual(set(br["members"]), set(ll["members"]))
        self.assertTrue(ll["members"][x]["significant"])
        self.assertFalse(br["members"][x]["significant"])
        self.assertNotIn("lead_reached", br["members"][x])                        # Brier: superiority test only

    def test_ablation_two_sided_60(self):
        fam = P.family("ablation_loss")
        self.assertEqual(len(fam["members"]), 60)
        self.assertEqual(fam["sided"], "two")
        x = fam["members"][7]
        rows = {k: dict(diffs=diffs_for_p(1e-9, alternative="greater"), half=0.0001) for k in fam["members"]}
        rows[x] = dict(diffs=diffs_for_p(0.03, alternative="greater"), half=0.0001)
        res = ST.ablation_verdicts(rows, fam)
        self.assertAlmostEqual(res["members"][x]["test"]["p"], 0.03, places=9)
        self.assertAlmostEqual(res["members"][x]["test"]["p_two_sided"], 0.06, places=9)
        self.assertFalse(res["members"][x]["significant"])               # two-sided 0.06 at the last step 0.05/1
        self.assertTrue(holm_ref({k: (0.03 if k == x else 1e-9) for k in fam["members"]})[x])   # one-sided would pass

    def test_attack_families_and_record_group_sets(self):
        for attack in P.MALICIOUS_ATTACKS:
            for d in P.DATASETS:
                fam = P.family(f"attack_{attack}_{d}")
                self.assertEqual(len(fam["members"]), 15)
                self.assertEqual(set(fam["members"]), {(p, float(e)) for p in range(5) for e in (4, 8, 12)})
        x = (2, 8.0)
        own = {m: (0.003 if m == x else 0.5) for m in P.family("attack_label_flip_pima")["members"]}
        pooled = {("lf",) + m: v for m, v in own.items()}
        pooled.update({("sf",) + m: 0.5 for m in P.family("attack_sign_flip_pima")["members"]})
        self.assertTrue(ST.holm(own)[x][1])                              # 0.003 <= 0.05/15
        self.assertFalse(ST.holm(pooled)[("lf",) + x][1])                # pooling two attacks: 0.05/30
        sets = P.simultaneous_interval_sets()
        for d in P.DATASETS + ("brfss2025",):
            self.assertEqual(set(sets[d]), {(d, float(e), F, c) for e in (4, 8, 12) for c in NATIVES})
        rng = np.random.default_rng(3)
        est = {c: dict(effect=0.0, draws=rng.normal(0, 1, 2000)) for c in sets["pima"]}
        sim = ST.max_t_simultaneous(est, sets["pima"])
        self.assertGreater(sim["critical"], 1.9)                         # wider than one pointwise interval
        bad = dict(est)
        bad.pop(sets["pima"][0])
        self.assertRaises(ValueError, ST.max_t_simultaneous, bad, sets["pima"])
        bad[("debrecen", 8.0, F, "dp-fedavg")] = est[sets["pima"][1]]
        self.assertRaises(ValueError, ST.max_t_simultaneous, bad, sets["pima"])

    def test_holm_ties_and_first_step_failure(self):
        p = {"a": 0.01, "b": 0.01, "c": 0.01, "d": 0.2}
        out = ST.holm(p)
        self.assertEqual({k: v[1] for k, v in out.items()}, {"a": True, "b": True, "c": True, "d": False})
        self.assertEqual({k: v[0] for k, v in out.items()}, {"a": 0.04, "b": 0.04, "c": 0.04, "d": 0.2})
        out = ST.holm({"a": 0.02, "b": 0.03, "c": 0.0001 * 0 + 0.04})
        self.assertFalse(any(v[1] for v in out.values()))                # 0.02 > 0.05/3: nothing passes
        self.assertEqual({k: v[1] for k, v in out.items()}, holm_ref({"a": 0.02, "b": 0.03, "c": 0.04}))


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def frow(dataset, arm, block, fold, status="completed", log_loss=0.5, brier=0.2, draw=0, rep=None, records=10,
         positives=3, divergent=False, counts=(2, 1, 6, 1)):
    tp, fn, tn, fp = counts
    return dict(dataset=dataset, arm=arm, block=block, fold=fold, draw=draw, rep=rep, status=status,
                log_loss=None if status == "failed" else log_loss, brier=None if status == "failed" else brier,
                test_records=records, test_positives=positives, divergent=divergent, tp=tp, fn=fn, tn=tn, fp=fp,
                task_id=f"{arm}-{block}-{fold}-{draw}-{rep}")


class Rules(unittest.TestCase):
    def test_failure_condition_per_cell(self):
        fam = P.family("primary_pima")
        rows = {}
        div = {4.0: (0, 1), 8.0: (0, 1), 12.0: (3, 1)}                   # claimant, comparator
        for c in fam["members"]:
            cd, comp = div[c[1]]
            rows[c] = contrast_input(1e-8, cd=cd, comp_d=comp)
        res = ST.pass_conditions(rows, 0.0001, fam)
        x = ("pima", 12.0, F, "dp-fedavg")
        self.assertFalse(res["members"][x]["divergence_within_comparator"])
        self.assertTrue(res["members"][("pima", 4.0, F, "dp-fedavg")]["divergence_within_comparator"])
        pooled_claimant = sum(div[e][0] for e in div)
        pooled_comparator = sum(div[e][1] for e in div)
        self.assertLessEqual(pooled_claimant, pooled_comparator)          # the pooled count would pass
        self.assertFalse(res["cells"][("pima", 12.0)])
        self.assertTrue(res["cells"][("pima", 4.0)])

    def test_failed_fedsift_fit_blocks_every_cell(self):
        fam = P.family("primary_debrecen")
        rows = {c: contrast_input(1e-8, cf=1) for c in fam["members"]}
        res = ST.pass_conditions(rows, 0.0001, fam)
        self.assertFalse(any(res["cells"].values()))

    def test_consent_sentences_per_cell(self):
        cells = P.consent_scenario_cells()
        rows = {}
        for e, holds in ((4.0, True), (8.0, False), (12.0, True)):
            rows[("clinical", e)] = {b: [(-0.002 if holds else 0.002) + 0.0001 * z for z in Z]
                                     for b in cells[("clinical", e)]}
        res = ST.consent_scenario_bounds(rows, {"clinical": 0.00046})
        self.assertTrue(res[("clinical", 4.0)]["sentence_holds"])
        self.assertFalse(res[("clinical", 8.0)]["sentence_holds"])
        self.assertEqual(len(res[("clinical", 8.0)]["failed_bounds"]), 16)
        # 47 of 48 hold: two passing cells, one failing cell naming the one bound
        rows = {("pima", e): {b: [-0.002 + 0.0001 * z for z in Z] for b in cells[("pima", e)]} for e in (4.0, 8.0, 12.0)}
        bad = ("B2", "dp-fedyogi")
        rows[("pima", 12.0)][bad] = [0.003 + 0.0001 * z for z in Z]
        res = ST.consent_scenario_bounds(rows, {"pima": 0.0014})
        self.assertEqual([res[("pima", e)]["sentence_holds"] for e in (4.0, 8.0, 12.0)], [True, True, False])
        failed = res[("pima", 12.0)]["failed_bounds"]
        self.assertEqual([(f["scenario"], f["comparator"]) for f in failed], [bad])
        self.assertAlmostEqual(failed[0]["d_s"], 0.003, places=12)
        self.assertEqual(set(res), {("pima", 4.0), ("pima", 8.0), ("pima", 12.0)})   # no dataset-wide key
        rows[("pima", 4.0)].pop(bad)
        self.assertRaises(ValueError, ST.consent_scenario_bounds, rows, {"pima": 0.0014})

    def test_consent_margin_is_half_delta_m(self):
        """A bound between Delta_m/2 and Delta_m fails; one just below Delta_m/2 holds (the margin is Delta_m/2)."""
        half, s = 0.0014, 0.00001
        t1 = stats.t.ppf(0.95, len(Z) - 1)

        def at_upper(u):
            return [u - t1 * s / math.sqrt(len(Z)) + s * z for z in Z]
        keys = P.consent_scenario_cells()[("pima", 4.0)]
        bounds = {b: [-0.002 + 0.0001 * z for z in Z] for b in keys}
        between, below = keys[0], keys[1]
        bounds[between] = at_upper(1.5 * half)
        bounds[below] = at_upper(0.9 * half)
        res = ST.consent_scenario_bounds({("pima", 4.0): bounds}, {"pima": half})[("pima", 4.0)]
        self.assertAlmostEqual(res["bounds"][between]["upper_one_sided"], 1.5 * half, places=12)
        self.assertAlmostEqual(res["bounds"][below]["upper_one_sided"], 0.9 * half, places=12)
        self.assertEqual(res["bounds"][between]["margin"], half)
        self.assertFalse(res["bounds"][between]["holds"])
        self.assertTrue(res["bounds"][below]["holds"])
        self.assertFalse(res["sentence_holds"])
        self.assertEqual([(f["scenario"], f["comparator"]) for f in res["failed_bounds"]], [between])

    def test_duplicate_formal_row_refused(self):
        rows = [frow("pima", F, 0, f, rep=r) for r in P.LR_REPS for f in P.OUTER_FOLDS]
        self.assertAlmostEqual(ST.block_losses(rows)["values"][0], 0.5, places=12)
        dup = rows + [dict(rows[3])]
        for fn in (lambda r: ST.block_losses(r), lambda r: ST.block_losses(r, "brier"),
                   lambda r: ST.block_count_metrics(r), lambda r: ST.block_losses(r, pool="fold_mean")):
            self.assertRaisesRegex(ValueError, "two rows", fn, dup)

    def test_secondary_checks_out_of_force(self):
        """A secondary check the design file does not retain neither blocks the secondary condition nor counts; a
        retained check does."""
        fam = P.family("primary_pima")
        x = ("pima", 12.0, F, "dp-fedadam")
        rows = {c: contrast_input(1e-8) for c in fam["members"]}
        rows[x] = contrast_input(1e-8, recall=-0.05, checks=(True, False))
        res = ST.pass_conditions(rows, 0.0001, fam)
        self.assertFalse(res["members"][x]["secondary_checks"]["recall"]["in_force"])
        self.assertFalse(res["members"][x]["secondary_checks"]["recall"]["passed"])
        self.assertTrue(res["members"][x]["secondary_checks_pass"])
        rows[x] = contrast_input(1e-8, recall=-0.05, checks=(True, True))
        self.assertFalse(ST.pass_conditions(rows, 0.0001, fam)["members"][x]["secondary_checks_pass"])

    def test_unfavourable_named(self):
        """Every contrast in which FedSift is worse is named, and at reporting level 5 every failed non-inferiority
        check is named with d and its bound."""
        def t(mean):
            return dict(mean=mean, ci_low=mean - 0.001, ci_high=mean + 0.001)
        a, b, c, u = NATIVES
        cell = dict(contrasts={a: dict(role="family", metrics=dict(log_loss=t(0.0004), brier=t(-0.0002))),
                               b: dict(role="family", metrics=dict(log_loss=t(-0.0004), brier=t(0.0001))),
                               c: dict(role="family", metrics=dict(log_loss=t(-0.0004), brier=t(-0.0001))),
                               u: dict(role="family", metrics=dict(log_loss=t(-0.0004), brier=t(-0.0001))),
                               "full-step-control": dict(role="mechanism_control", metrics=dict(log_loss=t(0.0002), brier=None)),
                               P.FEDAVG: dict(role="reference", metrics=dict(log_loss=t(-0.01), brier=t(-0.01)))})

        def v(name, d, non_inferior, upper):
            return dict(contrast=name, d=d, non_inferior=non_inferior, significant=False, brier_significant=False, brier_disagreement=False,
                        simultaneous=[-1.0, 1.0], secondary_checks={}, no_excess_failures=True, secondary_checks_pass=True,
                        ni=dict(upper_one_sided=upper, margin=0.0007, holds=upper <= 0.0007))
        verdicts = {a: v("A", 0.0004, False, 0.0011), b: v("B", -0.0004, True, 0.0001),
                    c: v("C", -0.0004, True, 0.0001), u: v("U", -0.0004, True, 0.0001)}
        out = AN._unfavourable(cell, verdicts, 5)
        worse = {(x["comparator"], x["metric"]) for x in out if x["kind"] == "FedSift worse (d > 0)"}
        self.assertEqual(worse, {(a, "log_loss"), (b, "brier"), ("full-step-control", "log_loss")})
        failures = [x for x in out if x["kind"] == "not non-inferior (level 5)"]
        self.assertEqual([(x["comparator"], x["d"], x["upper_one_sided"], x["margin"]) for x in failures],
                         [(a, 0.0004, 0.0011, 0.0007)])
        self.assertEqual([x for x in AN._unfavourable(cell, verdicts, 4) if x["kind"] == "not non-inferior (level 5)"],
                         [])

    def test_failed_fit_and_three_draws(self):
        rows = []
        for b in range(2):
            for draw in range(3):
                for f in P.OUTER_FOLDS:
                    st = "failed" if (b, draw, f) == (1, 2, 3) else "completed"
                    rows.append(frow("clinical", "uniform-sift", b, f, st, log_loss=0.3 + 0.01 * draw,
                                     brier=0.1, draw=draw, records=10 + f))
        out = ST.block_losses(rows, "log_loss")
        self.assertEqual(out["failed"], 1)
        w = [10 + f for f in P.OUTER_FOLDS]
        draw2 = sum(wi * (P.FAILED_FIT_LOG_LOSS if f == 3 else 0.32) for wi, f in zip(w, P.OUTER_FOLDS)) / sum(w)
        self.assertAlmostEqual(out["values"][1], (0.30 + 0.31 + draw2) / 3, places=12)
        self.assertAlmostEqual(out["values"][0], 0.31, places=12)
        self.assertEqual(P.FAILED_FIT_LOG_LOSS, -math.log(1e-7))
        self.assertAlmostEqual(ST.block_losses(rows, "brier")["values"][1],
                               (0.1 + 0.1 + sum(wi * (1.0 if f == 3 else 0.1) for wi, f in zip(w, P.OUTER_FOLDS))
                                / sum(w)) / 3, places=12)
        # a missing draw is refused (a failed draw has a row and is never dropped)
        self.assertRaises(ValueError, ST.block_losses, [r for r in rows if not (r["block"] == 1 and r["draw"] == 2
                                                                                and r["fold"] == 3)], "log_loss")

    def test_metrics_per_draw_never_averaged_predictions(self):
        y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 0])
        draws = [np.array([.1, .9, .2, .3, .8, .7, .1, .6, .4, .2]), np.array([.6, .2, .1, .9, .5, .3, .2, .8, .1, .7]),
                 np.array([.2, .7, .3, .6, .4, .5, .9, .3, .2, .1])]
        per_draw = np.mean([ST.ranked_metrics(y, p)["auroc"] for p in draws])
        averaged_predictions = ST.ranked_metrics(y, np.mean(draws, axis=0))["auroc"]
        self.assertNotAlmostEqual(per_draw, averaged_predictions, places=6)
        values = {0: {(d, None): dict(auroc=ST.ranked_metrics(y, p)["auroc"]) for d, p in enumerate(draws)}}
        self.assertAlmostEqual(ST.average_units(values)["auroc"][0], per_draw, places=12)
        # a failed fit's predictions are misranked
        self.assertEqual(ST.ranked_metrics(y, ST.failed_predictions(y))["auroc"], 0.0)
        self.assertAlmostEqual(float(np.mean(ST.record_losses(y, ST.failed_predictions(y)))), P.FAILED_FIT_LOG_LOSS,
                               places=9)

    def test_divergence(self):
        const = ST.constant_predictor_loss(100, 30, 0.25)
        self.assertAlmostEqual(const, -(0.3 * math.log(0.25) + 0.7 * math.log(0.75)), places=14)
        self.assertTrue(ST.is_divergent(const + 1e-9, const))
        self.assertFalse(ST.is_divergent(const, const))
        rows = [frow("pima", F, 0, f, log_loss=0.5, rep=r, divergent=(r, f) == (1, 2)) for r in P.LR_REPS
                for f in P.OUTER_FOLDS]
        self.assertEqual(ST.block_losses(rows)["divergent"], 1)

    def test_bootstrap_closed_form(self):
        # two groups, one stratum: each resample is (2,0), (1,1) or (0,2) groups with probabilities 1/4, 1/2, 1/4;
        # the 2.5% and 97.5% quantiles are the two group means
        values = np.array([1.0, 1.0, 1.0, 5.0])
        groups = np.array([0, 0, 0, 1])
        res = ST.record_group_bootstrap(values, groups, np.zeros(4), seed=7)
        self.assertEqual(res["low"], 1.0)
        self.assertEqual(res["high"], 5.0)
        frac = np.mean(np.isclose(res["draws"], 2.0))                    # (1,1): (3*1 + 5)/4 = 2
        self.assertLess(abs(frac - 0.5), 0.05)
        self.assertEqual(res["effect"], 2.0)
        again = ST.record_group_bootstrap(values, groups, np.zeros(4), seed=7)
        self.assertTrue(np.array_equal(res["draws"], again["draws"]))
        self.assertRaises(ValueError, ST.record_group_bootstrap, values, groups, np.array([0, 1, 0, 0]), 7)
        # stratified: the positive-containing group count is fixed in every resample
        g = np.arange(6)
        s = np.array([1, 1, 0, 0, 0, 0])
        for _, m, _ in ST.group_multiplicities(g, s, 11, resamples=50):
            self.assertTrue(np.all(m[:, :2].sum(axis=1) == 2) and np.all(m[:, 2:].sum(axis=1) == 4))

    def test_ranked_bootstrap_equal_weights(self):
        rng = np.random.default_rng(5)
        y = rng.integers(0, 2, 40)
        p = np.round(rng.random(40), 1)
        unit = dict(labels=y, probabilities=p, predicted=p >= 0.5, row_ids=np.arange(40))
        out = ST.ranked_bootstrap({"a": [unit]}, np.arange(40), np.zeros(40), seed=1, resamples=4)
        self.assertEqual(out["a"]["auroc"].shape, (4,))
        o = np.argsort(-p, kind="stable")
        auc, ap = ST._weighted_ranked(y[o], p[o], np.ones((1, 40)))
        from fedsift import evaluation as EV
        m = EV.binary_metrics(y, p)
        self.assertAlmostEqual(auc[0], m["auroc"], places=12)
        self.assertAlmostEqual(ap[0], m["average_precision"], places=12)

    def test_ablation_labels(self):
        fam_l, fam_f = P.family("ablation_loss"), P.family("ablation_failure")
        half = 0.0005
        rows = {k: dict(diffs=diffs_for_p(0.5, alternative="greater"), half=half) for k in fam_l["members"]}

        def planted(mean):
            return [mean + 0.00002 * z for z in Z]
        rows[("public_initialization", "pima", 8.0)]["diffs"] = planted(0.002)              # contributes
        rows[("curvature_transformation", "pima", 4.0)]["diffs"] = planted(0.002)              # contributes ...
        rows[("curvature_transformation", "survey", 12.0)]["diffs"] = planted(-0.002)          # ... and harms: trade-off
        rows[("output_selection", "debrecen", 4.0)]["diffs"] = planted(0.002)         # contributes
        rows[("output_selection", "clinical", 8.0)]["diffs"] = planted(-0.0002)       # small harm below Delta_m/2
        lv = ST.ablation_verdicts(rows, fam_l)
        self.assertEqual(lv["members"][("public_initialization", "pima", 8.0)]["verdict"], "contributes")
        self.assertEqual(lv["members"][("curvature_transformation", "survey", 12.0)]["verdict"], "harms")
        self.assertEqual(lv["members"][("output_selection", "clinical", 8.0)]["verdict"], "small harm below Delta_m/2")
        frows = {k: dict(units=[(False, False, 0.0001 * z) for z in Z], half=half) for k in fam_f["members"]}
        frows[("loss_difference_screening", "debrecen")]["units"] = ([(True, False, None)] * 10 + [(False, False, 0.00001 * z) for z in Z])
        fv = ST.ablation_verdicts(frows, fam_f)
        self.assertAlmostEqual(fv["members"][("loss_difference_screening", "debrecen")]["p"], 0.5 ** 10, places=15)
        self.assertTrue(fv["members"][("loss_difference_screening", "debrecen")]["prevents_failures"])
        labels = ST.module_labels(lv, fv)
        got = {m: v["label"] for m, v in labels["modules"].items()}
        self.assertEqual(got, {"public_initialization": "supported", "curvature_transformation": "trade-off", "short_memory_direction": "not supported", "loss_difference_screening": "supported",
                               "output_selection": "supported", "output_weight_scaling": "not supported"})
        self.assertFalse(labels["objective2_met"])
        self.assertEqual(labels["modules"]["output_selection"]["small_harm_cells"], [("clinical", 8.0)])

    def test_reporting_level(self):
        def v(sup, non_inferior, nc=False):
            return dict(superior=sup, non_inferior=non_inferior, nc=nc)
        a, b, c, u = NATIVES
        self.assertEqual(ST.reporting_level(dict(pc=True, comparators={k: v(True, True) for k in NATIVES})), 1)
        self.assertEqual(ST.reporting_level(dict(pc=False, comparators={a: v(True, True), b: v(True, True),
                                                                        c: v(True, True), u: v(False, True)})), 2)
        self.assertEqual(ST.reporting_level(dict(pc=False, comparators={a: v(False, True, nc=True), b: v(True, True),
                                                                        c: v(True, True), u: v(False, True)})), 2)
        self.assertEqual(ST.reporting_level(dict(pc=False, comparators={a: v(True, True), b: v(False, True),
                                                                        c: v(False, True), u: v(False, True)})), 3)
        self.assertEqual(ST.reporting_level(dict(pc=False, comparators={k: v(False, True) for k in NATIVES})), 4)
        self.assertEqual(ST.reporting_level(dict(pc=False, comparators={a: v(True, True), b: v(False, False),
                                                                        c: v(False, True), u: v(False, True)})), 5)


# ---------------------------------------------------------------------------
# A full synthetic study
# ---------------------------------------------------------------------------

def _seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def make_info(dataset):
    n = 60 if dataset in P.MLP_DATASETS else 40
    rng = np.random.default_rng(_seed("records", dataset))
    y = (rng.random(n) < 0.35).astype(np.int64)
    group = np.arange(n) // 2
    reps = P.LR_REPS if dataset in P.LR_DATASETS else (None,)
    test_fold = np.zeros((len(reps), n), dtype=np.int8)
    for r in range(len(reps)):
        test_fold[r] = (group + r) % 5
    for r in range(len(reps)):
        for f in P.OUTER_FOLDS:
            m = test_fold[r] == f
            y[np.flatnonzero(m)[:1]] = 1
            y[np.flatnonzero(m)[1:2]] = 0
    pos = np.zeros(n, dtype=np.int8)
    for g in np.unique(group):
        pos[group == g] = 1 if y[group == g].any() else 0
    rate = np.zeros((len(reps), 5))
    nt = np.zeros((len(reps), 5), dtype=np.int64)
    kt = np.zeros((len(reps), 5), dtype=np.int64)
    for r in range(len(reps)):
        for f in P.OUTER_FOLDS:
            m = test_fold[r] == f
            rate[r, f] = y[~m].mean()
            nt[r, f] = m.sum()
            kt[r, f] = y[m].sum()
    z = 1.6 * (y - 0.35) + rng.normal(0, 0.9, n)
    return dict(row_ids=np.arange(100, 100 + n, dtype=np.int64), labels=y, group=group.astype(np.int64),
                group_positive=pos, test_fold=test_fold, train_positive_rate=rate, test_records=nt, test_positives=kt,
                _z=z)


ARM_SCALE = {F: 1.0, "dp-fedavg": 0.55, "dp-fedadam": 0.7, "dp-fedyogi": 0.65,
             "uniform-sift": 0.8, "full-step-control": 0.9, "min-public-loss-control": 0.85, P.CURVATURE_FULL: 0.9, P.FEDAVG: 1.05}


def predictions(info, row):
    fi = EX.fold_info(info, ST._design_dataset(row["dataset"]), row["rep"], row["fold"])
    idx = np.searchsorted(info["row_ids"], fi["row_ids"])
    rng = np.random.default_rng(_seed(row["task_id"]))
    scale = ARM_SCALE.get(row["arm"], 0.95)
    if row.get("_diverge"):
        scale = -1.5
    logit = scale * info["_z"][idx] + rng.normal(0, 0.15, len(idx)) - 0.6
    p = 1 / (1 + np.exp(-logit))
    return dict(row_ids=fi["row_ids"], labels=fi["labels"], probabilities=p)


def synthetic_rows(infos, failed=(), diverge=(), drop=None):
    """Every formal row of a synthetic evaluation: every item at every budget on every dataset."""
    rows = []
    for d in P.DATASETS:
        info = infos[d]
        for kind, spec in P.ITEMS.items():
            if d not in spec["datasets"]:
                continue
            for eps in spec["budgets"]:
                if drop == (d, kind, eps):
                    continue
                for scen in (P.SCENARIOS if spec["scenarios"] else ("B0",)):
                    tag = P.campaign_tag(ROOT, d, kind, eps, None if scen == "B0" else scen)
                    blocks = P.item_blocks(kind, d, DESIGN_FILE)
                    for arm in P.item_arms(kind, d, eps):
                        units = P.attack_units() if spec["attack"] else ("",)
                        ndraw = 1 if spec["attack"] else P.draws(d, arm)
                        for attack in units:
                            for b in range(blocks):
                                for rep in (P.LR_REPS if d in P.LR_DATASETS else (None,)):
                                    for draw in range(ndraw):
                                        for f in P.OUTER_FOLDS:
                                            rows.append(_row(info, d, kind, eps, scen, tag, arm, b, rep, draw, f,
                                                             attack, failed, diverge))
    return rows


def _row(info, d, kind, eps, scen, tag, arm, b, rep, draw, f, attack, failed, diverge):
    key = (d, kind, eps, scen, arm, b, rep, draw, f)
    task_id = hashlib.sha256(repr((key, attack)).encode()).hexdigest()[:32]
    fi = EX.fold_info(info, d, rep, f)
    row = dict(run_tag=tag, seed_tag=ROOT, campaign_kind=kind, dataset=d, arm=arm,
               role=EX.role_of(arm, kind, attack), epsilon=eps, scenario=scen, rep=rep, fold=f, block=b, draw=draw,
               attack=attack, node=task_id, task_id=task_id, candidate_id=0, config_sha256="c" * 64,
               noise_owner=arm, data_source="package_loaders", test_records=fi["test_records"],
               test_positives=fi["test_positives"], train_positive_rate=fi["train_positive_rate"],
               constant_predictor_log_loss=ST.constant_predictor_loss(fi["test_records"], fi["test_positives"],
                                                                      fi["train_positive_rate"]),
               record_path="", record_sha256="", arrays_path="", arrays_sha256="",
               failure_code="", log_loss_definition="synthetic", threshold_candidate_set="observed_scores")
    if key in failed:
        row.update(status="failed", failure_code="error", divergent=False, log_loss_scored=P.FAILED_FIT_LOG_LOSS,
                   brier_scored=P.FAILED_FIT_BRIER)
        for k in EX.FIELDS:
            row.setdefault(k, None)
        return row
    row["_diverge"] = key in diverge
    a = predictions(info, row)
    y, p = a["labels"], a["probabilities"]
    ll = float(np.mean(ST.record_losses(y, p)))
    thr = 0.3
    pred = p >= thr
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(y.sum()) - tp, len(y) - int(y.sum()) - fp
    cm = ST.count_metrics(tp, fn, tn, fp)
    rk = ST.ranked_metrics(y, p)
    row.update(status="completed", divergent=ST.is_divergent(ll, row["constant_predictor_log_loss"]), log_loss=ll,
               log_loss_scored=ll, brier=float(np.mean((p - y) ** 2)), brier_scored=float(np.mean((p - y) ** 2)),
               threshold=thr, tp=tp, fn=fn, tn=tn, fp=fp, sensitivity_threshold=0.35, sensitivity_recall=None,
               selection_recall=0.85, oe_ratio=None, calibration_intercept=None, calibration_slope=None, **cm, **rk)
    row.pop("_diverge")
    return row


def make_design():
    out = dict(schema=P.DESIGN_SCHEMA, datasets={})
    for d in P.DATASETS:
        half = P.HALF_DELTA_M_KEPT.get(d, 0.0014)
        e = dict(half_delta_m=half, delta_m=dict(value=2 * half, per_budget=(None if d in P.MLP_DATASETS else
                                                                             {"4": 0.0026, "8": 0.0028,
                                                                              "12": 0.003})),
                 nc_classes={"4": [], "8": (["dp-fedavg"] if d == "pima" else []), "12": []},
                 margins_retained=(None if d in P.MLP_DATASETS else
                                   {k: {c: {"auroc": True, "recall": k != "12"} for c in NATIVES}
                                    for k in ("4", "8", "12")}),
                 n=dict(value=N_SYN), scenario_n=dict(value=SCEN_N_SYN), selection_error=dict(computable=False,
                                                                                               wording="w"),
                 power_labels={})
        out["datasets"][d] = e
    return out


DESIGN_FILE = None
_SAVED = {}


def setUpModule():
    global DESIGN_FILE
    _SAVED.update(N_BLOCKS_KEPT=P.N_BLOCKS_KEPT, SCENARIO_N_KEPT=P.SCENARIO_N_KEPT)
    P.N_BLOCKS_KEPT = {"clinical": N_SYN, "survey": N_SYN}
    P.SCENARIO_N_KEPT = {"survey": SCEN_N_SYN, "pima": SCEN_N_SYN, "debrecen": SCEN_N_SYN}
    DESIGN_FILE = make_design()


def tearDownModule():
    for k, v in _SAVED.items():
        setattr(P, k, v)


INFOS = {d: make_info(d) for d in P.DATASETS}
FAILED = {("clinical", "b0", 4.0, "B0", "dp-fedadam", 1, None, 0, 2),
          ("debrecen", "b0", 8.0, "B0", F, 0, 1, 0, 1)}            # one failed FedSift fit on Debrecen
DIVERGE = {("pima", "b0", 12.0, "B0", F, 2, 1, 0, 3)}


def arrays_of_factory():
    def arrays_of(row):
        return predictions(INFOS[ST._design_dataset(row["dataset"])], dict(row, _diverge=(
            (row["dataset"], row["campaign_kind"], row["epsilon"], row["scenario"], row["arm"], row["block"],
             row["rep"], row["draw"], row["fold"]) in DIVERGE)))
    return arrays_of


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic_rows(INFOS, FAILED, DIVERGE)
        cls.seeds = {d: _seed("bootstrap", d) % (2 ** 63) for d in P.DATASETS}
        cls.results, cls.tables = AN.analyze(cls.rows, DESIGN_FILE, INFOS, arrays_of_factory(), cls.seeds)

    def test_refuses_missing_budget(self):
        rows = [r for r in self.rows if not (r["dataset"] == "debrecen" and r["campaign_kind"] == "ablations"
                                             and r["epsilon"] == 12.0)]
        with self.assertRaises(SystemExit) as cm:
            AN.analyze(rows, DESIGN_FILE, INFOS, arrays_of_factory(), self.seeds)
        self.assertIn("debrecen/ablations: rows lack epsilon 12", str(cm.exception))
        rows = [r for r in self.rows if not (r["dataset"] == "survey" and r["campaign_kind"] == "attack"
                                             and r["epsilon"] == 4.0)]
        self.assertIn("survey/attack: rows lack epsilon 4", " ".join(AN.budget_problems(rows)))
        self.assertTrue(any("no rows of dataset pima" in p for p in AN.budget_problems(
            [r for r in self.rows if r["dataset"] != "pima"])))

    def test_families_in_the_run(self):
        fams = self.results["families"]
        self.assertEqual(fams["primary_cs"]["size"], 24)
        self.assertEqual(len(fams["primary_cs"]["holm_members"]), 24)
        self.assertEqual(fams["primary_pima"]["size"], 12)
        self.assertEqual(len(fams["primary_pima"]["holm_members"]), 11)   # DP-FedAvg NC at epsilon 8 leaves
        self.assertEqual(fams["primary_debrecen"]["size"], 12)
        self.assertEqual(set(fams), {"primary_cs", "primary_pima", "primary_debrecen", "brier_cs", "brier_pima",
                                     "brier_debrecen"})
        for name, fam in fams.items():
            for cid in fam["members"]:
                self.assertIn(cid.split("|")[3], NATIVES, name)          # no distractor arm entered
        self.assertEqual(self.results["ablations"]["loss_family"]["k"], 60)
        self.assertEqual(self.results["ablations"]["failure_family"]["k"], 21)
        self.assertEqual(len(self.results["consent_scenarios"]["cells"]), 12)
        for d in P.DATASETS:
            self.assertEqual(len(self.results["datasets"][d]["simultaneous"]["members"]), 12)

    def test_independent_recomputation_of_one_contrast(self):
        """Holm over 24 recomputed from the predictions by an independent pooled-loss computation."""
        arrays_of = arrays_of_factory()

        def block_loss(d, eps, arm):
            out = {}
            for b in range(N_SYN):
                per_draw = []
                for draw in range(P.draws(d, arm)):
                    rs = [r for r in self.rows if r["dataset"] == d and r["campaign_kind"] == "b0"
                          and r["epsilon"] == eps and r["arm"] == arm and r["block"] == b and r["draw"] == draw]
                    tot, n = 0.0, 0
                    for r in rs:
                        if r["status"] == "failed":
                            tot += -math.log(1e-7) * r["test_records"]
                        else:
                            a = arrays_of(r)
                            p = np.clip(a["probabilities"], 1e-7, 1 - 1e-7)
                            y = a["labels"]
                            tot += float(np.sum(-(y * np.log(p) + (1 - y) * np.log(1 - p))))
                        n += r["test_records"]
                    per_draw.append(tot / n)
                out[b] = sum(per_draw) / len(per_draw)
            return out
        pvals = {}
        for d in ("clinical", "survey"):
            for eps in P.BUDGETS:
                fb = block_loss(d, eps, F)
                for c in NATIVES:
                    cb = block_loss(d, eps, c)
                    diff = [fb[b] - cb[b] for b in range(N_SYN)]
                    t = np.mean(diff) / (np.std(diff, ddof=1) / math.sqrt(N_SYN))
                    pvals[(d, float(eps), F, c)] = stats.t.cdf(t, N_SYN - 1)
        ref = holm_ref(pvals)
        fam = self.results["families"]["primary_cs"]["members"]
        for c, rej in ref.items():
            self.assertEqual(fam[P.contrast_id(c)]["significant"], rej, c)
            self.assertAlmostEqual(fam[P.contrast_id(c)]["one_sided_p"], pvals[c], places=10)

    def test_failures_and_divergence_in_tables(self):
        fails = self.tables["failures"]
        self.assertTrue(any(r["status"] == "failed" and r["arm"] == "dp-fedadam" and r["dataset"] == "clinical"
                            for r in fails))
        self.assertTrue(any(r["divergent"] and r["arm"] == F and r["dataset"] == "pima" for r in fails))
        cell = self.results["datasets"]["pima"]["cells"]["12"]
        self.assertEqual(cell["arms"][F]["divergent"], 1)
        self.assertGreaterEqual(cell["verdicts"]["dp-fedavg"]["divergent_fits_pooled"]["claimant"], 1)
        c4 = self.results["datasets"]["clinical"]["cells"]["4"]
        self.assertEqual(c4["arms"]["dp-fedadam"]["failed"], 1)
        self.assertTrue(c4["verdicts"]["dp-fedadam"]["comparator_flag"]["flagged"])

    def test_failed_fedsift_fit_end_to_end(self):
        """One failed FedSift formal fit (Debrecen, epsilon 8) fails the failure condition in every Debrecen cell (all
        budgets), and nowhere else."""
        deb = self.results["datasets"]["debrecen"]
        self.assertEqual(deb["no_failed_fits"]["claimant_failed_fits"], 1)
        self.assertFalse(deb["no_failed_fits"]["holds"])
        for e, cell in deb["cells"].items():
            self.assertFalse(cell["primary"]["holds"], e)
            for c, v in cell["verdicts"].items():
                self.assertFalse(v["no_failed_fits"], (e, c))
                self.assertFalse(v["no_excess_failures"], (e, c))
                self.assertFalse(v["meets_rule"], (e, c))
                self.assertFalse(v["superior"], (e, c))
        self.assertFalse(any(self.results["families"]["primary_debrecen"]["cells"].values()))
        for d in ("clinical", "survey", "pima"):
            dres = self.results["datasets"][d]
            self.assertEqual(dres["no_failed_fits"]["claimant_failed_fits"], 0, d)
            self.assertTrue(all(v["no_failed_fits"] for cell in dres["cells"].values() for v in cell["verdicts"].values()), d)

    def test_margin_checks_from_design(self):
        """The secondary checks in force come from the design file per cell on Pima/Debrecen (the synthetic design drops the recall
        check at epsilon 12) and are both in force on Clinical/Survey."""
        for d in P.DATASETS:
            for e, cell in self.results["datasets"][d]["cells"].items():
                for c, v in cell["verdicts"].items():
                    ch = v["secondary_checks"]
                    self.assertTrue(ch["auroc"]["in_force"], (d, e, c))
                    self.assertEqual(ch["recall"]["in_force"], not (d in ("pima", "debrecen") and e == "12"),
                                     (d, e, c))
        self.assertEqual(AN._checks_in_force(DESIGN_FILE, "pima", 12.0, NATIVES[0]), {"auroc": True, "recall": False})
        bad = json.loads(json.dumps(DESIGN_FILE))
        bad["datasets"]["pima"]["margins_retained"] = None
        self.assertRaises(SystemExit, AN._checks_in_force, bad, "pima", 4.0, NATIVES[0])
        bad["datasets"]["pima"]["margins_retained"] = {"4": {}}
        self.assertRaises(SystemExit, AN._checks_in_force, bad, "pima", 4.0, NATIVES[0])

    def test_duplicate_row_refused_in_run(self):
        dup = next(r for r in self.rows if r["dataset"] == "clinical" and r["campaign_kind"] == "reference")
        with self.assertRaisesRegex(ValueError, "two rows"):
            AN.analyze(self.rows + [dict(dup)], DESIGN_FILE, INFOS, arrays_of_factory(), self.seeds)

    def test_unfavourable_in_run(self):
        """In every cell the named 'FedSift worse' entries are exactly the contrasts with d > 0 on log loss or Brier,
        and a level-5 cell names its failed non-inferiority checks."""
        seen = 0
        for d in P.DATASETS:
            for e, cell in self.results["datasets"][d]["cells"].items():
                want = {(c, m) for c, entry in cell["contrasts"].items() for m in ("log_loss", "brier")
                        if entry["metrics"].get(m) is not None and entry["metrics"][m]["mean"] > 0}
                got = {(x["comparator"], x["metric"]) for x in cell["unfavourable"]
                       if x["kind"] == "FedSift worse (d > 0)"}
                self.assertEqual(got, want, (d, e))
                seen += len(want)
                failures = {x["comparator"] for x in cell["unfavourable"] if x["kind"] == "not non-inferior (level 5)"}
                self.assertEqual(failures, {c for c, v in cell["verdicts"].items() if not v["non_inferior"]} if cell["level"] == 5
                                 else set(), (d, e))
        self.assertGreater(seen, 0)   # the synthetic FedAvg reference (scale 1.05) is better than F somewhere

    def test_outputs_byte_identical(self):
        with _tmp() as tmp:
            outs = []
            for k in range(2):
                results, tables = AN.analyze(self.rows, DESIGN_FILE, INFOS, arrays_of_factory(), self.seeds)
                AN.write_outputs(results, tables, Path(tmp) / f"run{k}")
                outs.append({p.name: p.read_bytes() for p in sorted((Path(tmp) / f"run{k}").iterdir())})
            self.assertEqual(outs[0], outs[1])
            self.assertEqual(set(outs[0]), {"results.json", "contrasts.csv", "failures.csv", "blocks.csv"})
            json.loads(outs[0]["results.json"])
            self.assertRaises(FileExistsError, AN.write_outputs, self.results, self.tables, Path(tmp) / "run0")

    def test_rows_roundtrip_and_main(self):
        """The extract's writer and reader round-trip the rows; main runs on them with a stand-in for the seeds
        module, a dummy seed root and synthetic arrays."""
        with _tmp() as tmp:
            tmp = Path(tmp)
            rows = [dict(r) for r in self.rows]
            EX.write_rows(rows, tmp / "rows.csv")
            back = EX.read_rows(tmp / "rows.csv")
            self.assertEqual(len(back), len(rows))
            key = lambda r: r["task_id"]   # noqa: E731
            orig = {key(r): r for r in rows}
            for r in back[:500]:
                o = orig[key(r)]
                for k in ("log_loss", "brier", "epsilon", "rep", "block", "draw", "divergent", "status", "tp"):
                    self.assertEqual(r[k], o.get(k), k)
            ds = tmp / "datasets"
            ds.mkdir()
            manifest = dict(schema=EX.DATASET_SCHEMA, seed_root=DUMMY_SEED_ROOT, datasets={})
            for d, info in INFOS.items():
                path = ds / f"evaluation_dataset_{d}.npz"
                np.savez(path, **{k: v for k, v in info.items() if not k.startswith("_")})
                manifest["datasets"][d] = dict(file=path.name, sha256=EX.sha256_file(path), records=len(info["labels"]))
            (ds / "datasets.json").write_text(json.dumps(manifest), encoding="utf-8")
            seed_calls = []

            def bootstrap_seed(seed_root, d, purpose):
                # the analysis must ask for (this seed root, each dataset, 'record_group') and nothing else
                if seed_root != DUMMY_SEED_ROOT or d not in P.DATASETS or purpose != "record_group":
                    raise AssertionError(f"bootstrap_seed({seed_root!r}, {d!r}, {purpose!r})")
                seed_calls.append(d)
                return self.seeds[d]
            stub = types.ModuleType("fedsift.seeds")
            stub.refuse_test_hooks = lambda: None
            stub.design_checked = lambda path: DESIGN_FILE
            stub.bootstrap_seed = bootstrap_seed
            stub.bootstrap_seed_string = lambda seed_root, d, purpose: BOOTSTRAP_SEED_FORMAT.format(root=SEED_ROOT_PREFIX + seed_root, dataset=d, purpose=purpose)
            saved = sys.modules.get("fedsift.seeds")
            saved_attribute = getattr(fedsift, "seeds", None)
            sys.modules["fedsift.seeds"] = stub
            fedsift.seeds = stub   # `from fedsift import seeds` reads the package attribute first
            saved_root = AN.EVALUATION_SEED_ROOT
            AN.EVALUATION_SEED_ROOT = DUMMY_SEED_ROOT
            saved_loader = AN.npz_arrays_of
            loaded = EX.load_dataset_files(ds)[0]
            for d in loaded:
                loaded[d]["_z"] = INFOS[d]["_z"]
            fac = arrays_of_factory()
            AN.npz_arrays_of = fac
            saved_load = AN.EX.load_dataset_files
            AN.EX.load_dataset_files = lambda path, datasets=None: (loaded, manifest)
            args = ["--design", "d", "--rows", str(tmp / "rows.csv"), "--dataset-dir", str(ds)]
            try:
                AN.main(args + ["--out", str(tmp / "out")])
            finally:
                AN.EVALUATION_SEED_ROOT = saved_root
                AN.npz_arrays_of = saved_loader
                AN.EX.load_dataset_files = saved_load
                if saved is None:
                    sys.modules.pop("fedsift.seeds")
                else:
                    sys.modules["fedsift.seeds"] = saved
                if saved_attribute is None:
                    del fedsift.seeds
                else:
                    fedsift.seeds = saved_attribute
            res = json.loads((tmp / "out" / "results.json").read_text(encoding="utf-8"))
            ours = json.loads(json.dumps(AN._clean(self.results), sort_keys=True))
            self.assertEqual(res["families"], ours["families"])
            self.assertEqual(res["ablations"], ours["ablations"])
            self.assertEqual(sorted(seed_calls), sorted(P.DATASETS))
            for d in P.DATASETS:
                self.assertEqual(res["inputs"]["seeds"][d], self.seeds[d])
                self.assertEqual(res["inputs"]["seed_strings"][d],
                                 BOOTSTRAP_SEED_FORMAT.format(root=ROOT, dataset=d, purpose="record_group"))
                self.assertEqual(res["datasets"][d]["cells"]["8"]["contrasts"][NATIVES[0]]["record_group"]["seed"],
                                 self.seeds[d])
            self.assertNotIn("beside", res)

    def test_cell_outputs(self):
        for d in P.DATASETS:
            dres = self.results["datasets"][d]
            self.assertEqual(list(dres["cells"]), ["4", "8", "12"])
            for e, cell in dres["cells"].items():
                self.assertEqual(set(cell["verdicts"]), set(NATIVES))
                self.assertIn(cell["level"], (1, 2, 3, 4, 5))
                for c in NATIVES:
                    rg = cell["contrasts"][c]["record_group"]
                    self.assertEqual(set(rg) - {"seed", "resamples", "groups", "stratified_by"},
                                     {"log_loss", "brier", "auroc", "average_precision", "recall", "specificity"})
                    # the bootstrap effect equals the block-mean difference (every unit covers every record)
                    self.assertAlmostEqual(rg["log_loss"]["effect"], cell["contrasts"][c]["metrics"]["log_loss"]["mean"],
                                           places=12)
            wording = dres["partition_wording"]
            self.assertEqual(wording, P.PARTITION_WORDING if d in ("pima", "debrecen") else None)
            if d in ("pima", "debrecen"):
                self.assertIn("lead_per_budget_sensitivity", dres["cells"]["4"]["verdicts"][NATIVES[0]])
                self.assertIsNotNone(dres["descriptive_base_row"])
        self.assertIn("clinical_survey_joint", self.results)
        self.assertEqual(len(self.results["abstract"]["cells"]), 12)


class Extract(unittest.TestCase):
    def test_rows_from_record_files(self):
        info = INFOS["survey"]
        tags = EX.tag_map(ROOT)
        tag = P.campaign_tag(ROOT, "survey", "b0", 8.0)
        with _tmp() as tmp:
            run = Path(tmp) / "camp" / "run"
            (run / "results" / "formal").mkdir(parents=True)
            (run / "failures").mkdir()
            (run / "task_status").mkdir()
            (Path(tmp) / "camp" / EX.MANIFEST_NAME).write_text(json.dumps({"run_tag": tag}), encoding="utf-8")

            def task(fold, block=0, arm=F):
                return dict(run_tag=tag, seed_tag=ROOT, dataset="survey", arm=arm, stage="formal", scenario="B0",
                            fold=fold, block=block, candidate=1, epsilon=8.0)
            fi = EX.fold_info(info, "survey", None, 0)
            a = predictions(info, dict(dataset="survey", arm=F, rep=None, fold=0, task_id="x"))
            np.savez(run / "results" / "formal" / "t0.npz", test_row_ids=a["row_ids"], test_labels=a["labels"],
                     test_probabilities=a["probabilities"])
            y, p = a["labels"], a["probabilities"]
            pred = p >= 0.4
            tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
            record = dict(task=task(0), task_id="t0", data_source="package_loaders",
                          array_sha256=EX.sha256_file(run / "results" / "formal" / "t0.npz"),
                          config_sha256="c" * 64, noise={"owner": F},
                          test=dict(records=fi["test_records"], positives=fi["test_positives"],
                                    log_loss=float(np.mean(ST.record_losses(y, p))), brier=float(np.mean((p - y) ** 2)),
                                    auroc=0.7, average_precision=0.5, log_loss_definition="d",
                                    at_primary_threshold=dict(threshold=0.4, candidate_set="observed_scores", tp=tp,
                                                              fn=int(y.sum()) - tp, tn=len(y) - int(y.sum()) - fp,
                                                              fp=fp),
                                    at_sensitivity_threshold=dict(threshold=0.45, recall=0.5)),
                          thresholds=dict(primary=dict(selected=dict(recall=0.86))))
            (run / "results" / "formal" / "t0.json").write_text(json.dumps(record), encoding="utf-8")
            (run / "failures" / "t1.json").write_text(json.dumps(dict(task=task(1), task_id="t1")), encoding="utf-8")
            (run / "task_status" / "t2.json").write_text(json.dumps(dict(state="started", task=task(2),
                                                                                 task_id="t2")), encoding="utf-8")
            rows = EX.campaign_rows(Path(tmp) / "camp", tags, ROOT, {"survey": info})
            by = {r["task_id"]: r for r in rows}
            self.assertEqual(by["t0"]["status"], "completed")
            self.assertEqual(by["t0"]["role"], "claimant")
            self.assertEqual(by["t0"]["train_positive_rate"], fi["train_positive_rate"])
            self.assertEqual(by["t1"]["status"], "failed")
            self.assertEqual(by["t1"]["log_loss_scored"], P.FAILED_FIT_LOG_LOSS)
            self.assertEqual(by["t2"]["failure_code"], "stopped_after_start")
            record["data_source"] = "synthetic_test_source"
            (run / "results" / "formal" / "t0.json").write_text(json.dumps(record), encoding="utf-8")
            self.assertRaises(SystemExit, EX.campaign_rows, Path(tmp) / "camp", tags, ROOT, {"survey": info})
            record["data_source"] = "package_loaders"
            record["test"]["log_loss"] += 1e-6
            (run / "results" / "formal" / "t0.json").write_text(json.dumps(record), encoding="utf-8")
            self.assertRaises(SystemExit, EX.campaign_rows, Path(tmp) / "camp", tags, ROOT, {"survey": info})

    def _campaign(self, tmp, tag, seed_tag=ROOT, invert_fold=None, failed_seed_tag=ROOT):
        """A synthetic evaluation campaign folder: completed records at folds 0 and 3 (fold invert_fold with inverted
        predictions) and a failure record at fold 1."""
        info = INFOS["survey"]
        camp = Path(tmp) / "camp"
        run = camp / "run"
        (run / "results" / "formal").mkdir(parents=True)
        (run / "failures").mkdir()
        (camp / EX.MANIFEST_NAME).write_text(json.dumps({"run_tag": tag}), encoding="utf-8")

        def task(fold, st):
            return dict(run_tag=tag, seed_tag=st, dataset="survey", arm=F, stage="formal", scenario="B0", fold=fold,
                        block=0, candidate=1, epsilon=8.0)
        out = {}
        for fold in (0, 3):
            fi = EX.fold_info(info, "survey", None, fold)
            a = predictions(info, dict(dataset="survey", arm=F, rep=None, fold=fold, task_id=f"x{fold}"))
            y, p = a["labels"], a["probabilities"]
            if fold == invert_fold:
                p = 1.0 - p
            name = f"t{fold}"
            np.savez(run / "results" / "formal" / f"{name}.npz", test_row_ids=a["row_ids"], test_labels=y,
                     test_probabilities=p)
            pred = p >= 0.4
            tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
            loss = float(np.mean(ST.record_losses(y, p)))
            record = dict(task=task(fold, seed_tag), task_id=name, data_source="package_loaders",
                          array_sha256=EX.sha256_file(run / "results" / "formal" / f"{name}.npz"),
                          config_sha256="c" * 64, noise={"owner": F},
                          test=dict(records=fi["test_records"], positives=fi["test_positives"], log_loss=loss,
                                    brier=float(np.mean((p - y) ** 2)), auroc=0.7, average_precision=0.5,
                                    log_loss_definition="d",
                                    at_primary_threshold=dict(threshold=0.4, candidate_set="observed_scores", tp=tp,
                                                              fn=int(y.sum()) - tp, tn=len(y) - int(y.sum()) - fp,
                                                              fp=fp)))
            (run / "results" / "formal" / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
            out[name] = (loss, ST.constant_predictor_loss(fi["test_records"], fi["test_positives"],
                                                          fi["train_positive_rate"]))
        (run / "failures" / "t1.json").write_text(json.dumps(dict(task=task(1, failed_seed_tag), task_id="t1")),
                                                  encoding="utf-8")
        return camp, out

    def test_seed_tag_refusals(self):
        """A record whose seed tag is not the tag of this seed root is refused, completed or failed."""
        tag = P.campaign_tag(ROOT, "survey", "b0", 8.0)
        tags = EX.tag_map(ROOT)
        other_root = SEED_ROOT_PREFIX + "0" * 63 + "2"
        bad_tags = (tag, ROOT[:-1], DUMMY_SEED_ROOT, other_root, ROOT.upper(), "")
        with _tmp() as tmp:
            camp, _ = self._campaign(tmp, tag)
            self.assertEqual(len(EX.campaign_rows(camp, tags, ROOT, {"survey": INFOS["survey"]})), 3)
        for bad in bad_tags:
            with _tmp() as tmp:
                camp, _ = self._campaign(tmp, tag, seed_tag=bad)
                with self.assertRaisesRegex(SystemExit, "seed tag", msg=bad):
                    EX.campaign_rows(camp, tags, ROOT, {"survey": INFOS["survey"]})
            with _tmp() as tmp:
                camp, _ = self._campaign(tmp, tag, failed_seed_tag=bad)
                with self.assertRaisesRegex(SystemExit, "seed tag", msg=bad):
                    EX.campaign_rows(camp, tags, ROOT, {"survey": INFOS["survey"]})
        # a run tag built from another root belongs to no campaign of this seed root
        with _tmp() as tmp:
            camp, _ = self._campaign(tmp, P.campaign_tag(other_root, "survey", "b0", 8.0))
            with self.assertRaisesRegex(SystemExit, "run tag"):
                EX.campaign_rows(camp, tags, ROOT, {"survey": INFOS["survey"]})

    def test_divergent_flag(self):
        """A planted record whose test log loss exceeds the fold's constant predictor is flagged divergent."""
        tag = P.campaign_tag(ROOT, "survey", "b0", 8.0)
        with _tmp() as tmp:
            camp, losses = self._campaign(tmp, tag, invert_fold=3)
            rows = {r["task_id"]: r for r in EX.campaign_rows(camp, EX.tag_map(ROOT), ROOT,
                                                              {"survey": INFOS["survey"]})}
        self.assertGreater(losses["t3"][0], losses["t3"][1])                # precondition: above the constant
        self.assertLess(losses["t0"][0], losses["t0"][1])
        self.assertIs(rows["t3"]["divergent"], True)
        self.assertIs(rows["t0"]["divergent"], False)
        self.assertIs(rows["t1"]["divergent"], False)                      # a failed fit is counted as failed
        self.assertAlmostEqual(rows["t3"]["constant_predictor_log_loss"], losses["t3"][1], places=14)

    def test_dataset_arrays(self):
        class Rec:
            row_ids = np.arange(10, 30)
            y = np.array([1, 0] * 10)

            def group_table(self):
                return {f"g{k}": (np.array([2 * k, 2 * k + 1]), 2, 1) for k in range(10)}

        class Part:
            def __init__(self, fold):
                self.rep, self.fold = None, fold
                self.test = np.isin(np.arange(20) // 2 % 5, [fold])
        out = EX.dataset_arrays("clinical", Rec(), [Part(f) for f in range(5)])
        self.assertEqual(out["test_fold"].shape, (1, 20))
        self.assertAlmostEqual(out["train_positive_rate"][0, 0], 0.5)
        self.assertEqual(int(out["test_records"][0].sum()), 20)


class Brfss(unittest.TestCase):
    def test_external_on_synthetic_scores(self):
        failed = {("survey", "b0", 8.0, "B0", "dp-fedyogi", 0, None, 0, 1)}
        survey_rows = [r for r in synthetic_rows(INFOS, failed) if r["dataset"] == "survey"]
        n = 80
        rng = np.random.default_rng(9)
        table = dict(label=(rng.random(n) < 0.3).astype(np.int8), features=rng.integers(0, 3, (n, 4)),
                     counts={"kept": n})
        z = 1.5 * (table["label"] - 0.3) + rng.normal(0, 1, n)

        def model_of(row):
            return dict(threshold=0.3, arm=row["arm"], task_id=row["task_id"])

        def scorer(model):
            g = np.random.default_rng(_seed(model["task_id"]))
            p = 1 / (1 + np.exp(-(ARM_SCALE.get(model["arm"], 0.9) * z + g.normal(0, 0.1, n) - 0.8)))
            y = table["label"].astype(float)
            loss = float(np.mean(ST.record_losses(y, p)))
            cal = ST.calibration(table["label"], p)
            return dict(loss=loss, auroc=ST.ranked_metrics(table["label"], p)["auroc"],
                        average_precision=ST.ranked_metrics(table["label"], p)["average_precision"],
                        observed_to_expected=cal["oe_ratio"], calibration_intercept=cal["calibration_intercept"],
                        calibration_slope=cal["calibration_slope"], weighted_log_loss=loss), p
        rows, vectors = BR.score(survey_rows, table, scorer, model_of)
        self.assertEqual({r["campaign_kind"] for r in rows}, set(BR.scored_kinds()))
        self.assertEqual(set(BR.scored_kinds()), {"b0", "controls", "reference", "ablations"})
        groups = BR.identical_feature_groups(table["features"])
        res = BR.analyze_external(rows, survey_rows, vectors, table["label"].astype(np.int64), groups, DESIGN_FILE, seed=123)
        self.assertEqual(res["family"]["size"], 12)
        self.assertEqual(res["brier_family"]["size"], 12)
        self.assertEqual(list(res["cells"]), ["4", "8", "12"])
        self.assertEqual(len(res["limits"]), 4)
        fy = [r for r in rows if r["status"] == "failed"]
        self.assertEqual(len(fy), 1)
        self.assertEqual(fy[0]["log_loss_scored"], P.FAILED_FIT_LOG_LOSS)
        for e, cell in res["cells"].items():
            for c, v in cell["verdicts"].items():
                # the bootstrap effect equals the block-mean difference (every fold model scores every 2025 row)
                self.assertAlmostEqual(v["record_group"]["log_loss"]["effect"], v["d"], places=12)
        # the pre-registered sensitivity analysis: each fit's own transferred grid101 threshold
        y = table["label"].astype(np.int64)
        for r in rows:
            if r["status"] == "failed":
                self.assertEqual((r["sensitivity_threshold"], r["sensitivity_recall"], r["sensitivity_specificity"]),
                                 (ST.FAILED_THRESHOLD, 0.0, 0.0))
                continue
            p = scorer(model_of(r))[1]
            self.assertEqual(r["sensitivity_threshold"], 0.35)
            self.assertEqual(r["sensitivity_recall"], np.sum((p >= 0.35) & (y == 1)) / np.sum(y == 1))
            self.assertEqual(r["sensitivity_specificity"], np.sum((p < 0.35) & (y == 0)) / np.sum(y == 0))
        pi = float(np.mean(y))
        null_brier, null_ll = pi * (1 - pi), -(pi * math.log(pi) + (1 - pi) * math.log(1 - pi))
        self.assertAlmostEqual(res["null_at_2025_prevalence"]["brier"], null_brier, places=15)
        self.assertAlmostEqual(res["null_at_2025_prevalence"]["log_loss"], null_ll, places=15)
        for e in ("4", "8", "12"):
            cell = res["cells"][e]
            sens = cell["sensitivity"]
            self.assertEqual(sens["label"], "pre-registered sensitivity analysis")
            self.assertEqual(sens["grid"], "grid101")
            f_rows = [r for r in rows if r["campaign_kind"] == "b0" and BR.AN.ekey(r["epsilon"]) == e
                      and r["arm"] == F]
            for m in ("sensitivity_recall", "sensitivity_specificity"):
                self.assertAlmostEqual(sens["arms"][F][m], np.mean([r[m] for r in f_rows]), places=12)
            for c in NATIVES:
                self.assertEqual(set(sens["contrasts"][c]), {"sensitivity_recall", "sensitivity_specificity"})
            # scaled Brier and McFadden R^2 with the null at the observed 2025 prevalence 
            f_brier = np.mean([r["brier_scored"] for r in f_rows])
            f_ll = np.mean([r["log_loss_scored"] for r in f_rows])
            self.assertAlmostEqual(cell["arms"][F]["scaled_brier"], 1 - f_brier / null_brier, places=12)
            self.assertAlmostEqual(cell["arms"][F]["mcfadden_r2"], 1 - f_ll / null_ll, places=12)
            for c in NATIVES:
                ct = cell["contrasts"][c]
                self.assertAlmostEqual(ct["scaled_brier"]["mean"], -ct["brier"]["mean"] / null_brier, places=12)
                self.assertAlmostEqual(ct["mcfadden_r2"]["mean"], -ct["log_loss"]["mean"] / null_ll, places=12)
            worse = {(x["comparator"], x["metric"]) for x in cell["unfavourable"] if x["kind"] == "FedSift worse (d > 0)"}
            self.assertEqual(worse, {(c, m) for c in NATIVES for m in ("log_loss", "brier")
                                     if cell["contrasts"][c][m]["mean"] > 0})
        with _tmp() as tmp:
            BR.write_scored(Path(tmp) / "s", rows, vectors, table, "x" * 64)
            rows2, vectors2, labels2, groups2, manifest2 = BR.load_scored(Path(tmp) / "s")
            res2 = BR.analyze_external(rows2, survey_rows, vectors2, labels2, groups2, DESIGN_FILE, seed=123)
            self.assertEqual(json.dumps(AN._clean(res), sort_keys=True), json.dumps(AN._clean(res2), sort_keys=True))
            ex = BR.exploratory_2025(rows2, manifest2)
            self.assertEqual(ex["label"], P.LABEL_EXPLORATORY)
            self.assertEqual(list(ex["weighted_log_loss"]), ["4", "8", "12"])
            yogi8 = ex["weighted_log_loss"]["8"]["dp-fedyogi"]
            self.assertEqual(yogi8["without_value"], 1)                      # the failed fit has no weighted loss
            self.assertEqual(yogi8["fits"], N_SYN * 5 - 1)
            want = np.mean([r["weighted_log_loss"] for r in rows if r["campaign_kind"] == "b0"
                            and r["epsilon"] == 8.0 and r["arm"] == "dp-fedyogi" and r["status"] != "failed"])
            self.assertAlmostEqual(yogi8["mean"], want, places=12)
            # the scored manifest must carry every row's specificity at the sensitivity threshold
            mpath = Path(tmp) / "s" / "brfss2025_scored.json"
            m = json.loads(mpath.read_text(encoding="utf-8"))
            m["sensitivity_specificity"].pop(rows[0]["task_id"])
            mpath.write_text(json.dumps(m), encoding="utf-8")
            self.assertRaisesRegex(SystemExit, "sensitivity", BR.load_scored, Path(tmp) / "s")
        broken = [r for r in rows if r["epsilon"] != 12.0]
        self.assertRaises(SystemExit, BR.analyze_external, broken, survey_rows, vectors, table["label"].astype(np.int64),
                          groups, DESIGN_FILE, 123)

    def test_unfavourable_2025_planted(self):
        """The BRFSS 2025 unfavourable list on a planted cell: a Brier contrast with d > 0 is named under brier even
        when log loss favours FedSift, and at reporting level 5 (alone) each failed non-inferiority check is named with
        d and its bounds."""
        c_brier, c_failing = NATIVES[0], NATIVES[1]

        def t(mean):
            return dict(mean=mean, ci_low=mean - 0.01, ci_high=mean + 0.01)
        contrasts = {c: dict(log_loss=t(-0.02), brier=t(-0.001)) for c in NATIVES}
        contrasts[c_brier] = dict(log_loss=t(-0.01), brier=t(0.002))
        cell = dict(contrasts=contrasts)

        def verdict(c, non_inferior=True):
            return dict(contrast=f"brfss2025|8|{c}", d=-0.02, simultaneous=[-0.05, -0.01],
                        secondary_checks={"auroc": dict(in_force=True, passed=True, mean_difference=0.0),
                                    "recall": dict(in_force=True, passed=True, mean_difference=0.0)},
                        brier_disagreement=False, significant=True, brier_significant=True, non_inferior=non_inferior, no_excess_failures=True, secondary_checks_pass=True,
                        ni=dict(upper_one_sided=-0.004, margin=0.006, holds=True))
        verdicts = {c: verdict(c) for c in NATIVES}
        verdicts[c_failing] = dict(verdict(c_failing, non_inferior=False), d=0.004, ni=dict(upper_one_sided=0.009, margin=0.006,
                                                                         holds=False))
        for level in (4, 5):
            out = BR.unfavourable_2025(cell, verdicts, level)
            worse = [x for x in out if x["kind"] == "FedSift worse (d > 0)"]
            self.assertEqual([(x["comparator"], x["metric"], x["d"]) for x in worse], [(c_brier, "brier", 0.002)])
            failures = [x for x in out if x["kind"] == "not non-inferior (level 5)"]
            if level == 4:
                self.assertEqual(failures, [])
                self.assertEqual(len(out), 1)
            else:
                self.assertEqual(len(failures), 1)
                self.assertEqual((failures[0]["comparator"], failures[0]["d"], failures[0]["upper_one_sided"], failures[0]["margin"]),
                                 (c_failing, 0.004, 0.009, 0.006))
                self.assertEqual(len(out), 2)

    def test_model_of_checks_hashes_before_use(self):
        """A fit's record and array files are hash-checked before the record is parsed or its split is loaded."""
        def no_split(task, config):
            raise AssertionError("load_split called before the SHA-256 checks")
        with _tmp() as tmp:
            tmp = Path(tmp)
            rec, arr = tmp / "rec.json", tmp / "arr.npz"
            rec.write_bytes(b"not json")
            np.savez(arr, final=np.zeros(3))
            row = dict(task_id="t", record_path=str(rec), record_sha256="0" * 64, arrays_path=str(arr),
                       arrays_sha256=EX.sha256_file(arr), threshold=0.3)
            with self.assertRaisesRegex(SystemExit, "record SHA-256"):
                BR.model_of(row, no_split)
            rec.write_text(json.dumps(dict(task={}, config={})), encoding="utf-8")
            row.update(record_sha256=EX.sha256_file(rec), arrays_sha256="0" * 64)
            with self.assertRaisesRegex(SystemExit, "array SHA-256"):
                BR.model_of(row, no_split)
            row["arrays_sha256"] = EX.sha256_file(arr)
            prep = dict(numeric_count=1, mean=[0.5], sd=[2.0])
            split = types.SimpleNamespace(reference=types.SimpleNamespace(preparation=prep))
            model = BR.model_of(row, lambda task, config: split)
            self.assertEqual(model["preprocessing"], prep)
            self.assertEqual(model["threshold"], 0.3)

    def test_zip_checked_and_extract(self):
        """The 2025 zip must hash to the expected SHA-256 (constants.BRFSS2025_ZIP_SHA256 by default); its single
        LLCP2025.XPT member is extracted once into a new directory, and its SHA-256 is that of the extracted bytes."""
        import zipfile
        payload = b"synthetic XPT bytes " * 1000
        with _tmp() as tmp:
            tmp = Path(tmp)
            good, other = tmp / "good.zip", tmp / "other.zip"
            with zipfile.ZipFile(good, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("LLCP2025.XPT ", payload)              # CDC zips have carried a trailing blank
            with zipfile.ZipFile(other, "w") as z:
                z.writestr("LLCP2025.XPT", payload + b"x")
            sha = EX.sha256_file(good)
            self.assertRaisesRegex(SystemExit, "differs from", BR.zip_checked, good)
            self.assertRaisesRegex(SystemExit, "differs from", BR.zip_checked, other, sha)
            self.assertEqual(BR.zip_checked(good, sha), sha)
            path, xsha = BR.extract_xpt(good, tmp / "scored")
            self.assertEqual(path, tmp / "scored" / "LLCP2025.XPT")
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(xsha, hashlib.sha256(payload).hexdigest())
            self.assertRaises(FileExistsError, BR.extract_xpt, good, tmp / "scored")
            for name, members in (("none.zip", ("README.TXT",)), ("two.zip", ("LLCP2025.XPT", "llcp2025.xpt "))):
                with zipfile.ZipFile(tmp / name, "w") as z:
                    for m in members:
                        z.writestr(m, payload)
                self.assertRaisesRegex(SystemExit, "members, not one", BR.extract_xpt, tmp / name, tmp / f"o_{name}")
                self.assertFalse((tmp / f"o_{name}").exists())

    def test_score_main_checks_the_zip(self):
        """score refuses a zip that does not hash to the expected SHA-256 before reading the zip or the rows, and with
        the right zip scores the extracted XPT and records both SHA-256 values in brfss2025_scored.json."""
        import zipfile
        spec = importlib.util.spec_from_file_location("test_brfss_dummy", PKG / "tests" / "test_brfss2025.py")
        dummy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dummy)
        failed = {("survey", "b0", 8.0, "B0", NATIVES[0], 0, None, 0, f) for f in P.OUTER_FOLDS}
        rows = [r for r in synthetic_rows(INFOS, failed) if r["dataset"] == "survey" and r["status"] == "failed"]
        self.assertEqual(len(rows), len(P.OUTER_FOLDS))
        with _tmp() as tmp:
            tmp = Path(tmp)
            xpt = tmp / "synthetic.xpt"
            dummy.write_dummy(xpt, np.random.default_rng(5))
            good, other = tmp / "LLCP2025XPT.zip", tmp / "other.zip"
            with zipfile.ZipFile(good, "w", zipfile.ZIP_DEFLATED) as z:
                z.write(xpt, "LLCP2025.XPT")
            with zipfile.ZipFile(other, "w") as z:
                z.write(xpt, "LLCP2025.XPT")
            EX.write_rows(rows, tmp / "rows.csv")
            good_sha = EX.sha256_file(good)
            stub = types.ModuleType("fedsift.seeds")
            stub.refuse_test_hooks = lambda: None
            saved = sys.modules.get("fedsift.seeds")
            saved_attribute = getattr(fedsift, "seeds", None)
            sys.modules["fedsift.seeds"] = stub
            fedsift.seeds = stub   # `from fedsift import seeds` reads the package attribute first
            saved_check, saved_xpt = BR.zip_checked, BR.BRFSS2025_XPT_SHA256
            BR.zip_checked = lambda path: saved_check(path, good_sha)
            BR.BRFSS2025_XPT_SHA256 = EX.sha256_file(xpt)
            base = ["score"]
            try:
                # refused before the rows are read: the rows path does not exist here
                with self.assertRaisesRegex(SystemExit, "differs from"):
                    BR.main(base + ["--rows", str(tmp / "missing.csv"), "--zip", str(other), "--out", str(tmp / "o1")])
                self.assertFalse((tmp / "o1").exists())
                BR.main(base + ["--rows", str(tmp / "rows.csv"), "--zip", str(good), "--out", str(tmp / "o2")])
                with self.assertRaises(FileExistsError):
                    BR.main(base + ["--rows", str(tmp / "rows.csv"), "--zip", str(good), "--out", str(tmp / "o2")])
            finally:
                BR.zip_checked, BR.BRFSS2025_XPT_SHA256 = saved_check, saved_xpt
                if saved is None:
                    sys.modules.pop("fedsift.seeds")
                else:
                    sys.modules["fedsift.seeds"] = saved
                if saved_attribute is None:
                    del fedsift.seeds
                else:
                    fedsift.seeds = saved_attribute
            manifest = json.loads((tmp / "o2" / "brfss2025_scored.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["zip_sha256"], EX.sha256_file(good))
            self.assertNotIn("zip_record_item", manifest)
            self.assertEqual(manifest["xpt_sha256"], EX.sha256_file(xpt))
            self.assertEqual(EX.sha256_file(tmp / "o2" / "LLCP2025.XPT"), EX.sha256_file(xpt))
            scored, _, labels, _, _ = BR.load_scored(tmp / "o2")
            self.assertEqual(len(scored), len(rows))
            self.assertEqual(len(labels), manifest["counts"]["kept"])

