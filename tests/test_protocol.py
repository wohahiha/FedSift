"""test_protocol: the evaluation protocol table (src/fedsift/protocol.py).

The protocol module is the one place every evaluation module reads its items, arms, budgets, design sizes, draws,
comparison families, server-learning-rate grid limits, scenario arms, attacked arms and the design-reduction rule
from. No data is read; nothing is fitted. The expected values below are written by hand, not computed by the module.

Pass conditions:
  names     every arm, prefix and dataset the protocol uses exists in config.py with that spelling; the ablation arms
            are FedSift with one module off.
  equal     every private item runs at epsilon 4, 8 and 12 and nothing else; FedAvg has no budget and appears only in
            the reference items; no name marks a primary or first-analysed budget; the presentation order is 4, 8, 12.
  arms      the arms of every item per dataset equal hand lists; the optional-arm flags add and remove exactly their
            arms.
  counts    per Clinical (and Survey) block, fold and budget 11 private B0 formal fits (11 x 5 x 3 = 165); the formal
            fits per dataset equal hand counts at indicative design values (Clinical 34,200; Survey 17,100 + 300;
            Pima 212,250; Debrecen 46,575; formal-only LR nodes 154,200 and 36,900); the reduction factor scales
            exactly the non-B0 items at every budget (a Pima/Debrecen scenario item unless the cap at its xi* source's
            blocks binds) and the B0 cap only N-derived items; a Pima/Debrecen scenario item has min(its scaled
            scenario N, its xi* source's blocks) blocks (Debrecen 15, Pima 20).
  families  Clinical+Survey one family of exactly 24 contrasts; Pima, Debrecen and BRFSS 2025 12 each; Brier families
            mirror the log-loss members; the ablations a two-sided loss family of 60 triples and a one-sided failure
            family of 21 pairs; the attacks 15 (position, budget) pairs per (attack, dataset); simultaneous-interval
            sets of 12 per dataset; the consent-scenario sentences 12 cells of 16 bounds; no arm other than the fixed
            comparators in a comparison family.
  rate grid the base and start steps equal the recorded grid steps (Survey's FedAdam family starts one step higher
            than its base); the top cap is 12.8 for Survey's FedAdam family and none for DP-FedAvg; extensions left:
            Survey FedAdam top 1 (to 12.8), Survey DP-FedAvg top 2 (to 400), every other edge 2; the voters are
            FedSift and the fixed comparators.
  constants the constants equal their stated values (Delta_m halves, secondary-check bounds, loss cap, bootstrap
            count, rho units, threshold grids, N, scenario N, the design-file block grid).
  purity    the module imports nothing from the package and reads no file; campaign tags are valid runner tags and
            distinct.
"""

import ast
import hashlib
import math
import unittest
from pathlib import Path

from fedsift import execution as CA, config as C, runner as RU, protocol as P
from fedsift.constants import CALIBRATION_STAGE, SEED_ROOT_PREFIX

SOURCE = Path(__file__).resolve().parents[1] / "src" / "fedsift" / "protocol.py"
F = "fedsift"
NAT = ("dp-fedavg", "dp-fedadam", "dp-fedyogi", "uniform-sift")
LOO = ("fedsift-no-public-init", "fedsift-no-curvature", "fedsift-no-short-memory", "fedsift-no-screening",
       "fedsift-no-output-selection")
GRADIENT_SCALING_ARM = "fedsift-no-gradient-scaling"
BASE = "fedsift-no-init-no-curvature"
FULL, ARGMIN = "full-step-control", "min-public-loss-control"
EPS = (4.0, 8.0, 12.0)
DUMMY_ROOT = SEED_ROOT_PREFIX + hashlib.sha256(b"dummy seed root (test only)").hexdigest()
# a synthetic design dictionary at the indicative values (Pima N 90, Debrecen N 15, Clinical scenario N 10)
DESIGN_FILE = {"datasets": {"pima": {"n": {"value": 90}}, "debrecen": {"n": {"value": 15}},
                   "clinical": {"scenario_n": {"value": 10}}}}


class Flags:
    """Temporarily set protocol flags."""

    def __init__(self, **values):
        self.values, self.saved = values, {}

    def __enter__(self):
        for k, v in self.values.items():
            self.saved[k] = getattr(P, k)
            setattr(P, k, v)

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(P, k, v)
        return False


class NamesTest(unittest.TestCase):
    def test_arm_names_exist(self):
        self.assertEqual(P.NATIVE_ARMS, C.NATIVE_ARMS)
        self.assertEqual(P.NATIVE_ARMS, NAT)
        self.assertEqual(P.CLAIMANT, F)
        self.assertIn(P.CLAIMANT, C.FEDSIFT_ARMS)
        for arm in P.CONTROL_ARMS + (P.FEDAVG, P.CURVATURE_FULL):
            self.assertIn(arm, C.COMPARATOR_ARMS)
        self.assertEqual(set(P.DATASETS), set(C.DATASETS))
        self.assertEqual(P.MLP_DATASETS, tuple(d for d in P.DATASETS if C.DATASETS[d]["model"] == "mlp"))
        self.assertEqual(P.LR_DATASETS, tuple(d for d in P.DATASETS if C.DATASETS[d]["model"] == "lr"))
        self.assertEqual(set(P.SCENARIOS) | {"B0"}, set(C.SCENARIOS))

    def test_loo_arms(self):
        self.assertEqual(P.ABLATION_ARMS, LOO)
        self.assertEqual(P.ABLATION_BY_MODULE, {m: C.ABLATION_BY_SECTION[m] for m in P.ABLATION_MODULES})
        self.assertEqual({m: P.ablation_arm(m) for m in P.ABLATION_MODULES}, dict(zip(P.ABLATION_MODULES, LOO)))
        self.assertEqual(P.ablation_arm("output_weight_scaling"), GRADIENT_SCALING_ARM)
        for arm in LOO + (GRADIENT_SCALING_ARM, BASE):
            self.assertIn(arm, C.FEDSIFT_ARMS)


class EqualStatusTest(unittest.TestCase):
    def test_budgets(self):
        self.assertEqual(P.BUDGETS, EPS)
        self.assertEqual(P.PRESENTATION_ORDER, EPS)
        for name in ("PRIMARY_EPSILON", "SECONDARY_EPSILONS", "ANALYSIS_ORDER"):
            self.assertFalse(hasattr(P, name), name)   # no budget is primary or analysed first
        text = SOURCE.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"(?i)analys\w+ first\b(?! or)")

    def test_every_private_item_at_three_budgets(self):
        for item, spec in P.ITEMS.items():
            if item in ("reference", "scenario_reference", "attack_reference"):
                self.assertEqual(spec["budgets"], (None,), item)
            else:
                self.assertEqual(spec["budgets"], EPS, item)
        for d in P.DATASETS:
            for item in P.CAMPAIGN_KINDS:
                for e in P.item_budgets(item):
                    arms = P.item_arms(item, d, e)
                    if P.FEDAVG in arms:
                        self.assertIsNone(e)
                        self.assertIn(item, ("reference", "scenario_reference", "attack_reference"))
        self.assertRaises(ValueError, P.item_arms, "b0", "clinical", 6.0)
        self.assertRaises(ValueError, P.item_arms, "b0", "clinical", None)
        self.assertRaises(ValueError, P.item_arms, "reference", "clinical", 8.0)
        self.assertRaises(ValueError, P.item_arms, "b0", "brfss2025", 8.0)
        self.assertRaises(ValueError, P.item_arms, CALIBRATION_STAGE, "clinical", 8.0)

    def test_same_n_at_every_budget(self):
        for d in P.DATASETS:
            by_item = {}
            for row in P.design_rows(d, DESIGN_FILE):
                by_item.setdefault(row["item"], set()).add(row["blocks"])
            self.assertTrue(all(len(v) == 1 for v in by_item.values()), (d, by_item))
            covered = {(r["item"], r["epsilon"]) for r in P.design_rows(d, DESIGN_FILE)}
            for item in P.CAMPAIGN_KINDS:
                if d in P.ITEMS[item]["datasets"]:
                    self.assertEqual({e for i, e in covered if i == item}, set(P.item_budgets(item)), (d, item))


class ArmsTest(unittest.TestCase):
    def test_item_arms(self):
        for d in P.DATASETS:
            for e in EPS:
                self.assertEqual(P.item_arms("b0", d, e), (F,) + NAT)
                self.assertEqual(P.item_arms("controls", d, e), (FULL, ARGMIN))
                self.assertEqual(P.item_arms("scenario", d, e), (F,) + NAT)   # no full-step or minimum-public-loss control
                self.assertEqual(P.item_arms("attack", d, e), ("dp-fedavg", F, FULL))
                self.assertEqual(P.item_arms("curvfull", d, e),
                                 ("full-step-curvature",) if d in ("pima", "debrecen") else ())
            for item in ("reference", "scenario_reference", "attack_reference"):
                self.assertEqual(P.item_arms(item, d), ("fedavg",))

    def test_ablation_arms_default_flags(self):
        self.assertTrue(P.INCLUDE_GRADIENT_SCALING_ABLATION and P.INCLUDE_BASE_ABLATION_ARM)   # recommended defaults
        for e in EPS:
            self.assertEqual(P.item_arms("ablations", "clinical", e), LOO)
            self.assertEqual(P.item_arms("ablations", "survey", e), LOO + (GRADIENT_SCALING_ARM,))
            self.assertEqual(P.item_arms("ablations", "pima", e), LOO + (BASE,))
            self.assertEqual(P.item_arms("ablations", "debrecen", e), LOO + (BASE,))

    def test_flags_remove_exactly_their_arms(self):
        with Flags(INCLUDE_GRADIENT_SCALING_ABLATION=False):
            self.assertEqual(P.item_arms("ablations", "survey", 4.0), LOO)
            self.assertEqual(P.item_arms("ablations", "pima", 4.0), LOO + (BASE,))
            self.assertEqual(len(P.ablation_failure_pairs()), 20)
            self.assertNotIn(GRADIENT_SCALING_ARM, P.evaluation_arms("survey"))
        with Flags(INCLUDE_BASE_ABLATION_ARM=False):
            self.assertEqual(P.item_arms("ablations", "pima", 12.0), LOO)
            self.assertEqual(P.item_arms("ablations", "survey", 12.0), LOO + (GRADIENT_SCALING_ARM,))
            self.assertNotIn(BASE, P.evaluation_arms("debrecen"))
        self.assertEqual(P.item_arms("ablations", "pima", 8.0), LOO + (BASE,))   # restored

    def test_scenarios(self):
        self.assertEqual(P.SCENARIOS, ("B1+", "B1-", "B2", "B3"))
        self.assertEqual(P.scenario_n("survey"), 5)
        self.assertEqual(P.scenario_n("pima"), 20)
        self.assertEqual(P.scenario_n("debrecen"), 20)
        self.assertRaises(ValueError, P.scenario_n, "clinical")
        self.assertEqual(P.scenario_n("clinical", DESIGN_FILE), 10)
        self.assertEqual(P.SCENARIO_RESEARCH, {"clinical": True, "survey": True, "pima": False, "debrecen": False})
        self.assertEqual(P.XI_SOURCE_ITEMS, {"scenario": "b0", "scenario_reference": "reference"})

    def test_fixed_choices(self):
        self.assertFalse(P.DESCRIPTIVE_UNIFORMSIFT_RUN)
        self.assertEqual(P.RATE_GRID_TOP_CAP, {"survey": {"fedadam": 12.8, "fedavg": None}})

    def test_arms(self):
        self.assertEqual(set(P.evaluation_arms("clinical")), {F, *NAT, FULL, ARGMIN, "fedavg", *LOO})
        self.assertEqual(set(P.evaluation_arms("survey")), {F, *NAT, FULL, ARGMIN, "fedavg", *LOO, GRADIENT_SCALING_ARM})
        self.assertEqual(set(P.evaluation_arms("pima")), {F, *NAT, FULL, ARGMIN, "fedavg", "full-step-curvature", *LOO, BASE})


class CountsTest(unittest.TestCase):
    def test_draws(self):
        for d in ("clinical", "survey"):
            self.assertEqual(P.draws(d, "uniform-sift"), 3)
            self.assertEqual(P.draws(d, ARGMIN), 3)
            for arm in (F, "dp-fedavg", "dp-fedadam", "dp-fedyogi", FULL, "fedavg") + LOO:
                self.assertEqual(P.draws(d, arm), 1)
        for d in ("pima", "debrecen"):
            for arm in P.evaluation_arms(d):
                self.assertEqual(P.draws(d, arm), 1)

    def test_eleven_private_fits(self):
        for d in ("clinical", "survey"):
            for e in EPS:
                arms = P.item_arms("b0", d, e) + P.item_arms("controls", d, e)
                self.assertEqual(sum(P.draws(d, a) for a in arms), 11, (d, e))
        total = sum(P.draws("clinical", a) for e in EPS
                    for a in P.item_arms("b0", "clinical", e) + P.item_arms("controls", "clinical", e))
        self.assertEqual(total * len(P.OUTER_FOLDS), 165)   # 11 fits x 5 folds x 3 budgets

    def test_design_sizes(self):
        self.assertEqual(P.n_blocks("clinical"), 40)
        self.assertEqual(P.n_blocks("survey"), 20)
        self.assertRaises(ValueError, P.n_blocks, "pima")
        self.assertEqual(P.n_blocks("pima", DESIGN_FILE), 90)
        self.assertEqual(P.n_blocks("debrecen", DESIGN_FILE), 15)
        self.assertEqual(P.LR_REPS, (0, 1, 2))
        self.assertEqual(P.OUTER_FOLDS, (0, 1, 2, 3, 4))
        self.assertEqual(P.CANDIDATES_PER_ARM, {"clinical": 4, "survey": 4, "pima": 48, "debrecen": 48})

    def test_formal_fits_equal_hand_counts(self):
        """Formal fits counted by hand at Pima N 90, Debrecen N 15, Clinical scenario N 10."""
        c = P.formal_fit_counts("clinical", DESIGN_FILE)
        self.assertEqual(c["b0"] + c["controls"], 6600)
        self.assertEqual(c["reference"], 200)
        self.assertEqual(c["ablations"], 3000)
        self.assertEqual(c["scenario"] + c["scenario_reference"], 4400)
        self.assertEqual(c["attack"] + c["attack_reference"], 20000)
        self.assertEqual(sum(c.values()), 34200)
        s = P.formal_fit_counts("survey", DESIGN_FILE)
        self.assertEqual(sum(s.values()), 17100 + 300)   # plus 300 for the output-weight-scaling ablation
        gradient_scaling = [r for r in P.design_rows("survey", DESIGN_FILE) if r["arm"] == GRADIENT_SCALING_ARM]
        self.assertEqual(sum(r["formal_fits"] for r in gradient_scaling), 300)
        p = P.formal_fit_counts("pima", DESIGN_FILE)
        self.assertEqual(p["b0"] + p["controls"], 28350)
        self.assertEqual(p["reference"], 1350)
        base = sum(r["formal_fits"] for r in P.design_rows("pima", DESIGN_FILE) if r["arm"] == BASE)
        self.assertEqual((p["ablations"] - base, base), (20250, 4050))
        self.assertEqual(p["curvfull"], 4050)
        self.assertEqual(p["scenario"] + p["scenario_reference"], 19200)
        self.assertEqual(p["attack"] + p["attack_reference"], 135000)
        self.assertEqual(sum(p.values()), 212250)
        # Debrecen's scenario items have 15 blocks (B0 N), not 20: 51,375 less 4,800
        # (5 arms x 3 budgets + 1 FedAvg) x 4 scenarios x 5 blocks x 15 splits
        self.assertEqual(sum(P.formal_fit_counts("debrecen", DESIGN_FILE).values()), 46575)
        # formal-only LR nodes: scenarios and malicious units (Pima 154,200; Debrecen 36,900)
        for d, n in (("pima", 154200), ("debrecen", 36900)):
            q = P.formal_fit_counts(d, DESIGN_FILE)
            self.assertEqual(q["scenario"] + q["scenario_reference"] + q["attack"] + q["attack_reference"], n)

    def test_reduction_rule(self):
        full = {d: P.formal_fit_counts(d, DESIGN_FILE) for d in P.DATASETS}
        for s in P.REDUCTION_FACTORS:
            for d in P.DATASETS:
                red = P.formal_fit_counts(d, DESIGN_FILE, reduction=s)
                for item in full[d]:
                    if item in ("b0", "reference"):
                        self.assertEqual(red[item], full[d][item], (d, item))
                    elif d in P.LR_DATASETS and item in P.XI_SOURCE_ITEMS and                             -(-P.scenario_n(d, DESIGN_FILE) * s // 1) >= P.n_blocks(d, DESIGN_FILE):
                        # the scaled scenario N still reaches the xi* source's blocks, which cap it
                        self.assertEqual(red[item], full[d][item], (d, item, s))
                    else:
                        self.assertLess(red[item], full[d][item], (d, item, s))
                eps = {(r["item"], r["epsilon"]) for r in P.design_rows(d, DESIGN_FILE, reduction=s)}
                self.assertEqual(eps, {(r["item"], r["epsilon"]) for r in P.design_rows(d, DESIGN_FILE)})   # no budget dropped
        self.assertEqual(P.item_blocks("scenario", "clinical", DESIGN_FILE, reduction=0.75), 8)   # ceil(7.5)
        self.assertEqual(P.item_blocks("scenario", "survey", DESIGN_FILE, reduction=0.5), 3)       # ceil(2.5)
        self.assertEqual(P.item_blocks("ablations", "pima", DESIGN_FILE, reduction=0.5), 45)
        self.assertEqual(P.item_blocks("b0", "pima", DESIGN_FILE, reduction=0.5), 90)
        self.assertEqual(P.item_blocks("b0", "pima", DESIGN_FILE, b0_cap=60), 60)
        self.assertEqual(P.item_blocks("ablations", "pima", DESIGN_FILE, reduction=0.5, b0_cap=60), 30)
        self.assertEqual(P.item_blocks("scenario", "pima", DESIGN_FILE, b0_cap=10), 10)   # B0's capped N
        # a Pima/Debrecen scenario item has min(scaled scenario N, its xi* source's blocks)
        for item in ("scenario", "scenario_reference"):
            self.assertEqual(P.item_blocks(item, "pima", DESIGN_FILE), 20)
            self.assertEqual(P.item_blocks(item, "debrecen", DESIGN_FILE), 15)
            self.assertEqual(P.item_blocks(item, "debrecen", DESIGN_FILE, reduction=0.75), 15)   # min(ceil(15), 15)
            self.assertEqual(P.item_blocks(item, "debrecen", DESIGN_FILE, reduction=0.5), 10)    # min(10, 15)
            self.assertEqual(P.item_blocks(item, "debrecen", DESIGN_FILE, b0_cap=10), 10)
            self.assertEqual(P.item_blocks(item, "pima", DESIGN_FILE, reduction=0.5, b0_cap=10), 10)
        self.assertEqual(P.item_blocks("scenario", "survey", DESIGN_FILE), 5)       # Clinical/Survey re-search: unchanged
        self.assertEqual(P.item_blocks("scenario", "clinical", DESIGN_FILE), 10)
        self.assertRaises(ValueError, P.item_blocks, "ablations", "pima", DESIGN_FILE, 0.6)
        self.assertRaises(ValueError, P.item_blocks, "b0", "pima", DESIGN_FILE, None, 70)
        self.assertEqual((P.COMPUTE_LIMIT_HOURS, P.COMPUTE_PROCESSES), (240, 6))


class FamiliesTest(unittest.TestCase):
    def test_primary_cs_is_exactly_24(self):
        f = P.family("primary_cs")
        expected = {(d, e, F, c) for d in ("clinical", "survey") for e in EPS for c in NAT}
        self.assertEqual(set(f["members"]), expected)
        self.assertEqual(len(f["members"]), 24)
        self.assertEqual((f["sided"], f["correction"], f["success"], f["nc"]), ("one", "holm", "all_24", "stays"))
        self.assertEqual(f["rules"], P.LOG_LOSS_RULES)
        self.assertEqual(len(P.LOG_LOSS_RULES), 4)

    def test_per_dataset_families_of_12(self):
        for name, d in (("primary_pima", "pima"), ("primary_debrecen", "debrecen"), ("external", "brfss2025")):
            f = P.family(name)
            self.assertEqual(set(f["members"]), {(d, e, F, c) for e in EPS for c in NAT})
            self.assertEqual(len(f["members"]), 12)
            self.assertEqual(f["nc"], "leaves_cell")   # a near-ceiling comparator leaves its cell

    def test_brier_mirrors(self):
        for name in ("cs", "pima", "debrecen"):
            log, brier = P.family("primary_" + name), P.family("brier_" + name)
            self.assertEqual(brier["members"], log["members"])
            self.assertEqual(brier["rules"], P.LOG_LOSS_RULES[:1])
            self.assertFalse(brier["decides_cell"])
            self.assertTrue(log["decides_cell"])
        self.assertEqual(P.family("brier_external")["members"], P.family("external")["members"])
        self.assertEqual(len(P.comparison_families()), 8)

    def test_family_count(self):
        self.assertEqual(len(P.families()), 8 + 2 + 8)
        self.assertEqual(len({f["name"] for f in P.families()}), len(P.families()))

    def test_no_other_arm_in_comparison_families(self):
        outside = {FULL, ARGMIN, "fedavg", "full-step-curvature", GRADIENT_SCALING_ARM, BASE} | set(LOO)
        for f in P.comparison_families():
            for d, e, a, c in f["members"]:
                self.assertEqual(a, F)
                self.assertIn(c, NAT)
                self.assertNotIn(c, outside)
                self.assertIn(e, EPS)

    def test_ablation_families(self):
        loss = P.family("ablation_loss")
        self.assertEqual(len(loss["members"]), 60)
        self.assertEqual(set(loss["members"]), {(m, d, e) for m in ("public_initialization", "curvature_transformation", "short_memory_direction", "loss_difference_screening", "output_selection")
                                                for d in P.DATASETS for e in EPS})
        self.assertEqual(loss["sided"], "two")
        fail = P.family("ablation_failure")
        self.assertEqual(len(fail["members"]), 21)
        self.assertIn(("output_weight_scaling", "survey"), fail["members"])
        self.assertEqual(fail["sided"], "one")
        self.assertNotIn("output_weight_scaling", {m for m, _, _ in loss["members"]})   # the guard arm is judged by the failure route

    def test_attack_families(self):
        af = [f for f in P.families() if f["name"].startswith("attack_")]
        self.assertEqual(len(af), 8)   # 2 attacks x 4 datasets
        for f in af:
            self.assertEqual(len(f["members"]), 15)
            self.assertEqual(set(f["members"]), {(p, e) for p in range(5) for e in EPS})
            self.assertEqual(f["contrast"][1:], (F, "dp-fedavg"))
            self.assertEqual(f["control_contrast"][1:], (F, FULL))
            self.assertEqual(f["sided"], "two")

    def test_simultaneous_sets_and_consent_cells(self):
        sets = P.simultaneous_interval_sets()
        self.assertEqual(sorted(sets), sorted(P.DATASETS + ("brfss2025",)))
        for d, members in sets.items():
            self.assertEqual(set(members), {(d, e, F, c) for e in EPS for c in NAT})
        cells = P.consent_scenario_cells()
        self.assertEqual(len(cells), 12)
        for key, bounds in cells.items():
            self.assertEqual(len(bounds), 16)
            self.assertEqual(set(bounds), {(s, c) for s in ("B1+", "B1-", "B2", "B3") for c in NAT})
        self.assertEqual(P.cells()[:3], (("clinical", 4.0), ("clinical", 8.0), ("clinical", 12.0)))

    def test_module_labels(self):
        self.assertEqual(P.module_label(0, 0), "not supported")
        self.assertEqual(P.module_label(0, 3), "not supported")
        self.assertEqual(P.module_label(1, 0), "supported")
        self.assertEqual(P.module_label(3, 2), "supported")
        self.assertEqual(P.module_label(1, 1), "trade-off")
        self.assertEqual(P.module_label(2, 5), "trade-off")

    def test_secondary_sets(self):
        self.assertEqual(P.SUPERIOR_TO, NAT[:3])
        self.assertEqual(P.NONINFERIOR_TO, ("uniform-sift",))


class RateGridTest(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(P.RATE_GRID_BASE_STEPS, {"clinical": {"fedadam": (3, 0), "fedavg": (3, 0)},
                                                "survey": {"fedadam": (2, 1), "fedavg": (0, 0)}})
        self.assertEqual(P.RATE_GRID_START_STEPS, {"clinical": {"fedadam": (3, 0), "fedavg": (3, 0)},
                                                 "survey": {"fedadam": (2, 2), "fedavg": (0, 0)}})
        self.assertEqual(P.RATE_GRID_MAX_EXTENSIONS, 2)

    def test_grids(self):
        expected = {("clinical", "fedadam"): (0.00625, 0.4), ("clinical", "fedavg"): (0.125, 8.0),
                    ("survey", "fedadam"): (0.05, 6.4), ("survey", "fedavg"): (1.0, 100.0)}
        for (d, f), (low, top) in expected.items():
            grid = CA.mlp_family_grid(d, f, P.RATE_GRID_START_STEPS[d][f])
            self.assertAlmostEqual(grid[0], low, places=12)
            self.assertAlmostEqual(grid[-1], top, places=12)
            self.assertAlmostEqual(P.RATE_GRID_TOP_AT_START[d][f], top, places=12)

    def test_caps_and_extensions_left(self):
        self.assertEqual(P.RATE_GRID_TOP_CAP["survey"]["fedadam"], 12.8)
        self.assertEqual(P.rate_grid_extensions_left("survey", "fedadam"), {"down": 2, "up": 1})
        self.assertEqual(P.rate_grid_extensions_left("survey", "fedavg"), {"down": 2, "up": 2})
        self.assertEqual(P.rate_grid_extensions_left("clinical", "fedadam"), {"down": 2, "up": 2})
        self.assertEqual(P.rate_grid_extensions_left("clinical", "fedavg"), {"down": 2, "up": 2})
        top = P.RATE_GRID_TOP_AT_START["survey"]   # DP-FedAvg's Survey top reaches 200 and then 400
        self.assertEqual([top["fedavg"] * 2 ** k for k in (1, 2)], [200.0, 400.0])
        self.assertAlmostEqual(top["fedadam"] * 2 ** P.rate_grid_extensions_left("survey", "fedadam")["up"], 12.8, places=12)
        self.assertEqual(P.RATE_GRID_MAX_ROUNDS_AFTER_FIRST, 2)

    def test_voting_arms_and_reference_grid(self):
        self.assertEqual(P.RATE_GRID_VOTING_ARMS, (F,) + NAT)
        for arm in (FULL, ARGMIN, "full-step-curvature", "fedavg", GRADIENT_SCALING_ARM) + LOO:
            self.assertNotIn(arm, P.RATE_GRID_VOTING_ARMS)
        for d in P.MLP_DATASETS:   # FedAvg calibrates its server rate on its own grid on the MLP
            moments_cfg = C.arm_config(d, "fedavg")["server_moments"]
            self.assertEqual(moments_cfg["server_learning_rate_source"], "calibration")
            self.assertTrue(moments_cfg["server_learning_rate_grid"])


class ConstantsTest(unittest.TestCase):
    def test_decision_constants(self):
        self.assertAlmostEqual(P.HALF_DELTA_M_KEPT["clinical"], 0.000460, places=15)
        self.assertAlmostEqual(P.HALF_DELTA_M_KEPT["survey"], 0.000644, places=15)
        self.assertEqual(P.SECONDARY_AUROC_MIN_DIFF, -0.002)
        self.assertEqual(P.SECONDARY_RECALL_MIN_DIFF, -0.01)
        self.assertEqual(P.FAILED_FIT_LOG_LOSS, -math.log(1e-7))
        self.assertEqual(repr(P.FAILED_FIT_LOG_LOSS), "16.11809565095832")
        self.assertEqual(P.FAILED_FIT_BRIER, 1.0)
        self.assertEqual(P.BOOTSTRAP_RESAMPLES, 2000)
        self.assertEqual(P.BOOTSTRAP_PURPOSES, ("record_group", "attack"))
        self.assertEqual(P.DIVERGENCE_SCOPE, "dataset_all_budgets")
        self.assertIn("partitions", P.PARTITION_WORDING)
        self.assertEqual(P.PARTITION_WORDING_DATASETS, ("pima", "debrecen"))
        self.assertEqual(P.DELTA_M_SHARE, 0.2)

    def test_privacy_units(self):
        self.assertEqual(P.RHO_SEARCH, 0.148826)
        self.assertEqual(P.RHO_FORMAL, {4.0: 0.148826, 8.0: 0.900310, 12.0: 1.970943})
        self.assertEqual(P.PRV_MU, {4.0: 0.923, 8.0: 1.664, 12.0: 2.315})
        self.assertEqual(P.DELTA, 1e-5)

    def test_threshold_grids(self):
        for d in P.DATASETS:
            self.assertEqual(P.THRESHOLD_SENSITIVITY_GRIDS[d], C.DATASETS[d]["threshold_sensitivity_grid"])
        self.assertEqual(P.THRESHOLD_SENSITIVITY_GRIDS["brfss2025"], "grid101")

    def test_attacks(self):
        self.assertEqual(P.ATTACKED_ARMS, ("fedavg", "dp-fedavg", F))
        self.assertEqual(P.ATTACK_CONTROL_ARMS, (FULL,))
        self.assertEqual(len(P.attack_units()), 10)
        self.assertEqual(P.attack_units()[0], "label_flip/0")
        self.assertEqual(P.attack_units()[-1], "sign_flip/4")
        self.assertEqual(P.RECONSTRUCTION_DATASETS, ("pima", "debrecen"))
        self.assertTrue(all("|" not in u for u in P.attack_units()))

    def test_design_grid(self):
        self.assertEqual(P.DESIGN_BLOCK_GRID, (10, 15, 20, 25, 30, 40, 60, 90, 120, 150))


class PurityTest(unittest.TestCase):
    def test_imports_nothing_from_the_package(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                self.assertEqual(node.module, "__future__")
            elif isinstance(node, ast.Import):
                self.fail(f"protocol imports {[a.name for a in node.names]}")
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, ("open", "__import__", "eval", "exec"))

    def test_campaign_tags(self):
        self.assertEqual(P.campaign_tag(DUMMY_ROOT, "clinical", "b0", 8.0), DUMMY_ROOT + "-clinical-b0-eps8")
        self.assertEqual(P.campaign_tag(DUMMY_ROOT, "pima", "ablations", 12), DUMMY_ROOT + "-pima-ablations-eps12")
        self.assertEqual(P.campaign_tag(DUMMY_ROOT, "survey", "scenario", 4.0, "B1+"),
                         DUMMY_ROOT + "-survey-scenario-b1p-eps4")
        self.assertEqual(P.campaign_tag(DUMMY_ROOT, "survey", "scenario_reference", scenario="B3"),
                         DUMMY_ROOT + "-survey-scenario-b3-reference")
        self.assertEqual(P.campaign_tag(DUMMY_ROOT, "debrecen", "attack", 4.0), DUMMY_ROOT + "-debrecen-attack-eps4")
        self.assertEqual(P.campaign_tag(DUMMY_ROOT, "debrecen", "attack_reference"),
                         DUMMY_ROOT + "-debrecen-attack_reference")
        self.assertEqual(P.campaign_tag(DUMMY_ROOT, "clinical", "reference"), DUMMY_ROOT + "-clinical-reference")
        self.assertRaises(ValueError, P.campaign_tag, DUMMY_ROOT, "clinical", "curvfull", 8.0)
        self.assertRaises(ValueError, P.campaign_tag, DUMMY_ROOT, "clinical", CALIBRATION_STAGE, 8.0)
        self.assertRaises(ValueError, P.campaign_tag, DUMMY_ROOT, "clinical", "scenario", 8.0)
        self.assertRaises(ValueError, P.campaign_tag, DUMMY_ROOT, "clinical", "b0", 8.0, "B2")
        # per dataset: b0 3 + controls 3 + reference 1 + ablations 3 + scenario 12 + scenario_reference 4 + attack 3 +
        # attack_reference 1 = 30; Pima and Debrecen add curvfull 3
        counts = {"clinical": 30, "survey": 30, "pima": 33, "debrecen": 33}
        every = []
        for d, n in counts.items():
            tags = P.campaign_tags(DUMMY_ROOT, d)
            self.assertEqual(len(tags), n, d)
            every += tags
        self.assertEqual(len(set(every)), len(every))
        for tag in every:
            task = dict(run_tag=tag, dataset="clinical", arm=F, stage="formal", scenario="B0", fold=0, block=0,
                        candidate=0, epsilon=8.0, seed_tag=DUMMY_ROOT)
            RU.normalize_task(task)   # a valid runner tag and seed tag

