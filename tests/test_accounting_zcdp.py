"""test_accounting_zcdp: the zCDP budgets of Clinical and Survey.

Pass conditions:
  * for every planned Clinical/Survey fit type, search rho + formal rho <= rho(epsilon) in exact
    Fraction arithmetic. Checked twice: against Fraction(float rho(epsilon)) and against the true
    rho*(epsilon) through the rigorous test 4 rho ln(1/delta) <= (epsilon - rho)^2 with ln(1/delta)
    bounded above;
  * the two-phase sigma spends exactly the formal rho: its exact spend is within the formal budget
    (rho(epsilon) cap minus the exact search spend) and the next smaller float base would exceed it.
    The same minimality holds for the constant formal schedule and for sigma_s.
Fit types: datasets Clinical and Survey; epsilon 4, 8, 12; FedSift, every ablation and every private
comparator (Uniform Sift, the full-step and minimum-public-loss controls, DP-FedAdam, DP-FedYogi, DP-FedAvg);
stages search and formal; scenario B0 and B3 (budgets read no scenario).
Supporting checks: search accesses 80 (Clinical) and 200 (Survey) with sigma_s 16.39 and 25.92; per-client caps training = the fit's rounds and 0 for every other purpose, accepted by
the MLP client's limit parser; a fifth search fit is refused; two-phase boundary 20 of 50;
exact-arithmetic sigmas within 8 units in the last place of the float sigmas of
schedule.zcdp_two_phase_sigmas and uniformsift.privacy.noise_multiplier.
"""

import math
import unittest
from fractions import Fraction

from fedsift import config as C, schedule as SCH
from fedsift.accounting import zcdp as Z
from fedsift.constants import CALIBRATION_STAGE
from uniformsift.privacy import noise_multiplier, rho_for_epsilon

PRIVATE_ARMS = {d: tuple(a for a in C.ARMS if d in C.arm_datasets(a) and a != "fedavg") for d in ("clinical", "survey")}


def arm_configs(dataset):
    for arm in PRIVATE_ARMS[dataset]:
        yield arm, C.arm_config(dataset, arm)


def with_epsilon(cfg, epsilon, scenario="B0"):
    out = C.copy.deepcopy(cfg)
    out["accounting"]["epsilon"] = float(epsilon)
    out["consent"]["scenario"] = scenario
    return out


REFUSED_SEARCH_VIEWS = set()


def search_plan_of(cfg):
    """The search plan of cfg's fold and arm, from the search view (config.for_stage) and from
    zcdp.search_plan on the formal view, which reads the record-clipping and accounting sections only; both
    routes must agree. config.for_stage gives the search view of every arm, so a refused view fails here."""
    direct = Z.search_plan(cfg)
    view = C.for_stage(cfg, "search")
    staged = Z.fit_plan(view)
    assert staged["sigmas"] == direct["sigmas"] and staged["spend"] == direct["spend"]
    return staged


def ulps(a, b):
    return abs(a - b) / math.ulp(max(abs(a), abs(b)))


class TestZCDPBudgets(unittest.TestCase):
    def test_every_fit_type_within_rho_epsilon(self):
        count = 0
        for dataset in ("clinical", "survey"):
            for arm, base in arm_configs(dataset):
                for epsilon in Z.EPSILONS:
                    for scenario in ("B0", "B3"):
                        cfg = with_epsilon(base, epsilon, scenario)
                        search = search_plan_of(cfg)
                        formal = Z.fit_plan(cfg)
                        b = formal["budget"]
                        search_total = Z.exact_spend([search["sigmas"][0]], search["search_accesses"])
                        self.assertEqual(search_total, b["search_spend"], (dataset, arm))
                        self.assertEqual(search["spend"] * cfg["configuration_search"]["candidates"], search_total)
                        total = search_total + formal["spend"]
                        with self.subTest(dataset=dataset, arm=arm, epsilon=epsilon, scenario=scenario):
                            self.assertLessEqual(total, Fraction(rho_for_epsilon(epsilon)))
                            self.assertTrue(Z.epsilon_condition(total, epsilon, 1e-5))
                            self.assertLessEqual(search_total, Fraction(0.5 * rho_for_epsilon(4.0)))
                            self.assertLessEqual(formal["spend"], b["formal_budget"])
                        count += 1
        self.assertEqual(count, sum(len(a) for a in PRIVATE_ARMS.values()) * 3 * 2)

    def test_two_phase_spends_exactly_the_formal_rho(self):
        for dataset in ("clinical", "survey"):
            for epsilon in Z.EPSILONS:
                cfg = with_epsilon(C.arm_config(dataset, "full-step-control"), epsilon)   # the two-phase schedule
                self.assertTrue(cfg["noise_schedule"]["on"])
                b = Z.fit_plan(cfg)["budget"]
                base, factors, budget = b["formal_base_sigma"], b["formal_factors"], b["formal_budget"]
                spend = Z.exact_spend([base * c for c in factors])
                smaller = math.nextafter(base, 0.0)
                with self.subTest(dataset=dataset, epsilon=epsilon):
                    self.assertEqual(spend, b["formal_spend"])
                    self.assertLessEqual(spend, budget)
                    self.assertGreater(Z.exact_spend([smaller * c for c in factors]), budget)
                    self.assertEqual(factors, [1.35] * 20 + [0.85] * 30)
                    self.assertEqual(SCH.boundary(50, 0.4, "round"), 20)
                    self.assertLess(float((budget - spend) / budget), 2.0 ** -45)

    def test_constant_and_search_sigma_minimal(self):
        for dataset, accesses, expected in (("clinical", 80, 16.39), ("survey", 200, 25.92)):
            cfg = C.for_stage(with_epsilon(C.arm_config(dataset, "fedsift"), 8.0), "search")
            search = Z.fit_plan(cfg)
            s = search["sigmas"][0]
            cap = search["search_cap"]
            self.assertEqual(search["search_accesses"], accesses)
            self.assertEqual(round(s, 2), expected)
            self.assertLessEqual(Z.exact_spend([s], accesses), cap)
            self.assertGreater(Z.exact_spend([math.nextafter(s, 0.0)], accesses), cap)
            for epsilon in Z.EPSILONS:
                b = Z.fit_plan(with_epsilon(C.arm_config(dataset, "fedsift"), epsilon))["budget"]
                sig = b["formal_base_sigma"]
                self.assertEqual(set(b["formal_sigmas"]), {sig})
                self.assertLessEqual(Z.exact_spend([sig] * 50), b["formal_budget"])
                self.assertGreater(Z.exact_spend([math.nextafter(sig, 0.0)] * 50), b["formal_budget"])

    def test_search_independent_of_epsilon(self):
        for dataset in ("clinical", "survey"):
            sig = {Z.fit_plan(C.for_stage(with_epsilon(C.arm_config(dataset, "fedsift"), e), "search"))["sigmas"][0] for e in Z.EPSILONS}
            self.assertEqual(len(sig), 1)

    def test_near_reference_float_sigmas(self):
        reserve = 0.5 * rho_for_epsilon(4.0)
        for dataset, accesses in (("clinical", 80), ("survey", 200)):
            s = Z.fit_plan(C.for_stage(with_epsilon(C.arm_config(dataset, "fedsift"), 8.0), "search"))["sigmas"][0]
            self.assertLessEqual(ulps(s, noise_multiplier(accesses, reserve)), 8)
            for epsilon in Z.EPSILONS:
                b = Z.fit_plan(with_epsilon(C.arm_config(dataset, "full-step-control"), epsilon))["budget"]
                reference_values = SCH.zcdp_two_phase_sigmas(50, rho_for_epsilon(epsilon) - reserve, 0.4, 1.35, 0.85)
                self.assertLessEqual(max(ulps(a, c) for a, c in zip(b["formal_sigmas"], reference_values)), 8)

    def test_query_caps(self):
        from fedsift.clients_mlp import _limits
        for dataset, rounds in (("clinical", 20), ("survey", 50)):
            search = Z.fit_plan(C.for_stage(with_epsilon(C.arm_config(dataset, "fedsift"), 8.0), "search"))
            formal = Z.fit_plan(with_epsilon(C.arm_config(dataset, "fedsift"), 8.0))
            for plan, n in ((search, rounds), (formal, 50)):
                lim = _limits(plan["query_limits"])
                self.assertEqual(lim["training"], n)
                for purpose in Z.PURPOSES:
                    if purpose != "training":
                        self.assertEqual(lim[purpose], 0)
            budget = Z.SearchQueryBudget(4, rounds)
            for _ in range(4):
                budget.charge_fit()
            self.assertEqual(budget.used, search["search_accesses"])
            with self.assertRaises(Z.AccountingError):
                budget.charge_fit()
            with self.assertRaises(Z.AccountingError):
                Z.SearchQueryBudget(4, rounds).charge_fit(rounds + 1)

    def test_refusals(self):
        with self.assertRaises(Z.AccountingError):
            Z.fit_plan(with_epsilon(C.arm_config("pima", "fedsift"), 8.0))
        with self.assertRaises(Z.AccountingError):
            Z.fit_plan(C.for_stage(with_epsilon(C.arm_config("clinical", "fedsift"), 8.0), CALIBRATION_STAGE))

    def test_rigorous_bounds(self):
        lo, hi = Z.log_inverse_delta_bounds(1e-5)
        self.assertLess(lo, Fraction(math.log(1e5)) + Fraction(1, 10 ** 12))
        self.assertLess(hi - lo, Fraction(1, 10 ** 80))
        for epsilon in Z.EPSILONS:
            rlo, rhi = Z.rho_star_bounds(epsilon, 1e-5)
            self.assertTrue(Z.epsilon_condition(rlo, epsilon, 1e-5))
            self.assertFalse(Z.epsilon_condition(rhi + Fraction(1, 10 ** 60), epsilon, 1e-5))
            self.assertAlmostEqual(float(rlo), rho_for_epsilon(epsilon), delta=1e-14)
        self.assertEqual(round(rho_for_epsilon(4.0), 6), 0.297652)
        self.assertEqual(round(rho_for_epsilon(8.0), 6), 1.049136)

