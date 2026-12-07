"""Per-round noise multipliers and the two-stage noise schedule (noise_schedule; paper Section 4.2).

The two-stage schedule (r, a, b) multiplies a base noise multiplier by a during the first `boundary` rounds (the saving
stage) and by b afterwards (the spending stage). Each model class uses its own boundary rule:
  * "round"  int(round(T r)) for the neural network under zCDP accounting (Clinical, Survey);
  * "ceil"   ceil(T r) for the logistic model under PRV accounting (Pima, Debrecen).
Both rules give boundary 20 at r = 0.4 and T = 50.

zcdp_two_phase_sigmas calibrates the base multiplier to a zCDP budget rho = sum_t 1 / (2 sigma_t^2) and raises it by
nextafter until the spend is within the budget. On Pima and Debrecen the base multipliers come from the packaged PRV
tables (accounting.prv_tables), and scaled_sigmas applies the two stage factors to such a base.
"""

from __future__ import annotations

import math

BOUNDARY_RULES = ("round", "ceil")


def boundary(rounds, fraction, rule):
    """The number of rounds in the saving stage; both stages must hold at least one round."""
    if rule == "round":
        split = int(round(rounds * float(fraction)))
    elif rule == "ceil":
        split = math.ceil(rounds * float(fraction))
    else:
        raise ValueError(f"unknown boundary rule {rule}")
    if not 1 <= split < rounds:
        raise ValueError("Expected a two-phase schedule with two nonempty phases")
    return split


def factors(rounds, fraction, saving_factor, spending_factor, rule):
    """The per-round factor of the base multiplier: a in the saving stage, b in the spending stage."""
    split = boundary(rounds, fraction, rule)
    return [float(saving_factor)] * split + [float(spending_factor)] * (rounds - split)


def rho_spent(sigmas):
    """zCDP cost of full-batch Gaussian releases with unit sensitivity: sum 1 / (2 sigma^2)."""
    return math.fsum(1 / (2 * s * s) for s in sigmas)


def zcdp_constant_sigmas(rounds, queries, rho_budget):
    """Constant sigma = sqrt(queries / (2 rho)) in every round, UniformSift's noise multiplier: queries = rounds for a
    formal fit, and the search's total query cap for a search fit."""
    if queries <= 0 or rho_budget <= 0 or rounds <= 0:
        raise ValueError("Positive rounds, query count and rho are required")
    return [math.sqrt(queries / (2 * rho_budget))] * rounds


def zcdp_two_phase_sigmas(rounds, rho_budget, fraction, saving_factor, spending_factor, rule="round"):
    """Two-stage sigmas whose zCDP spend is at most rho_budget: the base multiplier solves
    rho = sum_t 1 / (2 (base * factor_t)^2) and is raised by the smallest float steps until the spend fits."""
    f = factors(rounds, fraction, saving_factor, spending_factor, rule)
    base = math.sqrt(math.fsum(1 / (c * c) for c in f) / (2 * rho_budget))
    sigmas = [base * c for c in f]
    while math.fsum(1 / (2 * s * s) for s in sigmas) > rho_budget:
        base = math.nextafter(base, math.inf)
        sigmas = [base * c for c in f]
    spent = rho_spent(sigmas)
    if spent > rho_budget + 16 * math.ulp(max(1.0, rho_budget)):
        raise ValueError("Per-round schedule exceeds its allocated rho")
    return sigmas


def scaled_sigmas(base, rounds, fraction, saving_factor, spending_factor, rule="ceil"):
    """sigma_t = base * a before the boundary and base * b from the boundary on (PRV-calibrated base)."""
    split = boundary(rounds, fraction, rule)
    pair = (float(saving_factor), float(spending_factor))
    return [base * pair[int(t >= split)] for t in range(rounds)]


def zcdp_sigmas_for_config(config, rho_budget, queries=None):
    """The per-round sigmas of one Clinical/Survey fit from its configuration: the two-stage schedule when
    noise_schedule is on, otherwise a constant sigma (search fits pass the search's query cap as queries)."""
    rounds = config["rounds"]
    if config["accounting"]["accountant"] != "zcdp":
        raise ValueError("zCDP schedules are for Clinical and Survey")
    noise_cfg = config["noise_schedule"]
    if noise_cfg["on"]:
        return zcdp_two_phase_sigmas(rounds, rho_budget, noise_cfg["saving_round_fraction"], noise_cfg["saving_sigma_factor"],
                                     noise_cfg["spending_sigma_factor"], rule="round")
    return zcdp_constant_sigmas(rounds, rounds if queries is None else queries, rho_budget)
