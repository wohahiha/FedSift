"""zCDP budgets, noise multipliers and per-client query caps of the network models on Clinical and Survey
(paper Section 4.2, Eqs. (6) and (7)).

Only the clients' private training records send differentially private releases. Per private record and per
delivered model, the zCDP budget rho*(epsilon) at delta = 1e-5 is split into
  * the search share  rho_s = search_rho_fraction * rho*(search_reference_epsilon) = rho*(4) / 2, spent once per
    fold and method by the parameter search (Clinical: 4 candidates x 20 rounds = 80 releases; Survey: 4 x 50 =
    200 releases; one constant noise multiplier sigma_hp);
  * the training share  rho*(epsilon) - rho_s, spent by the training run of 50 rounds (the two-stage schedule
    when noise_schedule is on, one constant noise multiplier otherwise).
Screening, preprocessing, scoring and threshold selection read the public records and release nothing private, so
the per-client query caps are the fit's rounds for training and 0 for every other purpose.

Exact arithmetic. A floating-point calibration rounds each term and can exceed its budget by about 1e-16, and the
float rho*(epsilon) can lie above the true value. The calibration here therefore works on exact rationals:
  * every sigma is a binary float, so the spend sum_t 1 / (2 sigma_t^2) is an exact Fraction;
  * rho*(epsilon) = (sqrt(L + epsilon) - sqrt(L))^2 with L = ln(1 / delta) is bracketed by
    Fractions from 100-digit decimal arithmetic (correctly rounded ln and sqrt, margin 1e-85);
  * the total cap is min(Fraction(float rho*(epsilon)), lower bracket of rho*(epsilon)); the search
    cap is min(Fraction(float rho_s), search_rho_fraction * lower bracket of rho*(4));
  * sigma_hp is the smallest float whose exact search spend is within the search cap; the training
    base sigma is the smallest float whose exact training spend is within the cap minus the exact search spend.
The searches start from UniformSift's noise_multiplier and from the closed form
sqrt(sum_t 1 / c_t^2 / (2 budget)) for the stage coefficients c_t.

delta is the decimal value of the configuration's float (1e-5 means exactly 1/100000), which is
smaller than the binary float 1e-5, so the stated guarantee is the stricter one.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

from uniformsift.privacy import noise_multiplier, rho_for_epsilon

from .. import schedule as SCH
from ..constants import CALIBRATION_STAGE

PURPOSES = ("preprocess_initialize", "training", "screening", "tuning_validation", "calibration")
EPSILONS = (4.0, 8.0, 12.0)
FORMAL_ROUNDS = 50
_DIGITS = 100
_MARGIN = Fraction(1, 10 ** 85)


class AccountingError(RuntimeError):
    """A schedule or cap would exceed its zCDP budget; the fit must not run."""


# ---------------------------------------------------------------------------
# Exact quantities
# ---------------------------------------------------------------------------

def exact_delta(delta):
    """The decimal value of delta's shortest repr (1e-5 -> 1/100000)."""
    value = Fraction(Decimal(repr(float(delta))))
    if not 0 < value < 1:
        raise AccountingError("delta must lie in (0, 1)")
    return value


def log_inverse_delta_bounds(delta):
    """Fractions lo < ln(1/delta) < hi."""
    d = exact_delta(delta)
    with localcontext() as ctx:
        ctx.prec = _DIGITS
        value = (Decimal(d.denominator) / Decimal(d.numerator)).ln()
    centre = Fraction(value)
    return centre - _MARGIN, centre + _MARGIN


def rho_star_bounds(epsilon, delta):
    """Fractions lo < rho*(epsilon) < hi, rho* = (sqrt(L + epsilon) - sqrt(L))^2 = epsilon^2 / (sqrt(L + eps) + sqrt(L))^2."""
    d = exact_delta(delta)
    eps = Fraction(Decimal(repr(float(epsilon))))
    with localcontext() as ctx:
        ctx.prec = _DIGITS
        log_term = (Decimal(d.denominator) / Decimal(d.numerator)).ln()
        e = Decimal(eps.numerator) / Decimal(eps.denominator)
        value = (e / ((log_term + e).sqrt() + log_term.sqrt())) ** 2
    centre = Fraction(value)
    return centre - _MARGIN, centre + _MARGIN


def epsilon_condition(rho, epsilon, delta):
    """Rigorous test of rho + 2 sqrt(rho L) <= epsilon, i.e. epsilon > rho and 4 rho L <= (epsilon - rho)^2,
    with L replaced by its upper bracket (a pass implies the true condition)."""
    rho = Fraction(rho)
    eps = Fraction(Decimal(repr(float(epsilon))))
    _, log_hi = log_inverse_delta_bounds(delta)
    return eps > rho and 4 * rho * log_hi <= (eps - rho) ** 2


def exact_spend(sigmas, accesses_per_sigma=1):
    """Exact zCDP spend of full-batch Gaussian releases with unit sensitivity: sum 1 / (2 sigma^2)."""
    total = Fraction(0)
    for s in sigmas:
        f = Fraction(float(s))
        if f <= 0:
            raise AccountingError("sigma must be positive")
        total += Fraction(accesses_per_sigma) / (2 * f * f)
    return total


def total_cap(epsilon, delta):
    """The exact cap on the total zCDP spend for a target epsilon."""
    lo, _ = rho_star_bounds(epsilon, delta)
    return min(Fraction(rho_for_epsilon(float(epsilon), float(delta))), lo)


def search_cap(reference_epsilon, fraction, delta):
    """The exact cap on the search's zCDP spend: fraction x rho*(reference_epsilon)."""
    lo, _ = rho_star_bounds(reference_epsilon, delta)
    frac = Fraction(float(fraction))
    return min(Fraction(float(fraction) * rho_for_epsilon(float(reference_epsilon), float(delta))), frac * lo)


def _smallest_base(spend_of, budget, start):
    """Smallest positive float b with spend_of(b) <= budget; spend_of is non-increasing in b."""
    if not (start > 0 and math.isfinite(start)):
        raise AccountingError("calibration start must be a positive finite float")
    base = start
    while spend_of(base) > budget:
        base = math.nextafter(base, math.inf)
    while True:
        lower = math.nextafter(base, 0.0)
        if lower <= 0 or spend_of(lower) > budget:
            return base
        base = lower


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def search_sigma(accesses, cap):
    """The search's noise multiplier sigma_hp for `accesses` releases at one constant sigma, exact spend within
    `cap`."""
    if accesses <= 0 or cap <= 0:
        raise AccountingError("positive accesses and cap are required")
    start = noise_multiplier(accesses, float(cap))
    return _smallest_base(lambda b: exact_spend([b], accesses), cap, start)


def formal_sigmas(rounds, budget, two_phase=None):
    """Noise multipliers of the training run's `rounds` releases within the exact `budget`.

    two_phase = (r, a, b): sigma_t = base * c_t with the stage coefficients of schedule.factors and the
    boundary round int(round(T r)); None gives a constant noise multiplier."""
    if rounds <= 0 or budget <= 0:
        raise AccountingError("positive rounds and budget are required")
    if two_phase is None:
        factors = [1.0] * rounds
    else:
        r, a, b = two_phase
        factors = SCH.factors(rounds, r, a, b, "round")
    start = math.sqrt(math.fsum(1 / (c * c) for c in factors) / (2 * float(budget)))
    base = _smallest_base(lambda x: exact_spend([x * c for c in factors]), budget, start)
    return [base * c for c in factors], base, factors


def delivered_model_budget(search_shape, epsilon, delta=1e-5, reference_epsilon=4.0, fraction=0.5,
              two_phase=None, formal_rounds=FORMAL_ROUNDS):
    """Budgets and noise multipliers of one delivered model on Clinical or Survey (Eq. (6)): the search share at
    rho*(reference_epsilon) x fraction and the training run within the rest of rho*(epsilon).

    search_shape = (candidates, search_rounds): Clinical (4, 20), Survey (4, 50)."""
    candidates, search_rounds = search_shape
    accesses = int(candidates) * int(search_rounds)
    cap_total = total_cap(epsilon, delta)
    cap_search = search_cap(reference_epsilon, fraction, delta)
    if cap_search >= cap_total:
        raise AccountingError("the search share must be smaller than the total budget")
    s_sigma = search_sigma(accesses, cap_search)
    s_spend = exact_spend([s_sigma], accesses)
    formal_budget = cap_total - s_spend
    sigmas, base, factors = formal_sigmas(formal_rounds, formal_budget, two_phase)
    f_spend = exact_spend(sigmas)
    total = s_spend + f_spend
    if total > cap_total or not epsilon_condition(total, epsilon, delta):
        raise AccountingError("search plus formal spend exceeds rho(epsilon)")
    return dict(
        epsilon=float(epsilon), delta=float(delta), delta_exact=str(exact_delta(delta)),
        reference_epsilon=float(reference_epsilon), search_rho_fraction=float(fraction),
        total_cap=cap_total, search_cap=cap_search, formal_budget=formal_budget,
        search_candidates=int(candidates), search_rounds=int(search_rounds), search_accesses=accesses,
        search_sigma=s_sigma, search_spend=s_spend, search_spend_per_fit=exact_spend([s_sigma], int(search_rounds)),
        formal_rounds=int(formal_rounds), formal_two_phase=None if two_phase is None else [float(v) for v in two_phase],
        formal_base_sigma=base, formal_factors=factors, formal_sigmas=sigmas, formal_spend=f_spend,
        total_spend=total, epsilon_of_total=epsilon_of_rho(total, delta),
    )


def epsilon_of_rho(rho, delta):
    """Float epsilon of a zCDP rho, rho + 2 sqrt(rho ln(1/delta)), for reporting."""
    rho = float(rho)
    return rho + 2 * math.sqrt(rho * math.log(1 / float(exact_delta(delta))))


# ---------------------------------------------------------------------------
# Configuration interface
# ---------------------------------------------------------------------------

def _require_zcdp(config):
    """Refuses a configuration outside the zCDP accounting of Clinical and Survey."""
    if config["dataset"] not in ("clinical", "survey") or config["accounting"]["accountant"] != "zcdp":
        raise AccountingError("zCDP budgets are for Clinical and Survey")
    if not config["accounting"]["search_inside_epsilon"]:
        raise AccountingError("the Clinical and Survey budget includes the parameter search")


def budget_for_config(config):
    """Budget of the delivered model that config's fit belongs to (epsilon from the accounting section)."""
    _require_zcdp(config)
    accounting_cfg, search_cfg, noise_cfg = config["accounting"], config["configuration_search"], config["noise_schedule"]
    if accounting_cfg["epsilon"] is None:
        raise AccountingError("a private fit needs a target epsilon")
    two_phase = (noise_cfg["saving_round_fraction"], noise_cfg["saving_sigma_factor"], noise_cfg["spending_sigma_factor"]) if noise_cfg["on"] else None
    formal_rounds = FORMAL_ROUNDS if config["stage"] == "search" else config["rounds"]
    return delivered_model_budget((search_cfg["candidates"], search_cfg["search_rounds"]), accounting_cfg["epsilon"], accounting_cfg["delta"],
                     accounting_cfg["search_reference_epsilon"], accounting_cfg["search_rho_fraction"], two_phase, formal_rounds)


def fit_plan(config):
    """Per-round sigmas, per-fit spend and per-client query caps of one fit (search or formal stage).

    A search fit's sigma does not depend on epsilon: one search per fold and arm serves every budget.
    The caps go to the network clients' query_limits; the search driver also charges a SearchQueryBudget."""
    _require_zcdp(config)
    stage = config["stage"]
    if stage == CALIBRATION_STAGE:
        raise AccountingError("a calibration run reads V_ctrl and releases nothing private")
    if stage == "search":
        if config["noise_schedule"]["on"]:
            raise AccountingError("a search fit uses one constant noise multiplier")
        if config["rounds"] != config["configuration_search"]["search_rounds"]:
            raise AccountingError("a search fit runs the configured search rounds")
        return search_plan(config)
    budget = budget_for_config(config)
    return dict(stage="formal", sigmas=budget["formal_sigmas"], spend=budget["formal_spend"],
                budget=budget, query_limits=query_limits(config["rounds"]))


def search_plan(config):
    """The search fits of config's fold and method, from the accounting and configuration_search sections (config
    may be the method's formal-fit view)."""
    _require_zcdp(config)
    accounting_cfg, search_cfg = config["accounting"], config["configuration_search"]
    rounds = search_cfg["search_rounds"]
    accesses = search_cfg["candidates"] * rounds
    cap = search_cap(accounting_cfg["search_reference_epsilon"], accounting_cfg["search_rho_fraction"], accounting_cfg["delta"])
    sigma = search_sigma(accesses, cap)
    return dict(stage="search", sigmas=[sigma] * rounds, spend=exact_spend([sigma], rounds),
                search_accesses=accesses, search_cap=cap, query_limits=query_limits(rounds))


def query_limits(training_rounds):
    """Per-client query caps of one fit: the fit's training rounds, and 0 for every other purpose."""
    limits = {p: 0 for p in PURPOSES}
    limits["training"] = int(training_rounds)
    return limits


class SearchQueryBudget:
    """Counts the private training accesses of one fold's and method's search and refuses any beyond
    candidates x search_rounds, the access count that sigma_hp was calibrated for."""

    def __init__(self, candidates, search_rounds):
        self.cap = int(candidates) * int(search_rounds)
        self.search_rounds = int(search_rounds)
        self.used = 0
        self.fits = 0

    def charge_fit(self, rounds=None):
        """Charge one search fit and return the accesses left."""
        rounds = self.search_rounds if rounds is None else int(rounds)
        if rounds != self.search_rounds:
            raise AccountingError("a search fit runs the configured search rounds")
        if self.used + rounds > self.cap:
            raise AccountingError("search query cap exceeded: sigma_hp was calibrated for fewer accesses")
        self.used += rounds
        self.fits += 1
        return self.cap - self.used


def fraction_text(value):
    """Exact rational as 'p/q' text, for JSON records."""
    value = Fraction(value)
    return f"{value.numerator}/{value.denominator}"
