"""PRV-calibrated noise tables for logistic regression on Pima and Debrecen: reader, lookup and independent checks.

On Pima and Debrecen the noise multipliers are calibrated with PRV accounting so that each client's cumulative privacy
loss over the 50 rounds meets the target epsilon at delta = 1e-5 (paper Section 4.2). The tables
resources/schedules/prv_<dataset>.json hold, for every target epsilon and noise schedule a Pima or Debrecen fit uses,
the per-round noise multipliers calibrated in advance with the Opacus 1.5.4 PRV accountant. This module reads them
with the standard library; the two check functions use numpy and scipy.

Table schema fedsift-prv-noise-table:
  dataset, protocol (rounds, sample_rate, delta, epsilon_error, delta_error), accountant, generator (runtime
  versions), rows, content_sha256 (SHA-256 of the canonical JSON of every other field). Each row: row_id (SHA-256 of
  the canonical JSON of dataset, protocol, epsilon and schedule), name, target_epsilon, schedule, boundary,
  calibrated_factors, common_scale, base_noise_multiplier, sigmas (per round, as used by the clients),
  epsilon_prv_upper, epsilon_rdp, rdp_order, analytic_gdp_epsilon, mu, bracket.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ..package_files import resource

TABLE_SCHEMA = "fedsift-prv-noise-table"
DATASETS = ("pima", "debrecen")
SCHEDULE_DIR = resource("schedules")
GDP_TOLERANCE = 0.02


class PRVTableError(RuntimeError):
    """A table is missing, altered or lacks the requested schedule."""


def canonical(value):
    """Canonical JSON text: sorted keys, compact separators, ASCII, no NaN."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normal_schedule(schedule):
    """A schedule as a canonical dict: uniform (constant noise), or two_phase_time with the transition fraction r and
    the stage coefficients a (saving_sigma_factor) and b (spending_sigma_factor) as floats."""
    if schedule is None:
        raise PRVTableError("a private fit needs a schedule")
    kind = schedule["kind"]
    if kind == "uniform":
        return {"kind": "uniform"}
    if kind == "two_phase_time":
        return {"kind": kind, "saving_round_fraction": float(schedule["saving_round_fraction"]),
                "saving_sigma_factor": float(schedule["saving_sigma_factor"]),
                "spending_sigma_factor": float(schedule["spending_sigma_factor"])}
    raise PRVTableError(f"unknown schedule kind {kind}")


def row_id(dataset, protocol, epsilon, schedule):
    """SHA-256 of the canonical JSON of dataset, protocol, epsilon and schedule: the key of a table row."""
    return sha256_text(canonical(dict(dataset=dataset, protocol=protocol, epsilon=float(epsilon),
                                      schedule=normal_schedule(schedule))))


def content_hash(table):
    """SHA-256 of the canonical JSON of every table field except content_sha256."""
    return sha256_text(canonical({k: v for k, v in table.items() if k != "content_sha256"}))


def table_path(dataset):
    """The packaged table file of a dataset."""
    if dataset not in DATASETS:
        raise PRVTableError("PRV tables exist for Pima and Debrecen only")
    return SCHEDULE_DIR / f"prv_{dataset}.json"


def load_table(dataset, path=None):
    """Read and check a dataset's table (the packaged file unless path is given)."""
    path = Path(path) if path is not None else table_path(dataset)
    if not path.exists():
        raise PRVTableError(f"missing schedule table {path.name}")
    return check_table(json.loads(path.read_text(encoding="utf-8")), dataset)


def check_table(table, dataset):
    """Schema, dataset, content hash and row identities of a parsed table; returns the table."""
    if table.get("schema") != TABLE_SCHEMA or table.get("dataset") != dataset:
        raise PRVTableError("schedule table schema or dataset differs")
    if content_hash(table) != table.get("content_sha256"):
        raise PRVTableError("schedule table content hash differs")
    seen = set()
    for row in table["rows"]:
        expected = row_id(dataset, table["protocol"], row["target_epsilon"], row["schedule"])
        if row["row_id"] != expected or expected in seen:
            raise PRVTableError("schedule table row identity differs or repeats")
        seen.add(expected)
    return table


def lookup(table, epsilon, schedule):
    """The table row of a target epsilon and noise schedule."""
    key = row_id(table["dataset"], table["protocol"], epsilon, schedule)
    for row in table["rows"]:
        if row["row_id"] == key:
            return row
    raise PRVTableError(f"no table row for epsilon {epsilon} and schedule {normal_schedule(schedule)}")


def schedule_of_config(config):
    """The noise schedule of a configuration: uniform, or the two-stage schedule of its noise_schedule section."""
    noise_cfg = config["noise_schedule"]
    if not noise_cfg["on"]:
        return {"kind": "uniform"}
    return {"kind": "two_phase_time", "saving_round_fraction": noise_cfg["saving_round_fraction"],
            "saving_sigma_factor": noise_cfg["saving_sigma_factor"], "spending_sigma_factor": noise_cfg["spending_sigma_factor"]}


def sigmas_for_config(config, table=None):
    """Per-round noise multipliers of one Pima or Debrecen fit (formal or search) and their table row."""
    if config["accounting"]["accountant"] != "prv":
        raise PRVTableError("PRV tables are for Pima and Debrecen")
    if config["accounting"]["epsilon"] is None:
        raise PRVTableError("a private fit needs a target epsilon")
    table = load_table(config["dataset"]) if table is None else table
    if config["rounds"] != table["protocol"]["rounds"] or float(config["accounting"]["delta"]) != table["protocol"]["delta"]:
        raise PRVTableError("the fit's rounds or delta differ from the table protocol")
    row = lookup(table, config["accounting"]["epsilon"], schedule_of_config(config))
    return list(row["sigmas"]), row


def expected_sigmas(row, rounds):
    """sigma_t = sigma_0 a for the rounds before the boundary and sigma_0 b after it, from a row's fields."""
    base, (a, b), split = row["base_noise_multiplier"], row["calibrated_factors"], row["boundary"]
    return [base * (a if t < split else b) for t in range(rounds)]


def expected_boundary(schedule, rounds):
    """The transition round t_0 = ceil(r T) of a two-stage schedule (1 for a uniform schedule)."""
    s = normal_schedule(schedule)
    return 1 if s["kind"] == "uniform" else math.ceil(rounds * s["saving_round_fraction"])


# --- independent checks of the table rows (numpy and scipy) --------------------------------------

def rdp_epsilon(sigmas, delta):
    """Opacus's RDP-to-DP conversion (Balle et al. 2020, Thm 21) for full-batch Gaussian steps,
    rdp(alpha) = alpha * sum 1/(2 sigma^2) (Eq. (7)), minimized over a fixed grid of orders (1.1 to 10.9 in
    steps of 0.1, 12 to 64, then steps of 8), whose top is doubled while the optimum is the largest order."""
    import numpy as np
    rho = math.fsum(1 / (2 * s * s) for s in sigmas)
    maximum = 256
    while True:
        orders = np.array([1.0 + v / 10.0 for v in range(1, 100)] + list(range(12, 65))
                          + list(range(72, maximum + 1, 8)), dtype=float)
        rdp = orders * rho
        eps = rdp - (np.log(delta) + np.log(orders)) / (orders - 1) + np.log((orders - 1) / orders)
        index = int(np.nanargmin(eps))
        if orders[index] < maximum:
            return float(eps[index]), float(orders[index])
        if maximum >= 8192:
            raise PRVTableError("RDP optimum remained on the largest order")
        maximum *= 2


def analytic_gdp_epsilon(sigmas, delta):
    """Exact epsilon of the composed full-batch Gaussian mechanism (mu-GDP, mu = sqrt(sum 1/sigma^2))."""
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import log_ndtr
    mu = math.sqrt(math.fsum(1 / (s * s) for s in sigmas))

    def residual(epsilon):
        a = log_ndtr(-epsilon / mu + mu / 2)
        b = epsilon + log_ndtr(-epsilon / mu - mu / 2)
        return float(np.exp(a) * -np.expm1(b - a) - delta)

    upper = 1.0
    while residual(upper) > 0:
        upper *= 2
    return float(brentq(residual, 0, upper, xtol=1e-12))
