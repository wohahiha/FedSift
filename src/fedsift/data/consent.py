"""Consent draw: which record groups consent to the server's use of their records, per consent scenario
(paper Section 5.1).

The draw depends on the records alone (no fold, no seed), so it is rebuilt on every load. ``table_csv`` writes the
dataset's consent table as CSV text; its SHA-256 is checked against constants.CONSENT_TABLE_SHA256 before the
evaluation reads the table.

  key        u_g = first 8 bytes (big-endian) of SHA-256 of [CONSENT_NAMESPACE, D, g]; the split key s_g uses
             [CONSENT_SPLIT_NAMESPACE, D, g]. Neither depends on any fold.
  strata     a group is positive-containing when it holds at least one positive record.
  B0         random consent: round(20%) of the groups of each stratum with the smallest (u_g, g).
  B1+ / B1-  label-dependent consent: shares p+ and p- solving p+ pi + p- (1 - pi) = 0.2 and odds(p+)/odds(p-) = 2
             or 0.5; the positive stratum consents round(p+ n_1) groups, the negative stratum the rest of
             K = round(20%).
  B2         covariate-dependent consent: the K groups with the smallest logit(u_g) + ln 2 * z_g, z_g the
             standardized covariate, so the odds of consent halve per standard deviation of the covariate.
  split      within each stratum, the consented groups ordered by (s_g, g): the first ceil(k/2) go to V_ctrl, the
             rest to V_sel.
  B3         B0 with one client's consent removed; it needs the client assignment, so ``assemble`` applies it.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass

import numpy as np

from .common import key64, round_half_up_share
from ..constants import CONSENT_NAMESPACE, CONSENT_SPLIT_NAMESPACE

CONSENT_NS = CONSENT_NAMESPACE
SPLIT_NS = CONSENT_SPLIT_NAMESPACE
SHARE = (2, 10)
B1_ODDS = {"B1+": 2.0, "B1-": 0.5}
B2_LOG_OR_PER_SD = -math.log(2.0)
SCENARIOS = ("B0", "B1+", "B1-", "B2", "B3")
DRAWN = ("B0", "B1+", "B1-", "B2")
TABLE_COLUMN = {"B0": "b0", "B1+": "b1p", "B1-": "b1m", "B2": "b2"}
TABLE_HEADER = ("row_id", "group_id", "label", "group_stratum", "u_key_hex", "split_key_hex",
                "b0", "b1p", "b1m", "b2", "union_b0_b3")
STATUSES = ("ctrl", "sel", "private")


@dataclass
class ConsentDraw:
    """Consent status of every record group under B0, B1+, B1- and B2.

    groups    group id -> dict(n, pos, stratum, u, s, cov)
    members   scenario -> set of consented groups
    roles     scenario -> {group: 'ctrl' | 'sel'} for its consented groups
    union     groups consented in at least one of B0, B1+, B1-, B2 (B3 is a subset of B0)
    info      draw parameters (counts, B1 shares, B2 intercept)
    """

    dataset: str
    groups: dict
    members: dict
    roles: dict
    union: set
    info: dict

    def group_status(self, scenario, group):
        if scenario == "B3":
            raise ValueError("B3 needs the client assignment; use assemble.record_status")
        return self.roles[scenario].get(group, "private") if group in self.members[scenario] else "private"

    def record_status(self, records, scenario):
        """Status ('ctrl', 'sel' or 'private') of every record of ``records`` under a drawn scenario."""
        return np.array([self.group_status(scenario, g) for g in records.groups], dtype="<U7")


def build_groups(dataset, records):
    """Per record group: size, positives, covariate, stratum and the two keys u_g and s_g."""
    groups = {}
    for index, group in enumerate(records.groups):
        cov = records.covariate[index]
        entry = groups.get(group)
        if entry is None:
            groups[group] = dict(n=1, pos=int(records.y[index]), cov=cov)
        else:
            if entry["cov"] != cov:
                raise ValueError(f"{dataset}: the B2 covariate differs within group {group}")
            entry["n"] += 1
            entry["pos"] += int(records.y[index])
    for g, entry in groups.items():
        entry["stratum"] = 1 if entry["pos"] > 0 else 0
        entry["u"] = key64(CONSENT_NS, dataset, g)
        entry["s"] = key64(SPLIT_NS, dataset, g)
    return groups


def _split_ctrl_sel(groups, consented):
    """{group: 'ctrl' | 'sel'}: within each stratum the first half (rounded up) by (s_g, g) goes to V_ctrl."""
    role = {}
    for s in (0, 1):
        members = sorted((g for g in consented if groups[g]["stratum"] == s), key=lambda g: (groups[g]["s"], g))
        half = (len(members) + 1) // 2
        for i, g in enumerate(members):
            role[g] = "ctrl" if i < half else "sel"
    return role


def solve_b1(pi, odds_ratio):
    """(p_pos, p_neg) with p_pos pi + p_neg (1 - pi) = 0.2 and odds(p_pos)/odds(p_neg) = odds_ratio
    (bisection, 200 steps)."""
    lo, hi = 0.0, min(1.0, 0.2 / (1.0 - pi))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        p_pos = (0.2 - mid * (1.0 - pi)) / pi
        if p_pos >= 1.0:
            ratio = math.inf
        elif p_pos <= 0.0:
            ratio = 0.0
        else:
            ratio = (p_pos / (1 - p_pos)) / (mid / (1 - mid))
        if ratio > odds_ratio:
            lo = mid
        else:
            hi = mid
    p_neg = 0.5 * (lo + hi)
    return (0.2 - p_neg * (1.0 - pi)) / pi, p_neg


def draw(records):
    """The B0, B1+, B1- and B2 consent draws of one dataset."""
    dataset = records.dataset
    groups = build_groups(dataset, records)
    by_stratum = {s: sorted((g for g in groups if groups[g]["stratum"] == s), key=lambda g: (groups[g]["u"], g))
                  for s in (0, 1)}
    n_g = {s: len(v) for s, v in by_stratum.items()}
    total = n_g[0] + n_g[1]
    members, info = {}, {"groups_by_stratum": dict(n_g)}
    k0 = {s: round_half_up_share(n_g[s], *SHARE) for s in (0, 1)}
    members["B0"] = set(by_stratum[0][:k0[0]]) | set(by_stratum[1][:k0[1]])
    info["B0"] = {"k_groups": k0}
    pi = n_g[1] / total
    K = round_half_up_share(total, *SHARE)
    for name, odds in B1_ODDS.items():
        p_pos, p_neg = solve_b1(pi, odds)
        k_pos = math.floor(p_pos * n_g[1] + 0.5)
        members[name] = set(by_stratum[1][:k_pos]) | set(by_stratum[0][:K - k_pos])
        info[name] = {"p_pos_exact": p_pos, "p_neg_exact": p_neg, "k_pos": k_pos, "k_neg": K - k_pos}
    names = list(groups)
    cov = np.array([np.nan if groups[g]["cov"] is None else groups[g]["cov"] for g in names], dtype=np.float64)
    ok = ~np.isnan(cov)
    mean, sd = float(cov[ok].mean()), float(cov[ok].std())
    z = np.where(ok, (cov - mean) / sd, 0.0)
    u = (np.array([groups[g]["u"] for g in names], dtype=np.float64) + 0.5) / 2.0 ** 64
    score = np.log(u) - np.log1p(-u) - B2_LOG_OR_PER_SD * z
    order = sorted(range(len(names)), key=lambda i: (score[i], names[i]))
    members["B2"] = {names[i] for i in order[:K]}
    a = 0.5 * (score[order[K - 1]] + score[order[K]])
    info["B2"] = {"covariate_mean_over_groups": mean, "covariate_sd_over_groups": sd,
                  "missing_groups_set_to_z0": int((~ok).sum()), "k_groups": K, "intercept": float(a)}
    roles = {name: _split_ctrl_sel(groups, m) for name, m in members.items()}
    union = members["B0"] | members["B1+"] | members["B1-"] | members["B2"]
    return ConsentDraw(dataset, groups, members, roles, union, info)


def table_rows(records, consent):
    """One row per record in ascending row-id order: row id, group id, label, group stratum, the two keys (16 hex
    digits each), the status under B0, B1+, B1- and B2, and whether the group consents in any scenario."""
    out = []
    for index in np.argsort(records.row_ids, kind="stable"):
        g = records.groups[index]
        e = consent.groups[g]
        out.append([str(int(records.row_ids[index])), g, str(int(records.y[index])), str(e["stratum"]),
                    f"{e['u']:016x}", f"{e['s']:016x}"]
                   + [consent.group_status(s, g) for s in DRAWN] + [str(int(g in consent.union))])
    return out


def table_csv(records, consent, rows=None):
    """The consent table as UTF-8 CSV bytes (header TABLE_HEADER, one line per record, LF line ends)."""
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(TABLE_HEADER)
    writer.writerows(table_rows(records, consent) if rows is None else rows)
    return text.getvalue().encode("utf-8")
