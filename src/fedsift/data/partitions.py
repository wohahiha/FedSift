"""Partitions of the evaluation, generated from the evaluation seed root (paper Sections 5.1 and 5.2).

  Clinical, Survey  five class-stratified, group-intact outer folds; clients and inner folds by a keyed hash of the
                    group id (about one fifth of the records per client) in a namespace that carries the seed root.
  Pima, Debrecen    3 repetitions x 5 class-stratified, group-intact outer folds, 3 inner folds per outer
                    development part; clients by the label-skew split (client ranks receive 10% to 30% of the
                    positive records and the reverse shares of the negative records) with a study id that carries
                    the seed root.

Every partition keeps record groups whole. Strata are the consent strata: a group is positive-containing when it
holds a positive record. No function here reads a model output or a loss.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from ..constants import (ATTEMPT_TAG, CLIENT_CHOICE_TAG, CLIENT_NAMES, CLIENT_RANK_TAG, CLIENT_ROLE_NAMESPACE,
                         CLIENT_SPLIT_ROLE, CLIENT_SPLIT_SCOPE, CLIENT_SPLIT_STUDY_PREFIX, FOLD_ORDER_TAG, FOLD_PART_TAG,
                         GROUP_MANIFEST_DOMAIN, GROUP_ORDER_TAG, INNER_FOLD_DOMAIN, LABEL_SKEW_DOMAIN, OUTER_FOLD_DOMAIN,
                         OUTER_SPLIT_DOMAIN, OUTER_SPLIT_ROOT_FIELD, OUTER_SPLIT_SOURCE, ROLE_CLIENT, ROLE_INNER)
from .common import canonical_json, key64, sha256_json, sha256_text

CS_DATASETS = ("clinical", "survey")
PD_DATASETS = ("pima", "debrecen")
CLIENT_COUNT = 5
CLIENT_SCOPE = CLIENT_SPLIT_SCOPE
CLIENT_ROLE = CLIENT_SPLIT_ROLE
GROUP_MANIFEST_SCHEMA = GROUP_MANIFEST_DOMAIN
OUTER_SPLIT_SCHEMA = OUTER_SPLIT_DOMAIN
OUTER_FOLD_COUNT = 5
LR_REPEAT_COUNT = 3
INNER_FOLDS = 3


@dataclass
class Partition:
    """One outer partition: which records are test records, and each development record's client and
    inner fold (-1 for test records). ``b3_client`` is the client whose consent B3 removes."""

    dataset: str
    stage: str
    name: str
    rep: int | None
    fold: int
    test: np.ndarray
    client: np.ndarray
    inner: np.ndarray
    b3_client: int
    meta: dict = field(default_factory=dict)

    @property
    def development(self):
        return ~self.test


# ----------------------------------------------------------------------------- strata and groups

def group_strata(records):
    """Group id -> (record indices, n, positives, stratum) in first-appearance order."""
    out = {}
    for g, (idx, n, pos) in records.group_table().items():
        out[g] = (idx, n, pos, 1 if pos > 0 else 0)
    return out


def stratified_group_folds(groups, parts, seed_text):
    """Assign whole groups to ``parts`` parts, stratified by consent stratum.

    ``groups`` maps a group id to (n, positives, stratum). Within the positive-containing stratum the
    groups are taken in the order (-positives, -n, H(seed|order|g)) and each goes to the part with the
    fewest positive records, then the fewest records, then the smallest H(seed|part|g|p); within the
    negative-only stratum the order is (-n, H) and the part has the fewest records. H is SHA-256 hex.
    Returns group id -> part index."""
    assignment = {}
    for stratum in (1, 0):
        members = [g for g, v in groups.items() if v[2] == stratum]
        if stratum == 1:
            members.sort(key=lambda g: (-groups[g][1], -groups[g][0], sha256_text(f"{seed_text}{FOLD_ORDER_TAG}{g}")))
        else:
            members.sort(key=lambda g: (-groups[g][0], sha256_text(f"{seed_text}{FOLD_ORDER_TAG}{g}")))
        pos = [0] * parts
        rec = [0] * parts
        for g in members:
            n, p, _ = groups[g]
            if stratum == 1:
                choice = min(range(parts), key=lambda k: (pos[k], rec[k], sha256_text(f"{seed_text}{FOLD_PART_TAG}{g}|{k}")))
            else:
                choice = min(range(parts), key=lambda k: (rec[k], sha256_text(f"{seed_text}{FOLD_PART_TAG}{g}|{k}")))
            assignment[g] = choice
            pos[choice] += p
            rec[choice] += n
    return assignment


# ----------------------------------------------------------------------------- label-skew client split
# Five clients with fixed label shares: the clients, in a keyed rank order, receive 10, 15, 20, 25 and 30% of the
# positive records and 30, 25, 20, 15 and 10% of the negative records. 64 deterministic attempts assign whole groups
# greedily, and the accepted attempt with the smallest squared share error is kept.
# Fixed bytes: the schema, policy and seed-chain strings below enter the hashed client-partition record and its seed
# chain; changing them changes the recorded hashes.

LABEL_SKEW_SCHEMA = "fedsift_n1_registered_client_partition_v1"
LABEL_SKEW_SEED_SCHEMA = "fedsift_n1_client_partition_seed_chain_v1"
LABEL_SKEW_SEED_DOMAIN = LABEL_SKEW_DOMAIN
POSITIVE_SHARE_PERCENT = (10, 15, 20, 25, 30)
NEGATIVE_SHARE_PERCENT = tuple(reversed(POSITIVE_SHARE_PERCENT))
MIN_ROWS_PER_CLIENT = 24
MIN_POSITIVE_PER_CLIENT = 2
MIN_NEGATIVE_PER_CLIENT = 2
CANDIDATE_ATTEMPTS = 64
POLICY_NAME = "fixed_label_share_skew_tv030_group_safe_v1"


class ClientPartitionInfeasible(RuntimeError):
    """The development groups cannot meet the per-client minimums."""


def _policy():
    """The partition policy as recorded in the hashed client-partition record."""
    return {
        "name": POLICY_NAME,
        "family": "fixed_label_distribution_skew",
        "client_count": len(CLIENT_NAMES),
        "client_names": list(CLIENT_NAMES),
        "positive_share_percent_by_rank": list(POSITIVE_SHARE_PERCENT),
        "negative_share_percent_by_rank": list(NEGATIVE_SHARE_PERCENT),
        "target_label_distribution_total_variation": 0.3,
        "target_max_min_class_share_ratio": 3.0,
        "strength_selection": "pre_registered_result_blind_not_tuned",
        "group_atomicity": "group_id_indivisible",
        "candidate_attempts": CANDIDATE_ATTEMPTS,
        "selection_objective": "minimum_exact_equal_weight_positive_negative_share_squared_error",
        "selection_tie_break": "lexicographic_assignment_sha256",
        "minimum_rows_per_client": MIN_ROWS_PER_CLIENT,
        "minimum_positive_per_client": MIN_POSITIVE_PER_CLIENT,
        "minimum_negative_per_client": MIN_NEGATIVE_PER_CLIENT,
        "performance_fields_used": [],
        "limitations": [
            "controlled_label_skew_not_observed_hospital_heterogeneity",
            "does_not_independently_parameterize_covariate_or_quantity_shift",
            "does_not_model_client_availability_or_system_heterogeneity",
            "five_pseudo_clients_do_not_establish_multicenter_external_validity",
        ],
    }


def _require_sha(value, name):
    """The value, refused unless it is a lowercase SHA-256 hex digest."""
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _seed_chain(*, study_id, dataset, source_sha256, group_manifest_sha256, row_to_group_sha256,
                selected_group_membership_sha256, parent_split_sha256, outer_repeat, outer_fold, inner_fold,
                role, scope):
    """The seed chain dataset -> repetition -> outer fold -> inner fold -> role; role_seed_sha256 keys the client
    ranks and the attempts."""
    dataset_seed = sha256_json({"domain": f"{LABEL_SKEW_SEED_DOMAIN}/dataset", "study_id": study_id,
                                "dataset": dataset, "source_sha256": source_sha256,
                                "group_manifest_sha256": group_manifest_sha256,
                                "row_to_group_sha256": row_to_group_sha256})
    repetition_seed = sha256_json({"domain": f"{LABEL_SKEW_SEED_DOMAIN}/repetition",
                                   "dataset_seed_sha256": dataset_seed, "outer_repeat": outer_repeat})
    outer_seed = sha256_json({"domain": f"{LABEL_SKEW_SEED_DOMAIN}/outer", "repetition_seed_sha256": repetition_seed,
                              "outer_fold": outer_fold, "parent_split_sha256": parent_split_sha256})
    inner_seed = sha256_json({"domain": f"{LABEL_SKEW_SEED_DOMAIN}/inner", "outer_seed_sha256": outer_seed,
                              "inner_fold": inner_fold})
    role_seed = sha256_json({"domain": f"{LABEL_SKEW_SEED_DOMAIN}/role", "inner_seed_sha256": inner_seed,
                             "role": role, "scope": scope,
                             "selected_group_membership_sha256": selected_group_membership_sha256})
    chain = {"schema": LABEL_SKEW_SEED_SCHEMA, "domain": LABEL_SKEW_SEED_DOMAIN, "study_id": study_id,
             "dataset": dataset, "source_sha256": source_sha256, "group_manifest_sha256": group_manifest_sha256,
             "row_to_group_sha256": row_to_group_sha256,
             "selected_group_membership_sha256": selected_group_membership_sha256,
             "parent_split_sha256": parent_split_sha256, "outer_repeat": outer_repeat, "outer_fold": outer_fold,
             "inner_fold": inner_fold, "role": role, "scope": scope, "dataset_seed_sha256": dataset_seed,
             "repetition_seed_sha256": repetition_seed, "outer_seed_sha256": outer_seed,
             "inner_seed_sha256": inner_seed, "role_seed_sha256": role_seed}
    chain["seed_chain_sha256"] = sha256_json(chain)
    return chain


def _build_candidate(groups, attempt_seed, total_pos, total_neg, pshare, nshare):
    """One greedy assignment attempt: groups in the order (-size, -|positives - negatives|, keyed hash), each to
    the client whose squared share error grows least (ties by keyed hash). Adding a group to client c changes c's
    two squared terms of the objective, so the change is computed from those terms, in exact integers. Returns the
    assignment, the objective and the per-client minimums it violates."""
    counts = {c: [0, 0, 0] for c in CLIENT_NAMES}  # rows, positive, negative
    tn2, tp2 = total_neg * total_neg, total_pos * total_pos
    ordered = sorted(groups, key=lambda r: (-r[1], -abs(r[2] - r[3]),
                                            sha256_text(f"{attempt_seed}{GROUP_ORDER_TAG}{r[0]}")))
    assignment = {}
    for gid, n, gp, gn in ordered:
        choices = []
        for c in CLIENT_NAMES:
            rows, p, q = counts[c]
            tp_term = pshare[c] * total_pos
            tq_term = nshare[c] * total_neg
            dp = (100 * (p + gp) - tp_term) ** 2 - (100 * p - tp_term) ** 2
            dq = (100 * (q + gn) - tq_term) ** 2 - (100 * q - tq_term) ** 2
            tie = sha256_text(f"{attempt_seed}{CLIENT_CHOICE_TAG}{gid}|{c}")
            choices.append((dp * tn2 + dq * tp2, tie, c))
        chosen = min(choices)[2]
        assignment[gid] = chosen
        counts[chosen][0] += n
        counts[chosen][1] += gp
        counts[chosen][2] += gn
    pe = sum((100 * counts[c][1] - pshare[c] * total_pos) ** 2 for c in CLIENT_NAMES)
    ne = sum((100 * counts[c][2] - nshare[c] * total_neg) ** 2 for c in CLIENT_NAMES)
    objective = pe * tn2 + ne * tp2
    violations = []
    for c in CLIENT_NAMES:
        rows, p, q = counts[c]
        if rows < MIN_ROWS_PER_CLIENT:
            violations.append(f"{c}:rows<{MIN_ROWS_PER_CLIENT}")
        if p < MIN_POSITIVE_PER_CLIENT:
            violations.append(f"{c}:positive<{MIN_POSITIVE_PER_CLIENT}")
        if q < MIN_NEGATIVE_PER_CLIENT:
            violations.append(f"{c}:negative<{MIN_NEGATIVE_PER_CLIENT}")
    return assignment, objective, violations


def _client_entry(client, assignment, root, total_pos, total_neg, pshare, nshare):
    """One client's groups, counts, target and attained label shares."""
    ids = sorted(g for g, v in assignment.items() if v == client)
    rows = sum(root[g]["n"] for g in ids)
    pos = sum(root[g]["positive"] for g in ids)
    neg = sum(root[g]["negative"] for g in ids)
    return {"group_ids": ids, "group_count": len(ids), "row_count": rows, "positive": pos, "negative": neg,
            "prevalence": pos / rows, "membership_sha256": sha256_json(sorted(ids)),
            "target_positive_share": pshare[client] / 100.0, "target_negative_share": nshare[client] / 100.0,
            "actual_positive_share": pos / total_pos, "actual_negative_share": neg / total_neg,
            "positive_share_error": pos / total_pos - pshare[client] / 100.0,
            "negative_share_error": neg / total_neg - nshare[client] / 100.0}


def _aggregate_diagnostics(clients, total_rows, total_pos):
    """Label-shift diagnostics of the partition (prevalence spread, total variation, share errors)."""
    prev = [float(clients[c]["prevalence"]) for c in CLIENT_NAMES]
    ps = [float(clients[c]["actual_positive_share"]) for c in CLIENT_NAMES]
    ns = [float(clients[c]["actual_negative_share"]) for c in CLIENT_NAMES]
    tps = [float(clients[c]["target_positive_share"]) for c in CLIENT_NAMES]
    tns = [float(clients[c]["target_negative_share"]) for c in CLIENT_NAMES]
    mean = sum(prev) / len(prev)
    return {"diagnostic_only_not_used_for_model_or_protocol_selection": True,
            "global_prevalence": total_pos / total_rows,
            "client_prevalence_min": min(prev), "client_prevalence_max": max(prev),
            "client_prevalence_range": max(prev) - min(prev),
            "client_prevalence_population_std": math.sqrt(sum((v - mean) ** 2 for v in prev) / len(prev)),
            "target_label_distribution_total_variation": 0.5 * sum(abs(a - b) for a, b in zip(tps, tns)),
            "attained_label_distribution_total_variation": 0.5 * sum(abs(a - b) for a, b in zip(ps, ns)),
            "positive_share_l1_error": sum(abs(float(clients[c]["positive_share_error"])) for c in CLIENT_NAMES),
            "negative_share_l1_error": sum(abs(float(clients[c]["negative_share_error"])) for c in CLIENT_NAMES),
            "label_shift_diagnostic_fields": ["client_prevalence_range", "client_prevalence_population_std",
                                              "attained_label_distribution_total_variation",
                                              "positive_share_l1_error", "negative_share_l1_error"]}


def generate_client_partition(manifest, group_ids, *, study_id, scope, outer_repeat, outer_fold, inner_fold,
                              role, parent_split_sha256):
    """The five-client label-skew partition of the given development groups: the full record with its
    ``split_sha256``. ``manifest`` needs ``dataset``, ``source_sha256``, ``group_manifest_sha256``,
    ``row_to_group_sha256`` and ``groups`` (dicts with group_id, row_ids, n, positive, negative), as
    group_manifest builds it."""
    root = {g["group_id"]: g for g in manifest["groups"]}
    ordered_ids = sorted(group_ids)
    if not ordered_ids or len(ordered_ids) != len(set(ordered_ids)):
        raise ValueError("client input membership must be non-empty and unique")
    if not set(ordered_ids) <= set(root):
        raise ValueError("client input membership contains an unknown group")
    membership_sha256 = sha256_json(ordered_ids)
    groups = [(g, root[g]["n"], root[g]["positive"], root[g]["negative"]) for g in ordered_ids]
    total_rows = sum(r[1] for r in groups)
    total_pos = sum(r[2] for r in groups)
    total_neg = sum(r[3] for r in groups)
    problems = []
    if len(groups) < len(CLIENT_NAMES):
        problems.append("fewer groups than clients")
    if total_rows < len(CLIENT_NAMES) * MIN_ROWS_PER_CLIENT:
        problems.append("insufficient total rows for per-client minimum")
    if total_pos < len(CLIENT_NAMES) * MIN_POSITIVE_PER_CLIENT:
        problems.append("insufficient positive rows for per-client minimum")
    if total_neg < len(CLIENT_NAMES) * MIN_NEGATIVE_PER_CLIENT:
        problems.append("insufficient negative rows for per-client minimum")
    if problems:
        raise ClientPartitionInfeasible("; ".join(problems))
    source_sha256 = _require_sha(manifest.get("source_sha256"), "source hash")
    gm_sha = _require_sha(manifest.get("group_manifest_sha256"), "group-manifest hash")
    r2g_sha = _require_sha(manifest.get("row_to_group_sha256"), "row-to-group hash")
    chain = _seed_chain(study_id=study_id, dataset=manifest.get("dataset"), source_sha256=source_sha256,
                        group_manifest_sha256=gm_sha, row_to_group_sha256=r2g_sha,
                        selected_group_membership_sha256=membership_sha256,
                        parent_split_sha256=_require_sha(parent_split_sha256, "parent split hash"),
                        outer_repeat=outer_repeat, outer_fold=outer_fold, inner_fold=inner_fold, role=role,
                        scope=scope)
    rank = tuple(sorted(CLIENT_NAMES, key=lambda c: sha256_text(f"{chain['role_seed_sha256']}{CLIENT_RANK_TAG}{c}")))
    pshare = {c: POSITIVE_SHARE_PERCENT[i] for i, c in enumerate(rank)}
    nshare = {c: NEGATIVE_SHARE_PERCENT[i] for i, c in enumerate(rank)}
    denominator = 10000 * total_pos * total_pos * total_neg * total_neg
    audit, accepted = [], []
    for attempt in range(CANDIDATE_ATTEMPTS):
        attempt_seed = sha256_text(f"{chain['role_seed_sha256']}{ATTEMPT_TAG}{attempt}")
        assignment, objective, violations = _build_candidate(groups, attempt_seed, total_pos, total_neg,
                                                             pshare, nshare)
        assignment_sha = sha256_json(sorted((g, assignment[g]) for g in assignment))
        audit.append({"attempt": attempt, "attempt_seed_sha256": attempt_seed,
                      "status": "ACCEPTED" if not violations else "REJECTED_CONSTRAINT",
                      "assignment_sha256": assignment_sha, "objective_numerator": objective,
                      "objective_denominator": denominator, "constraint_violations": violations})
        if not violations:
            accepted.append((objective, assignment_sha, attempt, assignment))
    if not accepted:
        raise ClientPartitionInfeasible("none of the 64 deterministic attempts meets the per-client minimums")
    objective, assignment_sha, attempt, assignment = min(accepted, key=lambda v: (v[0], v[1]))
    clients = {c: _client_entry(c, assignment, root, total_pos, total_neg, pshare, nshare) for c in CLIENT_NAMES}
    payload = {
        "schema": LABEL_SKEW_SCHEMA, "result_blind_selection": True, "performance_fields_used": [],
        "label_stratified": True, "label_fields_used": ["positive", "negative", "prevalence"], "policy": _policy(),
        "input_binding": {"dataset": manifest.get("dataset"), "source_sha256": source_sha256,
                          "root_group_manifest_sha256": gm_sha, "root_row_to_group_sha256": r2g_sha,
                          "parent_split_sha256": parent_split_sha256,
                          "selected_group_membership_sha256": membership_sha256,
                          "selected_group_count": len(groups), "selected_row_count": total_rows,
                          "selected_positive": total_pos, "selected_negative": total_neg},
        "seed_chain": chain, "client_rank_order": list(rank), "target_positive_share_percent": pshare,
        "target_negative_share_percent": nshare, "candidate_attempts": CANDIDATE_ATTEMPTS,
        "accepted_candidates": len(accepted), "selected_attempt": attempt, "selected_objective_numerator": objective,
        "objective_denominator": denominator, "selected_assignment_sha256": assignment_sha,
        "assignment": dict(sorted(assignment.items())), "clients": clients,
        "aggregate_diagnostics": _aggregate_diagnostics(clients, total_rows, total_pos),
        "candidate_audit": audit, "candidate_audit_sha256": sha256_json(audit)}
    payload["split_sha256"] = sha256_json(payload)
    return payload


def positive_share_30_client(payload):
    """Index of the client with the 30% positive target share (rank 4 of the keyed order), the client whose
    consent scenario B3 removes on Pima and Debrecen."""
    return CLIENT_NAMES.index(payload["client_rank_order"][POSITIVE_SHARE_PERCENT.index(30)])


# ----------------------------------------------------------------------------- group manifest

def group_manifest(records, source_sha256):
    """Group manifest of one dataset for the label-skew seed chain. ``row_to_group_sha256`` is the SHA-256 of the
    lines '<row id>:<group id>' over the source row ids, in group order."""
    table = {}
    for index, g in enumerate(records.groups):
        table.setdefault(g, []).append(int(records.row_ids[index]))
    label = {int(r): int(v) for r, v in zip(records.row_ids, records.y)}
    groups = []
    for g in sorted(table):
        rows = tuple(sorted(table[g]))
        pos = sum(label[r] for r in rows)
        groups.append({"group_id": g, "row_ids": list(rows), "n": len(rows), "positive": pos,
                       "negative": len(rows) - pos})
    payload = "\n".join(f"{r}:{g['group_id']}" for g in groups for r in g["row_ids"]).encode("utf-8")
    manifest = {"schema": GROUP_MANIFEST_SCHEMA, "dataset": records.dataset, "source_sha256": source_sha256,
                "row_to_group_sha256": hashlib.sha256(payload).hexdigest(), "groups": groups}
    manifest["group_manifest_sha256"] = sha256_json(manifest)
    return manifest


def outer_split_sha256(dataset, source, rep, fold, test_row_ids, seed_root_sha256):
    """SHA-256 of the outer split record (dataset, source, repetition, fold, test row ids and seed root): the parent
    hash in the client partition's seed chain."""
    value = {"schema": OUTER_SPLIT_SCHEMA, "dataset": dataset, "source": source, "outer_repeat": rep,
             "outer_fold": fold, "outer_test_row_ids": sorted(int(r) for r in test_row_ids),
             OUTER_SPLIT_ROOT_FIELD: seed_root_sha256}
    return sha256_json(value)


def _pd_partition(records, manifest, stage, rep, fold, test_rows, study_id, parent_sha, inner_seed):
    """One Pima or Debrecen outer partition: label-skew clients and stratified inner folds of the development
    groups."""
    row_index = {int(r): i for i, r in enumerate(records.row_ids)}
    test = np.zeros(records.n, dtype=bool)
    test[[row_index[r] for r in test_rows]] = True
    strata = group_strata(records)
    development_groups = [g for g, (idx, n, pos, s) in strata.items() if not test[idx].any()]
    if any(test[idx].any() and not test[idx].all() for idx, *_ in strata.values()):
        raise ValueError("an outer test fold splits a record group")
    payload = generate_client_partition(manifest, development_groups, study_id=study_id, scope=CLIENT_SCOPE,
                                        outer_repeat=rep, outer_fold=fold, inner_fold=-1, role=CLIENT_ROLE,
                                        parent_split_sha256=parent_sha)
    folds = stratified_group_folds({g: (strata[g][1], strata[g][2], strata[g][3]) for g in development_groups},
                                   INNER_FOLDS, inner_seed)
    client = np.full(records.n, -1, dtype=np.int8)
    inner = np.full(records.n, -1, dtype=np.int8)
    for g in development_groups:
        idx = strata[g][0]
        client[idx] = CLIENT_NAMES.index(payload["assignment"][g])
        inner[idx] = folds[g]
    meta = {"client_partition_split_sha256": payload["split_sha256"],
            "client_rank_order": payload["client_rank_order"], "selected_attempt": payload["selected_attempt"],
            "accepted_candidates": payload["accepted_candidates"], "parent_split_sha256": parent_sha,
            "study_id": study_id, "inner_seed_text": inner_seed,
            "clients": {c: {k: payload["clients"][c][k] for k in ("row_count", "positive", "negative",
                                                                   "target_positive_share")}
                        for c in CLIENT_NAMES}}
    return Partition(records.dataset, stage, f"rep{rep}_fold{fold}", rep, fold, test, client, inner,
                     positive_share_30_client(payload), meta)


# ----------------------------------------------------------------------------- evaluation partitions

def check_seed_root_sha256(value):
    """The seed root, refused unless it is a lowercase SHA-256 hex digest."""
    return _require_sha(value, "seed-root hash")


def evaluation_partitions(records, seed_root_sha256):
    """The evaluation partitions of one dataset, seeded by the evaluation seed root alone. Nothing is written;
    the caller stores the result."""
    seed_root = check_seed_root_sha256(seed_root_sha256)
    strata = group_strata(records)
    info = {g: (v[1], v[2], v[3]) for g, v in strata.items()}
    out = []
    if records.dataset in CS_DATASETS:
        outer = stratified_group_folds(info, OUTER_FOLD_COUNT, f"{OUTER_FOLD_DOMAIN}|{seed_root}|{records.dataset}")
        for fold in range(OUTER_FOLD_COUNT):
            test = np.zeros(records.n, dtype=bool)
            client = np.full(records.n, -1, dtype=np.int8)
            inner = np.full(records.n, -1, dtype=np.int8)
            for g, (idx, *_rest) in strata.items():
                if outer[g] == fold:
                    test[idx] = True
                else:
                    client[idx] = key64(CLIENT_ROLE_NAMESPACE, ROLE_CLIENT, seed_root, records.dataset, fold, g) % CLIENT_COUNT
                    inner[idx] = key64(CLIENT_ROLE_NAMESPACE, ROLE_INNER, seed_root, records.dataset, fold, g) % INNER_FOLDS
            out.append(Partition(records.dataset, "evaluation", f"fold{fold}", None, fold, test, client, inner, 0,
                                 {"seed_root": seed_root, "outer_seed_text":
                                  f"{OUTER_FOLD_DOMAIN}|{seed_root}|{records.dataset}"}))
        return out
    if records.dataset not in PD_DATASETS:
        raise ValueError(f"unknown dataset {records.dataset}")
    source_sha = next(iter(records.inputs_sha256.values()))
    manifest = group_manifest(records, source_sha)
    study = f"{CLIENT_SPLIT_STUDY_PREFIX}|{seed_root}"
    for rep in range(LR_REPEAT_COUNT):
        outer = stratified_group_folds(info, OUTER_FOLD_COUNT, f"{OUTER_FOLD_DOMAIN}|{seed_root}|{records.dataset}|rep{rep}")
        for fold in range(OUTER_FOLD_COUNT):
            test_rows = sorted(int(records.row_ids[i]) for g, (idx, *_r) in strata.items() if outer[g] == fold
                               for i in idx)
            parent = outer_split_sha256(records.dataset, OUTER_SPLIT_SOURCE, rep, fold, test_rows, seed_root)
            part = _pd_partition(records, manifest, "evaluation", rep, fold, test_rows, study, parent,
                                 f"{INNER_FOLD_DOMAIN}|{seed_root}|{records.dataset}|rep{rep}|fold{fold}")
            part.meta["seed_root"] = seed_root
            out.append(part)
    return out


def partition_fingerprint(partition, records):
    """SHA-256 over the partition's per-record test flag, client and inner fold in source row order."""
    order = np.argsort(records.row_ids, kind="stable")
    return sha256_json({"dataset": partition.dataset, "stage": partition.stage, "name": partition.name,
                        "test": partition.test[order].astype(int).tolist(),
                        "client": partition.client[order].astype(int).tolist(),
                        "inner": partition.inner[order].astype(int).tolist(), "b3_client": partition.b3_client})


__all__ = ["Partition", "stratified_group_folds", "generate_client_partition", "group_manifest",
           "evaluation_partitions",
           "positive_share_30_client", "partition_fingerprint", "canonical_json"]
