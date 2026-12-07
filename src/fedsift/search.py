"""Hyperparameter search (paper Section 4.5 and Algorithm 5).

Two searches, one per model class:

  Clinical, Survey   four fixed candidate rows per arm, charged to the privacy budget: each candidate
                     is trained with constant search sigma and full steps for the dataset's search rounds and scored
                     without noise on the public reference set V_ref (CARD_CANDIDATES, card_overrides,
                     candidate_configs); the experiment plan runs one search fit per candidate
                     (execution._plan_in_budget)
  Pima, Debrecen     48 roster candidates per arm, outside the privacy budget, scored by the pooled out-of-fold log
                     loss over three inner folds (roster, roster_overrides, native_roster; run_inner_cv_search,
                     pooled_oof_metrics)

Both select with the order of Algorithm 5 (select_candidate); search_view() gives the configuration of a search fit.
No function here reads a record or a result: the candidate lists and rosters are fixed inputs of the design.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from . import config as C
from .package_files import resource


# ---------------------------------------------------------------------------
# Clinical and Survey: the four search candidates of each arm
# ---------------------------------------------------------------------------

# Values every candidate row shares.
CARD_PUBLIC_L2 = 0.01   # L2 strength lambda_pub of the public initialization on the network (paper Section 4.1)
CARD_ZETA = 1.0         # curvature parameter zeta of FedSift's curvature transformation (FedSift arms only)

# The four candidate rows of each neural-network dataset. 'structural' marks the rows that use FedSift's output-weight
# gradient scaling; a comparator runs the same row with that scaling off, which is the clipped alternative at the row's
# clip_norm (on Survey C = 1.0 with local learning rate 0.03 or 0.001, UniformSift's own Survey settings).
CARD_CANDIDATES = {
    "clinical": (
        dict(id="clinical_c1_zero_output_lr0p3_clip5", off_init="mlp_zero_output", local_learning_rate=0.3,
             clip_norm=5.0, structural=False),
        dict(id="clinical_c2_zero_output_lr1p0_clip5", off_init="mlp_zero_output", local_learning_rate=1.0,
             clip_norm=5.0, structural=False),
        dict(id="clinical_c3_paired_nonzero_lr0p3_clip5", off_init="mlp_paired_nonzero", local_learning_rate=0.3,
             clip_norm=5.0, structural=False),
        dict(id="clinical_c4_paired_nonzero_lr1p0_clip5", off_init="mlp_paired_nonzero", local_learning_rate=1.0,
             clip_norm=5.0, structural=False),
    ),
    "survey": (
        dict(id="survey_c1_lr0p03_structural_or_clip1", off_init="mlp_paired_nonzero", local_learning_rate=0.03,
             clip_norm=1.0, structural=True),
        dict(id="survey_c2_lr0p03_clip8", off_init="mlp_paired_nonzero", local_learning_rate=0.03,
             clip_norm=8.0, structural=False),
        dict(id="survey_c3_lr0p001_structural_or_clip1", off_init="mlp_paired_nonzero", local_learning_rate=0.001,
             clip_norm=1.0, structural=True),
        dict(id="survey_c4_lr0p001_clip8", off_init="mlp_paired_nonzero", local_learning_rate=0.001,
             clip_norm=8.0, structural=False),
    ),
}

class SearchError(ValueError):
    """A search plan, a roster or a candidate's scores that the search cannot use."""


def is_fedsift_arm(arm):
    return C.is_fedsift_arm(arm)


def card_candidates(dataset, arm):
    """The four candidate rows of one Clinical/Survey arm: a FedSift arm keeps the output-weight gradient scaling in
    the 'structural' rows ('scaled' True); every other arm runs them with record clipping.

    FedSift without output-weight gradient scaling (card_rows 'clip8_for_scaled_rows') replaces each structural row by
    the clip-8 row of the same start and local learning rate, id '<row id without its clip part>_clip8_for_structural',
    so it keeps four candidates."""
    if dataset not in CARD_CANDIDATES:
        raise SearchError("the four-candidate search is defined for Clinical and Survey")
    fedsift = is_fedsift_arm(arm)
    clip8_only = fedsift and C.FEDSIFT_ARMS[arm].get("card_rows") == "clip8_for_scaled_rows"
    rows = []
    for row in CARD_CANDIDATES[dataset]:
        out = dict(row)
        out["scaled"] = bool(row["structural"] and fedsift)
        out["replaced"] = bool(row["structural"] and not fedsift)
        if clip8_only and row["structural"]:
            out.update(id=row["id"].replace("_structural_or_clip1", "") + "_clip8_for_structural",
                       clip_norm=C.GRADIENT_SCALING_CLIP_NORM, structural=False, substitutes=row["id"], scaled=False,
                       replaced=True)
        rows.append(out)
    return rows


def card_overrides(dataset, arm, row):
    """Dotted configuration overrides of one candidate row for one arm. A native comparator keeps the row's start
    (config.NATIVE_MLP_OFF_INIT for Uniform Sift on Survey) and has no public_l2, because it starts without the public
    initialization."""
    out = {"record_clipping.local_learning_rate": float(row["local_learning_rate"]),
           "record_clipping.clip_norm": float(row["clip_norm"]), "public_initialization.off_init": row["off_init"],
           "public_initialization.public_l2": CARD_PUBLIC_L2, "output_weight_scaling.on": bool(row["scaled"])}
    if arm in C.NATIVE_ARMS:
        del out["public_initialization.public_l2"]
        out["public_initialization.off_init"] = C.NATIVE_MLP_OFF_INIT.get((dataset, arm), row["off_init"])
    if is_fedsift_arm(arm):
        out["curvature_transformation.zeta"] = CARD_ZETA
    return out


# ---------------------------------------------------------------------------
# Configurations of one arm and candidate
# ---------------------------------------------------------------------------

def arm_base_config(dataset, arm, *, epsilon=8.0, scenario="B0", overrides=None, validate_result=True):
    """The formal-stage configuration of one arm before its candidate is applied."""
    if arm not in C.ARMS:
        raise SearchError(f"unknown arm {arm}")
    over = {"accounting.epsilon": epsilon, "consent.scenario": scenario}
    config = C.arm_config(dataset, arm, validate_result=False)
    if arm == "fedavg":
        over.pop("accounting.epsilon")
    for path, value in {**over, **(overrides or {})}.items():
        C.set_value(config, path, copy.deepcopy(value))
    return C.validate(config) if validate_result else config


def candidate_configs(dataset, arm, *, epsilon=8.0, scenario="B0", stage="formal"):
    """The candidate configurations of one arm, in a fixed order: four candidate rows (Clinical/Survey) or 48 roster
    rows (Pima/Debrecen). stage 'search' returns the search-fit views (search_view). The arm's fixed values
    (config.arm_fixed_values) are applied after each row, so no row can overwrite a value the arm fixes. Rows are
    named '<arm>_<dataset>_rNN' on Pima and Debrecen."""
    base = arm_base_config(dataset, arm, epsilon=epsilon, scenario=scenario, validate_result=False)
    out = []
    if dataset in CARD_CANDIDATES:   # the four candidate rows of every Clinical/Survey arm
        rows = [(r["id"], card_overrides(dataset, arm, r)) for r in card_candidates(dataset, arm)]
    elif arm == "full-step-curvature":   # the full-step control's rows
        rows = [(f"{arm}_{dataset}_r{i:02d}", roster_overrides(dataset, "full-step-control", entry))
                for i, entry in enumerate(roster(dataset, "full-step-control"))]
    elif arm in C.NATIVE_ARMS:   # the comparator's own 48 roster rows
        rows = [(f"{arm}_{dataset}_r{i:02d}", over) for i, (_, over) in enumerate(native_roster(dataset, arm))]
    else:
        rows = [(f"{arm}_{dataset}_r{i:02d}", roster_overrides(dataset, arm, entry))
                for i, entry in enumerate(roster(dataset, arm))]
    fixed = C.arm_fixed_values(arm)
    if fixed:
        rows = [(ident, {**over, **fixed}) for ident, over in rows]
    for ident, over in rows:
        config = copy.deepcopy(base)
        for path, value in over.items():
            C.set_value(config, path, copy.deepcopy(value))
        C.validate(config)
        out.append(dict(id=ident, overrides=over, config=search_view(config) if stage == "search" else config))
    return out


def search_view(config):
    """The configuration of a search fit (Algorithm 5): constant sigma, full steps (alpha_t = 1) and the dataset's
    search rounds, built by config.for_stage for every arm."""
    return C.for_stage(config, "search")


# ---------------------------------------------------------------------------
# Selection of a candidate (Algorithm 5)
# ---------------------------------------------------------------------------

def selection_key(row):
    """The selection order of Algorithm 5: smallest validation score; ties by higher AP, higher AUROC, lower Brier,
    lower communication volume, then the lower candidate index. Missing tie fields count as equal."""
    def opt(name, sign):
        value = row.get(name)
        return 0.0 if value is None else sign * float(value)
    score = row["score"]
    if score is None or not math.isfinite(float(score)):
        return (1, math.inf, 0.0, 0.0, 0.0, 0.0, int(row["index"]))
    return (0, float(score), opt("ap", -1), opt("auroc", -1), opt("brier", 1), opt("communication", 1), int(row["index"]))


def select_candidate(rows):
    """Index of the selected candidate. A failed fit (score None or non-finite) is never selected
    while a finite one exists; if every fit failed the search fails."""
    if not rows:
        raise SearchError("no candidate was evaluated")
    best = min(rows, key=selection_key)
    if best["score"] is None or not math.isfinite(float(best["score"])):
        raise SearchError("every candidate fit failed")
    return int(best["index"])


# ---------------------------------------------------------------------------
# Pima and Debrecen: the inner cross-validation search
# ---------------------------------------------------------------------------

SCORE_FIELDS = ("score", "ap", "auroc", "brier", "communication")   # the inputs of selection_key (Algorithm 5)
PROBABILITY_CLIP_EPSILON = 1e-07    # probability clip of the search's log loss


class InnerSearchFailure(SearchError):
    """An inner cross-validation search without a selection: an inner fit failed or the pooled metrics of a
    candidate could not be formed. Carries the candidate and inner rows computed so far."""

    def __init__(self, message, rows=None, inner_rows=None):
        super().__init__(message)
        self.rows, self.inner_rows = rows, inner_rows


def _score_fields(row):
    return {k: (None if row.get(k) is None else float(row[k])) for k in SCORE_FIELDS}


def _finite_fields(row):
    """True when every score field the fit reported is finite; a non-finite field counts as a failed fit."""
    return all(v is None or math.isfinite(v) for v in _score_fields(row).values())


# --- threshold-free metrics of the pooled out-of-fold predictions ---

def _validated_rows(row_ids, labels, probabilities):
    """The checked pooled rows: exact non-negative integer row ids without repeats, binary labels, finite
    probabilities in [0, 1] (-0.0 stored as 0.0), and both classes present."""
    row_ids, labels, probabilities = list(row_ids), list(labels), list(probabilities)
    if not row_ids or not len(row_ids) == len(labels) == len(probabilities):
        raise SearchError("pooled inner-validation rows must be non-empty and of equal length")
    ids = []
    for value in row_ids:
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise SearchError("row ids must be exact non-negative integers")
        ids.append(int(value))
    if len(set(ids)) != len(ids):
        raise SearchError("inner folds overlap in row membership")
    ys = []
    for value in labels:
        if isinstance(value, bool) or int(value) != value or int(value) not in (0, 1):
            raise SearchError("labels must be exact binary values 0 and 1")
        ys.append(int(value))
    ps = []
    for value in probabilities:
        p = float(value)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise SearchError("probabilities must be finite and in [0, 1]")
        ps.append(0.0 if p == 0.0 else p)
    if set(ys) != {0, 1}:
        raise SearchError("both binary classes must be present")
    return ids, ys, ps


def _average_precision(labels, probabilities):
    """Uninterpolated average precision, with tied scores taken as one threshold group."""
    order = sorted(range(len(labels)), key=lambda index: probabilities[index], reverse=True)
    positives = sum(labels)
    true_positives = seen = 0
    previous_recall = result = 0.0
    position = 0
    while position < len(order):
        score = probabilities[order[position]]
        group_end, group_positives = position, 0
        while group_end < len(order) and probabilities[order[group_end]] == score:
            group_positives += labels[order[group_end]]
            group_end += 1
        true_positives += group_positives
        seen += group_end - position
        recall = true_positives / positives
        precision = true_positives / seen
        result += (recall - previous_recall) * precision
        previous_recall = recall
        position = group_end
    return float(result)


def _auroc(labels, probabilities):
    """AUROC by counting positive-negative pairs; a tie counts 1/2."""
    favourable = 0.0
    pos = [p for y, p in zip(labels, probabilities) if y == 1]
    neg = [p for y, p in zip(labels, probabilities) if y == 0]
    for a in pos:
        for b in neg:
            if a > b:
                favourable += 1.0
            elif a == b:
                favourable += 0.5
    return favourable / (len(pos) * len(neg))


def _brier(labels, probabilities):
    return math.fsum((p - y) ** 2 for y, p in zip(labels, probabilities)) / len(labels)


def _log_loss(labels, probabilities):
    terms = []
    for y, p in zip(labels, probabilities):
        clipped = min(max(p, PROBABILITY_CLIP_EPSILON), 1.0 - PROBABILITY_CLIP_EPSILON)
        terms.append(-math.log(clipped) if y == 1 else -math.log1p(-clipped))
    return math.fsum(terms) / len(terms)


def _mean_over_seeds(values):
    """Mean over the inner noise seeds S_in (math.fsum divided by their count); the mean must be finite."""
    result = math.fsum(values) / len(values)
    if not math.isfinite(result):
        raise SearchError("a pooled inner-validation metric is not finite")
    return result


def pooled_oof_metrics(rows):
    """The search objective J of one candidate (paper Section 4.5, Algorithm 5): its inner-validation predictions
    are concatenated over its inner folds, in inner-fold order, before any metric is computed; log loss (clip 1e-7),
    AP, AUROC and Brier are computed on the pooled out-of-fold predictions; communication is the sum of the inner
    folds' bytes; each value is then the mean over the inner noise seeds S_in. The evaluation fits one inner noise
    seed per block (the block's search seed), so |S_in| = 1 and the mean is fsum([x]) / 1 = x.

    rows: one candidate's inner rows in inner-fold order, each with 'validation' = (row_ids, labels,
    probabilities) and 'communication' (int bytes, or None for every fold). Returns SCORE_FIELDS
    (score = pooled log loss). Raises SearchError when the pooled rows fail the checks of _validated_rows."""
    if not rows:
        raise SearchError("a candidate needs its inner rows")
    ids, ys, ps = [], [], []
    comms = []
    for row in rows:
        validation = row.get("validation")
        if validation is None:
            raise SearchError("an inner row carries no inner-validation predictions")
        r, y, p = validation
        ids.extend(r)
        ys.extend(y)
        ps.extend(p)
        comms.append(row.get("communication"))
    ids, ys, ps = _validated_rows(ids, ys, ps)
    seed = dict(score=_log_loss(ys, ps), ap=_average_precision(ys, ps), auroc=_auroc(ys, ps), brier=_brier(ys, ps))
    if all(c is None for c in comms):
        communication = None
    elif any(c is None or isinstance(c, bool) or int(c) != c or int(c) < 0 for c in comms):
        raise SearchError("communication bytes must be exact non-negative integers on every inner fold or on none")
    else:
        communication = sum(int(c) for c in comms)
    out = {k: _mean_over_seeds([float(v)]) for k, v in seed.items()}
    out["communication"] = None if communication is None else _mean_over_seeds([float(communication)])
    return out


def run_inner_cv_search(candidate_count, inner_folds, run_inner, combine):
    """One Pima/Debrecen search of one arm, block and outer split: every candidate is fitted on each inner
    fold and scored on that fold's inner-validation records, outside the privacy budget.

    run_inner(index, inner) -> dict that runs and records one inner fit: 'failure' (None when the fit
    succeeded), the score fields the fit reported (optional; recorded per fit), 'validation' (row ids,
    labels and probabilities of the inner-validation records, kept in memory only) and 'communication'.
    How it records (full result file or scores only, runner.execute_inner_search) does not reach this
    function. combine(rows) -> SCORE_FIELDS turns one candidate's inner rows, in inner_folds order, into its
    search score; the experiment plan names it explicitly (pooled_oof_metrics).

    Selection runs only when every inner fit completed with finite reported score fields and every candidate's
    pooled metrics are finite. Every fit runs in any case; when a fit failed or a candidate has no pooled
    metrics, InnerSearchFailure is raised with the rows.
    Returns (selected index, candidate rows, inner rows); no row holds the predictions."""
    inner_folds = [int(i) for i in inner_folds]
    if candidate_count < 1 or not inner_folds or len(set(inner_folds)) != len(inner_folds):
        raise SearchError("an inner-CV search needs candidates and distinct inner folds")
    rows, inner_rows, failed, problems = [], [], 0, []
    for index in range(int(candidate_count)):
        per = []
        for inner in inner_folds:
            result = run_inner(index, inner)
            ok = result.get("failure") is None and _finite_fields(result)
            failed += not ok
            per.append(result)
            inner_rows.append(dict(index=index, inner=inner, failed=not ok, **_score_fields(result)))
        combined = dict.fromkeys(SCORE_FIELDS)
        if all(r.get("failure") is None and _finite_fields(r) for r in per):
            try:
                combined = _score_fields(combine(per))
                if any(v is not None and not math.isfinite(v) for v in combined.values()) or combined["score"] is None:
                    raise SearchError("a pooled inner-validation metric is not finite")
            except SearchError as error:
                problems.append(f"candidate {index}: {type(error).__name__}")
                combined = dict.fromkeys(SCORE_FIELDS)
        rows.append(dict(index=index, **combined))
    if failed or problems:
        raise InnerSearchFailure(f"no selection: {failed} failed inner fits, {len(problems)} candidates without "
                                 "pooled metrics", rows, inner_rows)
    return select_candidate(rows), rows, inner_rows


# ---------------------------------------------------------------------------
# Pima and Debrecen: 48-candidate rosters
# ---------------------------------------------------------------------------

ROSTER_COUNT = 48                        # candidates per arm (paper Section 5.2)


# UniformSift's published Pima search: 48 candidates, its step candidates and the clipping threshold C = 1
UNIFORMSIFT_PIMA_PROTOCOL = dict(candidate_count=ROSTER_COUNT, step_candidates=[0.0, 0.25, 0.5, 0.75, 1.0],
                                 clip_norm=1.0)


ROSTER_FILE = resource("schedules", "rosters_pima_debrecen.json")
ROSTER_SCHEMA = "fedsift-candidate-rosters"
_ROSTERS = {}


def load_rosters(path=None):
    """The candidate rosters (resources/schedules/rosters_pima_debrecen.json), checked against their own payload
    SHA-256."""
    path = Path(path or ROSTER_FILE)
    key = str(path)
    if key not in _ROSTERS:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != ROSTER_SCHEMA:
            raise SearchError("the roster file has another schema")
        if hashlib.sha256(C.canonical_json(record["rosters"]).encode("utf-8")).hexdigest() != record["rosters_sha256"]:
            raise SearchError("the roster payload differs from its SHA-256")
        _ROSTERS[key] = record
    return _ROSTERS[key]


# the key of each arm's rows in the roster file: every FedSift arm searches FedSift's rows, the full step with
# curvature the full-step control's rows
ROSTER_KEY = {**{arm: "fedsift" for arm in C.FEDSIFT_ARMS},
              "full-step-control": "full-step-control", "full-step-curvature": "full-step-control",
              "min-public-loss-control": "min-public-loss-control", "fedavg": "fedavg", "dp-fedavg": "dp-fedavg",
              "dp-fedadam": "dp-fedadam", "dp-fedyogi": "dp-fedyogi", "uniform-sift": "uniform-sift"}


def roster(dataset, arm, count=ROSTER_COUNT):
    """The 48 roster candidates of one Pima/Debrecen arm."""
    if count != ROSTER_COUNT:
        raise SearchError("the rosters hold 48 candidates per arm")
    rosters = load_rosters()["rosters"]
    key = ROSTER_KEY.get(arm)
    if dataset not in rosters or key not in rosters[dataset]:
        raise SearchError(f"no roster for {dataset}/{arm}")
    return copy.deepcopy(rosters[dataset][key])


_BACKEND_RULE = {"fedadam": "fedadam", "fedyogi": "fedyogi", "weighted_average": "fedavg"}


def roster_overrides(dataset, arm, entry):
    """Dotted configuration overrides of one roster entry for one arm."""
    p, local = entry["parameters"], entry["local"]
    backend = p["backend"]
    rule = _BACKEND_RULE[backend["name"]]
    out = {"record_clipping.local_learning_rate": float(p["local_optimizer"]["learning_rate"]),
           "server_moments.rule": rule, "server_moments.server_learning_rate": float(backend["server_learning_rate"]),
           "server_moments.server_learning_rate_source": "search", "server_moments.server_learning_rate_grid": None,
           "public_initialization.public_l2": float(local["public_l2"])}
    if rule != "fedavg":
        out.update({"server_moments.beta1": float(backend["beta1"]), "server_moments.beta2": float(backend["beta2"]),
                    "server_moments.tau": float(backend["tau"])})
    schedule = p.get("privacy_schedule")
    if schedule and schedule["kind"] == "two_phase_time":
        out.update({"noise_schedule.on": True,
                    "noise_schedule.saving_round_fraction": float(schedule["saving_round_fraction"]),
                    "noise_schedule.saving_sigma_factor": float(schedule["saving_sigma_factor"]),
                    "noise_schedule.spending_sigma_factor": float(schedule["spending_sigma_factor"])})
    else:
        out["noise_schedule.on"] = False
    # UniformSift's Pima control rule has its own fields; every other arm's rule is the loss-difference screen
    screen = "uniformsift_step_rule" if arm == "uniform-sift" else "loss_difference_screening"
    control = p.get("control_rule")
    if control:
        out.update({f"{screen}.step_candidates": [float(a) for a in control["step_candidates"]],
                    f"{screen}.query_every_rounds": int(control["query_every_rounds"])})
    sift = p.get("sift")
    if sift:
        if float(sift.get("fallback_step", 1.0)) != 1.0:
            raise SearchError("the rosters use the fallback step 1")
        out.update({f"{screen}.kappa": float(sift["minimum_control_improvement"]),
                    f"{screen}.z": float(sift["safety_margin_z"])})
    if arm == "uniform-sift":     # UniformSift's Pima protocol fixes C and has no weight decay
        out.update({"record_clipping.clip_norm": float(UNIFORMSIFT_PIMA_PROTOCOL["clip_norm"]),
                    "client_weight_decay.on": False, "client_weight_decay.lam": 0.0})
    else:
        lam = float(local["l2"])
        out.update({"record_clipping.clip_norm": float(local["clip_norm"]), "client_weight_decay.on": lam > 0,
                    "client_weight_decay.lam": lam})
    if is_fedsift_arm(arm):
        out["curvature_transformation.zeta"] = float(local["zeta"])
    return out


# ---------------------------------------------------------------------------
# Pima and Debrecen: comparator rosters
# ---------------------------------------------------------------------------

NATIVE_FIELDS = ("noise_schedule.", "public_initialization.")   # the overrides a native comparator drops
_NATIVE = {}


def native_overrides(dataset, arm, entry):
    """The overrides of one roster row for a comparator: roster_overrides without the noise-schedule and
    public-initialization fields, and the noise schedule off."""
    out = {k: v for k, v in roster_overrides(dataset, arm, entry).items() if not k.startswith(NATIVE_FIELDS)}
    out["noise_schedule.on"] = False
    return out


def native_roster(dataset, arm):
    """The 48 rows of a comparator, [(roster row, overrides)]: the comparator's roster rows in order, each row's
    native_overrides applied to the arm's base configuration; every row's effective configuration (config_sha256 of
    the formal-stage candidate) differs from every earlier row's, which is checked here.
    native_roster_rows_read gives how many roster rows that took (48)."""
    key = (dataset, arm)
    if key not in _NATIVE:
        if arm not in C.NATIVE_ARMS or dataset not in ("pima", "debrecen"):
            raise SearchError(f"no native roster for {dataset}/{arm}")
        rows = roster(dataset, arm)
        base = arm_base_config(dataset, arm, validate_result=False)
        kept, seen, read = [], set(), 0
        for entry in rows:
            read += 1
            over = native_overrides(dataset, arm, entry)
            config = copy.deepcopy(base)
            for path, value in over.items():
                C.set_value(config, path, copy.deepcopy(value))
            digest = C.config_sha256(C.validate(config))
            if digest not in seen:
                seen.add(digest)
                kept.append((int(entry["row"]), over))
            if len(kept) == ROSTER_COUNT:
                break
        if len(kept) < ROSTER_COUNT:
            raise SearchError(f"{arm} on {dataset}: {len(kept)} distinct rows in {read} roster rows")
        _NATIVE[key] = (kept, read)
    return copy.deepcopy(_NATIVE[key][0])


def native_roster_rows_read(dataset, arm):
    """How many roster rows native_roster read to keep 48 distinct effective configurations."""
    native_roster(dataset, arm)
    return _NATIVE[(dataset, arm)][1]
