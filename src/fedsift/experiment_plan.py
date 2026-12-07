"""Evaluation campaign definitions, the server-learning-rate grid rounds and the planning checks.

Every evaluation campaign is built at run time, as data, from checked inputs only: the seed root hash
(constants.EVALUATION_SEED_ROOT), the evaluation design file (seeds.design_checked against constants.DESIGN_SHA256),
the hashed grid-round reports of each Clinical/Survey epsilon (scripts/rate_edge_report.py) and the manifest SHA-256s of
the campaigns a later campaign reads (the main-comparison campaigns whose selected candidates the Pima/Debrecen consent
scenarios reuse, and the clean campaigns whose formal fits the attack units attack). No definition is stored in the
package: register_evaluation adds the definitions to execution.CAMPAIGNS in the running process, and check_evaluation
(called by execution.build_plan for every evaluation definition) refuses a definition that differs from what
evaluation_definitions builds from the inputs it was registered with. Every protocol value (items, arms, budgets,
blocks, draws, scenarios, attacked arms, grid limits, the block-count reduction) is read from protocol, never copied.

Campaigns (one per protocol.campaign_tags entry, plus the grid-round campaigns of each Clinical/Survey epsilon):
  b0, controls, reference, curvfull, ablations   the standard plan of execution.build_plan (MLP: calibration runs,
                                           search fits and formal fits; LR: per block the 48 x 3 inner search and the
                                           formal fit), with three noise draws per formal fit of Uniform Sift and
                                           minimum-public-loss selection on Clinical and Survey (task field 'draw')
  scenario, scenario_reference             Clinical/Survey: the standard plan in the scenario (a new search that starts
                                           from the epsilon's grid after its grid rounds, with its own calibration
                                           runs and no grid round of its own); Pima/Debrecen: one formal fit per arm,
                                           split and block that reuses the candidate selected by the main-comparison
                                           inner search of the same split and block ('xi_source')
  attack, attack_reference                 node kind 'attack_fit': ten malicious units per clean formal fit of the
                                           attacked arms (task field 'attack'), each with the clean fit's selected
                                           configuration, seeds and noise streams (Section 5.3), entry
                                           attack_evaluation:fit
  rate_grid_round                          '<b0 tag>-rate-round<k>': the calibration runs of FedSift and the four
                                           comparison methods on the round's server-rate grid, without privacy cost.
                                           Round k+1 exists only when round k's hashed report widens an edge within
                                           the limits, and at most protocol.RATE_GRID_MAX_ROUNDS_AFTER_FIRST rounds
                                           follow the first. The campaigns of an epsilon (b0, controls, ablations,
                                           scenarios, attack) are defined only after its last grid report, so no
                                           search or formal node of that epsilon exists before the grid is final.

One fit per seed-view identity: all evaluation campaigns share the seed root, so two campaigns holding the same arm at
the same epsilon and scenario (clean, or attacked) would compute and spend privacy on the same fits twice. The
definitions are refused when two of them share such a (dataset, arm, epsilon, scenario, attacked) class (exact, since
the seed view of a node is fixed by those fields with fold, block, repetition, candidate, inner fold and draw);
refuse_duplicate_fits applies the node-level form to any set of plans. Calibration runs are left out: they spend no
privacy budget, and the last grid round's calibration runs and the main-comparison campaign's own calibration runs use
the same seed view by design.
"""

from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path

from . import execution as CA
from . import config as C
from . import runner as RU
from . import protocol as P
from .constants import SEED_ROOT_PREFIX

DEFINITION_SCHEMA = "fedsift-evaluation-definition"
RATE_GRID_REPORT_SCHEMA = "fedsift-rate-grid-report"
RATE_GRID_ROUND_KIND = "rate_grid_round"
ATTACK_KINDS = ("attack", "attack_reference")
XI_KINDS = ("scenario", "scenario_reference")
ATTACK_ENTRY = "fedsift.attack_evaluation:fit"          # the runner entry of an attack_fit node
FIT_KINDS = ("search_fit", "inner_search", "formal", "attack_fit")   # nodes that train on private records
TEST_HOOK_VARIABLES = ("FEDSIFT_ENTRIES_TEST_SOURCE", "FEDSIFT_ENTRIES_TEST_RECORDS")   # the fit entries' test hooks
_HEX64 = re.compile(r"[0-9a-f]{64}")
CampaignError = CA.CampaignError


def _seeds():
    """The seeds module (root_tag, seed_rows, refuse_test_hooks), imported when used."""
    from . import seeds as evaluation_seeds
    return evaluation_seeds


def sha256_json(value):
    """SHA-256 of the canonical JSON of a value (config.canonical_json)."""
    return hashlib.sha256(C.canonical_json(value).encode("utf-8")).hexdigest()


def _eps(epsilon):
    return None if epsilon is None else float(epsilon)


def rate_grid_key(dataset, epsilon):
    """The key of one Clinical/Survey epsilon in the rate_grid_reports input: '<dataset>|eps<e>'."""
    return f"{dataset}|eps{float(epsilon):g}"


def rate_grid_round_tag(root, dataset, epsilon, round_number):
    """The run tag of grid round k of one Clinical/Survey epsilon: '<b0 tag>-rate-round<k>'."""
    return P.campaign_tag(root, dataset, "b0", epsilon) + f"-rate-round{int(round_number)}"


def _root(seed_root):
    if not isinstance(seed_root, str) or not _HEX64.fullmatch(seed_root):
        raise CampaignError("the seed root hash is 64 lowercase hex characters (partitions.check_seed_root_sha256)")
    root = _seeds().root_tag(seed_root)
    if root != SEED_ROOT_PREFIX + seed_root:   # the fixed seed prefix: its bytes enter every seed string
        raise CampaignError("seeds.root_tag differs from the seed root prefix + hash")
    return root


# ---------------------------------------------------------------------------
# Server-learning-rate grid rounds (Clinical, Survey)
# ---------------------------------------------------------------------------

def _expected_family(arm):
    return "fedavg" if arm == P.NATIVE_DP_FEDAVG else "fedadam"


def rate_grid_report_sha256(report):
    """The SHA-256 of a grid-round report: of its canonical JSON, which is the report file's exact bytes
    (scripts/rate_edge_report.py writes config.canonical_json of the report and nothing else)."""
    return sha256_json(report)


def _check_report(report, dataset, epsilon, number, steps, seed_root=None):
    if not isinstance(report, dict) or report.get("schema") != RATE_GRID_REPORT_SCHEMA:
        raise CampaignError(f"grid report {number} of {rate_grid_key(dataset, epsilon)} is no {RATE_GRID_REPORT_SCHEMA} report")
    if report.get("dataset") != dataset or float(report.get("epsilon", -1)) != float(epsilon) \
            or report.get("round") != number:
        raise CampaignError(f"grid report {number} of {rate_grid_key(dataset, epsilon)} names dataset {report.get('dataset')}, "
                            f"epsilon {report.get('epsilon')}, round {report.get('round')}")
    if seed_root is not None and report.get("seed_root") != seed_root:
        raise CampaignError(f"grid report {number} of {rate_grid_key(dataset, epsilon)} belongs to another seed root")
    if seed_root is not None and report.get("run_tag") != rate_grid_round_tag(_root(seed_root), dataset, epsilon, number):
        raise CampaignError(f"grid report {number} of {rate_grid_key(dataset, epsilon)} reads campaign {report.get('run_tag')}")
    recorded = {f: tuple(int(k) for k in v) for f, v in (report.get("server_rate_steps") or {}).items()}
    if recorded != steps:
        raise CampaignError(f"grid report {number} of {rate_grid_key(dataset, epsilon)} has steps {recorded}, the rounds before "
                            f"it give {steps}")
    reads = report.get("reads") or {}
    for arm in P.RATE_GRID_VOTING_ARMS:
        entry = reads.get(arm)
        if entry is None:
            raise CampaignError(f"grid report {number} of {rate_grid_key(dataset, epsilon)} holds no calibration runs of voting arm {arm}")
        family = entry.get("family")
        if family != _expected_family(arm):
            raise CampaignError(f"grid report {number}: {arm} is in family {family}")
        grid = [float(g) for g in entry.get("grid", [])]
        if grid != CA.mlp_family_grid(dataset, family, steps[family]):
            raise CampaignError(f"grid report {number}: the grid of {arm} differs from the round's steps")


def rate_grid_state(dataset, epsilon, reports, seed_root=None):
    """The grid rounds of one Clinical/Survey epsilon after its hashed reports (in round order).

    Round 1 calibrates on the starting grids (protocol.RATE_GRID_START_STEPS). After round k an edge (family, side) is
    widened by one factor-2 step when at least one voting arm of the family chose a rate on it (FedSift and the four
    comparison methods vote; any other arm in a report is ignored), the edge has extensions left
    (protocol.rate_grid_extensions_left: two per edge counted from RATE_GRID_BASE_STEPS, the FedAdam-family Survey top
    capped at RATE_GRID_TOP_CAP, DP-FedAvg's Survey top uncapped) and round k is not the last allowed round
    (1 + RATE_GRID_MAX_ROUNDS_AFTER_FIRST). A round that widens no edge is the epsilon's last round.
    A voting arm's edge read that is incomplete (fires None: a calibration run failed or lacks a score, and a failed
    calibration run is never rerun) makes that edge's decision 'incomplete' and stops the epsilon's rounds: no further
    round and no final grid. The epsilon then stays open ('incomplete' gives the round) and only its own campaigns wait
    (evaluation_pending names the reason); the rule chooses no grid in this case.
    A report after an incomplete round is refused.
    Returns dict(steps (of the next round, or the final grid), final, incomplete (None, or the round number whose read
    is incomplete), next_round (None when final or incomplete), history, reports_sha256)."""
    if dataset not in P.MLP_DATASETS:
        raise CampaignError(f"grid rounds run on Clinical and Survey only, not on {dataset}")
    eps = float(epsilon)
    if eps not in P.BUDGETS:
        raise CampaignError(f"epsilon {epsilon} is no evaluation budget")
    steps = {f: tuple(int(k) for k in P.RATE_GRID_START_STEPS[dataset][f]) for f in P.RATE_FAMILIES}
    left = {f: dict(P.rate_grid_extensions_left(dataset, f)) for f in P.RATE_FAMILIES}
    last_round = 1 + P.RATE_GRID_MAX_ROUNDS_AFTER_FIRST
    history, final, incomplete = [], False, None
    for number, report in enumerate(reports, 1):
        if final:
            raise CampaignError(f"{rate_grid_key(dataset, epsilon)}: grid round {number} follows the last round")
        if incomplete is not None:
            raise CampaignError(f"{rate_grid_key(dataset, epsilon)}: grid round {number} follows round {incomplete}, whose read "
                                "is incomplete")
        if number > last_round:
            raise CampaignError(f"{rate_grid_key(dataset, epsilon)}: at most {P.RATE_GRID_MAX_ROUNDS_AFTER_FIRST} grid rounds follow "
                                "the first")
        _check_report(report, dataset, eps, number, steps, seed_root)
        decisions, extend = {}, {}
        for family in P.RATE_FAMILIES:
            voters = [a for a in P.RATE_GRID_VOTING_ARMS if _expected_family(a) == family]
            decisions[family] = {}
            for side, edge in (("low", "down"), ("high", "up")):
                fires = [report["reads"][a]["edges"][side]["fires"] for a in voters]
                fired = [a for a, x in zip(voters, fires) if x]
                if any(x is None for x in fires):
                    decision = "incomplete"
                    incomplete = number
                elif not fired:
                    decision = "no extension"
                elif left[family][edge] <= 0:
                    decision = "extension due but capped"
                elif number >= last_round:
                    decision = "extension due but no round left"
                else:
                    decision = "extend by one factor-2 step"
                    extend[(family, edge)] = True
                decisions[family][side] = dict(arms_firing=fired, decision=decision)
        if incomplete is not None:   # no edge of an incomplete round is extended
            for sides in decisions.values():
                for d in sides.values():
                    if d["decision"] == "extend by one factor-2 step":
                        d["decision"] = "extension due but the round's read is incomplete"
        history.append(dict(round=number, steps={f: list(s) for f, s in steps.items()}, decisions=decisions,
                            report_sha256=rate_grid_report_sha256(report)))
        if incomplete is not None:   # the pass stops at this round's steps; no edge is extended
            continue
        if not extend:
            final = True
            continue
        for (family, edge) in extend:
            down, up = steps[family]
            steps[family] = (down + 1, up) if edge == "down" else (down, up + 1)
            left[family][edge] -= 1
    return dict(dataset=dataset, epsilon=eps, steps=steps, final=final, incomplete=incomplete,
                next_round=None if final or incomplete is not None else len(reports) + 1, history=history,
                reports_sha256=[rate_grid_report_sha256(r) for r in reports])


def rate_grid_steps(dataset, epsilon, reports, private_started=False, seed_root=None):
    """{family: (down, up)} of the next grid round of one Clinical/Survey epsilon. Refused when a private node of that
    epsilon has started (the grid is fixed before any private fit uses it) and when the epsilon's grid is final (no
    further round: the last report widened no edge, or the round limit is reached)."""
    if private_started:
        raise CampaignError(f"{rate_grid_key(dataset, epsilon)}: a private node of this epsilon has started; no grid round follows")
    state = rate_grid_state(dataset, epsilon, reports, seed_root)
    if state["final"]:
        raise CampaignError(f"{rate_grid_key(dataset, epsilon)}: the grid is final after round {len(reports)}; no further "
                            "round")
    if state["incomplete"] is not None:
        raise CampaignError(incomplete_reason(dataset, epsilon, state["incomplete"]))
    return state["steps"]


def incomplete_reason(dataset, epsilon, number):
    """The pending reason of an epsilon whose grid round `number` has an incomplete read."""
    return (f"the grid read of round {number} of {rate_grid_key(dataset, epsilon)} is incomplete (a voting arm's calibration "
            "run failed or lacks a score; a failed calibration run is never rerun); the grid rule chooses no grid in "
            "this case, so the campaigns of this epsilon wait")


def rate_grid_final(dataset, epsilon, reports, seed_root=None):
    """The final grid steps of one Clinical/Survey epsilon, or None while its grid rounds are open."""
    state = rate_grid_state(dataset, epsilon, reports, seed_root)
    return state["steps"] if state["final"] else None


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------

_BUILT = {}        # (run tag, sha256_json(spec)) -> inputs key, filled by evaluation_definitions
_INPUT_SETS = {}   # inputs key -> the inputs (seed_root, design_file, rate_grid_reports, reduction, b0_cap, sources)
_REGISTERED = {}   # run tag -> inputs key of its registration


def _inputs_key(seed_root, design_file, rate_grid_reports, reduction, b0_cap, sources):
    return sha256_json(dict(seed_root=seed_root, design_file=sha256_json(design_file), reports={k: [rate_grid_report_sha256(r) for r in v]
                                                                          for k, v in sorted((rate_grid_reports or {}).items())},
                            reduction=reduction, b0_cap=b0_cap, sources=dict(sorted((sources or {}).items()))))


def _base(root, seed_root, design_file, kind, dataset, epsilon, scenario, arms, blocks, text):
    lr = dataset in P.LR_DATASETS
    spec = dict(task=text, evaluation=True, schema=DEFINITION_SCHEMA, seed_root=seed_root, seed_tag=root, kind=kind,
                datasets=(dataset,), arms=tuple(arms), folds=tuple(P.OUTER_FOLDS), rep=None, blocks=int(blocks),
                epsilon=_eps(epsilon), scenario=scenario, noise_stream="independent", design_sha256=sha256_json(design_file))
    if lr:
        spec.update(reps=tuple(P.LR_REPS), inner_combine=CA.INNER_COMBINE)
    draws = {a: P.draws(dataset, a) for a in arms if P.draws(dataset, a) > 1}
    if draws:
        spec["draws"] = draws
    return spec


def _build(seed_root, design_file, rate_grid_reports, reduction=None, b0_cap=None, sources=None):
    """(definitions {tag: spec}, pending {tag: reason}) of every evaluation campaign the inputs define."""
    root = _root(seed_root)
    if design_file is None or design_file.get("schema") != P.DESIGN_SCHEMA:
        raise CampaignError(f"the design input is no {P.DESIGN_SCHEMA} file")
    reports = {k: list(v) for k, v in (rate_grid_reports or {}).items()}
    known = {rate_grid_key(d, e) for d in P.MLP_DATASETS for e in P.BUDGETS}
    if set(reports) - known:
        raise CampaignError(f"grid reports for {sorted(set(reports) - known)}, which is no Clinical/Survey epsilon")
    sources = dict(sources or {})
    defs, pending = {}, {}

    def text(kind, dataset, epsilon=None, scenario=None, extra=""):
        where = dataset + ("" if epsilon is None else f", epsilon {float(epsilon):g}") + \
            ("" if scenario in (None, "B0") else f", scenario {scenario}")
        return f"evaluation campaign {kind} ({where})" + extra

    def add(tag, spec):
        if any(a not in C.ARMS for a in spec["arms"]):
            raise CampaignError(f"{tag}: a definition holds an unknown arm")
        defs[tag] = spec

    for dataset in P.DATASETS:
        mlp = dataset in P.MLP_DATASETS
        final = {}
        for eps in P.BUDGETS:
            if not mlp:
                final[eps] = None
                continue
            tag_reports = reports.get(rate_grid_key(dataset, eps), [])
            # every round's campaign stays defined, each from the reports before it, so its manifest can be rebuilt
            for number in range(1, len(tag_reports) + 2):
                state = rate_grid_state(dataset, eps, tag_reports[:number - 1], seed_root)
                if state["final"] or state["incomplete"] is not None:
                    break
                tag = rate_grid_round_tag(root, dataset, eps, number)
                spec = _base(root, seed_root, design_file, RATE_GRID_ROUND_KIND, dataset, eps, "B0", P.RATE_GRID_VOTING_ARMS, 1,
                             text("learning-rate grid round", dataset, eps, extra=f"; round {number}, no privacy cost"))
                spec.pop("draws", None)   # calibration runs only: draws exist on formal nodes only
                spec.update(rate_grid_round=number, calibrations_only=True,
                            server_rate_steps={f: tuple(s) for f, s in state["steps"].items()},
                            rate_grid_reports_sha256=list(state["reports_sha256"]))
                add(tag, spec)
            state = rate_grid_state(dataset, eps, tag_reports, seed_root)
            final[eps] = state if state["final"] else \
                incomplete_reason(dataset, eps, state["incomplete"]) if state["incomplete"] is not None else False
        for item in P.CAMPAIGN_KINDS:
            spec_item = P.ITEMS[item]
            if dataset not in spec_item["datasets"]:
                continue
            blocks = P.item_blocks(item, dataset, design_file, reduction, b0_cap)
            for eps in spec_item["budgets"]:
                for scenario in (P.SCENARIOS if spec_item["scenarios"] else (None,)):
                    tag = P.campaign_tag(root, dataset, item, eps, scenario)
                    arms = P.item_arms(item, dataset, eps)
                    spec = _base(root, seed_root, design_file, item, dataset, eps, scenario or "B0", arms, blocks,
                                 text(item, dataset, eps, scenario))
                    for key, value in (("reduction", reduction), ("b0_cap", b0_cap)):
                        if value is not None:
                            spec[key] = value
                    if mlp and eps is not None:   # the epsilon's server-rate grid after its grid rounds
                        state = final[float(eps)]
                        if isinstance(state, str):   # an incomplete grid read: the campaigns of this epsilon alone wait
                            pending[tag] = state
                            continue
                        if not state:
                            pending[tag] = f"the grid rounds of {rate_grid_key(dataset, eps)} are open"
                            continue
                        spec.update(server_rate_steps={f: tuple(s) for f, s in state["steps"].items()},
                                    rate_grid_reports_sha256=list(state["reports_sha256"]))
                    if item in ATTACK_KINDS:
                        targets, missing = {}, []
                        for arm in arms:
                            source_kind = "reference" if arm == P.FEDAVG else "controls" if arm in P.CONTROL_ARMS \
                                else "b0"
                            source = P.campaign_tag(root, dataset, source_kind, eps)
                            if source not in sources:
                                missing.append(source)
                            targets[arm] = dict(run_tag=source, manifest_sha256=sources.get(source))
                        if missing:
                            pending[tag] = f"the manifests of {sorted(set(missing))} are not yet given"
                            continue
                        source_blocks = {P.item_blocks("reference" if a == P.FEDAVG else "controls"
                                                       if a in P.CONTROL_ARMS else "b0", dataset, design_file, reduction, b0_cap)
                                         for a in arms}
                        if blocks > min(source_blocks):
                            raise CampaignError(f"{tag}: {blocks} attack blocks exceed the clean campaigns' blocks")
                        spec.update(attack_targets=targets, attack_units=tuple(P.attack_units()))
                    if item in XI_KINDS and not P.SCENARIO_RESEARCH[dataset]:   # Pima/Debrecen reuse the selected candidate
                        source = P.campaign_tag(root, dataset, "reference" if item == "scenario_reference" else "b0",
                                                eps)
                        source_blocks = P.item_blocks("reference" if item == "scenario_reference" else "b0", dataset,
                                                      design_file, reduction, b0_cap)
                        if blocks > source_blocks:
                            # scenario block b reuses the candidate selected in block b of the source campaign, so
                            # scenario blocks beyond the source's block count would have no selected candidate;
                            # protocol.item_blocks caps these items at the source's blocks, and this check confirms it
                            pending[tag] = (f"scenario blocks {blocks} exceed the source blocks {source_blocks}: the "
                                            "scenario blocks beyond them have no selected candidate")
                            continue
                        if source not in sources:
                            pending[tag] = f"the manifest of {source} is not yet given"
                            continue
                        spec["xi_source"] = dict(run_tag=source, manifest_sha256=sources[source])
                    add(tag, spec)
    refuse_shared_fits(defs)
    return defs, pending


def evaluation_definitions(seed_root, design_file, rate_grid_reports, reduction=None, b0_cap=None, sources=None):
    """Every evaluation campaign definition the hashed inputs define, as data ({run tag: definition}).

    seed_root   the seed-root hash (constants.EVALUATION_SEED_ROOT)
    design_file the parsed evaluation design file (from seeds.design_checked)
    rate_grid_reports  {'<dataset>|eps<e>': [report, ...]} the hashed grid-round reports of each Clinical/Survey epsilon,
                in round order (scripts/rate_edge_report.py)
    reduction   None or one of protocol.REDUCTION_FACTORS (the block-count reduction of the compute limit)
    b0_cap      None or a protocol.DESIGN_BLOCK_GRID value capping the main comparison's blocks
    sources     {run tag: SHA-256 of its CAMPAIGN_MANIFEST.json}: the planned campaigns that the Pima/Debrecen scenario
                campaigns (b0 and reference) and the attack campaigns (b0, controls, reference) read. A campaign whose
                source is not given yet, or whose epsilon's grid rounds are open, is left out (evaluation_pending names
                it)."""
    defs, _ = _build(seed_root, design_file, rate_grid_reports, reduction, b0_cap, sources)
    key = _inputs_key(seed_root, design_file, rate_grid_reports, reduction, b0_cap, sources)
    _INPUT_SETS[key] = (seed_root, copy.deepcopy(design_file), copy.deepcopy(rate_grid_reports), reduction, b0_cap, dict(sources or {}))
    for tag, spec in defs.items():
        _BUILT[(tag, sha256_json(spec))] = key
    return defs


def evaluation_pending(seed_root, design_file, rate_grid_reports, reduction=None, b0_cap=None, sources=None):
    """{run tag: reason} of the evaluation campaigns the inputs do not define yet."""
    return _build(seed_root, design_file, rate_grid_reports, reduction, b0_cap, sources)[1]


def register_evaluation(definitions):
    """Add definitions built by evaluation_definitions to execution.CAMPAIGNS in this process. A tag defined already
    keeps its definition (execution.register_campaign refuses another)."""
    for tag, spec in definitions.items():
        key = _BUILT.get((tag, sha256_json(spec)))
        if key is None or not spec.get("evaluation"):
            raise CampaignError(f"{tag}: the definition was not built by evaluation_definitions for this tag")
        CA.register_campaign(tag, spec)
        _REGISTERED.setdefault(tag, key)
    return list(definitions)


def check_evaluation(run_tag, spec):
    """An evaluation definition must equal what evaluation_definitions builds from the hashed inputs it was registered
    with; it holds no unknown arm; no two registered definitions of its seed root share a fit class."""
    key = _REGISTERED.get(run_tag)
    if key is None:
        raise CampaignError(f"{run_tag}: no evaluation registration in this process (experiment_plan.register_evaluation)")
    rebuilt = _build(*_INPUT_SETS[key])[0].get(run_tag)
    if rebuilt is None or spec != rebuilt:
        raise CampaignError(f"{run_tag}: the evaluation definition differs from the one its hashed inputs build")
    if any(a not in C.ARMS for a in spec["arms"]):
        raise CampaignError(f"{run_tag}: a definition holds an unknown arm")
    refuse_shared_fits({t: s for t, s in CA.CAMPAIGNS.items() if s.get("evaluation") and s.get("seed_root") == spec["seed_root"]})


def ensure_registered(run_tag):
    """An evaluation manifest's plan is rebuilt only after register_evaluation in this process."""
    if run_tag not in _REGISTERED or run_tag not in CA.CAMPAIGNS:
        raise CampaignError(f"{run_tag}: register the evaluation definitions from their hashed inputs before checking the manifest")


def fit_classes(spec):
    """The (dataset, arm, epsilon, scenario, attacked) classes whose fits a definition plans; none for a grid round."""
    if spec["kind"] == RATE_GRID_ROUND_KIND:
        return set()
    attacked = spec["kind"] in ATTACK_KINDS
    return {(d, a, spec["epsilon"], spec["scenario"], attacked) for d in spec["datasets"] for a in spec["arms"]}


def refuse_shared_fits(definitions):
    """One fit per seed-view identity across evaluation campaigns: refuse two definitions with a common fit class."""
    owner = {}
    for tag, spec in sorted(definitions.items()):
        for cls in fit_classes(spec):
            if cls in owner and owner[cls] != tag:
                raise CampaignError(f"{tag} and {owner[cls]} both plan the fits of {cls} (one fit per seed-view identity)")
            owner[cls] = tag
    return owner


def fit_identity(node):
    """A node's identity as its seeds and noise streams see it, campaign tag removed (runner.seed_view puts the seed
    root in place of the run tag), with its kind and attack unit."""
    if node["kind"] == "inner_search":
        view = sorted(C.canonical_json(RU.seed_view(t)) for t in node["members"])
    else:
        view = RU.seed_view(node["task"])
    return C.canonical_json(dict(kind=node["kind"], view=view, attack=node["task"].get("attack")))


def refuse_duplicate_fits(plans):
    """Refuse a fit node whose seed-view identity equals a fit node of another evaluation plan. plans: {tag: plan}."""
    seen = {}
    for tag, plan in sorted(plans.items()):
        for n in plan["nodes"]:
            if n["kind"] not in FIT_KINDS:
                continue
            ident = fit_identity(n)
            if ident in seen and seen[ident] != tag:
                raise CampaignError(f"{tag} plans node {n['node']}, a fit {seen[ident]} plans already")
            seen[ident] = tag
    return len(seen)


# ---------------------------------------------------------------------------
# Plans (called by execution.build_plan)
# ---------------------------------------------------------------------------

def _rep_view(spec, rep):
    return spec if rep == spec["rep"] else dict(spec, rep=rep)


def _candidates_of(rspec, dataset, arm, fold):
    try:
        return CA.candidate_list(rspec, dataset, arm, fold)
    except (CA.SE.SearchError, C.ConfigError, CampaignError) as error:   # an arm without configuration stops the plan
        raise CampaignError(f"{arm} on {dataset}: no configuration ({type(error).__name__}: {error})") from error


def build_evaluation_plan(run_tag, spec, arms=None):
    """execution.build_plan for an evaluation definition: check_evaluation, the seed rows of the seed root
    (seeds.seed_rows), then the definition's nodes. Returns (plan, {candidate key: [configs]}) in build_plan's form."""
    check_evaluation(run_tag, spec)
    dataset = spec["datasets"][0]
    lr = dataset in P.LR_DATASETS
    rows, seed_sha = _seeds().seed_rows(spec["seed_tag"], dataset, tuple(spec["folds"]), int(spec["blocks"]),
                                        tuple(spec["reps"]) if lr else None)
    index = CA._seed_index(rows)
    entry = dict(run_tag=run_tag, task=spec["task"], datasets=[dataset], blocks_listed=spec["blocks"],
                 source="seeds from the seed strings of the seed root (seeds.seed_rows)")
    use = [a for a in spec["arms"] if arms is None or a in arms]
    nodes, candidates = [], {}
    if spec["kind"] in ATTACK_KINDS:
        _plan_attacks(spec, run_tag, dataset, use, index, nodes, candidates)
    elif spec.get("xi_source"):
        _plan_xi(spec, run_tag, dataset, use, index, nodes, candidates)
    else:
        mlp = not lr
        for arm in use:
            for rep in CA.campaign_reps(spec, dataset):
                rspec = _rep_view(spec, rep)
                for fold in spec["folds"]:
                    key = f"{dataset}|{arm}|rep{rep}|fold{fold}"
                    cands = _candidates_of(rspec, dataset, arm, fold)
                    if mlp:
                        new = CA._plan_in_budget(rspec, run_tag, dataset, arm, fold, key, cands, index)
                    else:
                        new = CA._plan_inner_cv(rspec, run_tag, dataset, arm, fold, key, cands, index)
                    if spec["kind"] == RATE_GRID_ROUND_KIND:
                        new = [n for n in new if n["kind"] == CA.CALIBRATION_NODE]
                    candidates[key] = cands
                    nodes += new
    ids = [n["node"] for n in nodes]
    if len(set(ids)) != len(ids):
        raise CampaignError("two nodes share an identity")
    plan = dict(schema=CA.CAMPAIGN_SCHEMA, run_tag=run_tag, definition=spec, run_tag_entry=entry,
                seed_table_sha256=seed_sha, nodes=nodes, blocked=[],
                candidate_config_sha256={k: [c["config_sha256"] for c in v] for k, v in candidates.items()},
                counts=CA._counts(nodes))
    return plan, candidates


def _source_spec(tag):
    spec = CA.CAMPAIGNS.get(tag)
    if spec is None or not spec.get("evaluation"):
        raise CampaignError(f"source campaign {tag} is not registered")
    return spec


def _plan_attacks(spec, run_tag, dataset, arms, index, nodes, candidates):
    """Attack units (Section 5.3): per clean formal fit of an attacked arm, one attack_fit node per unit of
    protocol.attack_units(), with the clean task's fields, the attack campaign's run tag and the 'attack' field; it
    depends on the clean node of the source campaign (node field 'source') and runs the clean fit's configuration."""
    for arm in arms:
        target = spec["attack_targets"][arm]
        source = _source_spec(target["run_tag"])
        if P.draws(dataset, arm) != 1 or source.get("draws", {}).get(arm, 1) != 1:
            raise CampaignError(f"{arm}: an attacked arm runs one draw")
        for rep in CA.campaign_reps(source, dataset):
            sspec = _rep_view(source, rep)
            for fold in spec["folds"]:
                key = f"{dataset}|{arm}|rep{rep}|fold{fold}"
                cands = _candidates_of(sspec, dataset, arm, fold)
                candidates[key] = cands
                for b in range(spec["blocks"]):
                    clean = CA._task(sspec, target["run_tag"], dataset, arm, "formal", fold, b, 0, cands[0]["config"])
                    clean_id = RU.task_id(clean)
                    for unit in spec["attack_units"]:
                        task = RU.normalize_task(dict(clean, run_tag=run_tag, attack=unit))
                        nodes.append(CA._node("attack_fit", task, [], key, seeds=CA.check_seeds(task, index),
                                              source=dict(role="attack_target", run_tag=target["run_tag"],
                                                          node=clean_id, manifest_sha256=target["manifest_sha256"])))


def _plan_xi(spec, run_tag, dataset, arms, index, nodes, candidates):
    """Pima/Debrecen consent scenarios (Section 5.2): per arm, split and block one formal fit in the scenario whose
    configuration is xi*, the candidate the main-comparison (or reference) inner search of the same split and block
    selected; no search of its own."""
    xi = spec["xi_source"]
    source = _source_spec(xi["run_tag"])
    for arm in arms:
        for rep in CA.campaign_reps(spec, dataset):
            rspec, sspec = _rep_view(spec, rep), _rep_view(source, rep)
            for fold in spec["folds"]:
                key = f"{dataset}|{arm}|rep{rep}|fold{fold}"
                cands = _candidates_of(rspec, dataset, arm, fold)
                source_cands = _candidates_of(sspec, dataset, arm, fold)
                if [c["id"] for c in cands] != [c["id"] for c in source_cands]:
                    raise CampaignError(f"{key}: the scenario's candidates differ from the main-comparison candidates")
                candidates[key] = cands
                for b in range(spec["blocks"]):
                    members = [CA._task(sspec, xi["run_tag"], dataset, arm, "search", fold, b, c, cand["config"], inner=i)
                               for c, cand in enumerate(source_cands) for i in CA.INNER_FOLDS]
                    search_id = CA.inner_search_identity(members)
                    for draw in CA.formal_draws(spec, arm):
                        task = CA._task(rspec, run_tag, dataset, arm, "formal", fold, b, 0, cands[0]["config"], draw=draw)
                        nodes.append(CA._node("formal", task, [], key, seeds=CA.check_seeds(task, index),
                                              source=dict(role="xi", run_tag=xi["run_tag"], node=search_id,
                                                          manifest_sha256=xi["manifest_sha256"])))


# ---------------------------------------------------------------------------
# Materialization and run
# ---------------------------------------------------------------------------

def source_folder(campaign, node):
    """The folder of a node's source campaign: the campaigns of one seed root are sibling folders named by their
    run tags."""
    return Path(campaign).parent / node["source"]["run_tag"]


def _source_node(campaign, node):
    folder = source_folder(campaign, node)
    path = folder / CA.MANIFEST_NAME
    if not path.is_file() or RU.file_sha256(path) != node["source"]["manifest_sha256"]:
        raise CampaignError(f"the manifest of {node['source']['run_tag']} differs from the SHA-256 the plan records")
    found = [n for n in CA._manifest_nodes(folder) if n["node"] == node["source"]["node"]]
    if len(found) != 1:
        raise CampaignError(f"{node['source']['run_tag']} holds no node {node['source']['node']}")
    return folder, found[0]


def materialize_source(campaign, node, cands):
    """The configuration of a node with a source: for a consent-scenario fit, xi* (the source inner search's selected
    candidate of this node's own candidate listing, whose ids must equal the source's); for an attack_fit, the clean
    formal node's configuration, materialized in its campaign."""
    folder, src = _source_node(campaign, node)
    if node["source"]["role"] == "xi":
        source_cands = CA._candidates(folder, src["candidates_key"])
        if [c["id"] for c in source_cands] != [c["id"] for c in cands]:
            raise CampaignError(f"{node['node']}: its candidates differ from the source search's")
        return copy.deepcopy(cands[CA._selected_inner(folder, src["node"])]["config"])
    if node["source"]["role"] == "attack_target":
        if src["kind"] != "formal" or CA.node_state(folder, src) != "completed":
            raise CampaignError(f"{node['node']}: the clean formal fit has not completed")
        return CA.materialize(folder, src)
    raise CampaignError(f"unknown source role {node['source']['role']}")


def source_completed(campaign, node):
    """Whether the external source of a node (xi* search or clean formal fit) has completed."""
    try:
        folder, src = _source_node(campaign, node)
    except CampaignError:
        return False
    return CA.node_state(folder, src) == "completed"


def refuse_test_hooks():
    """No evaluation run with a fit-entry test hook set (checked here, then by seeds.refuse_test_hooks)."""
    import os
    for name in TEST_HOOK_VARIABLES:
        if os.environ.get(name):
            raise CampaignError(f"{name} is set; an evaluation command never runs with a fit-entry test hook")
    _seeds().refuse_test_hooks()


def before_run(campaign, manifest, only, states):
    """Before an evaluation run: refuse the fit-entry test hooks and an --only list naming a started or failed node (a
    node that started and stopped counts as a failed fit and is never retried; a node that never started may run)."""
    refuse_test_hooks()
    if only is not None:
        bad = sorted(i for i in only if states.get(i) in ("started", "failed"))
        if bad:
            raise CampaignError(f"{len(bad)} requested node(s) started or failed before; an evaluation node is never rerun")


def rate_grid_round_calibration_ids(campaign):
    """The node ids that 'scripts/plan_experiments.py calibrations' runs: every node of a grid-round campaign, each a
    calibration run without privacy cost. Refused for any other campaign kind and for a manifest with any other node
    kind, so the command never starts a node that spends privacy budget."""
    manifest = CA.read_json(Path(campaign) / CA.MANIFEST_NAME)
    spec = manifest["definition"]
    if not spec.get("evaluation") or spec.get("kind") != RATE_GRID_ROUND_KIND:
        raise CampaignError(f"{manifest['run_tag']} is no learning-rate grid round campaign; 'calibrations' runs grid round campaigns only")
    ids = [n["node"] for n in manifest["nodes"] if n["kind"] == CA.CALIBRATION_NODE]
    if not ids or len(ids) != len(manifest["nodes"]):
        raise CampaignError(f"{manifest['run_tag']}: a grid round campaign holds calibration nodes and nothing else")
    return ids


def rate_grid_round_unfinished(campaign):
    """The calibration nodes of a grid-round campaign that have neither completed nor failed (not_run or started): its
    report is written only when this list is empty (scripts/rate_edge_report.py), since a report file is never
    replaced."""
    manifest = CA.read_json(Path(campaign) / CA.MANIFEST_NAME)
    return sorted(n["node"] for n in manifest["nodes"] if CA.node_state(campaign, n) not in ("completed", "failed"))


def private_started(campaigns):
    """Whether any formal, search or attack node of the given campaign folders has left not_run (for rate_grid_steps)."""
    for folder in campaigns:
        path = Path(folder) / CA.MANIFEST_NAME
        if not path.is_file():
            continue
        for n in CA.read_json(path)["nodes"]:
            if n["kind"] in FIT_KINDS and CA.node_state(folder, n) != "not_run":
                return True
    return False


# ---------------------------------------------------------------------------
# Design check (the planned node set equals protocol.design_rows)
# ---------------------------------------------------------------------------

def design_counts(plans):
    """{(item, epsilon, scenario, arm): formal fits} of evaluation plans: formal and attack_fit nodes (grid rounds hold
    none)."""
    out = {}
    for plan in plans:
        spec = plan["definition"]
        for n in plan["nodes"]:
            if n["kind"] not in ("formal", "attack_fit"):
                continue
            k = (spec["kind"], spec["epsilon"], spec["scenario"], n["arm"])
            out[k] = out.get(k, 0) + 1
    return out


def check_design(plans, dataset, design_file, reduction=None, b0_cap=None):
    """The planned formal fits of one dataset must equal protocol.design_rows row by row (count and labels)."""
    expected = {(r["item"], r["epsilon"], r["scenario"], r["arm"]): r["formal_fits"]
                for r in P.design_rows(dataset, design_file, reduction, b0_cap)}
    got = design_counts([p for p in plans if p["definition"]["datasets"][0] == dataset])
    if got != expected:
        diff = sorted(k for k in set(got) | set(expected) if got.get(k) != expected.get(k))
        raise CampaignError(f"{dataset}: the planned fits differ from protocol.design_rows at {diff[:5]}")
    return sum(got.values())
