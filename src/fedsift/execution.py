"""Planning and running the evaluation tasks.

A campaign is one run tag of the evaluation, defined by experiment_plan (one dataset, a list of arms, an epsilon, a
consent scenario and a number of blocks) and registered in CAMPAIGNS in the running process. Its plan is a list of
nodes, each a unit that the runner executes. The node kinds are (a calibration node's task carries the stage value
constants.CALIBRATION_STAGE, a fixed label that enters the calibration noise keys):

  calibration   the server-learning-rate calibration of one candidate (public_reference.run_calibration through the
                calibration entry, Section 4.5); it reads the public control and selection sets only and releases
                nothing private.
  search_fit    one Clinical/Survey in-budget search fit (runner.execute_task, stage 'search'); its configuration is
                the candidate's search view resolved by the candidate's calibration.
  inner_search  one Pima/Debrecen inner cross-validation search of one arm and block (runner.execute_inner_search):
                every candidate on every inner fold, scores only.
  formal        one formal fit (runner.execute_task, stage 'formal') of the selected candidate.
  attack_fit    one malicious-client unit attacking a completed formal fit (attack_evaluation.fit).

A node's identity is runner.task_id of its task (inner_search: the runner's search identity), and every node's seeds
are checked against the seed rows of the seed root. Formal nodes carry candidate 0: the selected candidate is part of
the configuration, never of the task, so the keyed noise of a block is the same whichever candidate is selected.

write_manifest writes the plan and the candidate configurations once; run_campaign materializes each node's
configuration from its finished dependencies and runs the ready nodes in worker processes; collect writes the
completion report. Nothing here reads a feature value; fits happen inside the entries named at run time.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from . import config as C
from . import runner as RU
from . import search as SE
from .constants import CALIBRATION_STAGE

CAMPAIGN_SCHEMA = "fedsift-campaign"
REPORT_SCHEMA = "fedsift-campaign-report"
MANIFEST_NAME = "CAMPAIGN_MANIFEST.json"
REPORT_NAME = "COMPLETION_REPORT.json"
PAUSE_NAME = "PAUSE"
MEMORY_PAUSE_GIB = 3.0      # admission pauses below 3 GiB of free memory
MEMORY_RESUME_GIB = 4.0     # and resumes at 4 GiB
INNER_COMBINE = "fedsift.search:pooled_oof_metrics"   # inner-fold aggregation of the Pima/Debrecen search
CAMPAIGNS = {}              # run tag -> definition, filled by register_campaign (experiment_plan.register_evaluation)
INNER_FOLDS = (0, 1, 2)

CALIBRATION_NODE = "calibration"   # node kind of a server-learning-rate calibration run


class CampaignError(RuntimeError):
    """The campaign refuses to build or run; nothing further is written."""


def json_bytes(value):
    return (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def write_once(path, data):
    """Atomic write of a new file; an existing file is kept only when it holds these bytes."""
    path = Path(path)
    if path.exists():
        if RU.read_bytes_shared(path) == data:
            return "kept"
        raise CampaignError(f"{path} exists with other bytes; overwrite refused")
    RU.write_bytes_atomic(path, data)
    return "written"


def read_json(path):
    """A JSON file that a worker may be replacing while the parent reads it."""
    return json.loads(RU.read_bytes_shared(path).decode("utf-8"))


def _seed_index(rows):
    index = {}
    for r in rows:
        index[r["seed_string"]] = int(r["seed_uint64"])
    return index


def check_seeds(task, index):
    """Both seed strings of the task (initialization and search) must be seed rows with the same value."""
    seeds = RU.task_seeds(task)
    for kind in ("init", "search"):
        text = seeds[f"{kind}_string"]
        if index.get(text) != seeds[kind]:
            raise CampaignError(f"seed {text} is not a row of the seed table with value {seeds[kind]}")
    return seeds


def campaign_reps(spec, dataset):
    """The repetitions a campaign plans on one dataset: the definition's reps on the LR datasets (Pima, Debrecen:
    the paper's three repetitions), otherwise its single rep (None on Clinical/Survey)."""
    if "reps" in spec and C.DATASETS[dataset]["model"] == "lr":
        return tuple(spec["reps"])
    return (spec["rep"],)


def _task(spec, run_tag, dataset, arm, stage, fold, block, candidate, config, inner=None, draw=None):
    task = dict(run_tag=run_tag, dataset=dataset, arm=arm, stage=stage, scenario=spec["scenario"], fold=fold,
                block=block, candidate=candidate,
                epsilon=config["accounting"]["epsilon"] if config["record_clipping"]["private"] else None)
    if spec["rep"] is not None:
        task["rep"] = spec["rep"]
    if spec.get("seed_tag") is not None:
        task["seed_tag"] = spec["seed_tag"]   # the seeds and noise streams of the seed root
    if inner is not None:
        task["inner"] = inner
    if draw is not None:
        task["draw"] = int(draw)   # one of the three noise draws of a formal fit
    return RU.normalize_task(task)   # a non-private task keeps epsilon None


def formal_draws(spec, arm):
    """The 'draw' values of an arm's formal fits: [None] (one draw, no task field) unless the definition's 'draws'
    gives the arm more than one (protocol.draws), then 0, 1, 2. Calibration runs and searches are not repeated."""
    k = int(spec.get("draws", {}).get(arm, 1))
    return [None] if k == 1 else list(range(k))


def _counts(nodes):
    out = {}
    for n in nodes:
        k = f"{n['dataset']}|{n['arm']}|{n['kind']}"
        out[k] = out.get(k, 0) + (len(n["members"]) if n["kind"] == "inner_search" else 1)
    return dict(sorted(out.items()))


def _node(kind, task, depends, key, **extra):
    t = RU.normalize_task(task)
    return dict(node=RU.task_id(t), kind=kind, task=t, depends=list(depends), candidates_key=key,
                dataset=t["dataset"], arm=t["arm"], fold=t["fold"], block=t["block"], **extra)


def _plan_in_budget(spec, run_tag, dataset, arm, fold, key, cands, index):
    """Clinical/Survey: per candidate a calibration run (when the candidate's server rate is calibrated) and a search
    fit on block 0; per block and draw a formal fit."""
    out, search_ids = [], []
    for c, cand in enumerate(cands):
        deps = []
        if cand["config"]["server_moments"]["server_learning_rate_source"] == "calibration":
            pt = _task(spec, run_tag, dataset, arm, CALIBRATION_STAGE, fold, 0, c, cand["config"])
            check_seeds(pt, index)
            p = _node(CALIBRATION_NODE, pt, [], key, candidate_index=c, config_view="formal")
            out.append(p)
            deps = [p["node"]]
        st = _task(spec, run_tag, dataset, arm, "search", fold, 0, c, cand["config"])
        s = _node("search_fit", st, deps, key, candidate_index=c, seeds=check_seeds(st, index),
                  calibration_node=deps[0] if deps else None)
        out.append(s)
        search_ids.append(s["node"])
    calibrations = {n["candidate_index"]: n["node"] for n in out if n["kind"] == CALIBRATION_NODE}
    for b in range(spec["blocks"]):
        for draw in formal_draws(spec, arm):
            ft = _task(spec, run_tag, dataset, arm, "formal", fold, b, 0, cands[0]["config"], draw=draw)
            out.append(_node("formal", ft, search_ids + sorted(calibrations.values()), key, seeds=check_seeds(ft, index),
                             select_from=search_ids, calibrations_by_candidate=calibrations))
    return out


def _plan_inner_cv(spec, run_tag, dataset, arm, fold, key, cands, index):
    """Pima/Debrecen: per block one inner search (every candidate on each of the three inner folds) and one formal fit
    per draw of the candidate it selects."""
    out = []
    for b in range(spec["blocks"]):
        members = []
        for c, cand in enumerate(cands):
            for i in INNER_FOLDS:
                mt = _task(spec, run_tag, dataset, arm, "search", fold, b, c, cand["config"], inner=i)
                check_seeds(mt, index)
                members.append(mt)
        search_node = dict(node=inner_search_identity(members), kind="inner_search", task=members[0], members=members,
                           depends=[], candidates_key=key, dataset=dataset, arm=arm, fold=fold, block=b)
        out.append(search_node)
        for draw in formal_draws(spec, arm):
            ft = _task(spec, run_tag, dataset, arm, "formal", fold, b, 0, cands[0]["config"], draw=draw)
            out.append(_node("formal", ft, [search_node["node"]], key, seeds=check_seeds(ft, index),
                             select_from_inner=search_node["node"]))
    return out


INNER_SEARCH_SCHEMA = "fedsift-inner-search"      # hashed into inner-search identities (runner)


INNER_SEARCH_KEY = ("run_tag", "dataset", "arm", "stage", "scenario", "rep", "fold", "block", "epsilon")


def inner_search_identity(members):
    """The runner's identity of one inner search (runner._inner_search_plan), computed from the tasks alone."""
    tasks = [RU.normalize_task(t) for t in members]
    key = {f: tasks[0].get(f) for f in INNER_SEARCH_KEY}
    if any({f: t.get(f) for f in INNER_SEARCH_KEY} != key for t in tasks):
        raise CampaignError("the members of one inner search share their search key")
    digest = hashlib.sha256(C.canonical_json({"schema": INNER_SEARCH_SCHEMA, "key": key,
                                              "tasks": sorted(RU.task_id(t) for t in tasks)}).encode("utf-8"))
    return (f"{key['dataset']}-{key['arm']}-innersearch-r{key['rep']}-f{key['fold']}-b{key['block']}-"
            f"{digest.hexdigest()[:20]}")


def _candidates(campaign, key):
    data = read_json(Path(campaign) / "configs" / "candidates" / (key.replace("|", "_") + ".json"))
    for c in data:
        if C.config_sha256(c["config"]) != c["config_sha256"]:
            raise CampaignError(f"candidate configuration of {key} differs from its recorded SHA-256")
    return data


def _selected_search(campaign, node):
    rows = []
    for c, sid in enumerate(node["select_from"]):
        t = next(m for m in _manifest_nodes(campaign) if m["node"] == sid)["task"]
        meta = RU.paths(Path(campaign) / "run", t)["meta"]
        record = read_json(meta)
        rows.append(dict(index=c, **{k: record.get(k) for k in ("score", "ap", "auroc", "brier", "communication")}))
    return SE.select_candidate(rows)


_NODES_CACHE = {}   # campaign folder -> manifest nodes, read once per process


def _manifest_nodes(campaign):
    key = str(Path(campaign).resolve())
    if key not in _NODES_CACHE:
        _NODES_CACHE[key] = read_json(Path(campaign) / MANIFEST_NAME)["nodes"]
    return _NODES_CACHE[key]


def materialize(campaign, node, cache=None):
    """The configuration(s) a node runs under, from its candidates and finished dependencies. cache: a dict that
    keeps each candidates_key's checked listing for the next node; every return path copies the configuration it
    uses (deepcopy, CalibrationResult.resolve, search_view), so a cached listing is never changed."""
    key = node["candidates_key"]
    if cache is None:
        cands = _candidates(campaign, key)
    else:
        if key not in cache:
            cache[key] = _candidates(campaign, key)
        cands = cache[key]
    kind = node["kind"]
    if node.get("source") is not None or kind == "attack_fit":   # selected candidate of another search; attack units
        from . import experiment_plan
        return experiment_plan.materialize_source(campaign, node, cands)
    if kind == CALIBRATION_NODE:
        if node.get("select_from_inner"):
            base = cands[_selected_inner(campaign, node["select_from_inner"])]["config"]
        else:
            base = cands[node["candidate_index"]]["config"]
        return SE.search_view(base) if node["config_view"] == "search" else copy.deepcopy(base)
    if kind == "search_fit":
        base = cands[node["candidate_index"]]["config"]
        if node.get("calibration_node"):
            base = _calibration_resolver(campaign, node["calibration_node"]).resolve(base)
        return SE.search_view(base)
    if kind == "inner_search":
        jobs = []
        for t in node["members"]:
            jobs.append((t, SE.search_view(cands[t["candidate"]]["config"])))
        return jobs
    if kind == "formal":
        if node.get("select_from_inner"):
            chosen = _selected_inner(campaign, node["select_from_inner"])
            config = copy.deepcopy(cands[chosen]["config"])
        else:
            chosen = _selected_search(campaign, node)
            config = copy.deepcopy(cands[chosen]["config"])
            pid = node["calibrations_by_candidate"].get(str(chosen), node["calibrations_by_candidate"].get(chosen))
            if pid:
                config = _calibration_resolver(campaign, pid).resolve(config)
        return config
    raise CampaignError(f"unknown node kind {kind}")


def node_state(campaign, node):
    """completed | failed | started | not_run, read from the runner's files."""
    campaign = Path(campaign)
    run = campaign / "run"
    if (run / "materialization_failures" / f"{node['node']}.json").exists():
        return "failed"
    if node["kind"] == CALIBRATION_NODE:
        if (campaign / "calibrations" / f"{node['node']}.json").exists():
            return "completed"
        return "failed" if (run / "failures" / f"{node['node']}.json").exists() else "not_run"
    task_status = run / "task_status" / f"{node['node']}.json"
    if node["kind"] == "inner_search":
        if not task_status.exists():
            return "not_run"
        entry = read_json(task_status)
        if entry.get("state") != "completed":
            return "started"
        return "failed" if entry.get("search_failed") else "completed"
    p = RU.paths(run, node["task"])
    if p["meta"].exists():
        return "completed"
    if p["failure"].exists():
        return "failed"
    return "started" if (task_status.exists() or p["arrays"].exists()) else "not_run"


def _free_memory_gib():
    if os.name != "nt":
        return None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys / 2 ** 30


def _admission(campaign, log, pause_gib=MEMORY_PAUSE_GIB, resume_gib=MEMORY_RESUME_GIB):
    """Hold new submissions while campaign/PAUSE exists or free memory is below pause_gib (default 3 GiB), until it
    reaches resume_gib (4 GiB)."""
    paused = False
    while True:
        free = _free_memory_gib()
        manual = (Path(campaign) / PAUSE_NAME).exists()
        low = free is not None and free < (resume_gib if paused else pause_gib)
        if not manual and not low:
            if paused:
                log("admission resumed")
            return
        if not paused:
            log(f"admission paused: {'PAUSE file' if manual else 'free memory below the pause level'}")
            paused = True
        time.sleep(30)


PROGRESS_INTERVAL_SECONDS = 1.0   # run/progress.json at most once a second while nodes finish


REPORT_STATES = ("completed", "failed", "started", "blocked", "not_run")


def _json_or_none(path):
    try:
        return read_json(path) if Path(path).is_file() else None
    except (OSError, ValueError):
        return None   # an unreadable record is reported by the scan


def mlp_family_grid(dataset, family, steps):
    """The calibration grid of one rate family on one MLP dataset under (down, up) steps."""
    card = C.DATASETS[dataset]["fedavg_eta_grid" if family == "fedavg" else "eta_grid"]
    return stepped_grid(card, *steps)


def rate_family(config):
    """The server-rate family of a configuration: 'fedavg' for DP-FedAvg, 'fedadam' for every other arm."""
    return "fedavg" if config["server_moments"]["rule"] == "fedavg" else "fedadam"


def stepped_grid(grid, down, up):
    """A grid widened by `down` factor-2 steps below its lowest and `up` above its highest rate."""
    grid = [float(g) for g in grid]
    return [grid[0] / 2 ** k for k in range(int(down), 0, -1)] + grid + [grid[-1] * 2 ** k for k in range(1, int(up) + 1)]


def register_campaign(run_tag, spec):
    """Add a definition built at run time (experiment_plan.register_evaluation); an existing tag keeps its definition."""
    if run_tag in CAMPAIGNS and CAMPAIGNS[run_tag] != spec:
        raise CampaignError(f"{run_tag} is defined already with another definition")
    CAMPAIGNS[run_tag] = spec
    return spec



# ---------------------------------------------------------------------------
# Environment of a campaign
# ---------------------------------------------------------------------------

def environment_identity():
    """The Python, numpy and scipy versions of this process; the manifest records them at planning time."""
    import numpy
    import scipy
    return dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__)


def check_environment(manifest):
    """Refuse to run a campaign in another environment than the one it was planned in (Python, numpy and scipy
    versions): the fits are reproducible bit for bit within one environment."""
    planned = manifest.get("environment")
    current = environment_identity()
    if planned != current:
        raise CampaignError(f"the campaign was planned with {planned}; this process runs {current}")
    return current


# ---------------------------------------------------------------------------
# Candidate configurations and plan
# ---------------------------------------------------------------------------

def candidate_list(spec, dataset, arm, fold):
    """The formal-stage candidate configurations of one arm and fold, unresolved where the calibration run fills them
    in. A definition with 'server_rate_steps' widens the calibration grid of the arm's rate family."""
    rows = SE.candidate_configs(dataset, arm, epsilon=spec["epsilon"], scenario=spec["scenario"])
    out = []
    for row in rows:
        config = copy.deepcopy(row["config"])
        if spec.get("server_rate_steps"):
            if config["server_moments"]["server_learning_rate_source"] != "calibration":
                raise CampaignError(f"{arm} on {dataset} has no calibrated server rate grid to widen")
            down, up = spec["server_rate_steps"][rate_family(config)]
            C.set_value(config, "server_moments.server_learning_rate_grid",
                        stepped_grid(config["server_moments"]["server_learning_rate_grid"], down, up))
        C.validate(config)
        out.append(dict(id=row["id"], config=config, config_sha256=C.config_sha256(config)))
    return out


def build_plan(run_tag, arms=None):
    """Every node of a registered campaign with its dependencies, seeds and candidate configurations
    (experiment_plan.build_evaluation_plan). Returns (plan dict, {candidate key: [configs]})."""
    spec = CAMPAIGNS.get(run_tag)
    if spec is None or not spec.get("evaluation"):
        raise CampaignError(f"no campaign definition for run tag {run_tag}")
    from . import experiment_plan
    return experiment_plan.build_evaluation_plan(run_tag, spec, arms)


def _manifest_body(plan, environment):
    return dict(plan, environment=environment, task_ids=[n["node"] for n in plan["nodes"]],
                note="formal nodes carry candidate 0; the selected candidate is in their configuration")


def _candidate_bytes(cands):
    return json_bytes([dict(id=c["id"], config=c["config"], config_sha256=c["config_sha256"]) for c in cands])


def write_manifest(out_dir, plan, candidates):
    """CAMPAIGN_MANIFEST.json and configs/candidates/*.json, each written once (an existing file is kept only when it
    holds the same bytes). The manifest records the planning environment (environment_identity)."""
    out = Path(out_dir)
    for key, cands in candidates.items():
        name = key.replace("|", "_") + ".json"
        write_once(out / "configs" / "candidates" / name, _candidate_bytes(cands))
    manifest = _manifest_body(plan, environment_identity())
    write_once(out / MANIFEST_NAME, json_bytes(manifest))
    return manifest


def plan_problems(campaign):
    """The manifest identity check: CAMPAIGN_MANIFEST.json and every candidate file must equal, byte for byte, what
    write_manifest writes for the plan rebuilt from the manifest's run tag and arms (the planning environment is taken
    from the file; check_environment compares it). The definitions must be registered in this process
    (experiment_plan.register_evaluation). Returns a list of problems, empty when the folder matches its definition."""
    campaign = Path(campaign)
    try:
        raw = (campaign / MANIFEST_NAME).read_bytes()
        data = json.loads(raw.decode("utf-8"))
        run_tag = data["run_tag"]
        from . import experiment_plan
        experiment_plan.ensure_registered(run_tag)
        used = {n["arm"] for n in data["nodes"]} | {b["arm"] for b in data.get("blocked", [])}
        arms = [a for a in CAMPAIGNS[run_tag]["arms"] if a in used]
        plan, candidates = build_plan(run_tag, arms=arms)
    except (OSError, ValueError, KeyError, TypeError, CampaignError, SE.SearchError, C.ConfigError) as error:
        return [f"the manifest plan cannot be rebuilt from its run tag ({error})"]
    problems = []
    if json_bytes(_manifest_body(plan, data.get("environment"))) != raw:
        problems.append(f"{MANIFEST_NAME} differs from the rebuilt plan")
    for key, cands in candidates.items():
        name = key.replace("|", "_") + ".json"
        path = campaign / "configs" / "candidates" / name
        if not path.is_file() or path.read_bytes() != _candidate_bytes(cands):
            problems.append(f"configs/candidates/{name} differs from the rebuilt candidates")
    return problems


# ---------------------------------------------------------------------------
# Materialization of configurations from finished dependencies
# ---------------------------------------------------------------------------

def _calibration_resolver(campaign, node_id):
    """The calibrated server learning rate of a finished calibration run."""
    from .public_reference import CalibrationResult
    record = read_json(Path(campaign) / "calibrations" / f"{node_id}.json")
    return CalibrationResult(record["server_learning_rate"])


def _selected_inner(campaign, search_node_id):
    """The candidate an inner search selected, from its completed entry."""
    entry = read_json(Path(campaign) / "run" / "task_status" / f"{search_node_id}.json")
    if entry.get("state") != "completed" or entry.get("search_failed") or entry.get("selected") is None:
        raise CampaignError(f"inner search {search_node_id} has no selection")
    return int(entry["selected"])


# ---------------------------------------------------------------------------
# Node execution (worker side)
# ---------------------------------------------------------------------------

def run_calibration_node(node, config, campaign, calibration_entry):
    """Execute one calibration run: its record is written once, a failure is recorded and never retried."""
    out = Path(campaign)
    record_path = out / "calibrations" / f"{node['node']}.json"
    failure_path = out / "run" / "failures" / f"{node['node']}.json"
    if record_path.exists():
        return {"node": node["node"], "reused": True}
    if failure_path.exists():
        raise RU.TaskRefused(f"calibration run {node['node']} failed before; it is never retried")
    t = RU.normalize_task(node["task"])
    C.validate(config)
    for k in ("dataset", "arm"):
        if config[k] != t[k]:
            raise C.ConfigError([f"calibration task {k} differs from its configuration"])
    started = time.perf_counter()
    try:
        result = RU.resolve_fit(calibration_entry)(t, config, RU.task_seeds(t))
    except Exception as error:   # recorded, never retried
        RU.write_json_atomic(failure_path, {"node": node["node"], "task": t, "error": repr(error),
                                            "traceback": traceback.format_exc(), "time": time.time()})
        return {"node": node["node"], "failed": True}
    seconds = time.perf_counter() - started
    clear = {k: result.get(k) for k in ("server_learning_rate", "run_count")}
    RU.write_json_atomic(record_path, dict(result, **clear, seconds=seconds, node=node["node"], task=t,
                                           config_sha256=C.config_sha256(config)))
    return {"node": node["node"], "seconds": seconds}


def execute_node(node, config, campaign, fit_entry, calibration_entry, combine_entry, attack_entry=None):
    """Worker entry: one node under the runner contract, its configuration materialized by the parent. An
    attack_fit node runs through attack_entry (default experiment_plan.ATTACK_ENTRY)."""
    campaign = Path(campaign)
    output = campaign / "run"
    if node["kind"] == CALIBRATION_NODE:
        return run_calibration_node(node, config, campaign, calibration_entry)
    if node["kind"] == "attack_fit":
        from .experiment_plan import ATTACK_ENTRY
        fit = RU.resolve_fit(attack_entry or ATTACK_ENTRY)
        return dict(RU.execute_task(node["task"], config, output, fit), node=node["node"])
    fit = RU.resolve_fit(fit_entry)
    if node["kind"] in ("search_fit", "formal"):
        return dict(RU.execute_task(node["task"], config, output, fit), node=node["node"])
    if node["kind"] == "inner_search":
        if not combine_entry:
            raise CampaignError("an inner search needs the campaign's inner_combine")
        result = RU.execute_inner_search(config, output, fit, RU.resolve_fit(combine_entry))
        if result.get("search") != node["node"]:
            raise CampaignError(f"runner identity {result.get('search')} differs from the node {node['node']}")
        return dict(result, node=node["node"])
    raise CampaignError(f"unknown node kind {node['kind']}")


# ---------------------------------------------------------------------------
# Scheduler (parent side)
# ---------------------------------------------------------------------------

def run_campaign(campaign, fit_entry, calibration_entry, workers, only=None, log=print, memory_pause_gib=MEMORY_PAUSE_GIB,
                 progress_interval=PROGRESS_INTERVAL_SECONDS, candidate_cache=True, memory_stop_gib=None,
                 attack_entry=None):
    """Run every ready node of the campaign until none is left.

    only: node ids to restrict the run to. memory_pause_gib: free memory below which no node is submitted (resumed
    1 GiB above it; 0 turns the check off). The inner-fold combine is the definition's inner_combine.
    progress_interval: the shortest time between two writes of run/progress.json while nodes finish; the final state
    is always written. candidate_cache keeps each candidate listing the parent has read and checked for the next node
    of the same candidates_key. memory_stop_gib: when free memory is below it before a submission, the run submits
    nothing more, lets the running nodes finish and returns (the nodes not submitted stay not_run and a later run
    resumes them). The run refuses the fit entries' test hooks and an `only` list naming a node that has left not_run
    (a started or failed node is never rerun); a node with an external 'source' (the selected candidate of another
    campaign's search, or the clean formal fit an attack unit attacks) is ready only when that source has completed.
    attack_entry overrides the attack_fit entry."""
    campaign = Path(campaign)
    manifest = read_json(campaign / MANIFEST_NAME)
    # one copy of the manifest nodes per process (materialize reads them through this cache)
    _NODES_CACHE[str(campaign.resolve())] = manifest["nodes"]
    check_environment(manifest)
    if int(workers) < 1:
        raise CampaignError("a run needs at least one worker process")
    combine_entry = manifest["definition"].get("inner_combine")
    if any(n["kind"] == "inner_search" for n in manifest["nodes"]) and not combine_entry:
        raise CampaignError("the campaign has inner searches but names no inner_combine")
    nodes = {n["node"]: n for n in manifest["nodes"]}
    requested = set(nodes) if only is None else set(only)
    if not requested <= set(nodes):
        raise CampaignError("a requested node is not in the manifest")
    submitted, outcomes = set(), {}
    # elapsed times use time.monotonic(), which a wall-clock step cannot move back; time.time() stamps progress only
    started_at = time.monotonic()
    # node states are read from the files once; afterwards only a node this run submitted can change state, so its
    # state is re-read when its future returns. A dependency outside the requested set is read once when needed.
    states = {i: node_state(campaign, nodes[i]) for i in requested}
    outside = {}
    order = sorted(requested)
    sources_done = set()
    from . import experiment_plan
    experiment_plan.before_run(campaign, manifest, only, states)

    def state_of(i):
        if i in states:
            return states[i]
        if i not in outside:
            outside[i] = node_state(campaign, nodes[i])
        return outside[i]

    def source_ready(i):   # an external source must have completed (read until it has)
        if nodes[i].get("source") is None or i in sources_done:
            return True
        if experiment_plan.source_completed(campaign, nodes[i]):
            sources_done.add(i)
            return True
        return False

    written_at = [None]

    def progress(states, force=False):
        """Write run/progress.json and return its counts: between finished nodes at most once per progress_interval
        (None when skipped); force writes it now (the periodic log line and the final state)."""
        if not force and written_at[0] is not None and progress_interval and \
                time.monotonic() - written_at[0] < progress_interval:
            return None
        done = {i: s for i, s in states.items() if s in ("completed", "failed")}
        counts = dict(requested=len(requested), started=len(submitted),
                      completed=sum(1 for s in done.values() if s == "completed"),
                      failed=sum(1 for s in done.values() if s == "failed"),
                      remaining=len(requested) - len(done), elapsed_seconds=round(time.monotonic() - started_at, 1),
                      time=time.time())
        RU.write_json_atomic(campaign / "run" / "progress.json", counts, replace=True)
        written_at[0] = time.monotonic()
        return counts

    cache = {} if candidate_cache else None   # candidate listings per candidates_key, parent only
    last_log = None   # no progress line yet, so the first finished node writes one
    stopping = False
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        running = {}
        while True:
            order = [i for i in order if i not in submitted and states[i] == "not_run"]
            ready = [i for i in order if all(state_of(d) == "completed" for d in nodes[i]["depends"])
                     and source_ready(i)]
            for i in ready:
                if len(running) >= int(workers) or stopping:
                    break
                if memory_stop_gib is not None:
                    free = _free_memory_gib()
                    if free is not None and free < memory_stop_gib:
                        log("memory stop: free memory below the stop level")
                        stopping = True
                        break
                _admission(campaign, log, memory_pause_gib, memory_pause_gib + 1.0 if memory_pause_gib else 0.0)
                node = nodes[i]
                try:
                    config = materialize(campaign, node, cache)
                except Exception as error:   # recorded; the node and its dependants do not run
                    record = {"node": i, "error_type": type(error).__name__, "error": repr(error), "time": time.time()}
                    RU.write_json_atomic(campaign / "run" / "materialization_failures" / f"{i}.json", record)
                    outcomes[i] = {"node": i, "materialization_failed": type(error).__name__}
                    submitted.add(i)
                    states[i] = node_state(campaign, node)   # failed (its materialization failure file)
                    continue
                written = [c for _, c in config] if node["kind"] == "inner_search" else config
                write_once(campaign / "configs" / "nodes" / f"{i}.json", json_bytes(written))
                running[pool.submit(execute_node, node, config, str(campaign), fit_entry, calibration_entry, combine_entry,
                                    attack_entry)] = i
                submitted.add(i)
            if not running:
                break
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for future in done:
                i = running.pop(future)
                try:
                    outcomes[i] = future.result()
                except RU.TaskRefused as error:
                    outcomes[i] = {"node": i, "refused": str(error)}
                states[i] = node_state(campaign, nodes[i])   # only a returned node changes state
            if last_log is None or time.monotonic() - last_log > 600:   # the line's counts reach the file first
                counts = progress(states, force=True)
                log(f"progress started={counts['started']} completed={counts['completed']} failed={counts['failed']} "
                    f"remaining={counts['remaining']} elapsed_s={int(counts['elapsed_seconds'])}")
                last_log = time.monotonic()
            else:
                progress(states)
    progress({i: node_state(campaign, nodes[i]) for i in requested}, force=True)
    return outcomes


# ---------------------------------------------------------------------------
# Completion report
# ---------------------------------------------------------------------------

def report_body(campaign, manifest):
    """The completion report: node states, counts by dataset, arm and kind, failure kinds, inner searches with failed
    inner fits, nodes started without a result, nodes blocked by a failed dependency, and the manifest's SHA-256."""
    campaign = Path(campaign)
    nodes = {n["node"]: n for n in manifest["nodes"]}
    states = {i: node_state(campaign, n) for i, n in nodes.items()}
    blocked = {}
    for i in nodes:
        if states[i] == "not_run":
            failed_deps = [d for d in nodes[i]["depends"] if states[d] in ("failed", "started")]
            if failed_deps:
                blocked[i] = failed_deps
    counts = {}
    for i, n in nodes.items():
        state = "blocked" if i in blocked else states[i]
        key = f"{n['dataset']}|{n['arm']}|{n['kind']}"
        counts.setdefault(key, {}).setdefault(state, 0)
        counts[key][state] += 1
    failures = []
    for i, n in nodes.items():
        if states[i] != "failed":
            continue
        kind = None
        for folder, label in (("materialization_failures", "materialization: "), ("failures", "")):
            path = campaign / "run" / folder / f"{i}.json"
            if folder == "failures" and n["kind"] in ("search_fit", "formal", "attack_fit"):
                path = RU.paths(campaign / "run", n["task"])["failure"]
            if path.exists():
                record = read_json(path)
                if "exception_class" in record:
                    kind = label + record["exception_class"]
                elif "error_type" in record:
                    kind = label + record["error_type"]
                else:
                    text = record.get("error") or record.get("search_failure") or ""
                    kind = label + (text.split("(")[0] if text else ("inner fit failures" if record.get("failed_fits")
                                                                      else "unknown"))
                break
        if kind is None and n["kind"] == "inner_search":
            kind = "inner search without selection"
        failures.append(dict(node=i, kind=n["kind"], dataset=n["dataset"], arm=n["arm"], error_type=kind))
    inner_partial = []
    for i, n in nodes.items():
        entry_path = campaign / "run" / "task_status" / f"{i}.json"
        # a search refused before its entry was written (a materialization failure) is reported in failures only
        if n["kind"] == "inner_search" and states[i] in ("completed", "failed") and entry_path.exists():
            entry = read_json(entry_path)
            count = entry.get("failed", len(entry.get("failed_task_ids") or []))
            if count:
                inner_partial.append(dict(node=i, failed_inner_fits=int(count)))
    return dict(schema=REPORT_SCHEMA, run_tag=manifest["run_tag"],
                manifest_sha256=RU.file_sha256(campaign / MANIFEST_NAME), nodes=len(nodes),
                states={s: sum(1 for i in nodes if (("blocked" if i in blocked else states[i]) == s))
                        for s in REPORT_STATES},
                counts=dict(sorted(counts.items())), failures=failures, inner_searches_with_failed_fits=inner_partial,
                started_without_result=[i for i in nodes if states[i] == "started"],
                blocked_by=blocked, blocked_at_plan=manifest.get("blocked", []),
                finished=all(states[i] in ("completed", "failed") or i in blocked for i in nodes))


def collect(campaign):
    """Write COMPLETION_REPORT.json (report_body) and return it."""
    campaign = Path(campaign)
    manifest = read_json(campaign / MANIFEST_NAME)
    report = report_body(campaign, manifest)
    RU.write_json_atomic(campaign / REPORT_NAME, report, replace=True)
    return report
