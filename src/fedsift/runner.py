"""Task runner: one task is one fit, written once and never retried.

  1. A task is a dictionary (normalize_task: run tag, dataset, arm, stage, scenario, fold, block, candidate,
     epsilon, and optionally rep, inner, seed_tag, draw, attack). Its identity is task_id(task), a readable prefix
     plus the SHA-256 of the canonical task descriptor, so two different tasks never share files.
  2. Before any record is read, execute_task() validates the configuration with resolved=True and checks that it
     belongs to the task (dataset, arm, stage, scenario, epsilon). A configuration error raises ConfigError.
  3. The task's status file task_status/<id>.json is created with exclusive create and fsync ("started") before
     the fit runs; its later states (completed, failed_after_start) are written atomically. A fit that started once
     is therefore never run a second time, so each private release happens at most once.
  4. No retry. A task whose status file or arrays exist without its result metadata raises TaskRefused; a failed
     fit is written to failures/<id>.json and never runs again under the same identity.
  5. Results: results/<stage>/<id>.npz (arrays) and results/<stage>/<id>.json (metadata with the task, the
     configuration and its SHA-256, the seeds and the array SHA-256). A task with complete results is reused.
  6. Seeds: the first 8 bytes of the SHA-256 of the UTF-8 seed string, read big-endian as an unsigned 64-bit
     integer (seed_from_string). A task with 'seed_tag' (the evaluation's seed root) takes its seed strings and its
     keyed noise streams from seed_view(task), the same task under run tag seed_tag; its identity keeps both tags.
     'draw' enters the seed view (noise key, identity) but no seed string; 'attack' enters the identity only.
  7. Scores-only inner fits. On Pima and Debrecen an inner cross-validation search fit (stage 'search' with an
     'inner' fold, Section 4.5) writes no per-fit result file. One search (one arm, block and outer split: every
     candidate on every inner fold) is one task: execute_inner_search() validates every fit's configuration,
     creates the search's status file, runs the inner fits through the same fit function, keeps of each fit only
     its inner-validation score fields and the SHA-256 of its receipts, selects with search.run_inner_cv_search and
     writes one search record, inner_searches/<search id>.json. The completed status holds the record's SHA-256,
     the fit and failure counts and the selected candidate.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import os
import platform
import time
import traceback
from pathlib import Path

from .config import ConfigError, DATASETS, SCENARIOS, STAGES, canonical_json, config_sha256, validate
from .constants import (CALIBRATION_STAGE, INIT_SEED_FORMAT, SEARCH_SEED_FORMAT, SEARCH_SEED_FORMAT_REPEATED,
                        SEED_ROOT_PREFIX)

TASK_SCHEMA = "fedsift-task"
INNER_FAILURE_TEXT = 4 << 10        # an inner fit's failure record keeps the last 4 KiB of its error and traceback
SHORTENED_MARK = "[shortened] "
REQUIRED = ("run_tag", "dataset", "arm", "stage", "scenario", "fold", "block", "candidate", "epsilon")
# 'draw' (0, 1, 2) is one noise draw of a three-draw arm's formal fit, kept in seed_view so it enters the noise key and
# the identity but not the seed strings; 'attack' ("<label_flip|sign_flip>/<position>") names a malicious unit, dropped
# by seed_view so the unit draws the clean fit's seeds and noise while task_id keeps it (seeds.task_problems checks both)
OPTIONAL = ("rep", "inner", "seed_tag", "draw", "attack")
EVALUATION_FIELDS = ("draw", "attack")
LR_DATASETS = tuple(d for d, card in DATASETS.items() if card["model"] == "lr")
# the stage as task ids show it; the stage value itself is a fixed label of the noise keys (constants.CALIBRATION_STAGE)
STAGE_LABEL = {CALIBRATION_STAGE: "calibration"}


class TaskRefused(RuntimeError):
    """A started or partial task is never run again."""


# ---------------------------------------------------------------------------
# Tasks and seeds
# ---------------------------------------------------------------------------

def normalize_task(task):
    problems = []
    for key in REQUIRED:
        if key not in task:
            problems.append(f"task is missing '{key}'")
    for key in sorted(set(task) - set(REQUIRED) - set(OPTIONAL)):
        problems.append(f"unknown task field '{key}'")
    if problems:
        raise ConfigError(problems)
    out = {k: task[k] for k in REQUIRED + OPTIONAL if k in task and task[k] is not None}
    if task["epsilon"] is None:   # a non-private task (FedAvg) keeps epsilon None in its identity
        out["epsilon"] = None
    if out["dataset"] not in DATASETS:
        problems.append(f"unknown dataset {out['dataset']}")
    if out["stage"] not in STAGES:
        problems.append(f"unknown stage {out['stage']}")
    if out["scenario"] not in SCENARIOS:
        problems.append(f"unknown scenario {out['scenario']}")
    for key in ("fold", "block", "candidate", "rep", "inner"):
        if key in out and (isinstance(out[key], bool) or not isinstance(out[key], int) or out[key] < 0):
            problems.append(f"task {key} must be a non-negative int")
    if out["dataset"] in LR_DATASETS and "rep" not in out:
        problems.append("Pima/Debrecen tasks name their outer repetition 'rep'")
    if not isinstance(out["run_tag"], str) or not out["run_tag"] or "|" in out["run_tag"]:
        problems.append("run_tag must be a non-empty string without '|'")
    if "seed_tag" in out and (not isinstance(out["seed_tag"], str) or not out["seed_tag"] or "|" in out["seed_tag"]
                              or out["seed_tag"] == out["run_tag"]):
        problems.append("seed_tag must be a non-empty string without '|' other than run_tag")
    eps = out["epsilon"]
    if eps is not None and (isinstance(eps, bool) or not isinstance(eps, (int, float)) or eps <= 0):
        problems.append("task epsilon must be positive or None (non-private)")
    if "attack" in out and not isinstance(out["attack"], str):
        problems.append("task attack must be a string")
    if problems:
        raise ConfigError(problems)
    if isinstance(eps, int):
        out["epsilon"] = float(eps)
    if (any(k in out for k in EVALUATION_FIELDS) or out["run_tag"].startswith(SEED_ROOT_PREFIX)
            or str(out.get("seed_tag", "")).startswith(SEED_ROOT_PREFIX)):
        from . import seeds as evaluation_seeds   # imported here: evaluation_seeds imports this module
        problems = evaluation_seeds.task_problems(out)
        if problems:
            raise ConfigError(problems)
    return out


def task_id(task):
    t = normalize_task(task)
    digest = hashlib.sha256(canonical_json({"schema": TASK_SCHEMA, "task": t}).encode("utf-8")).hexdigest()[:20]
    stage = STAGE_LABEL.get(t["stage"], t["stage"])
    return f"{t['dataset']}-{t['arm']}-{stage}-f{t['fold']}-b{t['block']}-{digest}"


def seed_from_string(text):
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def seed_view(task):
    """The task as its seeds and keyed noise streams see it: a task with 'seed_tag' becomes the same task under run
    tag seed_tag, without the field; an attacked unit loses its 'attack' field, so it draws the
    clean fit's seeds and noise (clean and attacked runs share noise streams, Section 5.3); 'draw' stays. Any other task is returned normalized and unchanged."""
    t = normalize_task(task)
    if "seed_tag" not in t and "attack" not in t:
        return t
    out = {k: v for k, v in t.items() if k not in ("seed_tag", "attack")}
    if "seed_tag" in t:
        out["run_tag"] = t["seed_tag"]
    return normalize_task(out)


def init_seed_string(task):
    t = seed_view(task)
    return INIT_SEED_FORMAT.format(root=t["run_tag"], dataset=t["dataset"], fold=t["fold"], block=t["block"])


def search_seed_string(task):
    t = seed_view(task)
    if t["dataset"] in LR_DATASETS:
        return SEARCH_SEED_FORMAT_REPEATED.format(root=t["run_tag"], dataset=t["dataset"], rep=t["rep"], fold=t["fold"],
                                                  block=t["block"])
    return SEARCH_SEED_FORMAT.format(root=t["run_tag"], dataset=t["dataset"], fold=t["fold"])


def task_seeds(task):
    init, search = init_seed_string(task), search_seed_string(task)
    return {"init_string": init, "init": seed_from_string(init),
            "search_string": search, "search": seed_from_string(search)}


def check_config_for_task(task, config):
    """The configuration must be complete, resolved and belong to the task."""
    t = normalize_task(task)
    validate(config, resolved=True)
    problems = []
    for key in ("dataset", "arm", "stage"):
        if config[key] != t[key]:
            problems.append(f"task {key} '{t[key]}' differs from configuration {key} '{config[key]}'")
    if config["consent"]["on"] and config["consent"]["scenario"] != t["scenario"]:
        problems.append(f"task scenario {t['scenario']} differs from configuration scenario {config['consent']['scenario']}")
    expected_eps = config["accounting"]["epsilon"] if config["record_clipping"]["private"] else None
    if t["epsilon"] != expected_eps:
        problems.append(f"task epsilon {t['epsilon']} differs from configuration epsilon {expected_eps}")
    if problems:
        raise ConfigError(problems)
    return t


# ---------------------------------------------------------------------------
# File writing
# ---------------------------------------------------------------------------

SHARING_RETRY_SECONDS = 30.0   # bound on waiting out another process's open handle


def _sharing_retry(operation):
    """Run operation(), retrying a PermissionError for up to SHARING_RETRY_SECONDS. On Windows a
    rename over a file fails while another process holds it open without delete sharing (Python's open does
    not grant it), and an open can fail while the file is being replaced; both clear when the other handle
    closes, normally within milliseconds."""
    deadline, delay = time.monotonic() + SHARING_RETRY_SECONDS, 0.001
    while True:
        try:
            return operation()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.05)


def read_bytes_shared(path):
    """Read a file another process may be replacing."""
    return _sharing_retry(Path(path).read_bytes)


def _fsync_replace(tmp, target):
    _sharing_retry(lambda: os.replace(tmp, target))
    try:  # make the rename durable where the platform allows a directory handle
        fd = os.open(str(Path(target).parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_bytes_atomic(path, data, replace=False):
    """Write to a temporary name, fsync, then rename. Refuses an existing target unless replace=True."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(f"refusing to replace {path}")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_replace(tmp, path)
    except BaseException:   # a failed write leaves no temporary file behind
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def write_json_atomic(path, value, replace=False):
    write_bytes_atomic(path, (json.dumps(value, indent=1, sort_keys=True) + "\n").encode("utf-8"), replace=replace)


def create_exclusive_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=1, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _npz_bytes(arrays):
    import numpy as np  # imported here so this module loads without numpy for planning tools
    buffer = io.BytesIO()
    np.savez(buffer, **{k: np.asarray(v) for k, v in arrays.items()})
    return buffer.getvalue()


def paths(output, task):
    output, identity, stage = Path(output), task_id(task), normalize_task(task)["stage"]
    meta = output / "results" / stage / f"{identity}.json"
    return dict(identity=identity, meta=meta, arrays=meta.with_suffix(".npz"),
                task_status=output / "task_status" / f"{identity}.json",
                failure=output / "failures" / f"{identity}.json")


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def file_sha256(path):
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(read_bytes_shared(path)).hexdigest()


def _shortened(text, limit):
    """The last limit characters of text, marked; None stays None."""
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else SHORTENED_MARK + text[-limit:] if limit > 0 else SHORTENED_MARK


def execute_task(task, config, output, fit):
    """Run one fit under the rules of the module docstring. fit(task, config, seeds) -> (arrays: dict, metadata: dict)."""
    t = normalize_task(task)
    p = paths(output, t)
    if p["meta"].exists():
        return {"task": p["identity"], "reused": True}
    if p["arrays"].exists() or p["task_status"].exists() or p["failure"].exists():
        raise TaskRefused(f"task {p['identity']} started before without a result; it is never retried")
    check_config_for_task(t, config)
    seeds = task_seeds(t)
    create_exclusive_json(p["task_status"], {"state": "started", "task": t, "task_id": p["identity"],
                                        "config_sha256": config_sha256(config), "time": time.time()})
    started = time.perf_counter()
    try:
        arrays, metadata = fit(t, config, seeds)
    except Exception as error:  # recorded, never retried
        write_json_atomic(p["failure"], {"task": t, "task_id": p["identity"], "error": repr(error),
                                         "traceback": traceback.format_exc(), "time": time.time()})
        write_json_atomic(p["task_status"], {"state": "failed_after_start", "task": t, "task_id": p["identity"],
                                        "time": time.time()}, replace=True)
        return {"task": p["identity"], "failed": True}
    seconds = time.perf_counter() - started
    write_bytes_atomic(p["arrays"], _npz_bytes(arrays))
    record = dict(metadata)
    record.update(task=t, task_id=p["identity"], config=config, config_sha256=config_sha256(config),
                  seeds=seeds, array_sha256=file_sha256(p["arrays"]), seconds=seconds,
                  python=platform.python_version())
    write_json_atomic(p["meta"], record)
    write_json_atomic(p["task_status"], {"state": "completed", "task": t, "task_id": p["identity"],
                                    "metadata_sha256": file_sha256(p["meta"]),
                                    "array_sha256": record["array_sha256"], "time": time.time()}, replace=True)
    return {"task": p["identity"], "seconds": seconds}


def resolve_fit(name):
    module, _, function = name.partition(":")
    if not module or not function:
        raise ValueError("fit must be named 'module:function'")
    return getattr(importlib.import_module(module), function)


# ---------------------------------------------------------------------------
# Scores-only inner fits (Pima, Debrecen; item 7 of the module docstring)
# ---------------------------------------------------------------------------

INNER_SEARCH_SCHEMA = "fedsift-inner-search"
INNER_SEARCH_KEY = ("run_tag", "dataset", "arm", "stage", "scenario", "rep", "fold", "block", "epsilon")


def is_inner_search_task(task):
    """A Pima/Debrecen search-stage fit on one inner fold: the fits that record scores only."""
    t = normalize_task(task)
    return t["dataset"] in LR_DATASETS and t["stage"] == "search" and "inner" in t


def plain_value(value):
    """Receipts as canonical-JSON values: arrays keep dtype and shape, non-finite floats become strings."""
    if isinstance(value, dict):
        return {str(k): plain_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_value(v) for v in value]
    if hasattr(value, "dtype") and hasattr(value, "tolist"):   # numpy array or scalar, without importing numpy
        if getattr(value, "ndim", 0) == 0:
            return plain_value(value.item())
        return {"ndarray": str(value.dtype), "shape": list(value.shape), "values": plain_value(value.tolist())}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": repr(value)}
    return value


def receipts_digest(receipts):
    """SHA-256 of a fit's receipts (every round's step, screen and curvature receipt) in canonical JSON."""
    text = json.dumps(plain_value(receipts), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


VALIDATION_ARRAYS = ("validation_row_ids", "validation_labels", "validation_probabilities")


class InnerFitFailure(ValueError):
    """An inner fit returned an incomplete or non-finite result."""


def inner_validation(arrays, metadata):
    """The inner-validation predictions and checks of one inner fit.

    The fit returns, beside 'receipts' in its metadata, the arrays VALIDATION_ARRAYS (one-dimensional, equal
    length: the row ids, binary labels and predicted probabilities of its inner-validation records) and
    may return 'communication' (int bytes) and the search.SCORE_FIELDS it computed itself. A reported
    score field that is not finite, or a probability that is not finite or lies outside [0, 1], makes the
    fit a failed fit (InnerFitFailure). Returns (validation tuple, communication)."""
    from .search import _finite_fields
    if "receipts" not in metadata:
        raise InnerFitFailure("an inner fit returns 'receipts'")
    if not _finite_fields(metadata):
        raise InnerFitFailure("an inner fit reported a non-finite score field")
    missing = [k for k in VALIDATION_ARRAYS if k not in arrays]
    if missing:
        raise InnerFitFailure(f"an inner fit returns its inner-validation predictions ({', '.join(VALIDATION_ARRAYS)})")
    values = []
    for k in VALIDATION_ARRAYS:
        a = arrays[k]
        a = a.tolist() if hasattr(a, "tolist") else list(a)
        if any(isinstance(v, (list, tuple)) for v in a):
            raise InnerFitFailure(f"{k} must be one-dimensional")
        values.append(a)
    if not len(values[0]) == len(values[1]) == len(values[2]) or not values[0]:
        raise InnerFitFailure("the inner-validation arrays are empty or differ in length")
    probabilities = [float(p) for p in values[2]]
    if any(not math.isfinite(p) or p < 0.0 or p > 1.0 for p in probabilities):
        raise InnerFitFailure("an inner-validation probability is not finite or lies outside [0, 1]")
    communication = metadata.get("communication")
    if communication is not None:
        if isinstance(communication, bool) or float(communication) != int(communication):
            raise InnerFitFailure("communication is an exact number of bytes")
        communication = int(communication)
    return (values[0], values[1], probabilities), communication


def run_inner_fit(task, config, fit):
    """Run one inner fit and keep its score fields, receipts digest and (in memory only) its inner-validation
    predictions; its arrays are dropped and no per-fit file is written.
    fit(task, config, seeds) -> (arrays, metadata) as for execute_task, with the requirements of
    inner_validation. A fit that raises or fails those checks is recorded as failed and never retried.
    The returned row holds 'validation' (the predictions) for the combine; execute_inner_search drops it
    before anything is written."""
    from .search import SCORE_FIELDS, _score_fields
    t = normalize_task(task)
    if not is_inner_search_task(t):
        raise ConfigError(["scores-only recording is for Pima/Debrecen search fits on an inner fold"])
    check_config_for_task(t, config)
    seeds = task_seeds(t)
    started = time.perf_counter()
    try:
        arrays, metadata = fit(t, config, seeds)
        validation, communication = inner_validation(arrays, metadata)
        row = _score_fields(metadata)
        row["communication"] = communication
        row["receipts_digest"] = receipts_digest(metadata["receipts"])
        failure = None
    except BaseException as error:  # recorded, never retried
        row = dict.fromkeys(SCORE_FIELDS)
        row["receipts_digest"] = None
        validation = None
        failure = {"error": _shortened(repr(error), INNER_FAILURE_TEXT),
                   "exception_class": _shortened(type(error).__name__, INNER_FAILURE_TEXT),
                   "traceback": _shortened(traceback.format_exc(), INNER_FAILURE_TEXT)}
    row.update(task_id=task_id(t), candidate=t["candidate"], inner=t["inner"], config_sha256=config_sha256(config),
               seconds=time.perf_counter() - started, failure=failure, validation=validation)
    return row


def inner_common_config(config):
    """The part of one candidate's inner-fit configuration that is the same on every inner fold,
    the configuration with its calibration-resolved fields (public_reference.calibration_resolved_fields: the server
    learning rate when the calibration chooses it) set to None. Each inner fold's calibration reads that fold's
    training part, so those fields may differ between folds."""
    from .public_reference import without_calibration_fields
    return without_calibration_fields(config)


def _inner_search_plan(jobs):
    """Check the (task, config) jobs of one search and return its key, identity and fit grid. The configurations
    of one candidate may differ across its inner folds only in the calibration-resolved fields."""
    if not jobs:
        raise ConfigError(["an inner search needs jobs"])
    grid, key = {}, None
    for task, config in jobs:
        t = normalize_task(task)
        if not is_inner_search_task(t):
            raise ConfigError([f"task {task_id(t)} is not a Pima/Debrecen inner search fit"])
        check_config_for_task(t, config)
        k = {f: t.get(f) for f in INNER_SEARCH_KEY}
        if key is None:
            key = k
        elif k != key:
            raise ConfigError(["the jobs of one inner search share run tag, dataset, arm, scenario, rep, fold, "
                               "block and epsilon"])
        cell = (t["candidate"], t["inner"])
        if cell in grid:
            raise ConfigError([f"candidate {cell[0]} inner fold {cell[1]} appears twice"])
        grid[cell] = (t, config)
    candidates = sorted({c for c, _ in grid})
    inner_folds = sorted({i for _, i in grid})
    if candidates != list(range(len(candidates))) or len(grid) != len(candidates) * len(inner_folds):
        raise ConfigError(["an inner search fits candidates 0..n-1, each on every inner fold"])
    for c in candidates:   # each inner fold's calibration fills that fold's server learning rate
        if len({config_sha256(inner_common_config(grid[(c, i)][1])) for i in inner_folds}) != 1:
            raise ConfigError([f"candidate {c} has configurations on its inner folds that differ beyond the "
                               "calibration-resolved fields (the server learning rate)"])
    digest = hashlib.sha256(canonical_json({"schema": INNER_SEARCH_SCHEMA, "key": key,
                                            "tasks": sorted(task_id(t) for t, _ in grid.values())}).encode("utf-8"))
    identity = (f"{key['dataset']}-{key['arm']}-innersearch-r{key['rep']}-f{key['fold']}-b{key['block']}-"
                f"{digest.hexdigest()[:20]}")
    return key, identity, grid, candidates, inner_folds


def inner_search_paths(output, jobs):
    _, identity, _, _, _ = _inner_search_plan(jobs)
    output = Path(output)
    return dict(identity=identity, task_status=output / "task_status" / f"{identity}.json",
                record=output / "inner_searches" / f"{identity}.json",
                failure=output / "failures" / f"{identity}.json")


def execute_inner_search(jobs, output, fit, combine):
    """Run one Pima/Debrecen inner cross-validation search (item 7 of the module docstring).

    jobs: (task, config) for every candidate index 0..n-1 on every inner fold, each config the search view of its
    candidate. combine(rows) -> score fields of one candidate from its inner rows (search.run_inner_cv_search; the
    evaluation campaigns use search.pooled_oof_metrics, the pooled out-of-fold metrics of Section 4.5). A search without a selection is recorded and never retried.
    Returns completion and failure counts only."""
    from .search import InnerSearchFailure, SearchError, run_inner_cv_search
    key, identity, grid, candidates, inner_folds = _inner_search_plan(jobs)
    p = inner_search_paths(output, jobs)
    if p["record"].exists():
        return {"search": identity, "reused": True}
    if p["task_status"].exists() or p["failure"].exists():
        raise TaskRefused(f"search {identity} started before without a result; it is never retried")
    task_ids = [task_id(grid[(c, i)][0]) for c in candidates for i in inner_folds]
    create_exclusive_json(p["task_status"], {"state": "started", "kind": "inner_search", "search_id": identity, "key": key,
                                        "fits": len(task_ids), "task_ids": task_ids, "time": time.time()})
    started = time.perf_counter()
    fits = []

    def run_inner(index, inner):
        row = run_inner_fit(*grid[(index, inner)], fit)
        fits.append(row)
        return row

    try:
        selected, rows, _ = run_inner_cv_search(len(candidates), inner_folds, run_inner, combine)
        search_failure = None
    except InnerSearchFailure as error:   # no selection; recorded, never retried
        selected, rows, search_failure = None, error.rows, repr(error)
    except SearchError as error:
        selected, rows, search_failure = None, None, repr(error)
    for r in fits:
        r.pop("validation", None)          # the predictions never reach a file
        if r["failure"] is None and not _finite_score_row(r):
            r["failure"] = {"error": "InnerFitFailure('an inner fit reported a non-finite score field')",
                            "exception_class": "InnerFitFailure", "traceback": None}
    failed = [r for r in fits if r["failure"] is not None]
    # a candidate's SHA-256 is that of its configuration on the first inner fold
    configs = {c: config_sha256(grid[(c, inner_folds[0])][1]) for c in candidates}
    record = dict(schema=INNER_SEARCH_SCHEMA, search_id=identity, key=key,
                  inner_folds=inner_folds, candidate_config_sha256=[configs[c] for c in candidates],
                  inner_fits=fits, candidate_rows=rows, selected=selected,
                  selected_config_sha256=None if selected is None else configs[selected],
                  failed_task_ids=[r["task_id"] for r in failed],
                  search_failure=search_failure, seconds=time.perf_counter() - started,
                  python=platform.python_version())
    write_json_atomic(p["record"], plain_value(record))
    if failed or search_failure:
        write_json_atomic(p["failure"], {"search_id": identity, "search_failure": search_failure,
                                         "failed_fits": [{"task_id": r["task_id"], **r["failure"]} for r in failed],
                                         "time": time.time()})
    entry = {"state": "completed", "kind": "inner_search", "search_id": identity, "key": key,
             "record_sha256": file_sha256(p["record"]), "fits": len(fits),
             "failed_task_ids": [r["task_id"] for r in failed],
             "search_failed": search_failure is not None, "selected": selected,
             "selected_config_sha256": record["selected_config_sha256"], "time": time.time()}
    write_json_atomic(p["task_status"], entry, replace=True)
    return {"search": identity, "fits": len(fits), "failed": len(failed), "search_failed": search_failure is not None}


def _finite_score_row(row):
    from .search import _finite_fields
    return _finite_fields(row)


