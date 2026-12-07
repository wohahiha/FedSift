"""Seeds of the evaluation, derived from one seed root.

Seed root. constants.EVALUATION_SEED_ROOT (64 lowercase hex, H) is the evaluation's only seed. It enters every seed
through one run tag, the seed root R = constants.SEED_ROOT_PREFIX + H (root_tag). Every evaluation campaign carries seed_tag = R, so all
campaigns of a dataset (every epsilon, the controls, the consent scenarios, the attacks) share one set of block seeds,
while their own run tags (protocol.campaign_tag) keep node identities apart. The seed strings are the runner's:

  initialization   fedsift-init|R|<dataset>|fold<f>|block<b>
  search           fedsift-search|R|<dataset>|fold<f>                      (Clinical, Survey)
                   fedsift-search|R|<dataset>|rep<r>|fold<f>|block<b>      (Pima, Debrecen; the three repetitions of
                                                                            fold f share block b's initialization)

and the seed is the first 8 bytes of the string's SHA-256, read big-endian (runner.seed_from_string). MLP client noise and
calibration noise follow from the task's seed view (noise.noise_key, fits.calibration_noise_key), LR noise from the
gaussian_noise_v1 scope with study = R and seed = block (fits.lr_noise_scope). Bootstrap and attack seeds follow the
same 8-byte rule:

  record-group bootstrap    fedsift-bootstrap|R|<dataset>|record_group   (one per dataset, and one for BRFSS 2025)
  attack-interval bootstrap fedsift-bootstrap|R|<dataset>|attack
  attack study              fedsift-attack|R   (passed as `study` to attacks.attack_seed)

A bootstrap seed names no arm, block, repetition or fold: one resampling serves every arm, block, repetition and fold,
so all comparisons of a dataset are resampled together.

Task checks (runner.normalize_task calls task_problems for tags under a seed root and for the task fields 'draw' and
'attack'): a campaign tag must take its own seed root as seed_tag, a seed root must be a whole 64-hex root, and 'draw'
and 'attack' exist on formal tasks under a seed root only. design_checked reads the evaluation design file after
checking its SHA-256 against constants.DESIGN_SHA256, and refuse_test_hooks keeps the fit entries' test hooks away from
every evaluation command.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import runner as RU
from . import protocol as P
from .config import canonical_json
from .package_files import resource
from .constants import (ATTACK_STUDY_FORMAT, BOOTSTRAP_PURPOSE_ATTACK, BOOTSTRAP_PURPOSE_RECORD_GROUP, BOOTSTRAP_SEED_FORMAT,
                        DESIGN_SHA256, EVALUATION_SEED_ROOT, INIT_SEED_FORMAT, SEARCH_SEED_FORMAT,
                        SEARCH_SEED_FORMAT_REPEATED, SEED_ROOT_PREFIX)

HEX = "0123456789abcdef"
SEED_ROWS_SCHEMA = "fedsift-seed-rows"
SEED_ROW_COLUMNS = ("run_tag", "dataset", "kind", "rep", "fold", "block", "seed_string", "seed_uint64", "seed_hex")
# the fit entries' test hooks (fits.TEST_SOURCE_ENV, fits.TEST_RECORDS_ENV); written out so this module does not
# import fits (tests/test_seeds.py checks the names)
TEST_HOOK_ENVS = ("FEDSIFT_ENTRIES_TEST_SOURCE", "FEDSIFT_ENTRIES_TEST_RECORDS")
BOOTSTRAP_DATASETS = {BOOTSTRAP_PURPOSE_RECORD_GROUP: P.DATASETS + (P.BRFSS2025,), BOOTSTRAP_PURPOSE_ATTACK: P.DATASETS}


class SeedInputError(ValueError):
    """An evaluation input (seed root, design file, environment) is refused; nothing is planned or run."""


# ---------------------------------------------------------------------------
# Seed root
# ---------------------------------------------------------------------------

def _is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in HEX for c in value)


def check_seed_root(seed_root=EVALUATION_SEED_ROOT):
    """The seed root's hash part itself: 64 lowercase hex characters (the form partitions.check_seed_root_sha256
    checks)."""
    if not _is_hash(seed_root):
        raise SeedInputError("the seed root hash must be 64 lowercase hex characters")
    return seed_root


def root_tag(seed_root=EVALUATION_SEED_ROOT):
    """The seed root R = SEED_ROOT_PREFIX + H."""
    return SEED_ROOT_PREFIX + check_seed_root(seed_root)


def seed_root_of(tag):
    """The hash part H of a seed root SEED_ROOT_PREFIX + H, else None (a campaign tag, which continues with '-...', is
    not a root)."""
    if not isinstance(tag, str) or not tag.startswith(SEED_ROOT_PREFIX):
        return None
    rest = tag[len(SEED_ROOT_PREFIX):]
    return rest if _is_hash(rest) else None


def _tag_seed_root(tag):
    """The hash part H a run tag starts with (the seed root itself, or the seed root followed by '-...'), else
    None."""
    if not isinstance(tag, str) or not tag.startswith(SEED_ROOT_PREFIX):
        return None
    head = tag[len(SEED_ROOT_PREFIX):len(SEED_ROOT_PREFIX) + 64]
    if not _is_hash(head) or tag[len(SEED_ROOT_PREFIX) + 64:len(SEED_ROOT_PREFIX) + 65] not in ("", "-"):
        return None
    return head


def is_evaluation_task(task):
    """True when the task's seed view runs under a seed root (runner.seed_view(task)['run_tag'] is a seed root)."""
    return seed_root_of(RU.seed_view(task)["run_tag"]) is not None


def task_problems(t):
    """Problems of a normalized task's evaluation fields ('draw', 'attack') and seed-root tags (called by
    runner.normalize_task). t is the normalized dictionary before the seed view is taken."""
    problems = []
    run_tag, seed_tag = t["run_tag"], t.get("seed_tag")
    view_tag = seed_tag if seed_tag is not None else run_tag
    evaluation = seed_root_of(view_tag) is not None
    if run_tag.startswith(SEED_ROOT_PREFIX):
        own = _tag_seed_root(run_tag)
        if own is None:
            problems.append(f"run tag {run_tag} does not start with a whole seed root ({SEED_ROOT_PREFIX}<64 hex>)")
        elif (seed_tag is None and run_tag != SEED_ROOT_PREFIX + own) or (seed_tag is not None and seed_tag != SEED_ROOT_PREFIX + own):
            problems.append(f"run tag {run_tag} must take its seed root {SEED_ROOT_PREFIX + own} as seed_tag")
    if seed_tag is not None and seed_tag.startswith(SEED_ROOT_PREFIX):
        if seed_root_of(seed_tag) is None:
            problems.append(f"seed_tag {seed_tag} is not a whole seed root ({SEED_ROOT_PREFIX}<64 hex>)")
        elif not run_tag.startswith(seed_tag + "-"):
            problems.append(f"run tag {run_tag} does not belong to seed root {seed_tag}")
    if "draw" in t:
        draw = t["draw"]
        if isinstance(draw, bool) or not isinstance(draw, int):
            problems.append("task draw must be an int")
        elif not evaluation or t["stage"] != "formal":
            problems.append("task draw exists on formal evaluation tasks only")
        else:
            count = P.draws(t["dataset"], t["arm"])
            if count < 2 or not 0 <= draw < count:
                problems.append(f"task draw {draw} is not one of the {count} draws of {t['arm']} on {t['dataset']}")
    if "attack" in t:
        if not evaluation or t["stage"] != "formal":
            problems.append("task attack exists on formal evaluation tasks only")
        elif t["attack"] not in P.attack_units():
            problems.append(f"task attack {t['attack']!r} is not an attack unit (protocol.attack_units)")
    return problems


# ---------------------------------------------------------------------------
# Seed rows, bootstrap and attack seed strings
# ---------------------------------------------------------------------------

def _seed_row(run_tag, dataset, kind, rep, fold, block, text):
    seed = RU.seed_from_string(text)
    return dict(run_tag=run_tag, dataset=dataset, kind=kind, rep="" if rep is None else str(rep), fold=str(fold),
                block="" if block is None else str(block), seed_string=text, seed_uint64=str(seed),
                seed_hex=f"{seed:016x}")


def seed_rows(root, dataset, folds, blocks, reps=None):
    """The seed rows of run tag `root` (root_tag(H)) for one dataset, in SEED_ROW_COLUMNS: the initialization rows
    (fold, then block), then the search rows (Clinical/Survey per fold; Pima/Debrecen per repetition, fold and block),
    as strings (empty rep/block where the seed string has none). Returns (rows, SHA-256 of the canonical JSON of
    {schema, rows}); the seed strings are runner.init_seed_string/search_seed_string."""
    if not isinstance(root, str) or not root or "|" in root:
        raise SeedInputError("the seed run tag must be a non-empty string without '|'")
    if dataset not in P.DATASETS:
        raise SeedInputError(f"unknown dataset {dataset}")
    folds = [int(f) for f in folds]
    if isinstance(blocks, bool) or not isinstance(blocks, int) or blocks < 1:
        raise SeedInputError("blocks must be a positive int (blocks 0 .. blocks-1)")
    lr = dataset in P.LR_DATASETS
    if lr:
        reps = list(P.LR_REPS if reps is None else (int(r) for r in reps))
    elif reps is not None:
        raise SeedInputError("Clinical/Survey seed strings have no repetition")
    rows = []
    for fold in folds:
        for block in range(blocks):
            rows.append(_seed_row(root, dataset, "init", None, fold, block,
                                  INIT_SEED_FORMAT.format(root=root, dataset=dataset, fold=fold, block=block)))
    if lr:
        for rep in reps:
            for fold in folds:
                for block in range(blocks):
                    rows.append(_seed_row(root, dataset, "search", rep, fold, block,
                                          SEARCH_SEED_FORMAT_REPEATED.format(root=root, dataset=dataset, rep=rep,
                                                                             fold=fold, block=block)))
    else:
        for fold in folds:
            rows.append(_seed_row(root, dataset, "search", None, fold, None,
                                  SEARCH_SEED_FORMAT.format(root=root, dataset=dataset, fold=fold)))
    digest = hashlib.sha256(canonical_json({"schema": SEED_ROWS_SCHEMA, "rows": rows}).encode("utf-8")).hexdigest()
    return rows, digest


def bootstrap_seed_string(seed_root, dataset, purpose):
    """fedsift-bootstrap|R|<dataset>|<purpose>: one string per (dataset, purpose), with no arm, block, repetition or
    fold. purpose in protocol.BOOTSTRAP_PURPOSES; brfss2025 (the 2025 survey) takes record_group only."""
    if purpose not in P.BOOTSTRAP_PURPOSES:
        raise SeedInputError(f"unknown bootstrap purpose {purpose}")
    if dataset not in BOOTSTRAP_DATASETS[purpose]:
        raise SeedInputError(f"no {purpose} bootstrap on {dataset}")
    return BOOTSTRAP_SEED_FORMAT.format(root=root_tag(seed_root), dataset=dataset, purpose=purpose)


def bootstrap_seed(seed_root, dataset, purpose):
    return RU.seed_from_string(bootstrap_seed_string(seed_root, dataset, purpose))


def attack_study(seed_root):
    """The attack study string fedsift-attack|R, passed as `study` to attacks.attack_seed, which adds purpose,
    dataset, repetition and fold."""
    return ATTACK_STUDY_FORMAT.format(root=root_tag(seed_root))


# ---------------------------------------------------------------------------
# Evaluation design and test hooks
# ---------------------------------------------------------------------------

DESIGN_FILE = resource("design.json")


def design_checked(path=None, want=DESIGN_SHA256):
    """The evaluation design file (block counts and analysis margins; the packaged resources/design.json unless `path`
    names another) after its SHA-256 check against `want` (constants.DESIGN_SHA256) and its schema check
    (protocol.DESIGN_SCHEMA)."""
    payload = Path(path or DESIGN_FILE).read_bytes()
    if hashlib.sha256(payload).hexdigest() != want:
        raise SeedInputError(f"the design file's SHA-256 differs from {want}")
    design = json.loads(payload.decode("utf-8"))
    if not isinstance(design, dict) or design.get("schema") != P.DESIGN_SCHEMA:
        raise SeedInputError(f"the design file's schema is not {P.DESIGN_SCHEMA}")
    return design


def refuse_test_hooks():
    """An evaluation command refuses to start while either fit-entry test hook is set: the hooks replace the dataset
    records with synthetic ones and exist for the tests only."""
    present = [name for name in TEST_HOOK_ENVS if name in os.environ]
    if present:
        raise SeedInputError(f"the evaluation refuses to run with {', '.join(present)} set (test hooks)")


__all__ = ["SEED_ROOT_PREFIX", "SeedInputError", "check_seed_root", "root_tag", "seed_root_of", "is_evaluation_task", "task_problems",
           "seed_rows", "bootstrap_seed", "bootstrap_seed_string", "attack_study", "design_checked", "refuse_test_hooks"]
