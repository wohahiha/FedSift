from __future__ import annotations
from fedsift.paths import RESOURCE_ROOT, REPOSITORY_ROOT, WORKSPACE_ROOT, study_output

import copy
import hashlib
import json
import os
from pathlib import Path

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

ROOT = WORKSPACE_ROOT
OUT = study_output('mechanism_study')
CODE = REPOSITORY_ROOT

from fedsift.record_io import digest, file_hash, now, read, save

STUDY = 'fedsift_loop_20260928_v1'
DATASETS = ('pima', 'debrecen')
RULES = ('full', 'simple', 'sift')
DEV_SEEDS = (101, 211, 307)
CHECK_SEEDS = (401, 503, 607)

def seed_for(*parts):
    return int(digest([STUDY, *parts])[:8], 16)

def protocol():
    p = json.loads((RESOURCE_ROOT / 'configs/training.json').read_text(encoding='utf-8'))
    p.update(study=STUDY, datasets=list(DATASETS), outer_repeats=[0],
             candidate_count=96, hpo_seeds=list(DEV_SEEDS), check_seeds=list(CHECK_SEEDS),
             formal_seeds=[seed_for('confirmation-noise', i) for i in range(10)],
             worker_limit=4, noise_mode='scoped_v1', main_epsilon=8,
             minimum_free_gib=3, resume_free_gib=4)
    return p

def sources():
    from fedsift.source_integrity import source_manifest
    return source_manifest()

def protect():
    from fedsift.source_integrity import source_manifest
    return source_manifest()

def project(cfg, rule):
    c = copy.deepcopy(cfg)
    if rule == 'full':
        c.pop('control_rule', None)
        c.pop('sift', None)
    elif rule == 'simple':
        c.pop('sift', None)
        c['control_rule'].update(name='public_argmin_mean_logloss', tie_break='larger_step', safety_margin='none')
    elif rule != 'sift':
        raise ValueError(rule)
    return c

def changed(cfg, **values):
    c = copy.deepcopy(cfg)
    c.setdefault('research', {}).update(values)
    # Canonical zero/default settings reuse identical executable configurations.
    defaults = dict(clip_norm=1.0, l2=0.0, gamma=0.0, relative_floor=0.0, clip_only=False)
    for k, v in defaults.items():
        if c['research'].get(k) == v:
            c['research'].pop(k)
    if c['research'].get('gamma', 0) == 0:
        c['research'].pop('relative_floor', None)
    if not c['research']:
        c.pop('research')
    return c

def freeze(path, content):
    if path.exists():
        if read(path) != content:
            raise ValueError(f'Frozen artifact differs: {path}')
    else:
        save(path, content)

def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
