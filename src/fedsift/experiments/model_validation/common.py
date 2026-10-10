from fedsift.paths import study_output
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from fedsift.experiments.public_information_study.common import ROOT, read, save, freeze, digest, file_hash, now

OUTPUT = study_output('model_validation')
PARENT = study_output('public_information')
STUDY = 'fedsift_final_model_validation_20261009'
FAMILY = {'pima': 'P_sift', 'debrecen': 'comb_PLG_101_sift'}

def attack_seed(data, purpose):
    return int(digest([STUDY, purpose, data['dataset'], data['outer_repeat'], data['outer_fold']])[:8], 16)

def event(kind, **details):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'events.jsonl').open('a', encoding='utf-8') as handle:
        import json
        handle.write(json.dumps(dict(at=now(), event=kind, **details), ensure_ascii=False) + '\n')
