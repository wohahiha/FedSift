from __future__ import annotations
from fedsift.paths import REPOSITORY_ROOT, WORKSPACE_ROOT, study_output

import copy
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = WORKSPACE_ROOT
CODE = REPOSITORY_ROOT
OUT = Path(os.environ.get('PSG_OUTPUT', study_output('public_information')))
OLD = study_output('mechanism_validation')
STUDY = 'fedsift_psg_20260929_v3'
TASKS = ('pima','debrecen')
RULES = ('full','simple','sift')
ALL_RULES = (*RULES,'dp_fedavg','dp_fedadam','dp_fedyogi')

def now(): return datetime.now(timezone.utc).isoformat()
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()
def read(path):
    for attempt, delay in enumerate((.05, .1, .2, .4, 0)):
        try:
            payload=Path(path).read_text(encoding='utf-8-sig')
            break
        except OSError as exc:
            if exc.errno not in (2, 61) or attempt == 4:
                raise
            time.sleep(delay)
    value=json.loads(payload)
    if isinstance(value,dict) and 'content_sha256' in value:
        if digest(value['content']) != value['content_sha256']: raise ValueError('Artifact hash mismatch: '+str(path))
        return value['content']
    return value
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(dict(content_sha256=digest(value),content=value),ensure_ascii=False,allow_nan=False,separators=(',',':')))
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def freeze(path,value):
    if Path(path).exists():
        if read(path)!=value: raise ValueError('Frozen artifact differs: '+str(path))
    else:save(path,value)
def textfile(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(value,encoding='utf-8')
def event(kind,**detail):
    path=OUT/'events.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(at=now(),event=kind,**detail),ensure_ascii=False)+'\n')
def seed(*parts):return int(digest([STUDY,*parts])[:8],16)
DEV=tuple(seed('DEV',i) for i in range(3))
CHECK=tuple(seed('CHECK',i) for i in range(3))
CONFIRM=tuple(seed('CONFIRM',i) for i in range(10))
def protocol():
    p=copy.deepcopy(read(OLD/'protocol.json'))
    p.pop('worker_limit',None)
    p.update(study=STUDY,hpo_seeds=list(DEV),check_seeds=list(CHECK),formal_seeds=list(CONFIRM),
             worker_policy='elastic_per_node',minimum_free_gib=3,resume_free_gib=4,
             allocation_reserve_gib=4,memory_multiplier=1.3,heartbeat_seconds=15,lease_seconds=120,
             node_probe_seconds=60,capacity_review_seconds=300,main_epsilon=8,
             primary_loss='probability_clipped_1e-7',noise_mode='scoped_v1')
    return p
def resolve_history(path):
    path=str(path)
    if path.startswith('/mnt/d/') and os.name=='nt':return Path('D:/'+path[7:])
    marker='/output/'
    if marker in path:return ROOT/'output'/path.split(marker,1)[1]
    return Path(path)
def scopes(repeats=(0,)):
    return [f'{ds}/{r}/{f}' for ds in TASKS for r in repeats for f in range(5)]
def changed(cfg,**fields):
    result=copy.deepcopy(cfg);result.setdefault('research',{}).update(fields);return result
def recipe(cfg,**fields):
    result=copy.deepcopy(cfg);result.setdefault('psg',{}).update(fields);return canonical(result)
def canonical(cfg):
    cfg=copy.deepcopy(cfg)
    p=cfg.get('psg',{})
    public=p.get('public',{})
    for key,value in (('prep','P'),('ctrl','P'),('decomposition','pipeline'),('robust',False)):
        if public.get(key)==value:public.pop(key,None)
    if 'control_rule' not in cfg:
        public.pop('ctrl',None);p.pop('line',None)
    if p.get('geometry',{}).get('kind')=='identity':p.pop('geometry',None)
    for key in ('public','line'):
        if p.get(key)=={}:p.pop(key,None)
    if not p:cfg.pop('psg',None)
    return cfg
def distinct(configs):return list({digest(canonical(c)):canonical(c) for c in configs}.values())
def project(cfg,rule):
    cfg=copy.deepcopy(cfg)
    if rule=='full':cfg.pop('control_rule',None);cfg.pop('sift',None)
    elif rule=='simple':
        cfg.pop('sift',None)
        cfg['control_rule'].update(name='public_argmin_mean_logloss',tie_break='larger_step',safety_margin='none')
    return cfg
def source_manifest():
    from fedsift.source_integrity import source_manifest
    return source_manifest()
def assert_sources(manifest):
    from fedsift.source_integrity import assert_sources as verify
    verify(manifest)
def parents():
    pools=read(OLD/'selected/C_retuned_dev.json')['pools']
    return {f'{s}/{r}':canonical(pools[f'{s}/C_{r}_11'][0]) for s in scopes() for r in ALL_RULES}
