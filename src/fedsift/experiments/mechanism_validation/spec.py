from __future__ import annotations
from fedsift.paths import study_output
import copy
from pathlib import Path
from fedsift.experiments.mechanism_study.common import ROOT, CODE, read, save, freeze, digest, file_hash, now, changed, protect
from fedsift.experiments.mechanism_study.kernel import validate_data

OLD=study_output('mechanism_study')
OUT=study_output('mechanism_validation')
STUDY='fedsift_followup_20260928_v2'
DEV=(701,809,907)
CHECK=(1009,1103,1201)
TASKS=('pima','debrecen')
RULES=('full','simple','sift')
C_RULES=(*RULES,'dp_fedavg','dp_fedadam','dp_fedyogi')
COHORTS=('dev','subset0','subset1','subset2')

def protocol():
    p=copy.deepcopy(read(OLD/'protocol.json'))
    p.update(study=STUDY,hpo_seeds=list(DEV),check_seeds=list(CHECK),worker_limit=4)
    return p

def scope_keys():
    return [f'{ds}/0/{fold}' for ds in TASKS for fold in range(5)]

def source_manifest():
    from fedsift.source_integrity import source_manifest as collect
    return collect()

def assert_sources():
    from fedsift.source_integrity import assert_sources as verify
    verify(read(OUT / "source_freeze.json"))

def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'registration.json').exists():
        save(OUT/'registration.json',dict(at=now(),authorization='User requested further full exploration and algorithm/paper adoption decisions',
            prior_confirmation_already_observed=True,plan_sha256=digest(protocol()),no_online_manuscript_changes=True))
    freeze(OUT/'protocol.json',protocol())
    freeze(OUT/'source_freeze.json',source_manifest())
    freeze(OUT/'protected_before.json',protect())
    baseline_files=['confirmation_freeze.json','completion.json','A_frozen_parents.json','BC_selected.json','data_paths_with_subsets.json','final_audit/final_review.json']
    freeze(OUT/'v1_input_freeze.json',{p:file_hash(OLD/p) for p in baseline_files})
    oldpaths=read(OLD/'data_paths_with_subsets.json');paths={}
    for key,path in oldpaths.items():
        d=copy.deepcopy(read(path));d['study']=STUDY+'/development'
        d['supplementary_origin']=dict(v1_data_sha256=digest(read(path)),v1_path=str(path))
        validate_data(d)
        newpath=OUT/'prepared'/(key.replace('/','_')+'.json')
        freeze(newpath,d);paths[key]=str(newpath)
    freeze(OUT/'data_paths.json',paths)
    for ds in TASKS:
        for fold in range(5):
            for inner in range(3):
                base=read(paths[f'dev/{ds}/0/{fold}/{inner}'])
                for subset in range(3):
                    d=read(paths[f'subset{subset}/{ds}/0/{fold}/{inner}'])
                    assert d['initial_parameters']==base['initial_parameters'] and d['preprocessing']==base['preprocessing']
                    for name,role in base['roles'].items():
                        if not name.startswith('client_'):assert d['roles'][name]==role
                        else:assert set(d['roles'][name]['row_ids'])<set(role['row_ids'])
    # Accountants are independent of study IDs and training subset sizes. Reuse
    # only the complete original objects, under their exact shape/epsilon keys.
    if not (OUT/'accounting.json').exists():
        save(OUT/'accounting.json',read(OLD/'accounting.json'))
        freeze(OUT/'accounting_origin.json',dict(path=str(OLD/'accounting.json'),sha256=file_hash(OLD/'accounting.json'),rule='Exact complete accounting histories; no scale-equivalence cache reuse'))
    return paths

def hypothesis(question,change,refute,next_steps):
    return dict(question=question,parent='V1 development-selected configuration, never selected anew on V1 outer losses',
                changed_factors=change,expected_observables=['native log loss','six auxiliary metrics','clipping and moment diagnostics','per-record paired losses'],
                refutation=refute,next_steps=next_steps,study=STUDY,
                interpretation='Supplementary research designed after V1 confirmation was observed; no new patient validation')

def c_pools():
    parents=read(OLD/'A_frozen_parents.json')['parents'];chosen=read(OLD/'BC_selected.json')['pools']
    mechanisms={};centers={}
    for scope in scope_keys():
        for rule in C_RULES:
            a=parents[f'{scope}/{rule}'];joint=chosen[f'{scope}/C_{rule}_grid'][0]
            control=chosen[f'{scope}/C_{rule}_base'][0]
            r=joint.get('research',{});clip=r.get('clip_norm',1.);lam=r.get('l2',0.)
            for cell in ('00','10','01','11'):
                values=dict(clip_norm=clip if cell[0]=='1' else 1.,l2=lam if cell[1]=='1' else 0.,gamma=0,relative_floor=0)
                family=f'{scope}/C_{rule}_{cell}'
                mechanisms[family]=[changed(a,**values)]
                centers[family]=[changed(control,**values),changed(joint,**values)]
    return mechanisms,centers
