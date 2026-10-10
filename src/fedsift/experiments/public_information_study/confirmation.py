from __future__ import annotations
import itertools
import numpy as np
from scipy.stats import qmc
from .common import *
from .catalog import best,scale,boundary
from fedsift.experiments.mechanism_study.space import roster

METHODS=dict(full='time_dpfedadam',simple='public_argmin_time_dpfedadam',sift='fedsift',dp_fedavg='dp_fedavg',dp_fedadam='dp_fedadam',dp_fedyogi='dp_fedyogi')

def freeze_design():
    representatives={d:read(OUT/'selected'/f'{d}.json')['representatives'] for d in ('P','L','G')}
    families={};clips={.25,.5,1.,2.,4.,8.};lambdas={0.,.0001,.001,.01,.03,.1}
    for ds in TASKS:
        families[ds]={}
        for rule in ALL_RULES:families[ds]['baseline_'+rule]=dict(rule=rule,recipes=[{}])
        for direction in ('P','L','G'):
            values=[c.get('psg',{}) for c in representatives[direction][ds]['configurations'].values()]
            recipes=list({digest(v):v for v in values}.values())
            for cfg in representatives[direction][ds]['configurations'].values():
                clips.add(cfg.get('research',{}).get('clip_norm',1));lambdas.add(cfg.get('research',{}).get('l2',0))
            for rule in (ALL_RULES if direction=='P' else RULES):
                rr=copy.deepcopy(recipes)
                for settings in rr:
                    if rule=='full':settings.pop('line',None)
                    if rule=='simple' and 'line' in settings:settings['line']['selector']='argmin'
                families[ds][direction+'_'+rule]=dict(rule=rule,recipes=rr)
        comb=read(OUT/'selected/combine.json')['dev']
        labels=sorted({s.rsplit('/',1)[1] for s in comb if s.startswith(ds+'/')})
        for label in labels:
            rule=label.rsplit('_',1)[1];rr=[comb[f'{ds}/0/{f}/{label}'][0]['config'].get('psg',{}) for f in range(5)]
            families[ds][label]=dict(rule=rule,recipes=list({digest(c):c for c in rr}.values()))
        families[ds]['public_only']=dict(rule='public',recipes=[dict(public=dict(initialization='only',public_l2=l)) for l in (.0001,.001,.01,.1)])
    value=dict(study=STUDY,families=families,clip=sorted(clips),l2=sorted(lambdas),global_candidates=96,local_centers=3,
        repeats=3,folds=5,inner_folds=3,inner_seeds=list(DEV),outer_seeds=list(CONFIRM),main_budget=8,
        budget_policy=read(OUT/'budget_policy.json'),primary_comparisons={ds:[[d+'_sift','baseline_sift'] for d in ('P','L','G')] for ds in TASKS},
        bootstrap=10000,ordinary_coverage=.95,simultaneous_alpha=.05/6,source_binding=read(OUT/'source_freeze.json'))
    freeze(OUT/'confirmation_freeze.json',value);return value

def prepare(engine):
    from fedsift.experiments.mechanism_study import prepare as old
    old.OUT=OUT;old.STUDY=STUDY;old.DATASETS=TASKS;old.sources=source_manifest;old.protocol=protocol
    paths=old.fresh_confirmation()
    relative={k:Path(v).relative_to(ROOT).as_posix() for k,v in paths.items()}
    engine.paths.update(relative);save(OUT/'all_data_paths.json',engine.paths)
    return relative

def candidate_pool(design):
    pools={}
    for ds in TASKS:
        for family,description in design['families'][ds].items():
            rule=description['rule'];recipes=description['recipes']
            if rule=='public':
                parent=read(OUT/'parents.json')[f'{ds}/0/0/full'];parent.pop('record_dp',None);parent.pop('privacy_schedule',None)
                values=[recipe(parent,**p) for p in recipes]
            else:
                base=roster(METHODS[rule],int(seed('confirm_catalog',ds,rule)), 'original',96)
                points=qmc.Sobol(3,scramble=True,seed=seed('confirm_mechanisms',ds,family)).random_base2(7)[:96]
                values=[]
                for cfg,point in zip(base,points):
                    cfg=changed(cfg,clip_norm=design['clip'][min(int(point[0]*len(design['clip'])),len(design['clip'])-1)],l2=design['l2'][min(int(point[1]*len(design['l2'])),len(design['l2'])-1)],gamma=0)
                    values.append(recipe(cfg,**recipes[min(int(point[2]*len(recipes)),len(recipes)-1)]))
                if len(distinct(values))!=96:raise ValueError('Confirmation catalog cardinality')
            for repeat,fold in itertools.product(range(3),range(5)):pools[f'{ds}/{repeat}/{fold}/{family}']=values
    return pools

def run(engine):
    design=freeze_design();prepare(engine);pools=candidate_pool(design)
    ranks=engine.run('confirm_global',pools,DEV,cohort='confirmation')
    local={scope:values if scope.endswith('/public_only') else scale({scope:values})[scope] for scope,values in best(ranks,3).items()}
    refined=engine.run('confirm_local',local,DEV,cohort='confirmation')
    edges=boundary({k:v for k,v in refined.items() if not k.endswith('/public_only')})
    edges.update({k:[v[0]['config']] for k,v in refined.items() if k.endswith('/public_only')})
    final=engine.run('confirm_boundary',edges,DEV,cohort='confirmation');chosen=best(final)
    freeze(OUT/'selected/confirmation.json',dict(pools=chosen,source='new nested inner DEV evaluation'))
    engine.run('confirm_outer',chosen,CONFIRM,cohort='confirmation',inner=False)
    policy=design['budget_policy']
    for epsilon in (4,12):
        if str(epsilon) not in policy:continue
        if 'retuned' in policy[str(epsilon)]:
            adjusted=engine.run(f'confirm_e{epsilon}_local',scale(chosen),DEV,epsilon=epsilon,cohort='confirmation');pool=best(adjusted)
        else:pool=chosen
        engine.run(f'confirm_e{epsilon}_outer',pool,CONFIRM,epsilon=epsilon,cohort='confirmation',inner=False)
