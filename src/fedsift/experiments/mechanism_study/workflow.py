"""Evidence-driven development; confirmation is dispatched only after freezing."""
from __future__ import annotations

import argparse
import collections
import copy
import itertools
import json
import numpy as np
from .common import (OUT,DATASETS,RULES,DEV_SEEDS,CHECK_SEEDS,ROOT,read,save,freeze,now,
                     protocol,project,changed,digest,protect,sources,write_text)
from .prepare import initialize,make_subsets,REFERENCE
from .engine import Engine
from .space import roster,prior_quantiles,local_grid,distinct,extend_boundary
from .reporting import summarize,top_pools,paired_gate,probability_diagnosis
from fedsift.benchmark_metrics import loss_values

SOURCES={'full':'time_dpfedadam','simple':'public_argmin_time_dpfedadam','sift':'fedsift'}
BASELINES=('fedavg_nonprivate','dp_fedavg','dp_fedadam','dp_fedyogi')

def scopes():
    return (f'{ds}/0/{fold}' for ds in DATASETS for fold in range(5))

def study_stage(engine,name,pools,*,seeds=DEV_SEEDS,epsilon=8,cohort='dev',question):
    freeze(OUT/'hypotheses'/f'{name}.json',dict(question=question,
        parents_and_candidate_changes=pools,noise_panel=list(seeds),epsilon=epsilon,
        expected_observables=['raw validation log loss','proposal and accepted displacement','clipping/class loss','zero-step decisions'],
        refutation='Fairly retuned parent matches or exceeds candidate, or additional development panel reverses the apparent gain',
        possible_exits=['advance','conditional','stop_no_replicated_gain','insufficient','implementation_failure'],
        decision_boundary='Candidate changes only through predeclared local grids, one edge extension, size transfer or budget branch'))
    engine.run(name,pools,seeds,epsilon=epsilon,cohort=cohort,hypothesis=dict(question=question,
        primary='uncalibrated log loss',development_only=True,
        alternatives='matched mechanism comparison and independently tuned comparator are separate',
        next='Read per-direction registered decision rule; no unbounded candidate expansion'))
    return summarize(engine,name)

def historical_diagnosis():
    target=OUT/'results/C0_existing_records.json'
    if target.exists():return read(target)
    ref=read(REFERENCE/'study_freeze.json');rows=[]
    for job in ref['jobs']:
        if job['outputs'][0]['method']!='original':continue
        record=read(REFERENCE/'hpo'/f'{digest(job)}.json')
        y=np.asarray(record['labels']);p=np.asarray(record['outputs'][0]['probabilities'])
        losses=loss_values(y,p);order=np.argsort(-losses,kind='stable')
        row={k:job[k] for k in ('dataset','outer_fold','inner_fold','seed')}
        row.update(loss=float(losses.mean()),positive_loss=float(losses[y==1].mean()),
            negative_loss=float(losses[y==0].mean()),saturated=float(np.mean((p<1e-6)|(p>1-1e-6))),
            high_confidence_error=float(np.mean(((p>.99)&(y==0))|((p<.01)&(y==1)))),
            tail_share={str(q):float(losses[order[:max(1,int(np.ceil(len(y)*q)))]].sum()/losses.sum()) for q in (.01,.05)},
            source=str(REFERENCE/'hpo'/f'{digest(job)}.json'))
        rows.append(row)
    result=dict(at=now(),existing_units=len(rows),rows=rows,training_runs_added=0,
        next='C1 separate clipping and noise; retain all records in primary comparisons')
    save(target,result);return result

def first_wave(engine,qq):
    pools={}
    for rule,method in SOURCES.items():
        values=roster(method,0,'original',24,qq)
        for scope in scopes():
            for space in ('original','effective'):
                pools[f'{scope}/A0_{space}_{rule}']=values
    parents=read(OUT/'historical_parents.json')
    for scope,cfg in parents.items():
        for rule in RULES:
            base=project(cfg,rule)
            pools[f'{scope}/B_old_{rule}_base']=[base]
            pools[f'{scope}/B_old_{rule}_corrected']=[changed(base,gamma=1.)]
            clean=copy.deepcopy(base);clean.pop('record_dp',None);clean.pop('privacy_schedule',None)
            pools[f'{scope}/C1_{rule}_clean']=[clean]
            for clip in (.25,.5,1.,2.,4.):
                tag=str(clip).replace('.','p')
                pools[f'{scope}/C1_{rule}_clip{tag}']=[changed(clean,clip_norm=clip,clip_only=True)]
                pools[f'{scope}/C1_{rule}_dp{tag}']=[changed(base,clip_norm=clip)]
    result=study_stage(engine,'wave1_A24_B1_C1',pools,
        question='Common 24-candidate prefixes; old-parent noise correction; clipping versus additive noise')
    save(OUT/'decisions/wave1.json',dict(at=now(),next=['A48/A96 coverage','B2 fair retuning','C2 clipping/L2'],
        reason='Each first diagnostic has a predeclared stronger-alternative test; no efficacy claim from this batch'))
    return result

def direction_a(engine,qq):
    stages=['wave1_A24_B1_C1'];global_stages=[]
    for catalog in range(3):
        previous=None;last_stage=None
        for budget in (24,48,96):
            if catalog==0 and budget==24:continue
            pools={}
            for rule,method in SOURCES.items():
                for space in ('original','effective'):
                    values=roster(method,catalog,space,budget,qq)
                    for scope in scopes():pools[f'{scope}/A{catalog}_{space}_{rule}']=values
            stage=f'A_catalog{catalog}_budget{budget}'
            result=study_stage(engine,stage,pools,question=f'Nested coverage at budget {budget}, pre-fixed independent catalog {catalog}')
            stages.append(stage)
            last_stage=stage
            current={k:v['score'] for k,v in result['selected'].items()}
            if previous is None and catalog==0:
                old=read(OUT/'results/wave1_A24_B1_C1.json')['selected']
                previous={k:v['score'] for k,v in old.items() if '/A0_' in k}
            changes={key:score-previous[key] for key,score in current.items() if previous and key in previous}
            no_gain=bool(changes) and all(change>=-1e-12 for change in changes.values())
            stop=(budget==48 and no_gain)
            save(OUT/'decisions'/f'{stage}.json',dict(budget=budget,catalog=catalog,
                paired_scope_improvements=changes,next='close_catalog_at_48' if stop else ('local_grid' if budget==96 else 'next_nested_budget'),
                interpretation='No claim of global search saturation; closure only of this finite coverage branch'))
            previous=current
            if stop:break
        global_stages.append(last_stage)
    # Baselines are separately tuned, with the same three 96-candidate catalogs.
    baseline_pools={}
    for method in BASELINES:
        values=distinct([cfg for catalog in range(3) for cfg in roster(method,catalog,'original',96,qq)])
        for scope in scopes():baseline_pools[f'{scope}/BASE_{method}']=values
    study_stage(engine,'A_baselines',baseline_pools,question='Independent baseline tuning, recorded actual unique candidate budget')
    local_pools={};centers={}
    for stage in global_stages:
        for scope,rows in engine.rankings(stage).items():
            centers[scope]=[r for r in rows[:3] if r['score'] is not None]
            local_pools[scope]=distinct([cfg for r in centers[scope] for cfg in local_grid(r['config'])])
    study_stage(engine,'A_local',local_pools,question='Top-three local learning-rate/damping grids in both search spaces')
    extra={}
    for scope,rows in engine.rankings('A_local').items():
        extensions=[]
        for center in centers[scope]:
            neighborhood={digest(c) for c in local_grid(center['config'])}
            scored=[r for r in rows if r['config_id'] in neighborhood and r['score'] is not None]
            if scored:extensions.extend(extend_boundary(center['config'],scored))
        if extensions:extra[scope]=distinct(extensions)
    candidate_stages=[*global_stages,'A_local']
    if extra:
        study_stage(engine,'A_boundary_once',extra,question='One factor-two boundary expansion after within-grid monotonic improvement')
        candidate_stages.append('A_boundary_once')
    tops=top_pools(engine,candidate_stages,count=3)
    study_stage(engine,'A_finalists_dev',tops,question='Re-evaluate the same top-three candidates on complete initial development panel')
    selected=top_pools(engine,['A_finalists_dev'])
    study_stage(engine,'A_finalists_check',selected,seeds=CHECK_SEEDS,
        question='Fixed selected candidates on the three additional development streams; no seed chasing')
    pairs={f'A{k}_effective_{r}':f'A{k}_original_{r}' for k in range(3) for r in RULES}
    # Match the exact chosen configurations on both panels, rather than comparing differently sized pools.
    study_stage(engine,'A_selected_dev',selected,question='Fixed choices for paired development/check comparisons')
    decisions=paired_gate(engine,'A_selected_dev','A_finalists_check',pairs,'A_search')
    best_by_rule={};all_rows=engine.rankings('A_finalists_dev')
    for scope in scopes():
        for rule in RULES:
            options=[row for key,rows in all_rows.items() if key.startswith(scope+'/') and key.endswith('_'+rule) for row in rows]
            choice=min(options,key=lambda r:(r['score'],r['config_id']))
            best_by_rule[f'{scope}/{rule}']=choice['config']
    for scope,rows in engine.rankings('A_baselines').items():
        best_by_rule[scope.replace('/BASE_','/')]=rows[0]['config']
    freeze(OUT/'A_frozen_parents.json',dict(parents=best_by_rule,decision_source='A_search',
        choice_rule='Initial-development mean log loss; all catalogs/spaces retained in reports',
        additional_noise_not_used_to_choose_parent=True))
    return best_by_rule

def local_with_boundary(engine,prefix,pools,question):
    grid={scope:distinct([c for parent in parents for c in local_grid(parent)]) for scope,parents in pools.items()}
    study_stage(engine,prefix+'_local',grid,question=question)
    extra={}
    ranking=engine.rankings(prefix+'_local')
    for scope,parents in pools.items():
        extensions=[]
        for parent in parents:
            identities={digest(c) for c in local_grid(parent)}
            scored=[r for r in ranking[scope] if r['config_id'] in identities and r['score'] is not None]
            if scored:extensions.extend(extend_boundary(parent,scored))
        if extensions:extra[scope]=distinct(extensions)
    stages=[prefix+'_local']
    if extra:
        study_stage(engine,prefix+'_boundary',extra,question='One registered monotonic-boundary extension, shared by comparators')
        stages.append(prefix+'_boundary')
    return top_pools(engine,stages)

def bc_pools(parents):
    bp,cp={},{}
    for key,base in parents.items():
        scope,rule=key.rsplit('/',1)
        if rule in RULES:
            bp[f'{scope}/B_{rule}_base']=[base]
            bp[f'{scope}/B_{rule}_corrected']=[changed(base,gamma=g,relative_floor=r)
                for g,r in itertools.product((.5,1.),(0.,.1))]
        # All applicable baseline methods receive C/lambda access; nonprivate too
        # receives regularization, with clip-only explicitly labeled diagnostic.
        cp[f'{scope}/C_{rule}_base']=[base]
        cp[f'{scope}/C_{rule}_grid']=[changed(base,clip_norm=c,l2=lam,
             **({'clip_only':True} if 'record_dp' not in base else {}))
             for c,lam in itertools.product((.25,.5,1.,2.,4.),(0.,.0001,.001,.01))]
        if 'record_dp' not in base:
            cp[f'{scope}/C_{rule}_grid']=distinct(cp[f'{scope}/C_{rule}_grid']+
                 [changed(base,l2=lam) for lam in (0.,.0001,.001,.01)])
    return bp,cp

def directions_bc(engine,parents):
    bp,cp=bc_pools(parents)
    combined={**bp,**cp}
    study_stage(engine,'BC_new_parent_grid',combined,
        question='Finite correction strengths/floors and C/L2 combinations on frozen A parents')
    rankings=engine.rankings('BC_new_parent_grid')
    # C/regularization edge extensions are distinct from the scale-grid extension.
    expanded_by_scope={}
    for scope,rows in rankings.items():
        if not scope.endswith('_grid') or not rows or rows[0]['score'] is None:continue
        best=rows[0];r=best['config'].get('research',{});c=r.get('clip_norm',1.);lam=r.get('l2',0.)
        additional_c=[];additional_l=[]
        for edge,neighbor,extension in ((.25,.5,.125),(4.,2.,8.)):
            near=[v for v in rows if v['score'] is not None and v['config'].get('research',{}).get('clip_norm',1.)==neighbor
                  and v['config'].get('research',{}).get('l2',0.)==lam]
            if c==edge and near and best['score']<min(v['score'] for v in near)-1e-12:additional_c.append(extension)
        near=[v for v in rows if v['score'] is not None and v['config'].get('research',{}).get('clip_norm',1.)==c
              and v['config'].get('research',{}).get('l2',0.)==.001]
        if lam==.01 and near and best['score']<min(v['score'] for v in near)-1e-12:additional_l=[.03,.1]
        parent_scope=scope.rsplit('/',1)[0]
        record=expanded_by_scope.setdefault(parent_scope,dict(clip=set(),l2=set()))
        record['clip'].update(additional_c);record['l2'].update(additional_l)
    extensions={}
    for key,base in parents.items():
        scope,rule=key.rsplit('/',1);added=expanded_by_scope.get(scope)
        if not added or not (added['clip'] or added['l2']):continue
        cells=set(itertools.product(added['clip'],(0.,.0001,.001,.01)))
        cells.update(itertools.product((.25,.5,1.,2.,4.),added['l2']))
        cells.update(itertools.product(added['clip'],added['l2']))
        extensions[f'{scope}/C_{rule}_grid']=[changed(base,clip_norm=c,l2=lam,
             **({'clip_only':True} if 'record_dp' not in base else {})) for c,lam in sorted(cells)]
    if extensions:
        study_stage(engine,'C_boundary_values',extensions,question='One shared C/L2 edge expansion after monotonic grid improvement')
        for scope,rows in engine.rankings('C_boundary_values').items():
            rankings[scope]=sorted(rankings[scope]+rows,key=lambda r:(r['score'] is None,r['score'] or 0,r['config_id']))
    local={}
    for scope,rows in rankings.items():
        if scope.rsplit('/',1)[1].startswith('B_'):
            # Every distinct correction receives its own scale-tuning opportunity.
            local[scope]=[r['config'] for r in rows if r['score'] is not None]
        else:
            local[scope]=[r['config'] for r in rows[:2] if r['score'] is not None]
    selected=local_with_boundary(engine,'BC',local,
        'Equal local tuning for corrected/uncorrected and clipped/regularized/reference alternatives')
    study_stage(engine,'BC_selected_dev',selected,question='Fixed selected configurations on initial development panel')
    study_stage(engine,'BC_selected_check',selected,seeds=CHECK_SEEDS,question='Additional fixed development-noise panel')
    pairs={f'B_{r}_corrected':f'B_{r}_base' for r in RULES}
    pairs.update({f'C_{r}_grid':f'C_{r}_base' for r in (*RULES,*BASELINES)})
    decisions=paired_gate(engine,'BC_selected_dev','BC_selected_check',pairs,'BC')
    probability_diagnosis(engine,'BC_selected_check','C4_C5_probability_diagnosis',with_calibration=True)
    freeze(OUT/'BC_selected.json',dict(pools=selected,decisions=decisions))
    return selected,decisions

def direction_a4(paths):
    expanded=make_subsets(paths);engine=Engine(protocol(),expanded)
    try:
        source=read(OUT/'stages/A_finalists_dev.json')['pools'];pools=collections.defaultdict(list)
        for key,values in source.items():
            scope,family=key.rsplit('/',1);rule=family.rsplit('_',1)[1]
            pools[f'{scope}/size_{rule}'].extend(values)
        pools={k:distinct(v) for k,v in pools.items()}
        study_stage(engine,'A4_full_pool',pools,question='Same candidate pool at full private training size; auxiliaries fixed')
        best_full=top_pools(engine,['A4_full_pool'])
        all_results=[]
        for subset in range(3):
            stage=f'A4_subset{subset}'
            study_stage(engine,stage,pools,cohort=f'subset{subset}',question='Group-respecting two-thirds private size, fixed evaluation and auxiliary roles')
            small=top_pools(engine,[stage]);transfer={}
            for scope,values in small.items():
                root_scope,family=scope.rsplit('/',1);rule=family.rsplit('_',1)[1]
                ds,repeat,fold=root_scope.split('/')
                base=values[0]
                transfer[f'{root_scope}/transfer_{rule}_direct']=[base]
                transfer[f'{root_scope}/transfer_{rule}_reselect']=best_full[scope]
                scales={}
                for inner in range(3):
                    small_data=engine.data[f'subset{subset}/{ds}/{repeat}/{fold}/{inner}']
                    full_data=engine.data[f'dev/{ds}/{repeat}/{fold}/{inner}']
                    total=lambda d:sum(v['reference_count'] for k,v in d['roles'].items() if k.startswith('client_'))
                    scales[str(inner)]=total(small_data)/total(full_data)
                transfer[f'{root_scope}/transfer_{rule}_scaled']=[changed(base,tau_scale_by_inner=scales)]
            name=f'A4_transfer{subset}'
            result=study_stage(engine,name,transfer,question='Direct versus full-size reselection versus known-noise-scale damping transfer')
            study_stage(engine,name+'_check',transfer,seeds=CHECK_SEEDS,question='Prespecified additional noise panel for size-transfer hypotheses')
            pairs={f'transfer_{r}_{variant}':f'transfer_{r}_direct' for r in RULES for variant in ('reselect','scaled')}
            all_results.extend(paired_gate(engine,name,name+'_check',pairs,name))
        save(OUT/'results/A4_conclusion.json',dict(at=now(),decisions=all_results,
            caveat='Development-only size simulation; an improvement does not justify outer-test parameter selection'))
    finally:engine.close()

def budget_migration(engine,selected,decisions):
    eligible={(d['dataset'],d['candidate']) for d in decisions if d['candidate'].startswith('B_') and d['status'] in ('advance','conditional')}
    pools={}
    for scope,values in selected.items():
        ds,repeat,fold,family=scope.split('/')
        if not family.startswith('B_'):continue
        rule=family.split('_')[1]
        if (ds,f'B_{rule}_corrected') not in eligible:continue
        for schedule in ('two_phase','uniform'):
            c=copy.deepcopy(values[0])
            if schedule=='uniform':c['privacy_schedule']={'kind':'uniform'}
            pools[f'{ds}/{repeat}/{fold}/{family}_{schedule}']=[c]
    if not pools:
        save(OUT/'decisions/B4.json',dict(status='not_entered',reason='No replicated or conditional B gain after fair tuning'))
        return
    summaries={}
    for eps in (8,4,12):
        stage=f'B4_epsilon{eps}'
        summaries[eps]=study_stage(engine,stage,pools,epsilon=eps,question='Frozen epsilon8 configurations under uniform/two-phase schedules')
        study_stage(engine,stage+'_check',pools,seeds=CHECK_SEEDS,epsilon=eps,question='Additional paired development-noise replication at target epsilon')
    # Predeclared operational definition of a material change: sign reversal or
    # absolute change larger than the epsilon8 effect (not clinical significance).
    lookup={eps:{(r['dataset'],r['family']):r['metrics']['log_loss'] for r in result['summary']} for eps,result in summaries.items()}
    retune={}
    for eps in (4,12):
        affected=set()
        for ds in DATASETS:
            for rule,schedule in itertools.product(RULES,('uniform','two_phase')):
                a=f'B_{rule}_corrected_{schedule}';b=f'B_{rule}_base_{schedule}'
                if (ds,a) not in lookup[eps]:continue
                old=lookup[8][(ds,a)]-lookup[8][(ds,b)];new=lookup[eps][(ds,a)]-lookup[eps][(ds,b)]
                if old*new<=0 or abs(new-old)>abs(old)+1e-12:affected.add((ds,rule,schedule))
        for scope,values in pools.items():
            ds,repeat,fold,family=scope.split('/');parts=family.split('_');rule=parts[1]
            schedule='uniform' if family.endswith('_uniform') else 'two_phase'
            if (ds,rule,schedule) in affected:retune.setdefault(eps,{})[scope]=local_grid(values[0])
    for eps,grid in retune.items():
        stage=f'B4_retuned_epsilon{eps}'
        study_stage(engine,stage,grid,epsilon=eps,question='Equal budget-specific local tuning after preregistered development trigger')
        winners=top_pools(engine,[stage]);study_stage(engine,stage+'_check',winners,epsilon=eps,seeds=CHECK_SEEDS,question='Fixed budget-specific choices on additional noise')
    save(OUT/'decisions/B4.json',dict(status='completed',retuned_budgets=sorted(retune),
        interpretation='Direct transfer and budget-specific tuning reported separately'))

def combination(engine,parents,selected,decisions):
    eligible={ds for ds in DATASETS if any(d['dataset']==ds and d['candidate'].startswith('B_') and d['status'] in ('advance','conditional') for d in decisions)
              and any(d['dataset']==ds and d['candidate'].startswith('C_') and d['status'] in ('advance','conditional') for d in decisions)}
    pools={}
    for scope in scopes():
        ds=scope.split('/')[0]
        if ds not in eligible:continue
        for rule in ('simple','sift'):
            base=parents[f'{scope}/{rule}']
            b=selected[f'{scope}/B_{rule}_corrected'][0].get('research',{})
            c=selected[f'{scope}/C_{rule}_grid'][0].get('research',{})
            for use_b,use_c in itertools.product((False,True),repeat=2):
                variant=changed(base,gamma=b.get('gamma',0) if use_b else 0,
                    relative_floor=b.get('relative_floor',0) if use_b else 0,
                    clip_norm=c.get('clip_norm',1) if use_c else 1,l2=c.get('l2',0) if use_c else 0)
                pools[f'{scope}/COMBO_{rule}_{int(use_b)}{int(use_c)}']=[variant]
    if not pools:
        save(OUT/'decisions/combination.json',dict(status='not_entered',reason='No common task with retained B and C gains'))
        return {}
    study_stage(engine,'combination_matched',pools,question='Matched 2x2 mechanisms on the same A parent')
    winners=local_with_boundary(engine,'combination',pools,'Equal local tuning of all four mechanism combinations')
    study_stage(engine,'combination_selected_dev',winners,question='Fixed combination choices for paired evaluation')
    study_stage(engine,'combination_selected_check',winners,seeds=CHECK_SEEDS,question='Additional development noise for combination versus single mechanisms')
    pairs={f'COMBO_{r}_11':f'COMBO_{r}_00' for r in ('simple','sift')}
    gate=paired_gate(engine,'combination_selected_dev','combination_selected_check',pairs,'combination')
    save(OUT/'combination_selected.json',dict(pools=winners,decisions=gate))
    return winners

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['first','develop','continue','all'])
    args=parser.parse_args()
    paths=initialize()
    validation=read(OUT/'validation.json')
    if validation['status']!='passed':raise ValueError('Implementation validation not passed')
    historical_diagnosis();qq=prior_quantiles()
    import fcntl,os
    lock=(OUT/'execution.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    freeze(OUT/'execution_defaults.json',dict(
        budget_change_trigger='Sign reversal or absolute change larger than absolute epsilon8 paired effect, plus 1e-12 numerical tolerance',
        A_catalog_early_exit='After 48, no scope of any family improves over 24 by >1e-12; still run other fixed catalogs',
        calibration_solver=dict(method='L-BFGS-B',slope_bounds=[1e-6,100],intercept_bounds=[-20,20],maxiter=1000,gtol=1e-8,ftol=1e-12),
        runtime='Existing WSL FedSift Python 3.10 environment; parent/worker BLAS threads=1',
        memory='Minimum of host and WSL guest available memory; 3 GiB stop / 4 GiB resume; up to four workers',
        accounting_amendment='Common-scale normalization before calibration; preserve and reuse exact previously accounted histories when compatible'))
    engine=Engine(protocol(),paths)
    try:
        first_wave(engine,qq)
        if args.stage=='first':return
        old=read(OUT/'historical_parents.json');old_pools={}
        for scope,cfg in old.items():
            for rule in RULES:
                base=project(cfg,rule)
                old_pools[f'{scope}/B_old_{rule}_base']=[base]
                old_pools[f'{scope}/B_old_{rule}_corrected']=[changed(base,gamma=1.)]
        old_selected=local_with_boundary(engine,'B_old',old_pools,
             'Retuned original versus corrected historical parent; separate from new A-parent replication')
        study_stage(engine,'B_old_selected_dev',old_selected,question='Fixed historical-parent choices on development panel')
        study_stage(engine,'B_old_selected_check',old_selected,seeds=CHECK_SEEDS,question='Historical-parent extra-noise replication')
        paired_gate(engine,'B_old_selected_dev','B_old_selected_check',
             {f'B_old_{r}_corrected':f'B_old_{r}_base' for r in RULES},'B_old')
        parents=direction_a(engine,qq)
    finally:engine.close()
    direction_a4(paths)
    engine=Engine(protocol(),paths)
    try:
        selected,decisions=directions_bc(engine,parents)
        budget_migration(engine,selected,decisions)
        combos=combination(engine,parents,selected,decisions)
        save(OUT/'development_checkpoint.json',dict(at=now(),status='development_completed',remaining=['frozen_nested_confirmation']))
    finally:
        engine.close()
    if args.stage in ('all','continue'):
        from .confirmation import freeze_methods,run_confirmation
        frozen=freeze_methods(decisions,combos)
        result=run_confirmation(frozen)
        final_reports(result)
    save(OUT/'protected_current.json',dict(at=now(),unchanged=protect()==read(OUT/'protected_before.json'),files=protect()))

def final_reports(result):
    from .delivery import write_final_reports
    write_final_reports(result)

if __name__=='__main__':main()
