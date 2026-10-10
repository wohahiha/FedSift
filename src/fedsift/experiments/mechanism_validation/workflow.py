from __future__ import annotations
import argparse,copy,itertools,os,fcntl
from .spec import *
from fedsift.experiments.mechanism_study.engine import Engine
from fedsift.experiments.mechanism_study.space import local_grid,distinct,extend_boundary
from fedsift.experiments.mechanism_study import reporting
reporting.OUT=OUT

def run(engine,name,pools,*,cohort='dev',seeds=DEV,epsilon=8,hyp):
    assert_sources()
    spec=dict(hyp,cohort=cohort,seeds=list(seeds),epsilon=epsilon)
    freeze(OUT/'hypotheses'/f'{name}.json',spec)
    receipt=OUT/'stages'/f'{name}.completion.json'
    if receipt.exists():
        original=read(OUT/'stages'/f'{name}.json')
        assert original['pools']==pools and original['seeds']==list(seeds) and original['epsilon']==epsilon and original['cohort']==cohort
        if read(receipt)['failures']:raise ValueError('Retained failed stage: '+name)
    else:
        engine.run(name,pools,seeds,cohort=cohort,epsilon=epsilon,hypothesis=spec)
        if read(receipt)['failures']:raise ValueError('Failed runs retained: '+name)
    result=OUT/'results'/f'{name}.json'
    return read(result) if result.exists() else reporting.summarize(engine,name)

def best(engine,stages):return reporting.top_pools(engine,stages)

def local_search(engine,prefix,centers,*,cohort='dev',epsilon=8,hyp):
    centers={k:distinct(v) for k,v in centers.items()}
    grid={k:distinct([c for base in v for c in local_grid(base)]) for k,v in centers.items()}
    run(engine,prefix+'_local',grid,cohort=cohort,epsilon=epsilon,hyp=hyp)
    ranked=engine.rankings(prefix+'_local');extensions={}
    for scope,rows in ranked.items():
        extra=[]
        for parent in centers[scope]:
            ids={digest(c) for c in local_grid(parent)}
            subset=[r for r in rows if r['config_id'] in ids and r['score'] is not None]
            if subset:extra+=extend_boundary(parent,subset)
        if extra:extensions[scope]=distinct(extra)
    stages=[prefix+'_local']
    if extensions:
        run(engine,prefix+'_edge_once',extensions,cohort=cohort,epsilon=epsilon,hyp=hyp)
        stages.append(prefix+'_edge_once')
    winners=best(engine,stages)
    freeze(OUT/'selected'/f'{prefix}.json',dict(pools=winners,criterion='DEV mean only; check noise never chooses a candidate',stages=stages))
    return winners

def compare(engine,prefix,pools,pairs,*,cohort='dev',epsilon=8,hyp):
    run(engine,prefix+'_dev',pools,cohort=cohort,epsilon=epsilon,hyp=hyp)
    run(engine,prefix+'_check',pools,cohort=cohort,epsilon=epsilon,seeds=CHECK,hyp=hyp)
    return reporting.paired_gate(engine,prefix+'_dev',prefix+'_check',pairs,prefix)

def direction_c(engine):
    mechanism,centers=c_pools();selected={};decisions={}
    pairs={f'C_{r}_{cell}':f'C_{r}_00' for r in C_RULES for cell in ('10','01','11')}
    for cohort in COHORTS:
        hyp=hypothesis('Separate clipping, L2 and their interaction at fixed private training size',
            ['four factorial cells','same public auxiliary/evaluation roles','fixed group-respecting size subset'],
            'Apparent benefit disappears after equal retuning, reverses in additional noise or does not replicate across fixed subsets',
            ['bounded local tuning','fixed check panel','report all cells and class costs'])
        compare(engine,'C_mechanism_'+cohort,mechanism,pairs,cohort=cohort,hyp=hyp)
        selected[cohort]=local_search(engine,'C_retuned_'+cohort,centers,cohort=cohort,hyp=hyp)
        decisions[cohort]=compare(engine,'C_selected_'+cohort,selected[cohort],pairs,cohort=cohort,hyp=hyp)
    for cohort in COHORTS[1:]:
        transfer={}
        for scope,values in selected[cohort].items():
            transfer[scope+'_retuned']=values
            transfer[scope+'_direct']=selected['dev'][scope]
        pairs_transfer={f'C_{r}_{cell}_retuned':f'C_{r}_{cell}_direct' for r in C_RULES for cell in ('00','10','01','11')}
        compare(engine,'C_transfer_'+cohort,transfer,pairs_transfer,cohort=cohort,
                hyp=hypothesis('Can full-size C/L2 choices transfer to smaller private size?',
                    ['direct transfer versus subset-local choice'],'Only size-specific retuning helps or one subset drives improvement',['record size dependence; no resampling']))
    freeze(OUT/'C_completion.json',dict(status='complete',selected=selected,decisions=decisions,subsets_checked=3))
    return selected,decisions

def b_pools(parents,*,datasets=TASKS,rule_filter=None):
    basep={};corrected={}
    for scope in scope_keys():
        ds=scope.split('/')[0]
        if ds not in datasets:continue
        for rule,schedule in itertools.product(RULES,('two_phase','uniform')):
            if rule_filter is not None and (ds,rule,schedule) not in rule_filter:continue
            base=changed(parents[f'{scope}/{rule}'],gamma=0,relative_floor=0)
            if schedule=='uniform':base['privacy_schedule']={'kind':'uniform'}
            root=f'{scope}/B_{rule}_{schedule}'
            basep[root+'_base']=[base]
            corrected[root+'_corrected']=[changed(base,gamma=g,relative_floor=r) for g,r in itertools.product((.5,1.),(0.,.1))]
    return {**basep,**corrected}

def direction_b(engine,c_selected,c_decisions):
    parents=read(OLD/'A_frozen_parents.json')['parents'];selected={};gates={}
    pairs={f'B_{r}_{s}_corrected':f'B_{r}_{s}_base' for r,s in itertools.product(RULES,('two_phase','uniform'))}
    hyp=hypothesis('Replicate B on fresh noise with equal local opportunities per actual correction mechanism',
        ['gamma .5 or 1','relative floor 0 or .1','independently retuned zero correction','uniform and two-phase schedules','epsilon8 and12'],
        'Zero-correction catches up or independent noise reverses gain',['close failed hypotheses','epsilon4 if B passes','C-context only after both pass on same task'])
    for eps in (8,12):
        selected[eps]=local_search(engine,f'B_e{eps}',b_pools(parents),epsilon=eps,hyp=hyp)
        gates[eps]=compare(engine,f'B_selected_e{eps}',selected[eps],pairs,epsilon=eps,hyp=hyp)
    eligible=set()
    for rows in gates.values():
        for r in rows:
            if r['status']=='advance':
                parts=r['candidate'].split('_');eligible.add((r['dataset'],parts[1],'uniform' if '_uniform_' in r['candidate'] else 'two_phase'))
    if eligible:
        p4=b_pools(parents,rule_filter=eligible)
        selected[4]=local_search(engine,'B_e4',p4,epsilon=4,hyp=hyp)
        gates[4]=compare(engine,'B_selected_e4',selected[4],pairs,epsilon=4,hyp=hyp)
    else:save(OUT/'decisions/B_e4_closed.json',dict(reason='Neither epsilon8 nor12 retained a replicated B effect; prior V1 epsilon4 evidence remains reported',status='not_entered'))
    # Genuine same-task entry gates are applied before constructing combinations.
    combos={}
    for eps,rows in gates.items():
        b_good={(r['dataset'],r['candidate'].split('_')[1],'uniform' if '_uniform_' in r['candidate'] else 'two_phase') for r in rows if r['status']=='advance'}
        if not b_good:continue
        cgood={r['dataset'] for r in c_decisions['dev'] if r['candidate'].endswith('_11') and r['status']=='advance'}
        candidates=b_good.intersection({(ds,r,s) for ds in cgood for r in RULES for s in ('two_phase','uniform')})
        if not candidates:continue
        # For non-main budgets first verify C itself at that budget, before B+C.
        c_at_budget=c_selected['dev']
        if eps!=8:
            cp={k:v for k,v in c_selected['dev'].items() if k.split('/')[0] in cgood and k.endswith(('_00','_11'))}
            c_at_budget=local_search(engine,f'C_for_B_e{eps}',cp,epsilon=eps,hyp=hypothesis('Verify C at B target budget before enabling combinations',['equal baseline/joint retuning'],'C fails additional-noise replication',['close same-task combination or proceed']))
            cg=compare(engine,f'C_for_B_selected_e{eps}',c_at_budget,{f'C_{r}_11':f'C_{r}_00' for r in C_RULES},epsilon=eps,hyp=hyp)
            cgood={r['dataset'] for r in cg if r['status']=='advance'}
            candidates={k for k in candidates if k[0] in cgood}
        if not candidates:continue
        pool={}
        for scope in scope_keys():
            ds=scope.split('/')[0]
            for rule,schedule in itertools.product(RULES,('two_phase','uniform')):
                if (ds,rule,schedule) not in candidates:continue
                base=selected[eps][f'{scope}/B_{rule}_{schedule}_base'][0]
                br=selected[eps][f'{scope}/B_{rule}_{schedule}_corrected'][0].get('research',{})
                cr=c_at_budget[f'{scope}/C_{rule}_11'][0].get('research',{})
                for cell in ('00','10','01','11'):
                    cfg=changed(base,gamma=br.get('gamma',0) if cell[0]=='1' else 0,relative_floor=br.get('relative_floor',0) if cell[0]=='1' else 0,
                        clip_norm=cr.get('clip_norm',1) if cell[1]=='1' else 1,l2=cr.get('l2',0) if cell[1]=='1' else 0)
                    pool[f'{scope}/BC_{rule}_{schedule}_{cell}']=[cfg]
        entry=sorted([list(c) for c in candidates])
        freeze(OUT/'selected'/f'BC_e{eps}_entry.json',dict(eligible_task_rule_schedule=entry,criterion='B and C independently pass on same task and budget; no global expansion'))
        combo=local_search(engine,f'BC_e{eps}',pool,epsilon=eps,hyp=hyp)
        combos[eps]=compare(engine,f'BC_selected_e{eps}',combo,
            {f'BC_{r}_{s}_11':f'BC_{r}_{s}_01' for r,s in itertools.product(RULES,('two_phase','uniform'))},epsilon=eps,hyp=hyp)
    freeze(OUT/'B_completion.json',dict(status='complete',decisions={str(k):v for k,v in gates.items()},combinations={str(k):v for k,v in combos.items()},epsilon4_conditional=True))
    return gates

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['all','validate','analyze']);args=parser.parse_args()
    paths=initialize();assert_sources()
    # Old coordinator and this coordinator must never train concurrently.
    legacy=(OLD/'execution.lock').open('r');fcntl.flock(legacy,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock=(OUT/'execution.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    from .validate import validate
    validate(paths)
    if args.stage=='validate':return
    if args.stage=='all':
        engine=Engine(protocol(),paths,destination=OUT)
        try:
            cp,cd=direction_c(engine);direction_b(engine,cp,cd)
        finally:engine.close()
        from .benchmark import benchmark
        benchmark()
    from .report import analyze
    analyze()
    unchanged=protect()==read(OUT/'protected_before.json')
    save(OUT/'protected_current.json',dict(at=now(),unchanged=unchanged))
    if not unchanged:raise ValueError('Protected files changed; final completion is withheld')
    assert_sources()
    for rel,h in read(OUT/'v1_input_freeze.json').items():assert file_hash(OLD/rel)==h
    save(OUT/'completion.json',dict(at=now(),status='complete',training_complete=True,analysis_complete=True,
        protected_unchanged=True,supplementary_not_independent_confirmation=True,review_ready=True,
        manuscript_modified=False,review_required='Inspect adoption report and verification before claiming research complete'))

if __name__=='__main__':main()
