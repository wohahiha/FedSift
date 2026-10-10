"""Frozen nested selection and conditional uncertainty on complete OOF predictions."""
from __future__ import annotations

import collections
import copy
import itertools
import json
import numpy as np
from scipy.stats import qmc
from .common import OUT,DATASETS,DEV_SEEDS,protocol,seed_for,read,save,freeze,changed,now,digest,write_text
from .space import roster,prior_quantiles,local_grid,distinct
from .prepare import fresh_confirmation
from .engine import Engine
from .reporting import summarize,top_pools
from .kernel import calibrate
from fedsift.benchmark_metrics import metrics,loss_values

def freeze_methods(decisions,combination_pools):
    # Primary contrasts are retained even when development closes an improvement
    # claim. Secondary full/simple variants provide interpretation, not extra wins.
    methods={
        'A_original_sift':dict(source='fedsift',space='original'),
        'A_effective_sift':dict(source='fedsift',space='effective'),
        'plain_full':dict(source='time_dpfedadam',space='effective'),
        'plain_simple':dict(source='public_argmin_time_dpfedadam',space='effective'),
        'B_sift':dict(source='fedsift',space='effective',correction=True),
        'B_simple':dict(source='public_argmin_time_dpfedadam',space='effective',correction=True),
        'C_sift':dict(source='fedsift',space='effective',clip_regularize=True),
        'C_simple':dict(source='public_argmin_time_dpfedadam',space='effective',clip_regularize=True),
    }
    for source in ('fedavg_nonprivate','dp_fedavg','dp_fedadam','dp_fedyogi'):
        methods['baseline_'+source]=dict(source=source,space='effective',clip_regularize=True)
    if combination_pools:
        for rule,source in (('sift','fedsift'),('simple','public_argmin_time_dpfedadam')):
            methods['combined_'+rule]=dict(source=source,space='effective',correction=True,clip_regularize=True)
    allowed={ds:dict(clip=[.25,.5,1.,2.,4.],l2=[0.,.0001,.001,.01]) for ds in DATASETS}
    boundary=OUT/'stages/C_boundary_values.json'
    if boundary.exists():
        for scope,configs in read(boundary)['pools'].items():
            ds=scope.split('/')[0]
            for cfg in configs:
                for key,default in (('clip_norm',1.),('l2',0.)):
                    dest='clip' if key=='clip_norm' else key
                    allowed[ds][dest].append(cfg.get('research',{}).get(key,default))
    for values in allowed.values():
        for key in values:values[key]=sorted(set(values[key]))
    content=dict(version=1,methods=methods,allowed=allowed,development_decisions=decisions,
        catalog=100,global_candidates=96,local_top=3,local_grid=[.25,.5,1.,2.],
        inner_noise=list(DEV_SEEDS),outer_noise=protocol()['formal_seeds'],
        contrasts=[['A_effective_sift','A_original_sift'],['B_sift','A_effective_sift'],['C_sift','A_effective_sift']],
        budgets=[8,4,12],selection='Fresh within-scope inner selection; epsilon4/12 direct transfer unless frozen development budget policy says retune',
        bootstrap=dict(repetitions=20000,group_unit='original record group',simultaneous_family=6,alpha=.05),
        boundary='No method/search/analysis changes after any outer prediction is inspected',
        limitation='Internal repeated confirmation on previously studied public data, not independent external validation')
    budget_policy=OUT/'decisions/B4.json'
    content['budget_specific_tuning']=read(budget_policy).get('retuned_budgets',[]) if budget_policy.exists() else []
    freeze(OUT/'confirmation_freeze.json',content)
    return content

def candidate_pool(family,recipe,ds,frozen,qq):
    candidates=roster(recipe['source'],frozen['catalog'],recipe['space'],96,qq)
    points=qmc.Sobol(4,scramble=True,seed=seed_for('confirmation-extensions',family,ds)).random_base2(7)
    result=[]
    for cfg,row in zip(candidates,points):
        additions={}
        if recipe.get('correction'):
            additions.update(gamma=(.5,1.)[min(int(row[0]*2),1)],relative_floor=(0.,.1)[min(int(row[1]*2),1)])
        if recipe.get('clip_regularize'):
            allowed=frozen['allowed'][ds]
            additions.update(clip_norm=allowed['clip'][min(int(row[2]*len(allowed['clip'])),len(allowed['clip'])-1)],
                             l2=allowed['l2'][min(int(row[3]*len(allowed['l2'])),len(allowed['l2'])-1)])
            if 'record_dp' not in cfg:
                # Nonprivate reference tunes regularization without being forced
                # through clipping or assigned a fictitious privacy budget.
                additions.pop('clip_norm')
        result.append(changed(cfg,**additions))
    return distinct(result)

def run_confirmation(frozen):
    paths=fresh_confirmation();p=protocol();engine=Engine(p,paths);qq=prior_quantiles()
    try:
        pools={}
        for ds,repeat,fold in itertools.product(DATASETS,range(3),range(5)):
            for family,recipe in frozen['methods'].items():
                pools[f'{ds}/{repeat}/{fold}/{family}']=candidate_pool(family,recipe,ds,frozen,qq)
        engine.run('confirmation_hpo',pools,DEV_SEEDS,cohort='confirmation',
            hypothesis=dict(question='Frozen fresh nested inner selection',outer_evaluation_accessed=False))
        summarize(engine,'confirmation_hpo')
        top=top_pools(engine,['confirmation_hpo'],count=3)
        local={scope:distinct([c for cfg in configs for c in local_grid(cfg)]) for scope,configs in top.items()}
        engine.run('confirmation_local',local,DEV_SEEDS,cohort='confirmation',
            hypothesis=dict(question='Frozen local refinement for every method',outer_evaluation_accessed=False))
        selected=top_pools(engine,['confirmation_hpo','confirmation_local'])
        freeze(OUT/'confirmation_selected.json',dict(pools=selected,criterion='Initial three-stream mean inner log loss',
                                                    outer_results_accessed=False))
        selections={8:selected}
        for eps in frozen['budget_specific_tuning']:
            # Apply the same local retuning budget to every method, not just the
            # corrected optimizer that triggered the development amendment.
            epools={scope:local_grid(values[0]) for scope,values in selected.items()}
            stage=f'confirmation_inner_epsilon{eps}'
            engine.run(stage,epools,DEV_SEEDS,cohort='confirmation',epsilon=eps,
                hypothesis=dict(question='Budget policy frozen before all outer evaluation',outer_evaluation_accessed=False))
            selections[eps]=top_pools(engine,[stage])
        freeze(OUT/'confirmation_all_budget_selections.json',{str(eps):selections.get(eps,selected) for eps in (8,4,12)})
        # No outer access occurs until all intended per-budget selections exist.
        for eps in (8,4,12):
            stage=f'confirmation_outer_epsilon{eps}'
            engine.run(stage,selections.get(eps,selected),p['formal_seeds'],cohort='confirmation',inner=False,epsilon=eps,
                hypothesis=dict(question='Frozen complete OOF internal repeated confirmation',development_closed=True))
        result=analyze_confirmation(engine,frozen)
        return result
    finally:engine.close()

def analyze_confirmation(engine,frozen):
    collected=collections.defaultdict(list);calibrated=collections.defaultdict(list)
    for eps in (8,4,12):
        for row in read(OUT/'stages'/f'confirmation_outer_epsilon{eps}.links.json'):
            ds,repeat,fold,family=row['scope'].split('/')
            data=engine.data[f'confirmation/{ds}/{repeat}/{fold}/-1'];role=data['roles']['outer_test']
            result=engine.get(row['uid'])
            if result['status']!='complete':
                raise ValueError('Outer failure: retain run and report incomplete confirmation, never drop it')
            sample=dict(row_ids=role['row_ids'],groups=role['group_ids'],labels=role['labels'],
                        probabilities=result['probabilities'],predictions=[q>=result['threshold'] for q in result['probabilities']],fold=int(fold))
            collected[(eps,ds,family,int(repeat),row['seed'])].append(sample)
            if eps==8:
                for strength in (.001,.01):
                    cal=calibrate(data,result,strength)
                    calibrated[(ds,family,int(repeat),row['seed'],strength)].append(dict(
                        **{k:sample[k] for k in ('row_ids','groups','labels','fold')},probabilities=cal['probabilities'],
                        predictions=[q>=cal['threshold'] for q in cal['probabilities']],fit_status=cal['status']))
    def pool(parts):
        if sorted(p['fold'] for p in parts)!=list(range(5)):raise ValueError('Incomplete five-fold OOF')
        rows=[(rid,g,y,p,pred) for part in parts for rid,g,y,p,pred in zip(part['row_ids'],part['groups'],part['labels'],part['probabilities'],part['predictions'])]
        rows.sort(key=lambda x:x[0]);ids=[r[0] for r in rows]
        if len(ids)!=len(set(ids)):raise ValueError('Repeated OOF record')
        return dict(row_ids=ids,groups=[r[1] for r in rows],labels=[r[2] for r in rows],
                    probabilities=[r[3] for r in rows],predictions=[r[4] for r in rows])
    oof={key:pool(parts) for key,parts in collected.items()}
    scores=[dict(epsilon=e,dataset=ds,method=m,repeat=r,seed=s,
                 **metrics(v['labels'],v['probabilities'],predictions=v['predictions'])) for (e,ds,m,r,s),v in oof.items()]
    cal_scores=[]
    for (ds,m,r,s,strength),parts in calibrated.items():
        v=pool(parts);cal_scores.append(dict(dataset=ds,method=m,repeat=r,seed=s,strength=strength,
             failed_fits=sum(p['fit_status']!='complete' for p in parts),
             **metrics(v['labels'],v['probabilities'],predictions=v['predictions'])))
    contrasts=[]
    for eps,ds,(a,b) in itertools.product((8,4,12),DATASETS,frozen['contrasts']):
        deltas=[];per_seed=collections.defaultdict(list);per_repeat=collections.defaultdict(list);ref=None
        for repeat,seed in itertools.product(range(3),protocol()['formal_seeds']):
            va=oof[(eps,ds,a,repeat,seed)];vb=oof[(eps,ds,b,repeat,seed)]
            if va['row_ids']!=vb['row_ids'] or va['groups']!=vb['groups'] or va['labels']!=vb['labels']:
                raise ValueError('Paired OOF identity mismatch')
            if ref is not None and va['row_ids']!=ref['row_ids']:raise ValueError('Repeat population mismatch')
            ref=va;d=loss_values(np.asarray(va['labels']),np.asarray(va['probabilities']))-loss_values(np.asarray(vb['labels']),np.asarray(vb['probabilities']))
            deltas.append(d);per_seed[seed].append(float(d.mean()));per_repeat[repeat].append(float(d.mean()))
        mean_record=np.mean(deltas,axis=0);_,groupindex=np.unique(ref['groups'],return_inverse=True)
        group_sum=np.bincount(groupindex,weights=mean_record);group_n=np.bincount(groupindex)
        rng=np.random.default_rng(seed_for('bootstrap',eps,ds,a,b));boot=[]
        for start in range(0,20000,100):
            sample=rng.integers(0,len(group_sum),size=(100,len(group_sum)))
            boot.extend((group_sum[sample].sum(axis=1)/group_n[sample].sum(axis=1)).tolist())
        noise=np.asarray([np.mean(v) for v in per_seed.values()])
        noise_boot=noise[rng.integers(0,len(noise),size=(20000,len(noise)))].mean(axis=1)
        alpha=.05/6
        contrasts.append(dict(epsilon=eps,dataset=ds,candidate=a,parent=b,log_loss_difference=float(mean_record.mean()),
            repeat_differences={str(k):float(np.mean(v)) for k,v in per_repeat.items()},
            conditional_group_interval95=np.quantile(boot,[.025,.975]).tolist(),
            conditional_group_bonferroni_interval=np.quantile(boot,[alpha/2,1-alpha/2]).tolist() if eps==8 else None,
            noise_interval95=np.quantile(noise_boot,[.025,.975]).tolist(),
            interpretation='Fixed-model paired original-group bootstrap; noise block preserves all folds/repeats; no refitting or selection uncertainty'))
    result=dict(at=now(),status='complete',oof_groups=len(oof),scores=scores,calibrated_scores=cal_scores,
                contrasts=contrasts,scope=frozen['limitation'],all_records_retained=True)
    save(OUT/'results/confirmation.json',result)
    save(OUT/'confirmation/oof_predictions.json',{'/'.join(map(str,k)):v for k,v in oof.items()})
    return result
