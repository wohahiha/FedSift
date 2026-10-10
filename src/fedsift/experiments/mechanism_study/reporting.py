from __future__ import annotations

import collections
import json
import numpy as np
from .common import OUT,DATASETS,now,save,read,write_text,digest
from .kernel import calibrate
from fedsift.benchmark_metrics import loss_values,metrics

def summarize(engine, stage):
    rankings=engine.rankings(stage)
    selected={k:v[0] for k,v in rankings.items() if v and v[0]['score'] is not None}
    families=collections.defaultdict(list)
    for scope,row in selected.items():
        ds,repeat,fold,family=scope.split('/')
        values=[engine.get(uid) for uid in row['uids']]
        met={k:float(np.mean([v['metrics'][k] for v in values])) for k in values[0]['metrics']}
        families[(ds,family)].append(dict(repeat=int(repeat),fold=int(fold),metrics=met,
            config=row['config'],score=row['score'],config_id=row['config_id']))
    summary=[dict(dataset=ds,family=fam,scope_count=len(rows),
            metrics={k:float(np.mean([v['metrics'][k] for v in rows])) for k in rows[0]['metrics']},folds=rows)
             for (ds,fam),rows in sorted(families.items())]
    result=dict(at=now(),stage=stage,summary=summary,selected=selected,
                all_candidates={k:[{a:b for a,b in row.items() if a!='uids'} for row in v] for k,v in rankings.items()})
    save(OUT/'results'/f'{stage}.json',result)
    text=['# '+stage,'','开发阶段结果；不构成新患者外部验证。','',
          '|任务|方法|log loss|AP|Brier|','|---|---|---:|---:|---:|']
    for row in summary:
        m=row['metrics'];text.append(f"|{row['dataset']}|{row['family']}|{m['log_loss']:.8f}|{m['average_precision']:.8f}|{m['brier']:.8f}|")
    write_text(OUT/'reports'/f'{stage}.md','\n'.join(text)+'\n')
    return result

def top_pools(engine, stages, *, count=1, rename=None):
    pooled=collections.defaultdict(dict)
    for stage in stages:
        for scope,rows in engine.rankings(stage).items():
            for row in rows:
                if row['score'] is not None:
                    pooled[scope][row['config_id']]=row
    result={}
    for scope,rows in pooled.items():
        ordered=sorted(rows.values(),key=lambda r:(r['score'],r['config_id']))
        target=rename(scope) if rename else scope
        result[target]=[r['config'] for r in ordered[:count]]
    return result

def paired_gate(engine, first, second, pairs, output):
    """Pairs map a candidate family to its comparable parent family."""
    stages=[summarize(engine,first),summarize(engine,second)]
    index=[{(r['dataset'],r['family']):r for r in stage['summary']} for stage in stages]
    decisions=[]
    for ds in DATASETS:
        for candidate,parent in pairs.items():
            if any((ds,candidate) not in ix or (ds,parent) not in ix for ix in index):
                decisions.append(dict(dataset=ds,candidate=candidate,parent=parent,status='insufficient'))
                continue
            differences=[ix[(ds,candidate)]['metrics']['log_loss']-ix[(ds,parent)]['metrics']['log_loss'] for ix in index]
            folds=[]
            for fold in range(5):
                dif=[]
                for ix in index:
                    a=next(r for r in ix[(ds,candidate)]['folds'] if r['fold']==fold)
                    b=next(r for r in ix[(ds,parent)]['folds'] if r['fold']==fold)
                    dif.append(a['metrics']['log_loss']-b['metrics']['log_loss'])
                folds.append(float(np.mean(dif)))
            improved=sum(d < -1e-12 for d in folds)
            if all(d < -1e-12 for d in differences) and improved>=3:
                status='advance'
            elif float(np.mean(differences)) < -1e-12:
                status='conditional'
            else:
                status='stop_no_replicated_gain'
            secondary={k:[ix[(ds,candidate)]['metrics'][k]-ix[(ds,parent)]['metrics'][k] for ix in index]
                       for k in ('average_precision','auroc','brier','recall','specificity')}
            decisions.append(dict(dataset=ds,candidate=candidate,parent=parent,status=status,
                log_loss_differences=differences,improved_scopes=improved,fold_differences=folds,
                auxiliary_differences=secondary,gate_type='development_scheduling_not_significance'))
    save(OUT/'decisions'/f'{output}.json',dict(at=now(),decisions=decisions))
    return decisions

def probability_diagnosis(engine, stage, output, with_calibration=False):
    links=read(OUT/'stages'/f'{stage}.links.json')
    spec=read(OUT/'stages'/f'{stage}.json')
    selected={scope:rows[0]['index'] for scope,rows in engine.rankings(stage).items() if rows[0]['score'] is not None}
    rows=[]
    for link in links:
        if link['index']!=selected.get(link['scope']):continue
        ds,repeat,fold,family=link['scope'].split('/')
        data=engine.data[f"{spec['cohort']}/{ds}/{repeat}/{fold}/{link['inner']}"]
        result=engine.get(link['uid']);role=data['roles'][data['evaluation_role']]
        y=np.asarray(role['labels']);p=np.asarray(result['probabilities']);loss=loss_values(y,p)
        order=np.argsort(-loss,kind='stable')
        row=dict(scope=link['scope'],inner=link['inner'],seed=link['seed'],uid=link['uid'],
            total_loss=float(loss.sum()),positive_loss=float(loss[y==1].mean()),negative_loss=float(loss[y==0].mean()),
            saturated_fraction=float(np.mean((p<1e-6)|(p>1-1e-6))),
            confident_error_fraction=float(np.mean(((p>.99)&(y==0))|((p<.01)&(y==1)))),
            tails={str(frac):dict(loss_share=float(loss[order[:max(1,int(np.ceil(len(y)*frac)))]].sum()/max(loss.sum(),1e-30)),
                   rows=[role['row_ids'][i] for i in order[:max(1,int(np.ceil(len(y)*frac)))]] ) for frac in (.01,.05)})
        if with_calibration:
            row['calibration']=[calibrate(data,result,strength) for strength in (.001,.01)]
        rows.append(row)
    save(OUT/'results'/f'{output}.json',dict(at=now(),rows=rows,
        interpretation='All records remain in primary analysis; tails are diagnostic; calibration fits V_sel only'))
    return rows
