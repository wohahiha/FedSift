from __future__ import annotations
import collections,math
import numpy as np
from .common import *

def loss_profile(result):
    labels=np.asarray(result['labels']);probability=np.clip(np.asarray(result['probabilities']),1e-7,1-1e-7)
    native=-(labels*np.log(probability)+(1-labels)*np.log1p(-probability))
    stable=np.asarray(result['record_losses'])
    profiles={}
    for name,loss in (('native',native),('stable',stable)):
        total=max(float(loss.sum()),np.finfo(float).tiny)
        profiles[name]=dict(mean=float(loss.mean()),
            tail1=float(np.sort(loss)[-max(1,math.ceil(.01*len(loss))):].sum()/total),
            tail5=float(np.sort(loss)[-max(1,math.ceil(.05*len(loss))):].sum()/total),
            classes={str(label):dict(count=int(sum(labels==label)),mean=float(loss[labels==label].mean())) for label in (0,1)})
    return profiles

def record_analysis(engine,stage):
    links=read(OUT/'stages'/f'{stage}.links.json');rows=[]
    for link in links:
        record=engine.ledger.get(link['uid'])
        if record['status']!='complete':continue
        r=record['result'];loss=np.asarray(r['record_losses']);yy=np.asarray(r['labels']);g=r['geometry_trace'];ct=r['control_trace']
        row=dict(scope=link['scope'],uid=link['uid'],inner=link['inner'],seed=link['seed'],metrics=r['metrics'],max_zero=r['max_zero_streak'],
            tail1=float(np.sort(loss)[-max(1,math.ceil(.01*len(loss))):].sum()/max(loss.sum(),np.finfo(float).tiny)),
            tail5=float(np.sort(loss)[-max(1,math.ceil(.05*len(loss))):].sum()/max(loss.sum(),np.finfo(float).tiny)),
            high_confidence_errors=int(sum((np.asarray(r['probabilities'])>.99)&(yy==0))+sum((np.asarray(r['probabilities'])<.01)&(yy==1))),
            clipping=float(np.mean([t[3] for t in r['diagnostics']])) if r['diagnostics'] else 0,
            alpha_gt1=float(np.mean([t[0]>1 for t in r['diagnostics']])) if r['diagnostics'] else 0,
            upper_fraction=float(np.mean([t['selected']==t['upper'] for t in ct])) if ct else 0,
            boundary_decreasing_fraction=float(np.mean([t['selected']==t['upper'] and t['points'][-1]['mean']<t['points'][-2]['mean'] for t in ct])) if ct else 0,
            control_evaluations=sum(t['evaluations'] for t in ct),control_seconds=sum(t['elapsed_seconds'] for t in ct),
            spectrum_adjustment_fraction=float(np.mean([t['adjusted']>0 for t in g])) if g else 0,
            direction_cosine=float(np.mean([t['cosine'] for t in g if t['cosine'] is not None])) if any(t['cosine'] is not None for t in g) else None)
        row['loss_profile']=loss_profile(r)
        row['tail_loss_definition']='stable_logit_cross_entropy'
        rows.append(row)
    save(OUT/'analysis'/f'{stage}.diagnostics.json',rows);return rows

def gate(dev,check,direction):
    output={}
    labels=sorted({scope.split('/')[-1] for scope in dev})
    for ds in TASKS:
        for label in labels:
            if '_parent_' in label:continue
            rule=next(r for r in sorted(ALL_RULES,key=len,reverse=True) if label.endswith('_'+r))
            baseline=f'{direction}_parent_{rule}';deltas=[]
            for fold in range(5):
                scope=f'{ds}/0/{fold}/';dd=dev.get(scope+label);cc=check.get(scope+label)
                bd=dev.get(scope+baseline);bc=check.get(scope+baseline)
                if not all((dd,cc,bd,bc)) or any(v[0]['score'] is None for v in (dd,cc,bd,bc)):continue
                deltas.append(dict(fold=fold,DEV=dd[0]['score']-bd[0]['score'],CHECK=cc[0]['score']-bc[0]['score']))
            if len(deltas)!=5:state='repair'
            else:
                d=np.mean([v['DEV'] for v in deltas]);c=np.mean([v['CHECK'] for v in deltas]);consistent=sum(v['DEV']+v['CHECK']<0 for v in deltas)
                state='advance' if d<0 and c<0 and consistent>=3 else ('conditional' if d+c<0 else 'end')
            output[f'{ds}/{label}']=dict(state=state,deltas=deltas,DEV=float(np.mean([v['DEV'] for v in deltas])) if deltas else None,CHECK=float(np.mean([v['CHECK'] for v in deltas])) if deltas else None)
    return output

def direction_report(direction,dev,check,gates,representatives):
    lines=[f'# {direction} 方向开发报告','', '参数由 DEV 内层评价选择，CHECK 提供开发复核。','', '| 任务与候选 | DEV 损失差 | CHECK 损失差 | 处理 |','|---|---:|---:|---|']
    decisions=dict(advance='晋升',conditional='条件保留',end='分支结束',repair='诊断修复')
    for key,g in sorted(gates.items()):
        if g['DEV'] is not None:lines.append(f"| {key} | {g['DEV']:.7f} | {g['CHECK']:.7f} | {decisions[g['state']]} |")
    lines+=['','主要代表依据 DEV 排名冻结，公平调参的父流程作为比较对象。','',f'代表配置记录：`selected/{direction}.json`。']
    textfile(OUT/'reports'/f'{direction}_方向报告.md','\n'.join(lines)+'\n')

def mechanism_signature(direction,cfg):
    settings=cfg.get('psg',{})
    if direction=='P':
        public=settings.get('public',{})
        return (public.get('initialization','original'),public.get('decomposition','pipeline'),
                public.get('robust',False),public.get('prep','P')=='P',public.get('ctrl','P')=='P',
                public.get('prep','P')==public.get('ctrl','P'))
    if direction=='L':
        line=settings.get('line',{})
        return (line.get('search','original'),line.get('reference',1),line.get('fallback',1),line.get('upper',1)>1)
    geo=settings.get('geometry',{})
    return (geo.get('kind','identity'),geo.get('length','preserve'),geo.get('refresh',5))

def representatives(direction,dev,gates):
    output={}
    for ds in TASKS:
        labels=sorted({s.rsplit('/',1)[1] for s in dev if s.startswith(ds+'/') and s.endswith('_sift') and '_parent_' not in s})
        labels=[label for label in labels if all(dev.get(f'{ds}/0/{f}/{label}') and
                dev[f'{ds}/0/{f}/{label}'][0]['score'] is not None and
                np.isfinite(dev[f'{ds}/0/{f}/{label}'][0]['score']) for f in range(5))]
        if not labels:raise ValueError('Representative family requires complete DEV evidence: '+direction+'/'+ds)
        ranked=sorted(labels,key=lambda label:(np.mean([dev[f'{ds}/0/{f}/{label}'][0]['score'] if dev[f'{ds}/0/{f}/{label}'][0]['score'] is not None else float('inf') for f in range(5)]),label))
        eligible=[label for label in ranked if gates[ds+'/'+label]['state'] in ('advance','conditional')]
        primary=(eligible or ranked)[0]
        signature=tuple(mechanism_signature(direction,dev[f'{ds}/0/{f}/{primary}'][0]['config']) for f in range(5))
        complementary=[label for label in eligible if label!=primary and
            tuple(mechanism_signature(direction,dev[f'{ds}/0/{f}/{label}'][0]['config']) for f in range(5))!=signature]
        secondary=complementary[0] if complementary else None
        output[ds]=dict(primary=primary,secondary=secondary,gate=gates[ds+'/'+primary],
            selection=dict(parameter_source='DEV',candidate_order='DEV mean across five scopes',
                           review_source='fixed CHECK routing',primary_role='reviewed_representative' if eligible else 'mechanism_analysis',
                           complementary_signature=list(signature)),
            configurations={str(f):dev[f'{ds}/0/{f}/{primary}'][0]['config'] for f in range(5)},
            secondary_configurations={str(f):dev[f'{ds}/0/{f}/{secondary}'][0]['config'] for f in range(5)} if secondary else {})
    return output
