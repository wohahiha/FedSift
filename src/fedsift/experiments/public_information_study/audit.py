from __future__ import annotations
import csv,gzip,math,collections
import numpy as np
from scipy.special import expit
from .common import *
from .data import materialize
from .kernel import calibrate
from fedsift.benchmark_metrics import metrics,sensitivity_threshold

def bootstrap(groups):
    ids=sorted(groups);totals=np.asarray([sum(groups[g]) for g in ids]);counts=np.asarray([len(groups[g]) for g in ids]);rng=np.random.default_rng(seed('record_bootstrap'))
    samples=[]
    for first in range(0,10000,128):
        weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=min(128,10000-first))
        samples.extend(((weights@totals)/(weights@counts)).tolist())
    return dict(effect=float(totals.sum()/counts.sum()),ordinary_95=np.quantile(samples,[.025,.975]).tolist(),
        bonferroni_six=np.quantile(samples,[.05/12,1-.05/12]).tolist(),groups=len(ids),repetitions=10000)

def run(engine):
    assert_sources(read(OUT/'source_freeze.json'))
    protected=read(OUT/'protected_before.json')
    for rel,h in protected.items():
        if file_hash(ROOT/rel)!=h:raise ValueError('Protected artifact differs: '+rel)
    stages=['confirm_outer']+[f'confirm_e{e}_outer' for e in (4,12) if (OUT/'stages'/f'confirm_e{e}_outer.completion.json').exists()]
    exports=OUT/'exports';exports.mkdir(parents=True,exist_ok=True);verified=0;cells={};calibrations=[]
    with gzip.open(exports/'predictions.csv.gz','wt',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['stage','task','repeat','fold','method','noise','record','group','label','logit','probability','loss','threshold'])
        for stage in stages:
            for link in read(OUT/'stages'/f'{stage}.links.json'):
                record=engine.ledger.get(link['uid'])
                if record['status']!='complete':raise ValueError('Final comparison includes retained failure: '+link['uid'])
                result=record['result'];yy=np.asarray(result['labels']);pp=np.asarray(result['probabilities']);zz=np.asarray(result['logits'])
                recalc=metrics(yy,pp,result['threshold'])
                if max(abs(recalc[k]-result['metrics'][k]) for k in recalc)>1e-12:raise ValueError('Independent saved metric comparison')
                if max(abs(expit(zz)-pp))>1e-12:raise ValueError('Saved logits/probabilities')
                original=read(ROOT/engine.paths[link['data_key']]);cfg=record['binding']['config'];data=materialize(original,cfg.get('psg',{}).get('public'),record['binding']['partition'])
                selection=data['roles']['v_sel'];sx=np.column_stack([selection['features'],np.ones(len(selection['labels']))]);threshold=sensitivity_threshold(selection['labels'],expit(sx@result['parameters']))
                if threshold['threshold']!=result['threshold']:raise ValueError('Threshold selection replay')
                for strength in (.001,.01):calibrations.append(dict(stage=stage,uid=link['uid'],strength=strength,result=calibrate(data,result,strength)))
                ds,repeat,fold,method=link['scope'].split('/');loss=-(yy*np.log(np.clip(pp,1e-7,1-1e-7))+(1-yy)*np.log1p(-np.clip(pp,1e-7,1-1e-7)))
                for i,(rid,gid) in enumerate(zip(result['row_ids'],result['group_ids'])):
                    writer.writerow([stage,ds,repeat,fold,method,link['seed'],rid,gid,int(yy[i]),float(zz[i]),float(pp[i]),float(loss[i]),result['threshold']])
                    if stage=='confirm_outer':cells[(ds,int(repeat),link['seed'],rid,method)]=(gid,float(loss[i]),int(yy[i]))
                verified+=1
    save(exports/'calibrations.json',calibrations)
    comparisons={};competitive={}
    for ds in TASKS:
        methods=sorted({k[-1] for k in cells if k[0]==ds});competitive[ds]={m:float(np.mean([v[1] for k,v in cells.items() if k[0]==ds and k[-1]==m])) for m in methods}
        for direction in ('P','L','G'):
            candidate=direction+'_sift';parent='baseline_sift';groups=collections.defaultdict(list);repeats=collections.defaultdict(list);streams=collections.defaultdict(list);classes=collections.defaultdict(list)
            for key,value in cells.items():
                if key[0]!=ds or key[-1]!=candidate:continue
                other=cells[(*key[:-1],parent)];difference=value[1]-other[1]
                groups[value[0]].append(difference);repeats[key[1]].append(difference);streams[key[2]].append(difference);classes[value[2]].append(difference)
            summary=bootstrap(groups);summary.update(repeat_effects={str(k):float(np.mean(v)) for k,v in repeats.items()},noise_effects={str(k):float(np.mean(v)) for k,v in streams.items()},class_effects={str(k):float(np.mean(v)) for k,v in classes.items()})
            score=competitive[ds][candidate];top=min(competitive[ds].values())
            summary['decision']='默认采用' if summary['bonferroni_six'][1]<0 and score<=top+1e-4 else ('按条件采用' if summary['effect']<0 else '机制分析保留')
            comparisons[ds+'/'+direction]=summary
    save(OUT/'final_statistics.json',dict(comparisons=comparisons,competition=competitive))
    lines=['# 算法与论文采用决策','', '三次分组五折、每折十个共同噪声流的内部重复确认已汇总。','', '| 任务与方向 | 平均损失差 | 六项同时覆盖区间 | 决定 |','|---|---:|---|---|']
    for key,row in comparisons.items():lines.append(f"| {key} | {row['effect']:.7f} | {row['bonferroni_six']} | {row['decision']} |")
    lines+=['','区间按原始记录组配对重采样，覆盖已保存模型下的样本组成变化。','', '逐记录预测、原生指标、统一校准与各重复、噪声流结果见 exports 和 final_statistics.json。']
    textfile(OUT/'算法与论文采用决策.md','\n'.join(lines)+'\n')
    textfile(OUT/'reports/跨方向组合与独立增量报告.md','# 跨方向组合与独立增量\n\n组合由各任务通过开发复核的方向构成，完整四单元或八单元经过共同局部调参。配置、DEV 与 CHECK 结果见 selected/combine.json；最终竞争结果见 final_statistics.json。\n')
    textfile(OUT/'reports/原因归纳.md','# 原因归纳\n\n公共信息、预处理、初始化、步长、方向、尺度与筛选的作用，分别由 P、L、G 机制对照、参数循环和最终主比较核对。各轮 diagnosis 文件记录类别、概率尾部、裁剪、搜索和曲率轨迹。采用决定逐项关联 final_statistics.json 与各方向报告。\n')
    save(OUT/'verification.json',dict(at=now(),status='passed',saved_prediction_runs=verified,protected_files=len(protected),sources=len(read(OUT/'source_freeze.json')),comparisons=6))
    save(OUT/'completion.json',dict(at=now(),status='awaiting_scientific_review',computational_validation='passed',
        remote_acceptance=(OUT/'remote/deployment_acceptance.json').exists(),review_items=['方向归因与反例逐项审阅','组合交互差与成本核对','双机上线离线实证','算法采用决定与源结果映射']))
    event('confirmation_audit_ready',comparisons=6,verified=verified)
