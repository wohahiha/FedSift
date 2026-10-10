"""Independent recomputation of stored predictions and attack-score summaries."""
import collections
import csv
import gzip
import math
import time
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score
from .common import *

def numeric_prediction_check(result):
    y=np.asarray(result['labels']);p=np.asarray(result['probabilities']);q=np.clip(p,1e-7,1-1e-7)
    loss=-y*np.log(q)-(1-y)*np.log1p(-q)
    threshold=result['threshold'];pred=p>=threshold
    tp=int(np.sum(pred & (y==1)));fp=int(np.sum(pred & (y==0)))
    fn=int(np.sum(~pred & (y==1)));tn=int(np.sum(~pred & (y==0)))
    metrics=dict(log_loss=float(loss.mean()),auroc=float(roc_auc_score(y,p)),
                 average_precision=float(average_precision_score(y,p)),brier=float(np.mean((p-y)**2)),
                 recall=tp/(tp+fn),specificity=tn/(tn+fp),accuracy=float(np.mean(pred==y)),
                 fnr=fn/(tp+fn),precision=tp/(tp+fp) if tp+fp else 0.,
                 f1=2*tp/(2*tp+fp+fn),tp=tp,fp=fp,fn=fn,tn=tn)
    error=max(abs(value-result['metrics'][key]) for key,value in metrics.items())
    if error>1e-12:
        raise ValueError('Independent saved-prediction metric comparison '+str(error))
    return error,loss

def interval(values,seed):
    values=np.asarray(values,float);rng=np.random.default_rng(seed)
    boot=[]
    for _ in range(20):
        index=rng.integers(0,len(values),size=(100,len(values)))
        boot.extend(values[index].mean(axis=1).tolist())
    return [float(v) for v in np.quantile(boot,[.025,.975])]

def audit(engine):
    from .selection import PREFIX
    plan=read(OUTPUT/'plan.json');sources=read(OUTPUT/'source_freeze.json')
    from fedsift.experiments.public_information_study.common import assert_sources
    assert_sources(sources)
    for relative,expected in plan['parent_artifacts'].items():
        if file_hash(ROOT/relative)!=expected:
            raise ValueError('Preserved parent artifact hash: '+relative)
    links=read(OUTPUT/'stages'/f'{PREFIX}security_outer.links.json')
    expected_models=2*3*5*(2*10+1)
    if len(links)!=expected_models*14:
        raise ValueError('Security coverage expected 630 models and 8820 units')
    rows=[];max_error=0.;model_units=collections.Counter();means=collections.defaultdict(list)
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    costs=collections.defaultdict(list);communications={}
    prediction_path=OUTPUT/'exports/validation_predictions.csv.gz'
    prediction_path.parent.mkdir(parents=True,exist_ok=True)
    engine.rpc.call('reserve',key='validation-prediction-export',amount=256*1024*1024,kind='data')
    try:
        with gzip.open(prediction_path,'wt',encoding='utf-8',newline='') as handle:
            writer=csv.writer(handle);writer.writerow(['uid','parent_uid','task','repeat','fold','method','noise','condition','client','record','group','label','probability','threshold','loss'])
            for index,link in enumerate(links):
                engine.read_activity(PREFIX+'audit','复算预测和攻击指标')
                record=engine.rpc.call('get',uid=link['uid'])
                if record is None or record['status']!='complete' or digest(record['binding'])!=link['uid']:
                    raise ValueError('Complete supplemental scientific unit identity')
                binding=record['binding'];result=record['result'];scope=link['scope'].split('/')
                task,repeat,fold,method=scope;kind=link['kind'];condition=(link.get('attack') or {}).get('kind',kind)
                variant=(link.get('attack') or {}).get('variant','')
                client=(link.get('attack') or {}).get('client','')
                model_units[(task,method,kind)]+=1
                key=(task,method,condition,variant)
                for metric,value in result['metrics'].items():
                    if value is not None:
                        rows.append(dict(uid=link['uid'],parent_uid=link['parent_uid'],task=task,repeat=repeat,fold=fold,
                                         method=method,noise=link['seed'],condition=condition,variant=variant,client=client,
                                         metric=metric,value=value,source='registered_result_ledger'))
                        means[(*key,metric)].append(value)
                costs[key].append(result['elapsed_seconds'])
                if kind in ('clean_replay','poisoning'):
                    if kind=='clean_replay':
                        dimension=len(result['parameters'])
                        communications[(task,method)]=dict(task=task,method=method,parameter_dimension=dimension,
                            scalar_bytes=8,clients=5,rounds=50,uploaded_bytes=dimension*8*5*50,
                            downloaded_bytes=dimension*8*5*50,wire_metadata='实际网络封装由传输工具记录')
                    error,loss=numeric_prediction_check(result);max_error=max(max_error,error)
                    parent=engine.rpc.call('get',uid=link['parent_uid'],detail=True)['result']
                    yy=np.asarray(parent['labels']);pp=np.clip(np.asarray(parent['probabilities']),1e-7,1-1e-7)
                    oldloss=-yy*np.log(pp)-(1-yy)*np.log1p(-pp)
                    if result['row_ids']!=parent['row_ids']:
                        raise ValueError('Paired prediction record identities')
                    for i,(rid,gid,label,prob,lv) in enumerate(zip(result['row_ids'],result['group_ids'],result['labels'],result['probabilities'],loss)):
                        writer.writerow([link['uid'],link['parent_uid'],task,repeat,fold,method,link['seed'],condition,client,rid,gid,label,prob,result['threshold'],float(lv)])
                        groups[(task,method,condition,'loss')][str(gid)].append(float(lv))
                        if kind=='poisoning':
                            groups[(task,method,condition,'paired_loss_increase')][str(gid)].append(float(lv-oldloss[i]))
                    if kind=='clean_replay' and result['clean_replay_check']['maximum_absolute_error']>1e-12:
                        raise ValueError('Full target replay identity')
                elif kind=='membership':
                    mask=np.asarray(result['evaluation_mask']);members=np.asarray(result['members']);scores=np.asarray(result['scores'])
                    auc=float(roc_auc_score(members[mask],scores[mask]))
                    max_error=max(max_error,abs(auc-result['metrics']['auroc']))
                    if abs(auc-result['metrics']['auroc'])>1e-12:
                        raise ValueError('Independent membership AUROC')
                    if set(result['calibration_groups']) & set(result['evaluation_groups']):
                        raise ValueError('Attack calibration/evaluation group isolation')
                elif kind=='reconstruction':
                    truth=np.asarray(result['truth']);recovered=np.asarray(result['reconstructed'])
                    span=np.maximum(np.asarray(result['high'])-result['low'],1e-8)
                    mae=np.mean(np.abs(recovered-truth)/span)
                    if abs(mae-result['metrics']['normalized_mae'])>1e-12:
                        raise ValueError('Independent reconstruction MAE')
                    max_error=max(max_error,float(abs(mae-result['metrics']['normalized_mae'])))
                if index%100==0:
                    save(OUTPUT/'audit_progress.json',dict(at=now(),checked_units=index+1,total_units=len(links),maximum_absolute_error=max_error))
    finally:
        engine.rpc.call('release',key='validation-prediction-export')
    table=OUTPUT/'validation_metrics.csv'
    with table.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for key,values in sorted(means.items()):
        task,method,condition,variant,metric=key
        summary.append(dict(task=task,method=method,condition=condition,variant=variant,metric=metric,
                            mean=float(np.mean(values)),count=len(values),minimum=float(np.min(values)),maximum=float(np.max(values))))
    group_summary=[]
    for key,bins in sorted(groups.items()):
        values=[float(np.mean(v)) for v in bins.values()]
        group_summary.append(dict(task=key[0],method=key[1],condition=key[2],metric=key[3],
                                  mean=float(np.mean(values)),group_count=len(values),ordinary_95_interval=interval(values,int(digest([STUDY,*key])[:8],16))))
    account_audit=[]
    account_keys=set()
    for link in parent_jobs_for_audit():
        record=engine.rpc.call('get',uid=link['uid'],detail=True);cfg=record['binding']['config'];account=engine.account(cfg,8)
        key=digest(account)
        if key in account_keys:continue
        account_keys.add(key)
        if account['private'] and (account['full_epsilon']>8 or len(account['sigmas'])!=50 or account['schedule']!=cfg['privacy_schedule']):
            raise ValueError('Final private account budget/schedule')
        account_audit.append(dict(account_digest=key,full_epsilon=account['full_epsilon'],target_epsilon=account['target_epsilon'],
                                  rounds=len(account['sigmas']),delta=engine.protocol['delta']))
    save(OUTPUT/'summary.json',dict(at=now(),model_metrics=summary,group_loss_intervals=group_summary,
         training_costs=[dict(task=k[0],method=k[1],condition=k[2],variant=k[3],count=len(v),median_seconds=float(np.median(v)),sum_seconds=float(np.sum(v))) for k,v in sorted(costs.items())],
         privacy_accounts=account_audit,communication=list(communications.values()),
         coverage=[dict(task=k[0],method=k[1],kind=k[2],units=v) for k,v in sorted(model_units.items())]))
    report=['# 终版算法补充验证结果','',f'两项任务共评价 {expected_models} 个保存模型，完成 {len(links)} 项复算和攻击评价。',
            '非隐私 FedAvg 通过每个外层划分的内部验证选择参数。私有模型采用已验收的终版设置和保存结果。',
            '成员推断采用预测概率和真实标签；攻击器拟合样本与评价样本按记录组分开。属性重构允许攻击者读取模型参数，特征范围取自公共数据。',
            '标签翻转和符号攻击分别覆盖五个客户端位置。符号攻击将单个客户端上传的更新乘以 −3，评价阈值沿用对应干净模型。','',
            '|任务|方法|条件|指标|均值|评价次数|','|---|---|---|---|---:|---:|']
    selected_metrics={'log_loss','auroc','maximum_advantage','calibrated_advantage','normalized_mae','optimization_failure_rate'}
    for row in summary:
        if row['metric'] in selected_metrics:
            report.append(f"|{row['task']}|{row['method']}|{row['condition']} {row['variant']}|{row['metric']}|{row['mean']:.6f}|{row['count']}|")
    report+=['',f'独立复算的最大绝对误差为 {max_error:.3g}。损失区间按记录组重新抽样，两项任务分别计算；完整概率、攻击分数、参数与训练轨迹保存在主账本中。',
             '隐私会计逐项核对了噪声计划、50轮训练和 ε=8 的预算。实际计时按训练函数记录；通信量按模型维度、五个客户端和50轮计算。',
             '结果表保留每项攻击条件和逐项比较所需的模型身份，供论文图表与统计分析使用。']
    (OUTPUT/'补充验证结果报告.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    outputs={p.relative_to(OUTPUT).as_posix():file_hash(p) for p in [table,prediction_path,OUTPUT/'summary.json',OUTPUT/'补充验证结果报告.md']}
    freeze(OUTPUT/'completion.json',dict(at=now(),study=STUDY,plan_digest=digest(plan),source_digest=digest(sources),
           checked_security_units=len(links),target_models=expected_models,maximum_absolute_error=max_error,
           parent_artifacts_preserved=True,outputs=outputs,status='compute_and_numeric_audit_complete'))

def parent_jobs_for_audit():
    from .selection import parent_jobs
    return parent_jobs()
