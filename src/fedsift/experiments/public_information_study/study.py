from __future__ import annotations
import itertools
import numpy as np
from .common import *
from .catalog import mechanisms,own_parents,best,scale,clip_l2,boundary
from .analysis import record_analysis,gate,representatives,direction_report

QUESTIONS={
'P':dict(question='公共预处理、控制分工与初始化各自贡献',alternative='样本规模、坐标、填补、公共监督与父参数',internal='公共统计、初始预测、裁剪与接受轨迹',performance='原生损失及类别、缺失与尾部记录变化'),
'L':dict(question='搜索分辨率、范围、参照与回退的作用',alternative='父学习率、公共拟合和评价次数',internal='候选排序、支持判定、端点与零步',performance='公共收益与内层收益的配对传递'),
'G':dict(question='公共曲率方向是否改善优化',alternative='位移长度、阻尼、刷新和父尺度',internal='谱、方向夹角、长度与接受位移',performance='长度保持与标量对照的预测增量')}

def axis_context(config,axis):
    context=changed(config,clip_norm=config.get('research',{}).get('clip_norm',1),
                    l2=config.get('research',{}).get('l2',0))
    context['research'].pop(axis)
    return canonical(context)

def fair_steps(engine,name,pools,partition=0,epsilon=8):
    args=dict(partition=partition,epsilon=epsilon,hypothesis=dict(phase='公平尺度与 C/L2 循环',parent=name,routing='前两尺度→C/L2→尺度配合→趋势边界→CHECK'))
    a=yield (name+'_scale1',scale(pools),DEV,args)
    b=yield (name+'_cl2',clip_l2(best(a,2)),DEV,args)
    # C/L2 receive their predeclared one-step boundary extension.
    expanded=best(b)
    for scope,rows in b.items():
        good=[r for r in rows if r['score'] is not None];winner=good[0]
        for axis,factor in (('clip_norm',2),('l2',3)):
            target=winner['config'].get('research',{}).get(axis,1 if axis=='clip_norm' else 0)
            context=axis_context(winner['config'],axis)
            matched=[r for r in good if axis_context(r['config'],axis)==context]
            by_value={r['config'].get('research',{}).get(axis,1 if axis=='clip_norm' else 0):r for r in matched};values=sorted(by_value)
            if len(values)<2:continue
            for edge,adj,mult in ((values[0],values[1],1/factor),(values[-1],values[-2],factor)):
                if target==edge and target>0 and by_value[edge]['score']<by_value[adj]['score']-1e-12:
                    expanded[scope].append(changed(winner['config'],**{axis:target*mult}))
    e=yield (name+'_cl2_boundary',expanded,DEV,args)
    c=yield (name+'_scale2',scale(best(e)),DEV,args)
    d=yield (name+'_scale_boundary',boundary(c),DEV,args)
    selected=best(d);freeze(OUT/'selected'/f'{name}.json',dict(pools=selected,selection='DEV',partition=partition,epsilon=epsilon))
    check=yield (name+'_check',selected,CHECK,args)
    record_analysis(engine,name+'_scale_boundary');record_analysis(engine,name+'_check')
    return d,check

def fair_parallel(engine,requests):
    generators={name:fair_steps(engine,name,pools,**kwargs) for name,pools,kwargs in requests};pending={name:next(g) for name,g in generators.items()};results={}
    while pending:
        for name,(stage,pools,seeds,args) in pending.items():engine.submit(stage,pools,seeds,**args)
        engine.drain([v[0] for v in pending.values()])
        for name,(stage,_,_,_) in list(pending.items()):
            try:pending[name]=generators[name].send(engine.rankings(stage))
            except StopIteration as done:results[name]=done.value;del pending[name]
    return results

def fair(engine,name,pools,partition=0,epsilon=8):
    return fair_parallel(engine,[(name,pools,dict(partition=partition,epsilon=epsilon))])[name]

def p_followups():
    pp=read(OUT/'parents.json');pools={}
    diagnostics=read(OUT/'diagnostics/public_baseline.json')['rows']
    robust_tasks={r['scope'].split('/')[1] for r in diagnostics if r['robust_trigger']}
    for root in scopes():
        for rule in ALL_RULES:
            base=pp[root+'/'+rule];pools[f'{root}/P_parent_{rule}']=[base]
            for prep in ('A','B'):
                for part in ('scale','imputation'):
                    pools[f'{root}/P_{part}_{prep}_{rule}']=[recipe(base,public=dict(prep=prep,ctrl='P',decomposition=part))]
                if root.split('/')[0] in robust_tasks:pools[f'{root}/P_robust_{prep}_{rule}']=[recipe(base,public=dict(prep=prep,ctrl='P',robust=True))]
            for prep,ctrl in itertools.product(('P','A','B'),repeat=2):
                pools[f'{root}/P_{prep}{ctrl}_{rule}']=[recipe(base,public=dict(prep=prep,ctrl=ctrl))]
            pools[f'{root}/P_warm_{rule}']=[recipe(base,public=dict(initialization='warm',public_l2=ll)) for ll in (.0001,.001,.01,.1)]
    return pools

def p_decomposition_mechanisms():
    pp=read(OUT/'parents.json');pools={}
    diagnostics=read(OUT/'diagnostics/public_baseline.json')['rows']
    robust_tasks={r['scope'].split('/')[1] for r in diagnostics if r['robust_trigger']}
    for root in scopes():
        for rule in RULES:
            base=project(pp[root+'/sift'],rule)
            pools[f'{root}/P_parent_{rule}']=[base]
            for prep in ('A','B'):
                for part in ('scale','imputation'):
                    pools[f'{root}/P_{part}_{prep}_{rule}']=[recipe(base,public=dict(prep=prep,ctrl='P',decomposition=part))]
                if root.split('/')[0] in robust_tasks:
                    pools[f'{root}/P_robust_{prep}_{rule}']=[recipe(base,public=dict(prep=prep,ctrl='P',robust=True))]
            pools[f'{root}/P_warm_{rule}']=[recipe(base,public=dict(initialization='warm',public_l2=ll)) for ll in (.0001,.001,.01,.1)]
    return pools

def public_reference(engine):
    pp=read(OUT/'parents.json');pools={}
    for root in scopes():
        base=copy.deepcopy(pp[root+'/full']);base.pop('record_dp',None);base.pop('privacy_schedule',None)
        pools[root+'/P_public_only_full']=[recipe(base,public=dict(initialization='only',public_l2=ll)) for ll in (.0001,.001,.01,.1)]
    ranks=engine.run('P3_public_reference',pools,hypothesis=dict(question='公共监督自身与后续 DP 增量',label_budget='完整公共池 P',selection='四个公共 L2'))
    engine.run('P3_public_reference_check',best(ranks),CHECK);record_analysis(engine,'P3_public_reference_check')

def l_followups(engine,dev):
    pools=best(dev);out={}
    for scope,configs in pools.items():
        cfg=configs[0];line=cfg.get('psg',{}).get('line')
        if not line or '_bridge_' in scope or not scope.endswith('_sift'):continue
        root,label=scope.rsplit('/',1)
        for ref,fallback in itertools.product((0,1),repeat=2):
            out[f'{root}/{label.replace("_sift","")}_ref{ref}_fallback{fallback}_sift']=[recipe(cfg,line=dict(line,reference=ref,fallback=fallback))]
    # Search extensions are triggered by matching DEV curves and recorded endpoint behaviour.
    diag=read(OUT/'analysis/L_fair_scale_boundary.diagnostics.json')
    grouped={}
    for row in diag:grouped.setdefault(row['scope'],[]).append(row)
    for scope,configs in pools.items():
        cfg=configs[0];line=cfg.get('psg',{}).get('line')
        if not line:continue
        root,label=scope.rsplit('/',1)
        if line['budget']==17:
            other=scope.replace('_n17_','_n9_');earlier=dev.get(other)
            if earlier and dev[scope][0]['score']<earlier[0]['score']:
                out[root+'/'+label.replace('_n17_','_n33_')]=[recipe(cfg,line=dict(line,budget=33))]
        rows=grouped.get(scope,[])
        if line['upper']==2 and rows and np.mean([r['upper_fraction'] for r in rows])>=.1 and np.mean([r['boundary_decreasing_fraction'] for r in rows])>=.1:
            out[root+'/'+label.replace('_u2_','_u4_')]=[recipe(cfg,line=dict(line,upper=4))]
    for scope,configs in pools.items():
        if '_parent_' in scope:out[scope]=configs
    return complete_families(out,'L')

def g_followups(engine,dev):
    out={};diag=read(OUT/'analysis/G_fair_scale_boundary.diagnostics.json');grouped={}
    for row in diag:grouped.setdefault(row['scope'],[]).append(row)
    for scope,rows in dev.items():
        cfg=rows[0]['config'];geo=cfg.get('psg',{}).get('geometry')
        if not geo:
            out[scope]=[cfg];continue
        root,label=scope.rsplit('/',1);body,rule=label.rsplit('_',1)
        out[f'{root}/{body}_original_{rule}']=[recipe(cfg,geometry=dict(kind='identity'))]
        for length in ('raw','preserve','scalar'):
            out[f'{root}/{body}_{length}_{rule}']=[recipe(cfg,geometry=dict(geo,length=length))]
        for refresh in (0,1,5):
            out[f'{root}/{body}_refresh{refresh}_{rule}']=[recipe(cfg,geometry=dict(geo,refresh=refresh))]
        if np.mean([r['spectrum_adjustment_fraction'] for r in grouped.get(scope,[])])>.1:
            out[f'{root}/{body}_K100_{rule}']=[recipe(cfg,geometry=dict(geo,condition_bound=100))]
        z=geo['zeta'];adj=1.
        alternate=scope.replace(f'_z{z}_',f'_z{adj}_')
        if z in (.1,10.) and alternate in dev and rows[0]['score']<dev[alternate][0]['score']:
            out[f'{root}/{body}_extended_{rule}']=[recipe(cfg,geometry=dict(geo,zeta=z/10 if z==.1 else z*10))]
    return complete_families(out,'G')

def complete_families(pools,direction):
    pp=read(OUT/'parents.json')
    for ds in TASKS:
        examples={scope.rsplit('/',1)[1]:configs[0] for scope,configs in pools.items() if scope.startswith(ds+'/')}
        for label,example in examples.items():
            rule=next(r for r in sorted(ALL_RULES,key=len,reverse=True) if label.endswith('_'+r))
            for fold in range(5):
                scope=f'{ds}/0/{fold}'
                pools.setdefault(scope+'/'+label,[recipe(pp[scope+'/'+rule],**example.get('psg',{}))])
    return pools

def merge(a,b):
    out=copy.deepcopy(a)
    for scope,rows in b.items():
        out.setdefault(scope,[]).extend(rows);out[scope].sort(key=lambda r:(r['score'] is None,r['score'] or 0,digest(r['config'])))
    return out

def public_transfer_summary(ranks):
    result={}
    for scope,rows in ranks.items():
        root,label=scope.rsplit('/',1)
        if '_parent_' in label:continue
        rule=next(r for r in sorted(ALL_RULES,key=len,reverse=True) if label.endswith('_'+r))
        baseline=ranks[root+'/P_parent_'+rule]
        delta=rows[0]['score']-baseline[0]['score'] if all(v[0]['score'] is not None for v in (rows,baseline)) else None
        ds,_,fold=root.split('/')
        result.setdefault(ds+'/'+label,[]).append(dict(fold=int(fold),CHECK=delta))
    return {label:dict(deltas=rows,mean_CHECK=float(np.mean([r['CHECK'] for r in rows]))
                if len(rows)==5 and all(r['CHECK'] is not None for r in rows) else None) for label,rows in result.items()}

def attach_public_sensitivity(reps,panels):
    for ds,representative in reps.items():
        key=ds+'/'+representative['primary']
        checks=[representative['gate']['CHECK']]
        evidence={}
        for partition,panel in panels.items():
            transfer=panel['transfer'].get(key,{})
            retuned=panel['retuned'].get(key,{})
            checks.append(transfer.get('mean_CHECK'))
            evidence[partition]=dict(transfer=transfer,retuned=retuned)
        complete=len(checks)==3 and all(v is not None for v in checks)
        stable=complete and all(v<0 for v in checks)
        representative['public_sensitivity']=dict(partitions=evidence,transfer_CHECK=checks,
            state='repeatable' if stable else ('scope_dependent' if complete else 'review_required'))
        representative['gate']=copy.deepcopy(representative['gate'])
        representative['gate']['initial_state']=representative['gate']['state']
        if representative['gate']['state']=='advance' and not stable:
            representative['gate']['state']='conditional' if complete else 'repair'
    return reps

def finish_direction(engine,direction,dev,check):
    check={scope:[next(r for r in check[scope] if digest(r['config'])==digest(rows[0]['config']))] for scope,rows in dev.items()}
    gates=gate(dev,check,direction);reps=representatives(direction,dev,gates)
    if direction=='P':reps=attach_public_sensitivity(reps,read(OUT/'selected/P_public_sensitivity.json'))
    freeze(OUT/'selected'/f'{direction}.json',dict(dev=dev,check=check,gates=gates,representatives=reps))
    direction_report(direction,dev,check,gates,reps);event('direction_development_complete',direction=direction,representatives={k:v['primary'] for k,v in reps.items()})
    return reps

def development(engine):
    stages=[]
    for direction in ('P','L','G'):
        stage=direction+'1_mechanism';engine.submit(stage,mechanisms(direction),hypothesis=QUESTIONS[direction]);stages.append(stage)
    engine.drain(stages)
    for stage in stages:record_analysis(engine,stage)
    engine.run('P2_decomposition_mechanism',p_decomposition_mechanisms(),
               hypothesis=dict(question='公共尺度、填补与初始化的固定父参数分解',parent='v2 C_sift_11',routing='机制轨迹→公平调参'))
    record_analysis(engine,'P2_decomposition_mechanism')
    # Parameter loops are interleaved at stage boundaries by the common scheduler.
    first=fair_parallel(engine,[('P_fair',p_followups(),{}),('L_fair',own_parents(mechanisms('L'),'L'),{}),('G_fair',own_parents(mechanisms('G'),'G'),{})])
    pd,pc=first['P_fair'];ld,lc=first['L_fair'];gd,gc=first['G_fair'];public_reference(engine)
    lpools=l_followups(engine,ld);gpools=g_followups(engine,gd)
    for stage,pools in (('L3_reference_fallback_mechanism',lpools),('G2_direction_scale_mechanism',gpools)):
        engine.submit(stage,pools,hypothesis=dict(question='同一父参数的四单元机制分解',
                      parent='DEV 固定中心',routing='四单元归因→各单元同等调参'))
    engine.drain(['L3_reference_fallback_mechanism','G2_direction_scale_mechanism'])
    for stage in ('L3_reference_fallback_mechanism','G2_direction_scale_mechanism'):record_analysis(engine,stage)
    second=fair_parallel(engine,[('L_followup',lpools,{}),('G_followup',gpools,{})])
    lx,lxc=second['L_followup'];ld=merge(ld,lx);lc=merge(lc,lxc)
    gx,gxc=second['G_followup'];gd=merge(gd,gx);gc=merge(gc,gxc)
    # Public resource sensitivity uses fixed partitions and both parameter-transfer paths.
    preliminary=representatives('P',pd,gate(pd,pc,'P'));sensitive={}
    for root in scopes():
        ds=root.split('/')[0];label=preliminary[ds]['primary']
        for rule in RULES:
            candidate=root+'/'+label.removesuffix('_sift')+'_'+rule
            if candidate in pd:sensitive[candidate]=[pd[candidate][0]['config']]
            sensitive[root+'/P_parent_'+rule]=[pd[root+'/P_parent_'+rule][0]['config']]
    panels={}
    for partition in (1,2):
        transferred=engine.run(f'P4_partition{partition}_transfer',sensitive,CHECK,partition=partition)
        retuned_dev,retuned_check=fair(engine,f'P4_partition{partition}_retune',sensitive,partition=partition)
        record_analysis(engine,f'P4_partition{partition}_transfer')
        panels[str(partition)]=dict(transfer=public_transfer_summary(transferred),
                                   retuned=gate(retuned_dev,retuned_check,'P'))
    freeze(OUT/'selected/P_public_sensitivity.json',panels)
    result={'P':finish_direction(engine,'P',pd,pc),'L':finish_direction(engine,'L',ld,lc),'G':finish_direction(engine,'G',gd,gc)}
    return result

def exchange(engine,reps):
    pp=read(OUT/'parents.json');pools={};budget_pools={}
    for root in scopes():
        ds,_,fold=root.split('/');public=reps['P'][ds]['configurations'][fold].get('psg',{}).get('public',{})
        for direction in ('L','G'):
            selected=read(OUT/'selected'/f'{direction}.json')['dev'];label=reps[direction][ds]['primary']
            for rule in RULES:
                key=root+'/'+label.removesuffix('_sift')+'_'+rule
                candidate=selected[key][0]['config'] if key in selected else project(reps[direction][ds]['configurations'][fold],rule)
                for state in ('old','new'):
                    for variation,cfg in (('candidate',candidate),('parent',pp[root+'/'+rule])):
                        psg=cfg.get('psg',{}).copy()
                        if state=='new':psg['public']=public
                        pools[f'{root}/{direction}_{state}_{variation}_{rule}']=[recipe(cfg,**psg)]
                if reps[direction][ds]['gate']['state'] in ('advance','conditional'):
                    for schedule in ('uniform','two_phase'):
                        for variation,cfg in (('candidate',candidate),('parent',pp[root+'/'+rule])):
                            cfg=copy.deepcopy(cfg)
                            if schedule=='uniform':cfg['privacy_schedule']={'kind':'uniform'}
                            budget_pools[f'{root}/{direction}_{schedule}_{variation}_{rule}']=[cfg]
    fair(engine,'exchange',pools)
    migration={}
    if budget_pools:
        for epsilon in (8,4,12):
            dev=engine.run(f'budget_{epsilon}_dev',budget_pools,DEV,epsilon=epsilon);check=engine.run(f'budget_{epsilon}_check',budget_pools,CHECK,epsilon=epsilon)
            record_analysis(engine,f'budget_{epsilon}_check');migration[str(epsilon)]=dict(direct=dev,check=check)
        for epsilon in (4,12):
            reversed_effect=False
            for scope in migration[str(epsilon)]['direct']:
                if '_candidate_' not in scope:continue
                parent=scope.replace('_candidate_','_parent_')
                values=[migration[str(e)]['direct'][scope][0]['score']-migration[str(e)]['direct'][parent][0]['score'] for e in (8,epsilon)]
                if values[0]*values[1]<0:reversed_effect=True
            if reversed_effect:
                dev,check=fair(engine,f'budget_{epsilon}_retune',budget_pools,epsilon=epsilon);migration[str(epsilon)]['retuned']=dev
    freeze(OUT/'budget_policy.json',migration);return pools

def combine(engine,reps):
    pp=read(OUT/'parents.json');pools={}
    for root in scopes():
        ds,_,fold=root.split('/');active=[d for d in ('P','L','G') if reps[d][ds]['gate']['state'] in ('advance','conditional')]
        if len(active)<2:continue
        for toggles in itertools.product((0,1),repeat=len(active)):
            settings={}
            for direction,on in zip(active,toggles):
                if on:settings.update(reps[direction][ds]['configurations'][fold].get('psg',{}))
            for rule in RULES:
                pools[f'{root}/comb_{"".join(active)}_{"".join(map(str,toggles))}_{rule}']=[recipe(pp[root+'/'+rule],**settings)]
    if pools:dev,check=fair(engine,'combine',pools)
    else:dev=check={}
    freeze(OUT/'selected/combine.json',dict(dev=dev,check=check,reason='按任务保留方向形成组合目录'))
