from __future__ import annotations
from fedsift.paths import REFERENCE_ROOT

import copy
import json
import numpy as np
from .common import ROOT,CODE,OUT,STUDY,DATASETS,DEV_SEEDS,CHECK_SEEDS,read,save,freeze,protect,protocol,seed_for,digest,write_text,sources
from .kernel import validate_data

REFERENCE = REFERENCE_ROOT/'standard_error_development'

def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/'protected_before.json',protect())
    freeze(OUT/'protocol.json',protocol())
    freeze(OUT/'research_contract.json',dict(
        authorization='User explicitly requested implementation of the complete three-direction loop plan, 2026-09-28.',
        primary='Uncalibrated log loss, separately for pima and debrecen',
        development_noise=list(DEV_SEEDS),additional_development_noise=list(CHECK_SEEDS),
        budgets=[24,48,96],catalogs=[0,1,2],one_boundary_extension=True,
        correction_gamma=[0,.5,1],correction_floor=[0,.1],clip=[.25,.5,1,2,4],l2=[0,.0001,.001,.01],
        calibration_penalties=[.001,.01],primary_comparisons=6,
        confirmation=dict(outer_repeats=3,outer_folds=5,inner_folds=3,noise_streams=10,
                          interpretation='Internal repeated confirmation on historically investigated patients'),
        exclusions=['No online manuscript changes','No new algorithm families beyond A/B/C',
                    'No tuning after confirmation output','No joint-release DP claim for benchmark sweeps'],
        status='Implementation and execution authorized; scientific conclusions remain pending'))
    ref=read(REFERENCE/'study_freeze.json')
    paths={}
    for name,expected in ref['binding']['prepared'].items():
        data=read(REFERENCE/'prepared'/name)
        if digest(data)!=expected:
            raise ValueError('Historical prepared binding mismatch')
        data.update(study=STUDY+'/development',outer_repeat=0)
        validate_data(data)
        key=f"dev/{data['dataset']}/0/{data['outer_fold']}/{data['inner_fold']}"
        path=OUT/'prepared'/f"dev_{name}"
        freeze(path,data);paths[key]=str(path)
    freeze(OUT/'data_paths.json',paths)
    parents={}
    for job in ref['jobs']:
        if job['outputs'][0]['method']=='original':
            parents[f"{job['dataset']}/0/{job['outer_fold']}"]=job['config']
    if len(parents)!=10:
        raise ValueError('Expected ten historical parent scopes')
    freeze(OUT/'historical_parents.json',parents)
    write_text(OUT/'README.md', '''# 三方向循环研究与实验\n\n本研究执行用户批准的 A 搜索与尺度、B 噪声二阶矩、C 裁剪与概率误差计划。\n\n- `protocol.json`、`research_contract.json`：冻结设计与授权边界。\n- `stages/`：每轮先冻结假设、候选、父配置，再保存完成情况。\n- `runs.sqlite`：带完整输入绑定的训练结果；未加噪诊断仅用于公共基准。\n- `progress.json`：最新实际进度；未完成阶段不能解释为完成。\n- `validation.json`：实现核对结果。\n- `reports/`：阶段和最终研究报告。\n\n正式在线文稿、旧训练源码与历史结果不修改。\n''')
    return paths

def make_subsets(paths):
    expanded=dict(paths)
    for key,path in paths.items():
        if not key.startswith('dev/'):
            continue
        original=read(path)
        for subset in range(3):
            data=copy.deepcopy(original)
            for name,role in data['roles'].items():
                if not name.startswith('client_'):
                    continue
                grouped={}
                for i,g in enumerate(role['group_ids']):
                    grouped.setdefault(g,[]).append(i)
                selected=[]
                for label in (0,1):
                    groups=[g for g,ids in grouped.items() if role['labels'][ids[0]]==label]
                    groups.sort(key=lambda g:digest([STUDY,'subset',subset,key,name,g]))
                    take=max(1,round(len(groups)*2/3))
                    selected.extend(i for g in groups[:take] for i in grouped[g])
                selected.sort()
                for field in ('features','labels','row_ids','group_ids'):
                    role[field]=[role[field][i] for i in selected]
                role['reference_count']=len(selected)
            validate_data(data)
            data['provenance']={'parent_data_sha256':digest(original),'subset':subset,'fraction_target':2/3,
                                'fixed_control_preprocessing_validation':True}
            subkey=key.replace('dev/',f'subset{subset}/',1)
            subpath=OUT/'prepared'/f"subset{subset}_{path_name(path)}"
            freeze(subpath,data);expanded[subkey]=str(subpath)
    save(OUT/'data_paths_with_subsets.json',expanded)
    return expanded

def path_name(path):
    from pathlib import Path
    return Path(path).name

def fresh_confirmation():
    # Called only after the method/search/analysis freeze has been written.
    if not (OUT/'confirmation_freeze.json').exists():
        raise ValueError('Confirmation methods must be frozen before preparation')
    if (OUT/'confirmation_paths.json').exists():
        return read(OUT/'confirmation_paths.json')
    import fedsift.commands.search as search
    from fedsift.nested_plan import generate_nested_plan,freeze_nested_plan,client_partition_policy_fingerprint
    from fedsift.group_manifest import group_records
    from fedsift.preprocessing import _fit_parameters,_transform_matrix,PIMA_ZERO_AS_MISSING
    from fedsift.modeling import build_fixed_model,extract_model_state,InitializationDomain
    authorization=json.loads((REFERENCE_ROOT / 'selection/launch_authorization.json').read_text())
    paths={}
    for ds in DATASETS:
        construction=search._construction('retinopathy' if ds=='debrecen' else ds,authorization)
        rows=construction.dataset_rows
        groups={g.group_id:g for g in group_records(construction.group_manifest)}
        row_groups={row:g.group_id for g in groups.values() for row in g.row_ids}
        labels=dict(zip(rows.row_ids,rows.labels))
        study=STUDY+'/confirmation/'+ds
        plan=generate_nested_plan(construction.group_manifest,study_id=study)
        plan=freeze_nested_plan(plan,construction.group_manifest,
             protocol_sha256=digest(read(OUT/'confirmation_freeze.json')),implementation_sha256=digest(sources()),
             client_policy_sha256=client_partition_policy_fingerprint())
        partitions=[digest(r['outer_partition']['assignment']) for r in plan['repetitions']]
        if len(set(partitions))!=3:raise ValueError('Outer repeat memberships unexpectedly identical')
        freeze(OUT/'confirmation'/f'{ds}_nested_plan.json',plan)
        for repeat,rep in enumerate(plan['repetitions']):
            for fold,outer in enumerate(rep['outer_folds']):
                domain=InitializationDomain(study_id=study,outer_repeat=repeat,outer_fold=fold,
                    client_id='server',model_role='global_screening_model')
                model=build_fixed_model('logistic_screening',len(rows.feature_names),
                    initialization_seed=protocol()['initialization_seed'],initialization_domain=domain)
                state=extract_model_state(model)
                initial=state['output.weight'].flatten().tolist()+state['output.bias'].tolist()
                for inner in (0,1,2,-1):
                    bundle=outer['outer_refit'] if inner==-1 else outer['inner_folds'][inner]
                    eval_role='outer_test' if inner==-1 else 'inner_validation'
                    members={**bundle['clients'],'v_ctrl':bundle['roles']['v_ctrl'],
                        'v_sel':bundle['roles']['v_sel'],eval_role:outer['outer_test'] if inner==-1 else bundle['inner_validation']}
                    role_ids={name:sorted(row for g in membership['group_ids'] for row in groups[g].row_ids)
                              for name,membership in members.items()}
                    pre=_fit_parameters(rows,role_ids['v_ctrl'],zero_missing=set(PIMA_ZERO_AS_MISSING) if ds=='pima' else set())
                    roles={name:dict(row_ids=ids,group_ids=[row_groups[r] for r in ids],
                         features=list(_transform_matrix(rows,ids,pre)),labels=[labels[r] for r in ids]) for name,ids in role_ids.items()}
                    for name,role in roles.items():
                        if name.startswith('client_'):role['reference_count']=len(role['labels'])
                    data=dict(dataset=ds,study=study,outer_repeat=repeat,outer_fold=fold,inner_fold=inner,
                        roles=roles,evaluation_role=eval_role,initial_parameters=initial,
                        preprocessing=dict(fit_role='v_ctrl',fit_row_ids=role_ids['v_ctrl'],feature_parameters=pre),
                        source_sha256=rows.source_sha256,registered_plan_sha256=digest(plan))
                    validate_data(data)
                    key=f'confirmation/{ds}/{repeat}/{fold}/{inner}'
                    path=OUT/'prepared'/f'confirmation_{ds}_r{repeat}_f{fold}_i{inner}.json'
                    freeze(path,data);paths[key]=str(path)
    freeze(OUT/'confirmation_paths.json',paths)
    return paths
