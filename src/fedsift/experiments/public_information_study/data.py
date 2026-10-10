from __future__ import annotations
from fedsift.paths import REFERENCE_ROOT
import copy,math
from functools import lru_cache
import numpy as np
from .common import *
from fedsift.experiments.mechanism_study.kernel import validate_data

def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/'protocol.json',protocol())
    if not (OUT/'registration.json').exists():
        save(OUT/'registration.json',dict(at=now(),study=STUDY,authorization='用户授权执行三方向循环研究 v3 与弹性双机调度',
            interpretation='既有公共数据的内部重复研究',development_review='DEV 选参，CHECK 开发复核',paper_state='保持当前版本'))
    if (OUT/'preparation_complete.json').exists():return read(OUT/'data_paths.json')
    from fedsift.experiments.mechanism_study.common import protect
    freeze(OUT/'protected_before.json',protect())
    originals=read(OLD/'data_paths.json');paths={}
    for key,path in originals.items():
        if not key.startswith('dev/'):continue
        data=copy.deepcopy(read(resolve_history(path)));data.update(study=STUDY+'/development')
        data['origin_binding']=digest(read(resolve_history(path)))
        validate_data(data)
        destination=OUT/'prepared'/f'{key.replace("/","_")}.json'
        freeze(destination,data);paths[key]=destination.relative_to(ROOT).as_posix()
    freeze(OUT/'data_paths.json',paths)
    freeze(OUT/'parents.json',parents())
    freeze(OUT/'accounting.json',read(OLD/'accounting.json'))
    import fedsift.commands.search as search
    auth=read(REFERENCE_ROOT / 'selection/launch_authorization.json')
    for ds in TASKS:
        rows=search._construction('retinopathy' if ds=='debrecen' else ds,auth).dataset_rows
        values=[]
        for rid,xx,y in zip(rows.row_ids,rows.features,rows.labels):
            values.append(dict(row_id=rid,x=[None if math.isnan(float(x)) else float(x) for x in xx],y=int(y)))
        freeze(OUT/'raw'/f'{ds}.json',dict(rows=values,feature_names=list(rows.feature_names),source_sha256=rows.source_sha256))
    freeze(OUT/'input_freeze.json',{str(Path(p).relative_to(ROOT)):file_hash(p) for p in
        [OLD/'selected/C_retuned_dev.json',OLD/'protocol.json',OLD/'data_paths.json',OLD/'accounting.json']})
    freeze(OUT/'preparation_complete.json',dict(study=STUDY,scopes=len(paths)))
    return paths

def register_diagnostics():
    paths=read(OUT/'data_paths.json');rows=[]
    for key,path in paths.items():
        data=read(ROOT/path);reference=materialize(data)['public_views']['parameters']
        for partition in (0,1,2):
            parts=halves(data,partition)
            for name in ('A','B'):
                fitted=stats(data,parts[name]);xx=matrix(data['dataset'],parts[name]);ratio=np.asarray(fitted['scale'])/reference['scale']
                rows.append(dict(scope=key,partition=partition,view=name,parameters=fitted,
                    effective_counts=np.sum(np.isfinite(xx),axis=0).tolist(),scale_ratio=ratio.tolist(),
                    robust_trigger=bool(np.max(abs(ratio-1))>.25)))
    freeze(OUT/'diagnostics/public_baseline.json',dict(threshold=.25,criterion='任一特征半组尺度相对变化超过 25%',rows=rows))
    return rows

@lru_cache(maxsize=2)
def raw(ds):return read(OUT/'raw'/f'{ds}.json')

def halves(data,partition):
    role=data['roles']['v_ctrl'];groups={}
    for rid,gid,y in zip(role['row_ids'],role['group_ids'],role['labels']):
        groups.setdefault(gid,[]).append((rid,y))
    selected={'A':[],'B':[]}
    for label in (0,1):
        gg=[g for g,rows in groups.items() if rows[0][1]==label]
        gg.sort(key=lambda g:digest([STUDY,'public',data['dataset'],data['outer_repeat'],data['outer_fold'],data['inner_fold'],partition,g]))
        for i,g in enumerate(gg):selected['A' if i%2==0 else 'B'].extend(r for r,_ in groups[g])
    selected['P']=list(role['row_ids'])
    for name,ids in selected.items():
        yy=[role['labels'][role['row_ids'].index(i)] for i in ids]
        if len(ids)<2 or set(yy)!={0,1}:raise ValueError('Public view needs both classes: '+name)
    return {k:sorted(v) for k,v in selected.items()}

def matrix(ds,ids):
    source=raw(ds);lookup={v['row_id']:v['x'] for v in source['rows']}
    x=np.asarray([[np.nan if v is None else v for v in lookup[i]] for i in ids],dtype=float)
    if ds=='pima':
        missing={'Glucose','BloodPressure','SkinThickness','Insulin','BMI'}
        for j,name in enumerate(source['feature_names']):
            if name in missing:x[x[:,j]==0,j]=np.nan
    return x

def stats(data,ids,robust=False):
    ds=data['dataset'];x=matrix(ds,ids);whole=matrix(ds,data['roles']['v_ctrl']['row_ids'])
    med=[];fallback=[]
    for j in range(x.shape[1]):
        v=x[:,j][np.isfinite(x[:,j])]
        if len(v)==0:
            v=whole[:,j][np.isfinite(whole[:,j])];fallback.append(j)
        if len(v)==0:raise ValueError('Public feature has zero observed values')
        med.append(float(np.median(v)))
    filled=np.where(np.isnan(x),np.asarray(med),x)
    mean=np.asarray([math.fsum(col)/len(col) for col in filled.T])
    sd=np.asarray([math.sqrt(math.fsum((float(v)-m)**2 for v in col)/len(col)) for col,m in zip(filled.T,mean)])
    if robust:
        center=np.median(filled,axis=0);iqr=(np.quantile(filled,.75,axis=0)-np.quantile(filled,.25,axis=0))/1.349
        scale=np.where(iqr>0,iqr,sd)
    else:center=mean;scale=sd
    scale=np.where(scale>0,scale,1.)
    source_ids=data['roles']['v_ctrl']['row_ids']
    return dict(median=med,center=center.tolist(),scale=scale.tolist(),fallback_features=fallback,
        fallback_sources={str(j):[rid for rid,value in zip(source_ids,whole[:,j]) if np.isfinite(value)] for j in fallback},
        fit_ids=ids,robust=robust)

def materialize(original,public=None,partition=0):
    data=copy.deepcopy(original);spec=public or {};parts=halves(data,partition)
    prep=spec.get('prep','P');ctrl=spec.get('ctrl','P');robust=spec.get('robust',False);decomp=spec.get('decomposition','pipeline')
    legacy=data['preprocessing'].get('feature_parameters',data['preprocessing'].get('parameters'))
    ref=dict(median=[r['median'] for r in legacy],center=[r['post_imputation_mean'] for r in legacy],scale=[r['standardization_scale'] for r in legacy])
    parameters=stats(data,parts[prep],robust) if prep!='P' or robust or decomp!='pipeline' else dict(ref,fit_ids=parts['P'],fallback_features=[],robust=False)
    if decomp=='scale':
        parameters['median']=ref['median']
        xx=matrix(data['dataset'],parts[prep]);xx=np.where(np.isnan(xx),parameters['median'],xx)
        parameters['center']=xx.mean(0).tolist()
        ss=xx.std(0);parameters['scale']=np.where(ss>0,ss,1).tolist()
    elif decomp=='imputation':parameters.update(center=ref['center'],scale=ref['scale'])
    transformed=prep!='P' or robust or decomp!='pipeline'
    for name,role in data['roles'].items():
        if transformed:
            xx=matrix(data['dataset'],role['row_ids'])
            role['features']=((np.where(np.isnan(xx),parameters['median'],xx)-parameters['center'])/parameters['scale']).tolist()
    pool=copy.deepcopy(data['roles']['v_ctrl'])
    ii=[pool['row_ids'].index(i) for i in parts[ctrl]]
    data['roles']['v_ctrl']={k:[v[i] for i in ii] for k,v in pool.items()}
    data['public_pool']=pool
    if decomp=='scale':
        w=np.asarray(data['initial_parameters']);ratio=np.asarray(parameters['scale'])/ref['scale']
        data['initial_parameters']=(w[:-1]*ratio).tolist()+[float(w[-1]+np.sum(w[:-1]*(np.asarray(parameters['center'])-ref['center'])/ref['scale']))]
        data['l2_factors']=(1/ratio**2).tolist()+[0.]
    data['public_views']=dict(partition=partition,prep_ids=parts[prep],control_ids=parts[ctrl],curvature_ids=parts['P'],
        initialization_ids=parts['P'],parameters=parameters,recipe=spec)
    validate_data(data)
    eval_ids=set(data['roles'][data['evaluation_role']]['row_ids'])
    if eval_ids.intersection(pool['row_ids']):raise ValueError('Evaluation/public overlap')
    return data
