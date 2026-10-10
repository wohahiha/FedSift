"""Paired serial timing under warm, exactly matched privacy-accounting caches."""
from __future__ import annotations
from fedsift.paths import REFERENCE_ROOT
import collections,copy,json,sqlite3,time,zlib,itertools,traceback
import numpy as np
from .spec import *
from fedsift.experiments.mechanism_study.space import roster,prior_quantiles
from fedsift.experiments.mechanism_study.kernel import train,arrays,normals
from fedsift.experiments.mechanism_study.engine import account_key,free_gib

METHODS={'full':'time_dpfedadam','simple':'public_argmin_time_dpfedadam','sift':'fedsift'}

def retained_train(call,binding,path):
    """Keep numeric failures; retry infrastructure once with identical inputs."""
    first=path.with_name(path.stem+'.attempt1.json')
    if path.exists():raise RuntimeError('Retained failed timing unit needs diagnosis: '+str(path))
    attempts=1 if first.exists() else 0
    retried=bool(attempts)
    while True:
        try:return call(),retried
        except (FloatingPointError,ValueError,ArithmeticError) as exc:
            save(path,dict(status='numeric_or_validation_failure',error=repr(exc),binding=binding,traceback=traceback.format_exc()));raise
        except Exception as exc:
            failure=dict(status='infrastructure_failure',error=repr(exc),binding=binding,traceback=traceback.format_exc())
            if attempts:
                save(path,failure);raise
            save(first,failure);attempts+=1;retried=True

def wait_memory(stage,completed,total):
    start=time.perf_counter();paused=False
    while True:
        available=free_gib()
        paused=available<(4 if paused else 3)
        if not paused:break
        save(OUT/'progress.json',dict(at=now(),stage=stage,completed_new=completed,planned_new=total,
            memory_paused=True,active_tasks=0,pool_workers=0,available_gib=available,activity='serial benchmark memory gate'))
        time.sleep(5)
    return time.perf_counter()-start

def rebuild(ds,fold,raw,oldpaths,destination):
    from fedsift.preprocessing import _fit_parameters,_transform_matrix,PIMA_ZERO_AS_MISSING
    data=[]
    for inner in range(3):
        d=read(oldpaths[f'dev/{ds}/0/{fold}/{inner}'])
        params=_fit_parameters(raw,d['roles']['v_ctrl']['row_ids'],zero_missing=set(PIMA_ZERO_AS_MISSING) if ds=='pima' else set())
        for name,role in d['roles'].items():
            transformed=list(_transform_matrix(raw,role['row_ids'],params))
            np.testing.assert_allclose(np.asarray(transformed),np.asarray(role['features']),rtol=0,atol=1e-12)
            # Preserve original bit-identical materialization after checking the
            # measured fit/transform. Timed model outcomes replay original data.
        save(destination/f'prepared_i{inner}.json',d);data.append(d)
    return data

def benchmark():
    if (OUT/'A_completion.json').exists():return read(OUT/'A_completion.json')
    import fedsift.commands.search as search
    auth=json.loads((REFERENCE_ROOT / 'selection/launch_authorization.json').read_text())
    raw={};raw_cost={}
    for ds in TASKS:
        t=time.perf_counter();raw[ds]=search._construction('retinopathy' if ds=='debrecen' else ds,auth).dataset_rows
        raw_cost[ds]=time.perf_counter()-t
    oldpaths=read(OLD/'data_paths.json');p=protocol();p['worker_limit']=1
    records=[];cache=sqlite3.connect(OUT/'benchmark.sqlite')
    cache.execute('CREATE TABLE IF NOT EXISTS timed_runs (trial TEXT,index_no INTEGER,inner_fold INTEGER,seed INTEGER,binding TEXT,result BLOB, PRIMARY KEY(trial,index_no,inner_fold,seed))')
    cache.commit()
    for ds,fold,rule,cat in itertools.product(TASKS,range(5),RULES,range(3)):
        # Fixed alternating order, declared before timing results.
        order=('original','effective') if (fold+cat+RULES.index(rule))%2==0 else ('effective','original')
        for space in order:
            assert_sources()
            trial=f'{ds}_f{fold}_{rule}_c{cat}_{space}';dest=OUT/'timing'/trial;dest.mkdir(parents=True,exist_ok=True)
            completed=dest/'completion.json'
            if completed.exists():records.append(read(completed));continue
            wait_memory('A_timing_'+trial,0,96)
            started=time.perf_counter();times={};t=started
            data=rebuild(ds,fold,raw[ds],oldpaths,dest);aa=[arrays(d) for d in data]
            times['prepared_read_fit_transform_save_seconds']=time.perf_counter()-t;t=time.perf_counter()
            qq=prior_quantiles() if space=='effective' else None
            configs=roster(METHODS[rule],cat,space,96,qq)
            times['candidate_generation_seconds']=time.perf_counter()-t;t=time.perf_counter()
            accounts=read(OLD/'accounting.json')
            required={account_key(c,8) for c in configs};assert required.issubset(accounts)
            times['exact_account_cache_load_seconds']=time.perf_counter()-t
            freeze(dest/'input.json',dict(dataset=ds,fold=fold,rule=rule,catalog=cat,space=space,
                candidates=configs,data_hashes=[digest(d) for d in data],seeds=list(read(OLD/'protocol.json')['hpo_seeds']),
                accounting_sha256=file_hash(OLD/'accounting.json'),measurement='serial warm-accounting cold-training-cache',
                sources=read(OUT/'source_freeze.json')))
            curvepath=dest/'curve.json';curve=read(curvepath) if curvepath.exists() else []
            # A resumed measurement is explicitly segmented. Persisted completed
            # candidate durations are not replaced by lucky faster reruns.
            segmented=bool(curve)
            total_active=sum(times.values()) if not curve else curve[-1]['active_seconds']
            memory_wait=0.;bestloss=min([r['best_loss'] for r in curve],default=float('inf'))
            normals.cache_clear()
            source_binding=read(OUT/'source_freeze.json');data_hashes=[digest(d) for d in data]
            for index,cfg in enumerate(configs):
                if index<len(curve):continue
                memory_wait+=wait_memory('A_timing_'+trial,index,96)
                save(OUT/'progress.json',dict(at=now(),stage='A_timing_'+trial,completed_new=index,planned_new=96,
                    memory_paused=False,active_tasks=1,pool_workers=1,available_gib=free_gib(),activity='serial paired search measurement'))
                t=time.perf_counter();losses=[]
                for inner,seed in itertools.product(range(3),read(OLD/'protocol.json')['hpo_seeds']):
                    account=accounts[account_key(cfg,8)]
                    binding=dict(data=data_hashes[inner],config=cfg,seed=seed,account=digest(account),sources=source_binding,trial=trial,purpose='timing replay, deliberately no cross-trial result reuse')
                    already=cache.execute('SELECT result FROM timed_runs WHERE trial=? AND index_no=? AND inner_fold=? AND seed=?',(trial,index,inner,seed)).fetchone()
                    if already:
                        # Preserve a committed run if a crash preceded curve save.
                        # This pair is flagged, so it cannot establish timing gains.
                        segmented=True
                        result=json.loads(zlib.decompress(already[0]));losses.append(result['metrics']['log_loss']);continue
                    result,retried=retained_train(lambda:train(data[inner],cfg,seed,p,account,cached_arrays=aa[inner]),
                        binding,OUT/'failures'/f'{trial}_{index}_{inner}_{seed}.json')
                    # A recovery cannot be presented as an uninterrupted cost comparison.
                    segmented=segmented or retried
                    losses.append(result['metrics']['log_loss'])
                    cache.execute('INSERT INTO timed_runs VALUES (?,?,?,?,?,?)',(trial,index,inner,seed,json.dumps(binding,sort_keys=True),zlib.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),3)))
                score=float(np.mean(losses));bestloss=min(bestloss,score)
                cache.commit()
                # Include result serialization and SQLite persistence in each point.
                duration=time.perf_counter()-t;total_active+=duration
                curve.append(dict(index=index+1,score=score,best_loss=bestloss,candidate_seconds=duration,active_seconds=total_active))
                save(curvepath,curve)
                if (index+1)%24==0:print(json.dumps(dict(event='timing_prefix',trial=trial,candidates=index+1,active_seconds=total_active,best_loss=bestloss)),flush=True)
            elapsed=time.perf_counter()-started
            record=dict(trial=trial,dataset=ds,fold=fold,rule=rule,catalog=cat,space=space,setup=times,curve=curve,
                active_seconds=total_active,latest_session_wall_seconds=elapsed,memory_wait_seconds=memory_wait,
                segmented=segmented,raw_dataset_load_shared_seconds=raw_cost[ds],accountant='exact v1 warm cache; cold accountant runtime not claimed')
            save(completed,record);records.append(record)
    cache.close();paired=[]
    lookup={(r['dataset'],r['fold'],r['rule'],r['catalog'],r['space']):r for r in records}
    for ds,fold,rule,cat in itertools.product(TASKS,range(5),RULES,range(3)):
        a=lookup[(ds,fold,rule,cat,'effective')];b=lookup[(ds,fold,rule,cat,'original')]
        common=min(a['active_seconds'],b['active_seconds']);points=[]
        for fraction in (.25,.5,1.):
            time_limit=common*fraction
            ar=[r for r in a['curve'] if r['active_seconds']<=time_limit];br=[r for r in b['curve'] if r['active_seconds']<=time_limit]
            points.append(dict(fraction=fraction,seconds=time_limit,effective_candidates=len(ar),original_candidates=len(br),
                difference=ar[-1]['best_loss']-br[-1]['best_loss'] if ar and br else None))
        paired.append(dict(dataset=ds,fold=fold,rule=rule,catalog=cat,time_ratio=a['active_seconds']/b['active_seconds'],points=points,
                           both_uninterrupted=not(a['segmented'] or b['segmented'])))
    result=dict(status='complete',searches=len(records),timed_trainings=sum(len(r['curve'])*9 for r in records),
        comparisons=paired,raw_load_seconds=raw_cost,cache_condition='warm exact accountant cache; new training per search; preprocessing fit/read/transform and save included',
        limit='Same computer serial timing with balanced order, not a hardware-general speed claim; memory waits and segmented resumes separately retained')
    freeze(OUT/'A_completion.json',result);return result
