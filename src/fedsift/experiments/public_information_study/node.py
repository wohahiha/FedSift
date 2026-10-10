"""A durable, leased node consumes complete comparison blocks."""
from __future__ import annotations
import argparse,concurrent.futures as cf,multiprocessing,platform,resource,subprocess,traceback
from functools import lru_cache
from .common import *
from .lease_handoff import acknowledgements
from fedsift.experiments.mechanism_study.engine import free_gib

def environment():
    import numpy,scipy
    return dict(host=platform.node(),python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,machine=platform.machine(),threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})

def execute(request_path):
    from .data import materialize
    from .kernel import train
    request=read(request_path);directory=Path(request_path).parent;assert_sources(request['sources'])
    started=time.perf_counter();hashes={};failures=[]
    for job in request['jobs']:
        target=directory/'units'/f"{job['uid']}.json"
        if target.exists():
            record=read(target)
            if record['binding']!=job['binding']:raise ValueError('Cached attempt binding differs')
            hashes[job['uid']]=digest(record);continue
        while True:
            lease=read(directory/'lease.json')
            if lease.get('state')=='superseded':return dict(state='superseded')
            if lease['until']>=time.time():break
            save(directory/'waiting.json',dict(at=now(),reason='lease_renewal',uid=job['uid']))
            time.sleep(2)
        save(directory/'current.json',dict(at=now(),uid=job['uid'],pid=os.getpid(),completed=len(hashes)))
        for attempt in range(2):
            try:
                original=read(ROOT/job['data_path'])
                if digest(original)!=job['binding']['data']:raise ValueError('Data binding differs')
                data=materialize(original,job['config'].get('psg',{}).get('public'),job.get('partition',0))
                result=train(data,job['config'],job['seed'],request['protocol'],job['account'])
                record=dict(status='complete',binding=job['binding'],result=result);break
            except (FloatingPointError,ArithmeticError) as exc:
                record=dict(status='numeric_failure',binding=job['binding'],error=str(exc),traceback=traceback.format_exc());break
            except ValueError as exc:
                record=dict(status='implementation_failure',binding=job['binding'],error=str(exc),traceback=traceback.format_exc());break
            except Exception as exc:
                record=dict(status='infrastructure_failure',binding=job['binding'],error=str(exc),traceback=traceback.format_exc())
                save(directory/'failures'/f"{job['uid']}.{attempt}.json",record)
        save(target,record);hashes[job['uid']]=digest(record)
        if record['status']!='complete':failures.append(dict(uid=job['uid'],status=record['status']))
    receipt=dict(block=request['block'],attempt=request['attempt'],hashes=hashes,failures=failures,environment=environment(),
        elapsed_seconds=time.perf_counter()-started,peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,at=now())
    save(directory/'receipt.json',receipt);return receipt

@lru_cache(maxsize=1)
def hardware():
    logical=os.cpu_count() or 1
    try:
        rows=subprocess.check_output(['lscpu','-p=CORE,SOCKET'],text=True).splitlines()
        physical=len(set(r for r in rows if r and not r.startswith('#')))
    except Exception:physical=logical
    host=Path(os.environ.get('FEDSIFT_HOST_MEMORY_FILE',OUT/'host_memory.json'))
    if host.exists():
        measured=read(host);physical=int(measured.get('physical_cores',physical));logical=int(measured.get('logical_cores',logical))
    return dict(logical=logical,physical=physical,candidates=sorted({n for n in (1,2,4,8,16,32,physical,logical) if 1<=n<=logical}))

def run(node):
    import fcntl
    directory=OUT/'nodes'/node;directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'node.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.write(str(os.getpid()));lock.flush()
    freeze(directory/'environment.json',environment());save(directory/'hardware.json',hardware())
    validation=read(OUT/'validation/execution_verification.json') if (OUT/'validation/execution_verification.json').exists() else {}
    futures={};pool=None;pool_size=0;paused=False;peak=max(.1,validation.get('worker_peak_gib',.25));last=0;completed=0;review=0
    while True:
        available=free_gib();paused=available<(4 if paused else 3)
        if not futures and available-1.3*peak<4:paused=True
        if not futures and time.time()-review>=300 and available>=4+1.3*peak and not (OUT/'quiesce.json').exists():
            if pool:pool.shutdown();pool=None;pool_size=0
            from .capacity import benchmark
            prior=read(directory/'capacity.json') if (directory/'capacity.json').exists() else None
            # Repeat the fixed pilot when resource capacity or observed throughput changes materially.
            measured=prior.get('memory_available',0) if prior else 0
            eligible=max([n for n in hardware()['candidates'] if available-1.3*peak*n>=4] or [1])
            tested=max([r['workers'] for r in prior.get('tested',[])] or [0]) if prior else 0
            expected_measurement='training_save_delivery_ack' if node=='edss' else 'training_save'
            if prior is None or abs(available-measured)>1 or not prior.get('tested') or eligible>tested or prior.get('measurement')!=expected_measurement:
                policy=benchmark(node,hardware(),peak);peak=max(peak,policy['peak_worker_gib'])
            review=time.time()
        policy=read(directory/'capacity.json') if (directory/'capacity.json').exists() else dict(workers=1)
        requested=max(1,min(int(policy['workers']),hardware()['logical']))
        if pool and not futures and (paused or pool_size!=requested):pool.shutdown();pool=None;pool_size=0
        if not paused:
            pending=[p for p in sorted((directory/'attempts').glob('*/request.json')) if not (p.parent/'receipt.json').exists() and p not in futures.values() and read(p.parent/'lease.json').get('state')!='superseded' and read(p.parent/'lease.json')['until']>=time.time()]
            for path in pending:
                # Available memory already includes resident workers; account for each newly dispatched worker.
                if len(futures)>=requested or available-1.3*peak<4:break
                if pool is None:pool=cf.ProcessPoolExecutor(max_workers=requested,mp_context=multiprocessing.get_context('spawn'));pool_size=requested
                futures[pool.submit(execute,str(path))]=path;available-=1.3*peak
        for future in list(futures):
            if future.done():
                path=futures.pop(future)
                try:
                    result=future.result();peak=max(peak,result.get('peak_gib',0));completed+=len(result.get('hashes',{}))
                except Exception:
                    save(path.parent/'node_failure.json',dict(at=now(),traceback=traceback.format_exc()))
                    save(path.parent/'lease.json',dict(state='superseded',until=0))
        if time.time()-last>=15:
            save(directory/'status.json',dict(at=now(),epoch=time.time(),pid=os.getpid(),active=len(futures),workers=pool_size,
                requested=requested,available_gib=free_gib(),memory_paused=paused,peak_worker_gib=peak,completed_units=completed,
                active_attempts=[p.parent.name for p in futures.values()],
                lease_acknowledgements=acknowledgements(directory,[p.parent.name for p in futures.values()]),environment=environment()))
            last=time.time()
        time.sleep(1)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--node',default='local');args=parser.parse_args();run(args.node)
