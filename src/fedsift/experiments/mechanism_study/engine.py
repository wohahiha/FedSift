"""Bounded process pool, content-addressed runs, and immutable stage manifests."""
from __future__ import annotations
from fedsift.paths import PACKAGE_ROOT, REFERENCE_ROOT

import concurrent.futures as cf
import copy
import ctypes
import json
import math
import multiprocessing
import os
import sqlite3
import time
import traceback
import zlib
import subprocess
from pathlib import Path

from .common import OUT, CODE, digest, file_hash, freeze, now, read, save
from .kernel import train, arrays, validate_data
from .accounting import calibrate as calibrate_schedule

_DATA = {}
_ARRAYS = {}
_HOST_MEMORY=(0.,100.)

def host_memory_snapshot(path):
    try:
        value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        age=time.time()-float(value['epoch_seconds'])
        available=float(value['available_gib'])
        if 0<=age<=45 and math.isfinite(available) and available>=0:
            return available
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return None

def initializer(paths,expected_sources=None):
    global _DATA, _ARRAYS
    if expected_sources is not None:
        for relative,expected in expected_sources.items():
            if file_hash(PACKAGE_ROOT/relative)!=expected:raise ValueError('Worker source binding mismatch')
    _DATA = {key:read(path) for key,path in paths.items()}
    for d in _DATA.values():
        validate_data(d)
    _ARRAYS = {key:arrays(d) for key,d in _DATA.items()}

def run_batch(jobs, protocol):
    results = []
    for job in jobs:
        try:
            result = train(_DATA[job['data_key']],job['config'],job['seed'],protocol,job['account'],
                           cached_arrays=_ARRAYS[job['data_key']])
            results.append((job['uid'],'complete',result))
        except (FloatingPointError, ValueError, ArithmeticError) as exc:
            results.append((job['uid'],'numeric_or_validation_failure',dict(error=str(exc),traceback=traceback.format_exc())))
        except Exception as exc:
            results.append((job['uid'],'infrastructure_failure',dict(error=str(exc),traceback=traceback.format_exc())))
    return results

def free_gib():
    global _HOST_MEMORY
    if not hasattr(ctypes,'windll'):
        lines=Path('/proc/meminfo').read_text().splitlines()
        guest=int(next(line for line in lines if line.startswith('MemAvailable:')).split()[1])/2**20
        host_path=os.environ.get('FEDSIFT_HOST_MEMORY_FILE')
        if host_path:
            host=host_memory_snapshot(host_path)
            # A missing/stale host reading must pause dispatch, never silently
            # substitute the larger WSL guest allowance.
            return min(guest,host) if host is not None else 0.
        probe=Path('/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe')
        if probe.exists() and time.monotonic()-_HOST_MEMORY[0]>15:
            try:
                value=subprocess.check_output([str(probe),'-NoProfile','-NonInteractive','-Command',
                     '(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory'],timeout=15)
                _HOST_MEMORY=(time.monotonic(),float(value.decode().strip())/2**20)
            except (OSError,subprocess.SubprocessError,ValueError):
                _HOST_MEMORY=(time.monotonic(),0.)
        return min(guest,_HOST_MEMORY[1])
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                    *[(k,ctypes.c_ulonglong) for k in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]]
    status = MemoryStatus(); status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError('Cannot query available memory')
    return status.available/2**30

def account_key(cfg, epsilon):
    return digest([cfg.get('privacy_schedule'),epsilon if 'record_dp' in cfg else None])

class Engine:
    def __init__(self, protocol, data_paths, destination=OUT):
        self.protocol = protocol; self.paths = {k:str(v) for k,v in data_paths.items()}
        self.out = Path(destination); self.out.mkdir(parents=True,exist_ok=True)
        self.data = {k:read(v) for k,v in self.paths.items()}
        self.hashes = {k:digest(v) for k,v in self.data.items()}
        self.db = sqlite3.connect(self.out/'runs.sqlite')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS runs (uid TEXT PRIMARY KEY, status TEXT NOT NULL, record BLOB NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (uid TEXT PRIMARY KEY, data_key TEXT, config TEXT, seed INTEGER, epsilon REAL, binding TEXT)')
        relevant = [Path(__file__).with_name('kernel.py'),Path(__file__).with_name('accounting.py'), PACKAGE_ROOT/'reference_training.py', PACKAGE_ROOT/'benchmark_metrics.py']
        self.kernel_binding = {p.relative_to(PACKAGE_ROOT).as_posix():file_hash(p) for p in relevant}
        self.accounts = read(self.out/'accounting.json') if (self.out/'accounting.json').exists() else {}
        # Reuse only full original accounting objects with exactly matching
        # schedule, target, q, delta and number of rounds. No scale equivalence.
        from .common import ROOT
        reused=[]
        for ref in ('standard_error_development','original_setting_stability'):
            path=REFERENCE_ROOT/'accounting'/ref/'accounting.json'
            if not path.exists():continue
            for value in read(path).values():
                if not value.get('private'):continue
                if (value.get('delta')!=protocol['delta'] or value.get('sample_rate')!=protocol['sample_rate']
                    or value.get('steps')!=protocol['rounds']):continue
                key=digest([value['schedule'],value['target_epsilon']])
                if key not in self.accounts:
                    self.accounts[key]=value;reused.append(dict(key=key,source=str(path),sha256=file_hash(path)))
        if reused:
            save(self.out/'accounting.json',self.accounts)
            save(self.out/'accounting_reuse.json',dict(sources=reused,rule='Exact complete accounted history and original shape'))
        self.pool = None
        self.pool_workers = 0
        self.new_count = 0

    def _ensure_pool(self, worker_limit):
        if self.pool is None:
            self.pool_workers = worker_limit
            self.pool = cf.ProcessPoolExecutor(max_workers=worker_limit,
                mp_context=multiprocessing.get_context('spawn'),initializer=initializer,
                initargs=(self.paths,self.kernel_binding))
        return self.pool

    def _release_pool(self):
        global _HOST_MEMORY
        if self.pool is None:
            return False
        self.pool.shutdown()
        self.pool = None
        self.pool_workers = 0
        _HOST_MEMORY = (0.,100.)
        return True

    def _release_when_idle(self, paused, futures):
        # Never interrupt a running unit. Completed results are saved before the
        # next iteration can release the pool and its retained accounting imports.
        if paused and not futures and self._release_pool():
            print(json.dumps(dict(event='idle_pool_released',at=now(),
                reason='Memory pause with no outstanding work')),flush=True)

    def close(self):
        self._release_pool(); self.db.close()

    def get(self, uid):
        row = self.db.execute('SELECT status,record FROM runs WHERE uid=?',(uid,)).fetchone()
        if row is None:
            return None
        return dict(status=row[0], **json.loads(zlib.decompress(row[1])))

    def ensure_accounts(self, configs, epsilon):
        wanted = {account_key(c,epsilon):c.get('privacy_schedule') if 'record_dp' in c else None for c in configs}
        pending = [(key,shape) for key,shape in wanted.items() if key not in self.accounts]
        futures = {}; index = 0;paused=False;start=time.perf_counter();last=0.
        while index<len(pending) or futures:
            available=free_gib()
            paused=available<(self.protocol['resume_free_gib'] if paused else self.protocol['minimum_free_gib'])
            active_limit=max(1,min(self.protocol['worker_limit'],int((available-self.protocol['minimum_free_gib'])/.65)))
            self._release_when_idle(paused,futures)
            while not paused and index<len(pending) and len(futures)<active_limit:
                key,shape = pending[index]; index += 1
                futures[self._ensure_pool(active_limit).submit(calibrate_schedule,self.protocol,epsilon,shape)] = key
            if futures:
                done,_ = cf.wait(futures,timeout=5,return_when=cf.FIRST_COMPLETED)
            else:
                time.sleep(5);done=set()
            for future in done:
                key = futures.pop(future); self.accounts[key] = future.result()
            if done:
                save(self.out/'accounting.json',self.accounts)
                if index % 25 == 0 or not futures:
                    print(json.dumps(dict(event='accounting',completed=index-len(futures),total=len(pending))),flush=True)
            elapsed=time.perf_counter()-start
            if (paused and not futures) or elapsed-last>=15 or (index==len(pending) and not futures):
                save(self.out/'progress.json',dict(at=now(),stage='accounting',memory_paused=paused,
                    available_gib=available,completed=index-len(futures),total=len(pending),
                    active_tasks=len(futures),pool_workers=self.pool_workers,elapsed_seconds=elapsed))
                last=elapsed

    def run(self, stage, pools, seeds, *, epsilon=8, cohort='dev', inner=True, hypothesis=None):
        """pools maps dataset/repeat/fold/method to an ordered config sequence."""
        for relative,expected in self.kernel_binding.items():
            if file_hash(PACKAGE_ROOT/relative)!=expected:raise ValueError('Execution source changed during process lifetime')
        stage_path = self.out/'stages'/f'{stage}.json'
        description = dict(stage=stage, pools=pools, seeds=list(seeds), epsilon=epsilon,
                           cohort=cohort, inner=inner, hypothesis=hypothesis,
                           kernel_binding=self.kernel_binding, protocol=self.protocol)
        freeze(stage_path,description)
        save(self.out/'progress.json',dict(at=now(),stage=stage,activity='checking_accounts_and_cache',
            active_tasks=0,pool_workers=self.pool_workers))
        configs = [c for values in pools.values() for c in values]
        self.ensure_accounts(configs,epsilon)
        links, jobs = [], {}
        for scope, candidates in pools.items():
            ds,repeat,fold,method = scope.split('/')
            for index,cfg in enumerate(candidates):
                for inner_fold in (range(3) if inner else (-1,)):
                    data_key = f'{cohort}/{ds}/{repeat}/{fold}/{inner_fold}'
                    executable=copy.deepcopy(cfg)
                    scaling=executable.get('research',{}).pop('tau_scale_by_inner',None)
                    if scaling is not None:
                        executable['backend']['tau']*=scaling[str(inner_fold)]
                        if not executable['research']:executable.pop('research')
                    for seed in seeds:
                        account = self.accounts[account_key(cfg,epsilon)]
                        binding = dict(data=self.hashes[data_key],config=executable,seed=seed,account=digest(account),
                                       noise_mode=self.protocol['noise_mode'],study=self.data[data_key].get('study',self.protocol['study']),
                                       training_protocol={k:self.protocol[k] for k in ('clients','rounds','sample_rate','clip_norm')},
                                       kernel=self.kernel_binding)
                        uid = digest(binding)
                        links.append(dict(scope=scope,index=index,config_id=digest(cfg),inner=inner_fold,seed=seed,uid=uid))
                        if uid not in jobs and self.get(uid) is None:
                            jobs[uid] = dict(uid=uid,data_key=data_key,config=executable,seed=seed,account=account)
                            self.db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?,?,?,?,?)',
                                (uid,data_key,json.dumps(executable,sort_keys=True),seed,epsilon,json.dumps(binding,sort_keys=True)))
        self.db.commit()
        save(self.out/'stages'/f'{stage}.links.json',links)
        values = [jobs[k] for k in sorted(jobs)]; batches = [values[i:i+9] for i in range(0,len(values),9)]
        start = time.perf_counter(); done_count=0; retries={}; futures={}; index=0; paused=False; last=0.
        while index<len(batches) or futures:
            available=free_gib()
            paused = available < (self.protocol['resume_free_gib'] if paused else self.protocol['minimum_free_gib'])
            active_limit=max(1,min(self.protocol['worker_limit'],int((available-self.protocol['minimum_free_gib'])/.65)))
            self._release_when_idle(paused,futures)
            while not paused and index<len(batches) and len(futures)<active_limit:
                batch=batches[index]; index+=1
                futures[self._ensure_pool(active_limit).submit(run_batch,batch,self.protocol)]=batch
            if futures:
                completed,_=cf.wait(futures,timeout=3,return_when=cf.FIRST_COMPLETED)
            else:
                time.sleep(3); completed=set()
            for future in completed:
                batch=futures.pop(future)
                try:
                    results=future.result()
                except Exception:
                    save(self.out/'failures'/f'{stage}.pool.json',dict(traceback=traceback.format_exc(),uids=[j['uid'] for j in batch]))
                    raise
                by_id={j['uid']:j for j in batch}
                for uid,status,result in results:
                    if status=='infrastructure_failure' and retries.get(uid,0)==0:
                        save(self.out/'failures'/f'{uid}.attempt1.json',result)
                        retries[uid]=1; batches.append([by_id[uid]]); continue
                    if status != 'complete':
                        save(self.out/'failures'/f'{uid}.json',result)
                    blob=zlib.compress(json.dumps(result,allow_nan=False,separators=(',',':')).encode(),3)
                    self.db.execute('INSERT INTO runs VALUES (?,?,?)',(uid,status,blob))
                    done_count+=1; self.new_count+=1
                self.db.commit()
            elapsed=time.perf_counter()-start
            if elapsed-last>=15 or (index==len(batches) and not futures):
                progress=dict(at=now(),stage=stage,completed_new=done_count,planned_new=len(values),
                    unique_cached=len({r['uid'] for r in links})-len(values),logical_outputs=len(links),
                    elapsed_seconds=elapsed,available_gib=available,memory_paused=paused,total_new_this_process=self.new_count,
                    active_tasks=len(futures),pool_workers=self.pool_workers)
                save(self.out/'progress.json',progress);print(json.dumps(progress),flush=True);last=elapsed
        failures=[r['uid'] for r in links if self.get(r['uid'])['status']!='complete']
        save(self.out/'stages'/f'{stage}.completion.json',dict(at=now(),new_runs=done_count,
             unique_runs=len({r['uid'] for r in links}),logical_outputs=len(links),failures=sorted(set(failures)),elapsed_seconds=time.perf_counter()-start))
        return links

    def rankings(self, stage):
        links=read(self.out/'stages'/f'{stage}.links.json')
        spec=read(self.out/'stages'/f'{stage}.json')
        grouped={}
        for row in links:
            grouped.setdefault((row['scope'],row['index']),[]).append(row)
        rankings={}
        for (scope,index), rows in grouped.items():
            results=[self.get(r['uid']) for r in rows]
            success=all(r is not None and r['status']=='complete' for r in results)
            score=sum(r['metrics']['log_loss'] for r in results)/len(results) if success else None
            rankings.setdefault(scope,[]).append(dict(index=index,config=spec['pools'][scope][index],
                config_id=rows[0]['config_id'],score=score,status='complete' if success else 'failed',uids=[r['uid'] for r in rows]))
        for values in rankings.values():
            values.sort(key=lambda x:(x['score'] is None,x['score'] if x['score'] is not None else 0,x['index']))
        return rankings
