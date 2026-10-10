from __future__ import annotations
import collections,subprocess,traceback,concurrent.futures as cf,multiprocessing
from .common import *
from .ledger import Ledger
from .record_stream import ReceiptRecords
from fedsift.experiments.mechanism_study.engine import free_gib
from fedsift.experiments.mechanism_study.accounting import calibrate

class Engine:
    def __init__(self):
        self.protocol=read(OUT/'protocol.json');self.paths=read(OUT/'data_paths.json')
        self.sources=read(OUT/'source_freeze.json');assert_sources(self.sources)
        self.accounts=read(OUT/'accounting.json');self.ledger=Ledger();self.last=0;self.nodes=['local']
        self.remote=None;self.registration=None
    def account(self,cfg,epsilon):
        key=digest([cfg.get('privacy_schedule'),epsilon if 'record_dp' in cfg else None])
        if key not in self.accounts:
            if 'record_dp' not in cfg:self.accounts[key]=calibrate(self.protocol,epsilon,None)
            else:
                while free_gib()<4.65:
                    self.tick();time.sleep(5)
                with cf.ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) as pool:
                    future=pool.submit(calibrate,self.protocol,epsilon,cfg['privacy_schedule'])
                    while not future.done():self.tick();time.sleep(2)
                    self.accounts[key]=future.result()
            save(OUT/'accounting.json',self.accounts)
        return self.accounts[key]
    def submit(self,stage,pools,seeds=DEV,epsilon=8,partition=0,cohort='dev',inner=True,hypothesis=None,force=None):
        assert_sources(self.sources)
        description=dict(stage=stage,pools=pools,seeds=list(seeds),epsilon=epsilon,partition=partition,cohort=cohort,inner=inner,
            hypothesis=hypothesis or dict(question=stage,parent='v2 C_11 / 当前批次冻结',expected='机制轨迹与成对预测共同分析',routing='DEV 排名、CHECK 复核、既定分支迭代'),sources=self.sources)
        path=OUT/'stages'/f'{stage}.json'
        if path.exists() and (OUT/'stages'/f'{stage}.completion.json').exists() and read(path)!=description:
            from .batch_state import validate_completed_stage
            accepted=validate_completed_stage(stage,description,self.sources,self.ledger)
            event('completed_batch_referenced',stage=stage,units=accepted['units'],binding='original completed batch')
            return stage
        freeze(path,description)
        if (OUT/'stages'/f'{stage}.completion.json').exists():return stage
        links=[];blocks={};total=0;cached=0;catalogs={};pulse=0;input_identities={}
        self.registration=dict(stage=stage,logical_units=sum(len(v) for v in pools.values())*len(seeds)*(3 if inner else 1),bound_units=0)
        for scope,configs in pools.items():catalogs.setdefault(scope.rsplit('/',1)[0],[]).extend(configs)
        catalog_hashes={root:digest(sorted(digest(c) for c in distinct(configs))) for root,configs in catalogs.items()}
        for scope,configs in pools.items():
            ds,repeat,fold,method=scope.split('/')
            for index,cfg in enumerate(configs):
                if time.time()-pulse>5:self.tick();pulse=time.time()
                cfg=canonical(cfg);account=self.account(cfg,epsilon)
                for infold in range(3) if inner else (-1,):
                    data_key=f'{cohort}/{ds}/{repeat}/{fold}/{infold}';data_path=self.paths[data_key]
                    if data_path not in input_identities:
                        original_hash=file_hash(ROOT/data_path);data=read(ROOT/data_path)
                        if file_hash(ROOT/data_path)!=original_hash:raise ValueError('Registration input changed during read')
                        input_identities[data_path]=(digest(data),data['study'],original_hash)
                    data_identity,data_study,_=input_identities[data_path]
                    for stream in seeds:
                        binding=dict(data=data_identity,config=cfg,seed=stream,account=digest(account),partition=partition,
                            study=data_study,protocol=self.protocol,sources=self.sources,comparison_catalog=catalog_hashes[scope.rsplit('/',1)[0]])
                        if force:binding['execution_fixture']=force
                        uid=digest(binding);total+=1;self.registration['bound_units']=total
                        links.append(dict(scope=scope,index=index,config_id=digest(cfg),inner=infold,seed=stream,uid=uid,data_key=data_key))
                        blockkey=(ds,repeat,fold,infold,stream)
                        blocks.setdefault(blockkey,{})[uid]=dict(uid=uid,binding=binding,config=cfg,seed=stream,account=account,data_path=data_path,partition=partition)
        for relative,(_,_,expected) in input_identities.items():
            if file_hash(ROOT/relative)!=expected:raise ValueError('Registration input changed before admission')
        blockids=[]
        for key,jobs in blocks.items():
            # Whole blocks are canonical cache objects; migration re-executes every member together.
            payload=dict(jobs=sorted(jobs.values(),key=lambda j:j['uid']),protocol=self.protocol,sources=self.sources,comparison_scope=list(key))
            bid=self.ledger.add(stage,payload);blockids.append(bid)
            cached+=sum(self.ledger.get(uid) is not None for uid in jobs)
        freeze(OUT/'stages'/f'{stage}.links.json',links);freeze(OUT/'stages'/f'{stage}.blocks.json',blockids)
        budget_path=OUT/'stages'/f'{stage}.budget.json'
        structure=dict(logical_trainings=total,unique_trainings=len({r['uid'] for r in links}),comparison_blocks=len(blocks))
        if budget_path.exists():
            original=read(budget_path)
            if any(original.get(k)!=v for k,v in structure.items()):raise ValueError('Registered budget structure requires exact equality')
            if original['cached_units_at_registration']+original['new_units_at_registration']!=structure['unique_trainings']:
                raise ValueError('Registered budget unit accounting')
            save(OUT/'stages'/f'{stage}.resume_budget.json',dict(at=now(),**structure,cached_units_now=cached,
                remaining_units_now=structure['unique_trainings']-cached,registration_budget_sha256=file_hash(budget_path)))
        else:
            freeze(budget_path,dict(**structure,cached_units_at_registration=cached,
                new_units_at_registration=sum(len(j) for j in blocks.values())-cached,estimated_peak_worker_gib=.25,resource_estimate='首批实测后更新'))
        event('stage_registered',stage=stage,logical=total,blocks=len(blocks));self.registration=None;return stage
    def start_local(self):
        directory=OUT/'nodes/local';directory.mkdir(parents=True,exist_ok=True)
        if (directory/'status.json').exists():
            state=read(directory/'status.json')
            try:
                if b'fedsift.experiments.public_information_study.node' in Path(f"/proc/{state['pid']}/cmdline").read_bytes().split(b'\0'):return
            except OSError:pass
        for proc in Path('/proc').iterdir():
            if proc.name.isdigit():
                try:
                    args=(proc/'cmdline').read_bytes().split(b'\0')
                    if b'fedsift.experiments.public_information_study.node' in args and b'local' in args and (proc/'cwd').resolve()==ROOT:return
                except OSError:pass
        log=(directory/'node.log').open('ab')
        subprocess.Popen([sys.executable,'-m','fedsift.experiments.public_information_study.node','--node','local'],cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=log,start_new_session=True)
        log.close()
    def observe_nodes(self):
        remote_path=OUT/'remote/control_status.json'
        remote_state=read(remote_path) if remote_path.exists() else (read(OUT/'remote/status.json') if (OUT/'remote/status.json').exists() else {})
        self.nodes=['local']+(['edss'] if getattr(self.remote,'prepared',False) and remote_state.get('ready') and 0<=time.time()-remote_state.get('epoch',0)<90 else [])
        states={}
        for node in ('local','edss'):
            path=OUT/'nodes'/node/'status.json'
            if path.exists():states[node]=read(path)
        return states,remote_state
    def tick(self):
        if (OUT/'quiesce.json').exists():
            if not self.ledger.active():raise RuntimeError('Coordinator quiesced at comparison-block boundary')
        self.start_local()
        # Remote transport owns deployment and file transfer; the coordinator alone mutates the ledger.
        adapter = os.environ.get('FEDSIFT_REMOTE_ADAPTER')
        if self.remote is None and adapter:
            import importlib
            module, name = adapter.split(':', 1)
            self.remote = getattr(importlib.import_module(module), name)()
            self.remote.start()
        states,remote_state=self.observe_nodes()
        for bid,aid,node,expiry in self.ledger.active():
            directory=OUT/'nodes'/node/'attempts'/aid
            if (directory/'receipt.json').exists():
                receipt=read(directory/'receipt.json');records=ReceiptRecords(directory/'units',receipt)
                if self.ledger.commit(receipt,records):
                    severe=self.ledger.last_commit_failures
                    if severe:
                        save(OUT/'repair_required.json',dict(at=now(),block=bid,attempt=aid,failures=severe));raise RuntimeError('Comparison block requires root-cause repair')
                continue
            failure=directory/'node_failure.json'
            if failure.exists():
                prior=self.ledger.db.execute('SELECT count(*) FROM attempts WHERE block=?',(bid,)).fetchone()[0]
                if prior>=2:raise RuntimeError('Repeated infrastructure failure: '+bid)
                self.ledger.requeue(bid,read(failure));continue
            states,remote_state=self.observe_nodes()
            from .lease_handoff import transition
            if transition(self.ledger,OUT,bid,aid,node,states,self.nodes,time.time()):continue
            state=states.get(node,{})
            live=0<=time.time()-state.get('epoch',0)<45 and node in self.nodes
            if live:
                deadline=self.ledger.renew(aid);save(directory/'lease.json',dict(until=deadline,state='leased'))
            elif time.time()>expiry+30:
                save(directory/'lease.json',dict(until=0,state='superseded'))
                self.ledger.requeue(bid,dict(reason='lease_expired',node_state=state))
        states,remote_state=self.observe_nodes()
        queued=self.ledger.queued();by_stage=collections.defaultdict(list)
        for bid,stage in queued:by_stage[stage].append(bid)
        balanced=[];order=sorted(by_stage);cursor_path=OUT/'dispatch_cursor.json'
        previous=read(cursor_path).get('last_stage') if cursor_path.exists() else None
        if previous in order:
            position=order.index(previous)+1;order=order[position:]+order[:position]
        stages_by_id=dict(queued)
        while any(by_stage.values()):
            for stage in order:
                if by_stage[stage]:balanced.append(by_stage[stage].pop(0))
        for node in self.nodes:
            if (OUT/'quiesce.json').exists() or self.registration is not None:break
            state=states.get(node,{})
            if time.time()-state.get('epoch',0)>45 or state.get('memory_paused',True):continue
            active=sum(n==node for _,_,n,_ in self.ledger.active())
            slots=min(1,max(0,int(state.get('requested',1))-active))
            for bid in balanced[:slots]:
                request=self.ledger.claim(bid,node)
                if request:
                    directory=OUT/'nodes'/node/'attempts'/request['attempt']
                    save(directory/'lease.json',dict(until=request['lease'],state='leased'))
                    save(directory/'request.json',request)
                    save(cursor_path,dict(last_stage=stages_by_id[bid],at=now()))
            balanced=balanced[slots:]
        if time.time()-self.last>15:
            local=states.get('local',{})
            save(OUT/'progress.json',dict(at=now(),stage='registration' if self.registration else 'training',registration=self.registration,blocks=self.ledger.counts(),nodes=states,
                memory_paused=local.get('memory_paused',False),pool_workers=local.get('workers',0),available_gib=local.get('available_gib'),
                active_tasks=sum(s.get('active',0) for s in states.values() if time.time()-s.get('epoch',0)<45),
                completed_units=self.ledger.db.execute('SELECT count(*) FROM results').fetchone()[0],remote=remote_state))
            self.last=time.time()
    def drain(self,stages):
        committed={row[0] for row in self.ledger.db.execute('SELECT block FROM commits')};needed={}
        for stage in stages:
            ids=set(read(OUT/'stages'/f'{stage}.blocks.json'))
            if (OUT/'stages'/f'{stage}.completion.json').exists():
                if not ids<=committed:raise ValueError('Stage completion requires committed blocks: '+stage)
            else:needed[stage]=ids
        while needed:
            self.tick()
            committed={r[0] for r in self.ledger.db.execute('SELECT block FROM commits')}
            for stage,ids in list(needed.items()):
                if ids<=committed:
                    ranks=self.rankings(stage);save(OUT/'stages'/f'{stage}.ranking.json',ranks)
                    save(OUT/'stages'/f'{stage}.completion.json',dict(at=now(),blocks=len(ids),candidates=sum(len(v) for v in ranks.values())))
                    event('stage_complete',stage=stage);del needed[stage]
            if needed:time.sleep(2)
    def run(self,stage,pools,seeds=DEV,**kwargs):
        self.submit(stage,pools,seeds,**kwargs);self.drain([stage]);return self.rankings(stage)
    def rankings(self,stage):
        links=read(OUT/'stages'/f'{stage}.links.json');spec=read(OUT/'stages'/f'{stage}.json');grouped=collections.defaultdict(list)
        for row in links:grouped[(row['scope'],row['index'])].append(row)
        ranks={}
        for (scope,index),rows in grouped.items():
            records=[self.ledger.get(r['uid']) for r in rows];ok=all(r and r['status']=='complete' for r in records)
            metrics={k:sum(r['result']['metrics'][k] for r in records)/len(records) for k in records[0]['result']['metrics']} if ok else {}
            ranks.setdefault(scope,[]).append(dict(config=spec['pools'][scope][index],score=metrics.get('log_loss'),metrics=metrics,status='complete' if ok else 'failed',uids=[r['uid'] for r in rows]))
        for values in ranks.values():values.sort(key=lambda r:(r['score'] is None,r['score'] or 0,digest(r['config'])))
        return ranks
    def close(self):self.ledger.close()
