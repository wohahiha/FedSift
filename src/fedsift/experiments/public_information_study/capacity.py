from __future__ import annotations
import concurrent.futures as cf,multiprocessing,resource
from .common import *
from fedsift.experiments.mechanism_study.engine import free_gib

def replay_one(index,folder):
    from .data import materialize
    from .kernel import train
    fixtures=read(OUT/'validation/psg_fixtures.json');case=fixtures[(index%3+6*(index//3%2))%len(fixtures)]
    # Explicitly rotate public-role, line-search and geometry cases across both tasks.
    case=fixtures[(0,5,7)[index%3]+9*((index//3)%2)]
    data=materialize(case['data'],case['config'].get('psg',{}).get('public'))
    result=train(data,case['config'],case['seed'],protocol(),case['account'])
    target=Path(folder)/f'{index}.json';save(target,result)
    return dict(bytes=target.stat().st_size,peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)

def benchmark(node,hardware,previous_peak=.25):
    folder=OUT/'nodes'/node;report=[];peak=previous_peak;deferred=[]
    run_id=digest([node,time.time_ns()])[:20]
    for count in hardware['candidates']:
        batches=[]
        for batch in range(2):
            available=free_gib();required=4+1.3*peak*count
            quiescing=(OUT/'quiesce.json').exists()
            if available<required or quiescing:
                deferred.append(dict(workers=count,batch=batch,available_gib=available,required_gib=required,
                    completed_batches=batches,reason='batch_boundary' if quiescing else 'memory_reservation'))
                save(folder/'status.json',dict(at=now(),epoch=time.time(),pid=os.getpid(),phase='capacity_deferred',active=0,
                    workers=0,requested=0,available_gib=available,memory_paused=available<required,completed_units=0,peak_worker_gib=peak))
                break
            size=max(24,4*count);destination=folder/'pilot/runs'/run_id/f'w{count}_b{batch}';start=time.perf_counter()
            with cf.ProcessPoolExecutor(max_workers=count,mp_context=multiprocessing.get_context('spawn')) as pool:
                futures=[pool.submit(replay_one,i,str(destination)) for i in range(size)];pending=set(futures);results=[]
                while pending:
                    done,pending=cf.wait(pending,timeout=10,return_when=cf.FIRST_COMPLETED)
                    results.extend(f.result() for f in done)
                    save(folder/'status.json',dict(at=now(),epoch=time.time(),pid=os.getpid(),phase='capacity_pilot',active=min(count,len(pending)),
                        workers=count,requested=0,available_gib=free_gib(),memory_paused=False,completed_units=0,peak_worker_gib=peak))
            elapsed=time.perf_counter()-start;total_bytes=sum(r['bytes'] for r in results);peak=max(peak,max(r['peak_gib'] for r in results))
            receipt=None
            if node=='edss':
                from .pilot_transport import request_transfer,verify_ack
                marker,request=request_transfer(OUT,node,[destination/f'{i}.json' for i in range(size)])
                ack=marker.parent/'ack.json';pulse=0
                while not ack.exists():
                    if time.time()-pulse>=15:
                        save(folder/'status.json',dict(at=now(),epoch=time.time(),pid=os.getpid(),phase='capacity_transport',active=0,
                            workers=0,requested=0,available_gib=free_gib(),memory_paused=False,completed_units=0,peak_worker_gib=peak,
                            pilot_transfer=request['token']))
                        pulse=time.time()
                    time.sleep(.5)
                receipt=read(ack);verify_ack(request,receipt)
            corrected=time.perf_counter()-start
            batches.append(dict(units=size,elapsed_seconds=elapsed,transport_seconds=corrected-elapsed,bytes=total_bytes,
                units_per_second=size/corrected,transfer_ack=receipt,measurement='training_save_delivery_ack' if node=='edss' else 'training_save'))
        if len(batches)<2:break
        report.append(dict(workers=count,batches=batches,throughput=sum(b['units'] for b in batches)/sum(b['elapsed_seconds']+b['transport_seconds'] for b in batches)))
    if report:
        maximum=max(r['throughput'] for r in report);chosen=min(r['workers'] for r in report if r['throughput']>=maximum*.97)
    else:chosen=1
    result=dict(at=now(),epoch=time.time(),tested=report,workers=chosen,peak_worker_gib=peak,hardware=hardware,memory_available=free_gib(),
                run_id=run_id,deferred=deferred,measurement='training_save_delivery_ack' if node=='edss' else 'training_save')
    save(folder/'capacity.json',result);save(folder/'pilot'/f'report-{int(time.time())}.json',result)
    return result
