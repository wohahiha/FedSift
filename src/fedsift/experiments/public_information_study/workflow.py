from __future__ import annotations
from fedsift.paths import PACKAGE_ROOT, study_output
import argparse,fcntl,traceback
from .common import *

def main(stage):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'coordinator.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lock.write(str(os.getpid()));lock.flush()
    from .data import initialize,register_diagnostics
    initialize()
    historical=[*PACKAGE_ROOT.joinpath('experiments/mechanism_study').glob('*.*'),*PACKAGE_ROOT.joinpath('experiments/mechanism_validation').glob('*.*')]
    historical += [p for folder in (study_output('mechanism_study'),OLD) for p in folder.glob('*.json') if p.name not in ('host_memory.json','progress.json')]
    freeze(OUT/'historical_protection.json',{p.relative_to(ROOT).as_posix():file_hash(p) for p in historical if p.is_file()})
    if not (OUT/'diagnostics/public_baseline.json').exists():register_diagnostics()
    if stage=='prepare':return
    from .validate import run as validate
    if stage in ('validate','all'):validate()
    if stage=='validate':return
    freeze(OUT/'source_freeze.json',source_manifest())
    from .engine import Engine
    engine=Engine()
    try:
        from . import study
        if stage=='pilot':
            engine.start_local()
            while not (OUT/'nodes/local/capacity.json').exists():engine.tick();time.sleep(2)
            return
        if stage in ('P','L','G'):
            pools=study.mechanisms(stage);engine.run(stage+'1_mechanism',pools,hypothesis=study.QUESTIONS[stage]);return
        if stage=='all':reps=study.development(engine)
        else:reps={d:read(OUT/'selected'/f'{d}.json')['representatives'] for d in ('P','L','G')}
        if stage in ('all','exchange'):study.exchange(engine,reps)
        if stage in ('all','combine'):study.combine(engine,reps)
        if stage in ('all','confirm'):
            from .confirmation import run
            run(engine)
        if stage in ('all','audit'):
            if (OUT/'all_data_paths.json').exists():engine.paths=read(OUT/'all_data_paths.json')
            from .audit import run
            run(engine)
    except Exception:
        save(OUT/'failures'/f'coordinator-{int(time.time())}.json',dict(at=now(),stage=stage,traceback=traceback.format_exc()));raise
    finally:engine.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','validate','pilot','P','L','G','exchange','combine','confirm','audit','all'),default='all',nargs='?');main(p.parse_args().stage)
