"""Accept completed batches by their original full bindings during an audited revision."""
from __future__ import annotations
from fedsift.paths import PACKAGE_ROOT
import shutil
import sqlite3
import zlib
from .common import *

STAGE_SUFFIXES=('.json','.links.json','.blocks.json','.ranking.json','.completion.json','.budget.json')
REVISION_FILES = {'experiments/public_information_study/lease_handoff.py', 'experiments/public_information_study/transport_export.py', 'experiments/public_information_study/archive_snapshot.py', 'experiments/public_information_study/node.py', 'experiments/public_information_study/batch_state.py', 'experiments/public_information_study/ledger.py', 'experiments/public_information_study/engine.py', 'experiments/public_information_study/record_stream.py', 'experiments/public_information_study/capacity.py', 'experiments/public_information_study/pilot_transport.py', 'experiments/public_information_study/control.py', 'experiments/public_information_study/analysis.py', 'experiments/public_information_study/transport_import.py', 'experiments/public_information_study/common.py', 'experiments/public_information_study/study.py'}

def semantic_description(description):
    return {k:v for k,v in description.items() if k!='sources'}

def seal_completed(stages,target_sources,revision):
    import fcntl
    lock=(OUT/'coordinator.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    database=sqlite3.connect('file:'+str(OUT/'ledger.sqlite')+'?mode=ro',uri=True,timeout=30)
    try:
        previous=read(OUT/'source_freeze.json');assert_sources(previous)
        predecessor=read(OUT/'completed_batches.json') if (OUT/'completed_batches.json').exists() else None
        if predecessor and predecessor['target_sources']!=previous:
            raise ValueError('Completed batch predecessor target')
        if predecessor and set(predecessor['stages'])-set(stages):
            raise ValueError('Revision preserves every prior completed stage')
        changes={p for p in set(previous)|set(target_sources) if previous.get(p)!=target_sources.get(p)}
        if changes-REVISION_FILES:raise ValueError('Revision requires affected scientific comparisons: '+str(sorted(changes-REVISION_FILES)))
        destination=OUT/'runtime_repairs'/revision/'source_before'
        for relative,expected in previous.items():
            target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if file_hash(target)!=expected:raise ValueError('Prior source snapshot binding')
            else:shutil.copy2(PACKAGE_ROOT/relative,target)
        proof=dict(at=now(),revision=revision,previous_sources=previous,target_sources=target_sources,
                   changed_files=sorted(changes),source_snapshot=destination.relative_to(ROOT).as_posix(),stages={})
        data_bindings={};account_bindings=set()
        for stage in stages:
            metadata={suffix:file_hash(OUT/'stages'/(stage+suffix)) for suffix in STAGE_SUFFIXES}
            spec=read(OUT/'stages'/(stage+'.json'))
            stage_sources=spec['sources'];stage_snapshot=destination.relative_to(ROOT).as_posix()
            if stage_sources!=previous:
                if predecessor is None:raise ValueError('Completed batch source version')
                from types import SimpleNamespace
                accepted=validate_completed_stage(stage,spec,previous,SimpleNamespace(db=database))
                if stage_sources!=accepted.get('sources',predecessor['previous_sources']):
                    raise ValueError('Historical stage source version')
                stage_snapshot=accepted.get('source_snapshot',predecessor['source_snapshot'])
            block_ids=read(OUT/'stages'/(stage+'.blocks.json'));units=set();attempts={}
            for bid in block_ids:
                block=database.execute('SELECT payload,state,attempt FROM blocks WHERE id=?',(bid,)).fetchone()
                if not block or block[1]!='committed':raise ValueError('Completed batch requires committed blocks')
                from .ledger import decode_payload
                payload=decode_payload(block[0])
                if digest(payload)!=bid or payload['sources']!=stage_sources:raise ValueError('Block payload binding')
                if payload['protocol']!=read(OUT/'protocol.json'):raise ValueError('Completed batch protocol binding')
                committed=database.execute('SELECT attempt FROM commits WHERE block=?',(bid,)).fetchone()
                if committed!=(block[2],):raise ValueError('Committed attempt association')
                saved=database.execute('SELECT receipt,state FROM attempts WHERE id=?',(block[2],)).fetchone()
                if not saved or saved[1]!='committed':raise ValueError('Attempt completion state')
                receipt=json.loads(saved[0])
                if set(receipt['hashes'])!={j['uid'] for j in payload['jobs']}:raise ValueError('Receipt whole block membership')
                attempts[bid]=block[2]
                for job in payload['jobs']:
                    uid=job['uid'];binding=job['binding']
                    if digest(binding)!=uid:raise ValueError('Scientific unit identity')
                    if binding['sources']!=stage_sources or binding['protocol']!=payload['protocol']:
                        raise ValueError('Scientific unit source and protocol binding')
                    if job['config']!=binding['config'] or job['seed']!=binding['seed']:
                        raise ValueError('Scientific unit execution inputs')
                    found=database.execute('SELECT body,hash FROM results WHERE uid=?',(uid,)).fetchone()
                    if not found:raise ValueError('Scientific unit result presence')
                    record=json.loads(zlib.decompress(found[0]));expected=digest(record)
                    if expected!=found[1] or expected!=receipt['hashes'][uid] or record['binding']!=binding:
                        raise ValueError('Scientific unit result binding')
                    if digest(job['account'])!=binding['account']:raise ValueError('Account input binding')
                    if job['data_path'] in data_bindings and data_bindings[job['data_path']]!=binding['data']:
                        raise ValueError('Shared data path content binding')
                    data_bindings[job['data_path']]=binding['data'];account_bindings.add(binding['account']);units.add(uid)
            links=read(OUT/'stages'/(stage+'.links.json'))
            if {link['uid'] for link in links}!=units:raise ValueError('Stage unit coverage')
            proof['stages'][stage]=dict(metadata=metadata,blocks=attempts,units=len(units),sources=stage_sources,source_snapshot=stage_snapshot,
                description=semantic_description(spec),protocol_digest=digest(read(OUT/'protocol.json')))
        for path,expected in data_bindings.items():
            if digest(read(ROOT/path))!=expected:raise ValueError('Completed batch data binding')
        current_accounts={digest(value) for value in read(OUT/'accounting.json').values()}
        if not account_bindings<=current_accounts:raise ValueError('Completed batch accounting coverage')
        proof.update(data_bindings=data_bindings,account_bindings=sorted(account_bindings),status='verified_completed_batches')
        if predecessor:
            archived=OUT/'runtime_repairs'/revision/'completed_batches.predecessor.json'
            freeze(archived,predecessor)
            proof['predecessor']=dict(path=archived.relative_to(ROOT).as_posix(),sha256=file_hash(archived))
        save(OUT/'completed_batches.json',proof)
        return proof
    finally:
        database.close();lock.close()

def validate_completed_stage(stage,description,sources,ledger):
    proof=read(OUT/'completed_batches.json')
    if proof['status']!='verified_completed_batches' or proof['target_sources']!=sources:
        raise ValueError('Completed batch revision target')
    accepted=proof['stages'].get(stage)
    if accepted is None or semantic_description(description)!=accepted['description']:
        raise ValueError('Completed batch requested inputs')
    for suffix,expected in accepted['metadata'].items():
        if file_hash(OUT/'stages'/(stage+suffix))!=expected:raise ValueError('Completed batch artifact binding')
    if digest(read(OUT/'protocol.json'))!=accepted['protocol_digest']:raise ValueError('Completed batch protocol binding')
    if 'predecessor' in proof and file_hash(ROOT/proof['predecessor']['path'])!=proof['predecessor']['sha256']:
        raise ValueError('Completed batch predecessor artifact')
    for relative,expected in accepted.get('sources',proof['previous_sources']).items():
        if file_hash(ROOT/accepted.get('source_snapshot',proof['source_snapshot'])/relative)!=expected:raise ValueError('Completed batch source snapshot')
    for relative,expected in proof['data_bindings'].items():
        if digest(read(ROOT/relative))!=expected:raise ValueError('Completed batch data binding')
    current_accounts={digest(value) for value in read(OUT/'accounting.json').values()}
    if not set(proof['account_bindings'])<=current_accounts:raise ValueError('Completed batch accounting coverage')
    for bid,attempt in accepted['blocks'].items():
        row=ledger.db.execute('SELECT b.state,b.attempt,c.attempt FROM blocks b JOIN commits c ON b.id=c.block WHERE b.id=?',(bid,)).fetchone()
        if row!=('committed',attempt,attempt):raise ValueError('Completed batch ledger association')
    return accepted
