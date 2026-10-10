"""Measure pilot delivery through the scientific node's actual archive transport."""
from .common import *


def request_transfer(output, node, files):
    output=Path(output).resolve()
    hashes={Path(p).resolve().relative_to(output).as_posix():digest(read(p)) for p in files}
    token=digest([node,hashes,time.time_ns()])
    request=dict(token=token,node=node,at=now(),hashes=hashes,
                 bytes=sum(Path(p).stat().st_size for p in files))
    path=output/'nodes'/node/'pilot/transfers'/token/'request.json'
    save(path,request)
    return path,request


def payload_paths(output,request):
    output=Path(output).resolve()
    base=output/'nodes'/request['node']/'pilot/runs'
    result=[]
    for rel in request['hashes']:
        path=(output/rel).resolve()
        if not path.is_relative_to(base) or path.suffix!='.json':
            raise ValueError('Pilot payload path binding')
        result.append(path)
    return result


def pending_exports(output,node):
    output=Path(output)
    paths=[]
    for marker in (output/'nodes'/node/'pilot/transfers').glob('*/request.json'):
        if (marker.parent/'ack.json').exists():continue
        request=read(marker)
        if request['node']!=node or request['token']!=marker.parent.name:
            raise ValueError('Pilot request identity')
        paths.extend(payload_paths(output,request));paths.append(marker)
    return paths


def acknowledge_received(output,node):
    output=Path(output).resolve()
    accepted=[]
    for marker in (output/'nodes'/node/'pilot/transfers').glob('*/request.json'):
        ack=marker.parent/'ack.json'
        if ack.exists():continue
        request=read(marker)
        if request['node']!=node or request['token']!=marker.parent.name:
            raise ValueError('Pilot request identity')
        paths=payload_paths(output,request)
        if any(not path.is_file() for path in paths):continue
        for path in paths:
            if digest(read(path))!=request['hashes'][path.relative_to(output).as_posix()]:
                raise ValueError('Pilot delivery payload hash')
        value=dict(at=now(),token=request['token'],request_sha256=digest(request),
                   payload_hashes_sha256=digest(request['hashes']),verified_files=len(paths))
        save(ack,value);accepted.append(request['token'])
    return accepted


def verify_ack(request,ack):
    if (ack.get('token')!=request['token'] or ack.get('request_sha256')!=digest(request)
            or ack.get('payload_hashes_sha256')!=digest(request['hashes'])
            or ack.get('verified_files')!=len(request['hashes'])):
        raise ValueError('Pilot acknowledgement binding')
    return True
