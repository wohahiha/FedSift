"""Validate a transport archive, then atomically install its JSON members."""
from .common import *
import tarfile

def import_archive(path,root=ROOT):
    members=[]
    with tarfile.open(path) as archive:
        for item in archive.getmembers():
            target=(root/item.name).resolve()
            if not target.is_relative_to(root.resolve()) or not item.isfile() or target.suffix!='.json':raise ValueError('Transport archive member')
            payload=archive.extractfile(item).read();value=json.loads(payload)
            if isinstance(value,dict) and 'content_sha256' in value and digest(value['content'])!=value['content_sha256']:raise ValueError('Transport JSON hash')
            members.append((target,payload))
    for target,payload in sorted(members,key=lambda v:v[0].name=='request.json'):
        if target.name=='lease.json':
            from .control import install_lease
            value=json.loads(payload);install_lease(target,value.get('content',value));continue
        target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.incoming.tmp')
        with tmp.open('wb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,target)
    return len(members)
if __name__=='__main__':print(import_archive(sys.argv[1]))
