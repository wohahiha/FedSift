"""Exchange current leases and a small node heartbeat over the control channel."""
import base64
import fcntl
import re
from .common import *


def install_lease(path, incoming):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_name('lease_install.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            current=read(path)
            if current.get('state')=='superseded':return 'terminal'
            if incoming.get('state')!='superseded' and incoming.get('until',0)<current.get('until',0):return 'newer_retained'
        save(path,incoming)
        return 'installed'


def exchange(leases,output=OUT):
    accepted={}
    for attempt,lease in leases.items():
        if re.fullmatch(r'[0-9a-f]{64}',attempt) is None:raise ValueError('Lease attempt identity')
        if lease.get('state') not in ('leased','superseded'):raise ValueError('Lease state')
        accepted[attempt]=install_lease(output/'nodes/edss/attempts'/attempt/'lease.json',lease)
    status=output/'nodes/edss/status.json'
    return dict(at=now(),node=read(status) if status.exists() else {},leases=accepted)


if __name__=='__main__':
    print(json.dumps(exchange(json.loads(base64.b64decode(sys.argv[1]))),separators=(',',':')))
