"""Validate a streamed return archive and publish receipts after their units."""
import json
import os
import tarfile
import tempfile
import threading
from pathlib import Path, PurePosixPath

from .common import digest, read

NODE_STATUS_LOCK = threading.Lock()


def unpack_return(archive_path, output):
    output = Path(output).resolve()
    staging_parent = output / 'remote_staging'
    staging_parent.mkdir(parents=True, exist_ok=True)
    entries = {}
    names = set()
    receipts = {}
    node_epoch = None
    with tempfile.TemporaryDirectory(prefix='return-', dir=staging_parent) as directory:
        staging = Path(directory)
        with tarfile.open(archive_path, mode='r|*') as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if (name.is_absolute() or member.name != name.as_posix() or name.parts[:2] != ('nodes', 'edss')
                        or any(part in ('.', '..') for part in name.parts)
                        or '\\' in member.name or ':' in member.name
                        or not member.isfile() or name.suffix != '.json'):
                    raise ValueError('Return archive path or member type')
                target = (output / name).resolve()
                if not target.is_relative_to(output):
                    raise ValueError('Return archive target containment')
                key = name.as_posix()
                folded = key.casefold()
                if folded in names:
                    raise ValueError('Duplicate return member')
                names.add(folded)
                with archive.extractfile(member) as stream:
                    payload = stream.read()
                envelope = json.loads(payload)
                content = envelope['content']
                content_hash = digest(content)
                if content_hash != envelope['content_sha256']:
                    raise ValueError('Return content hash')
                staged = staging / key
                staged.parent.mkdir(parents=True, exist_ok=True)
                with staged.open('wb') as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                entries[key] = (staged, target, content_hash)
                if key == 'nodes/edss/status.json':
                    node_epoch = content['epoch']
                if len(name.parts) == 5 and name.parts[2] == 'attempts' and name.name == 'receipt.json':
                    if content['attempt'] != name.parts[3]:
                        raise ValueError('Receipt attempt binding')
                    receipts[key] = dict(content['hashes'])
        for key in entries:
            parts = PurePosixPath(key).parts
            if len(parts) >= 5 and parts[2] == 'attempts' and parts[4] == 'units':
                if '/'.join(parts[:4]) + '/receipt.json' not in receipts:
                    raise ValueError('Unit archive requires its receipt')
        for key, hashes in receipts.items():
            parent = str(PurePosixPath(key).parent)
            expected = {}
            for uid, value in hashes.items():
                if len(uid) != 64 or any(c not in '0123456789abcdef' for c in uid):
                    raise ValueError('Receipt unit identity')
                expected[parent + '/units/' + uid + '.json'] = value
            actual = {name: entry[2] for name, entry in entries.items()
                      if name.startswith(parent + '/units/')}
            if actual != expected:
                raise ValueError('Complete receipt membership and hashes')
        published = []
        stale_status = False
        for key, (staged, target, _) in sorted(entries.items(), key=lambda pair: pair[0] in receipts):
            if key == 'nodes/edss/status.json':
                with NODE_STATUS_LOCK:
                    if target.exists() and read(target).get('epoch', 0) > node_epoch:
                        stale_status = True
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged, target)
                    published.append(key)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, target)
            published.append(key)
        return dict(members=len(entries), published=len(published),
                    receipts=len(receipts), stale_status_preserved=stale_status)
