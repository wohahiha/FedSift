"""Content-addressed study records and atomic writes."""
from fedsift.paths import REPOSITORY_ROOT

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

CODE = REPOSITORY_ROOT


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps({'content_sha256': digest(value), 'content': value},
                                   ensure_ascii=False, allow_nan=False, separators=(',', ':')),
                         encoding='utf-8')
    temporary.replace(path)


def read(path):
    envelope = json.loads(Path(path).read_text(encoding='utf-8'))
    if digest(envelope['content']) != envelope['content_sha256']:
        raise ValueError(f'Content hash mismatch: {path}')
    return envelope['content']


def source_manifest():
    from fedsift.source_integrity import source_manifest
    return source_manifest()
