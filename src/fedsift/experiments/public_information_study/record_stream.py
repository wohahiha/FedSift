"""Read and verify each receipt-bound result in a single streaming pass."""
import json
from collections.abc import Mapping
from pathlib import Path
from .common import digest


class ReceiptRecords(Mapping):
    def __init__(self, directory, receipt):
        self.directory=Path(directory)
        self.hashes=dict(receipt['hashes'])
        for uid in self.hashes:
            if len(uid)!=64 or any(c not in '0123456789abcdef' for c in uid):
                raise ValueError('Receipt unit identifier requires a SHA256 hex value')

    def __len__(self):return len(self.hashes)

    def __iter__(self):return iter(self.hashes)

    def _verified(self,uid):
        expected=self.hashes[uid]
        path=self.directory/(uid+'.json')
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        wrapped=isinstance(value,dict) and 'content_sha256' in value
        record=value['content'] if wrapped else value
        actual=digest(record)
        if wrapped and actual!=value['content_sha256']:raise ValueError('Artifact hash mismatch: '+str(path))
        if actual!=expected:raise ValueError('Receipt-bound result hash differs')
        return record,actual

    def __getitem__(self,uid):return self._verified(uid)[0]

    def validated_items(self):
        for uid in self.hashes:
            record,actual=self._verified(uid)
            yield uid,record,actual
