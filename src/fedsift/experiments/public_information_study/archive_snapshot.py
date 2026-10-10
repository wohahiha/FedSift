"""Bind each archive header and payload to the same opened file snapshot."""
import io
import tarfile
from pathlib import Path


def add_snapshot(archive, path, arcname):
    with Path(path).open('rb') as source:
        payload = source.read()
    member = tarfile.TarInfo(str(arcname))
    member.size = len(payload)
    member.mode = 0o600
    archive.addfile(member, io.BytesIO(payload))
