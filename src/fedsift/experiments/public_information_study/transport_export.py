"""Export completed records to an explicitly selected transport archive."""
from pathlib import Path
import argparse
import os
from .archive_snapshot import add_snapshot
from .common import OUT
from .pilot_transport import pending_exports
import tarfile

def export_archive(target, node='edss'):
    directory = OUT / 'nodes' / node
    paths = [p for p in directory.glob('*.json') if p.name != 'transport.json']
    paths.extend((directory / 'pilot').glob('report-*.json'))
    paths.extend(pending_exports(OUT, node))
    exported = 0
    for attempt in sorted((directory / 'attempts').glob('*')):
        paths.extend(p for p in (attempt / 'current.json', attempt / 'node_failure.json') if p.exists())
        if exported < 1 and (attempt / 'receipt.json').exists() and not (attempt / 'ack.json').exists():
            exported += 1
            paths.append(attempt / 'receipt.json')
            paths.extend((attempt / 'units').glob('*.json'))
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    with tarfile.open(temporary, 'w:xz', preset=1) as archive:
        for path in paths:
            add_snapshot(archive, path, path.relative_to(OUT).as_posix())
    os.replace(temporary, target)
    return len(paths)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--node', default='edss')
    arguments = parser.parse_args()
    print(export_archive(arguments.output, arguments.node))
