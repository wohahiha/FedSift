"""Verify the published experiment inputs against their SHA-256 manifest."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = ROOT / "artifacts" / "manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    verified = 0
    for entry in entries:
        path = (ROOT / entry["path"]).resolve()
        if not path.is_relative_to(ROOT / "artifacts") or not path.is_file():
            raise RuntimeError("Retrieve the registered artifact: " + entry["path"])
        if path.stat().st_size != entry["bytes"]:
            raise RuntimeError("Retrieve the artifact with the registered size: " + entry["path"])
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise RuntimeError("Retrieve the artifact with the registered checksum: " + entry["path"])
        verified += 1
    print(json.dumps({"status": "PASS", "verified_files": verified}))


if __name__ == "__main__":
    main()
