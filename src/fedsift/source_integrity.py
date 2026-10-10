"""Check installed source fingerprints independently of checkout location."""
import hashlib
from .paths import PACKAGE_ROOT

def source_manifest():
    paths = sorted(p for p in PACKAGE_ROOT.rglob("*") if p.is_file()
                   and "__pycache__" not in p.parts and p.suffix in (".py", ".json")
                   and p.name != "release_sources.json")
    return {p.relative_to(PACKAGE_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def assert_sources(manifest):
    for relative, expected in manifest.items():
        path = (PACKAGE_ROOT / relative).resolve()
        if not path.is_relative_to(PACKAGE_ROOT) or not path.is_file():
            raise ValueError("Source path outside the package: " + relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Source fingerprint differs: " + relative)
