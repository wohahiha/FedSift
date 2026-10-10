"""Resolve saved record paths and verify installed source bytes."""
from pathlib import Path, PurePosixPath
from functools import lru_cache
import hashlib
import json
import os
from .paths import PACKAGE_ROOT, RESOURCE_ROOT, RESULTS_ROOT, REFERENCE_ROOT
ROOT = RESOURCE_ROOT

def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def results_root():
    value = os.environ.get("FEDSIFT_OUTPUT_ROOT")
    if value is None:
        return REFERENCE_ROOT
    target = Path(value).resolve()
    if not target.is_relative_to(RESULTS_ROOT):
        raise ValueError("Select an output directory inside FEDSIFT_RESULTS_ROOT")
    return target

def resolve_record_path(relative):
    path = PurePosixPath(relative.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Recorded path is outside the experiment")
    mapping = _read(RESOURCE_ROOT / "contracts/path_map.json")
    value = path.as_posix()
    relocations = {"data/diabetes.csv": "datasets/pima.csv", "data/raw/diabetic_retinopathy_debrecen/messidor_features.arff": "datasets/debrecen.arff"}
    for prefix, specification in mapping["prefixes"].items():
        if value.startswith(prefix):
            suffix = PurePosixPath(value[len(prefix):])
            parts = [mapping["components"].get(p, p) for p in suffix.parts]
            base = results_root() if specification == "results" else RESOURCE_ROOT
            result = base.joinpath(*parts).resolve()
            if not result.is_relative_to(base.resolve()):
                raise ValueError("Resolved record path escaped its root")
            return result
    result = (RESOURCE_ROOT / relocations.get(value, value)).resolve()
    if not result.is_relative_to(RESOURCE_ROOT):
        raise ValueError("Recorded path escaped its resource directory")
    return result

@lru_cache(maxsize=1)
def verify_release_sources():
    manifest = _read(RESOURCE_ROOT / "contracts/release_sources.json")
    for entry in manifest["files"]:
        path = (PACKAGE_ROOT / entry["path"]).resolve()
        if not path.is_relative_to(PACKAGE_ROOT) or not path.is_file():
            raise RuntimeError("Release file is missing: " + entry["path"])
        if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError("Release file changed: " + entry["path"])
    return {"status": "PASS", "verified_files": len(manifest["files"])}

@lru_cache(maxsize=1)
def registered_study():
    verify_release_sources()
    selected = os.environ.get("FEDSIFT_STUDY_RECORD")
    return _read(Path(selected) if selected else RESOURCE_ROOT / "contracts/study_identity.json")
