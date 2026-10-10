"""Portable package resources and user-supplied experiment locations."""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parent
RESOURCE_ROOT = PACKAGE_ROOT / "resources"

def repository_root():
    for path in PACKAGE_ROOT.parents:
        if (path / "pyproject.toml").is_file():
            return path
    return Path.cwd().resolve()

REPOSITORY_ROOT = repository_root()
WORKSPACE_ROOT = Path(os.environ.get("FEDSIFT_WORKSPACE", str(REPOSITORY_ROOT))).resolve()
RESULTS_ROOT = Path(os.environ.get("FEDSIFT_RESULTS_ROOT", str(WORKSPACE_ROOT / "results"))).resolve()
REFERENCE_ROOT = Path(os.environ.get("FEDSIFT_REFERENCE_ROOT", str(RESULTS_ROOT / "reference"))).resolve()
RECORDS_ROOT = Path(os.environ.get("FEDSIFT_RECORDS_ROOT", str(RESULTS_ROOT / "records"))).resolve()

def study_output(name):
    return Path(os.environ.get("FEDSIFT_" + name.upper() + "_ROOT", str(RESULTS_ROOT / name))).resolve()
