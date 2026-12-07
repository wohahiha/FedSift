"""Shared pytest settings for the FedSift tests.

Tests marked ``real_data`` read the records of the packaged datasets. They run when the environment variable
``FEDSIFT_REAL_DATA_TESTS`` is set to ``1`` and are skipped otherwise. Tests marked ``slow`` take longer than about a
minute; the default selection in ``pyproject.toml`` leaves them out, and ``python -m pytest -m slow`` runs them.
"""

import os
from pathlib import Path

import pytest

REAL_DATA_VARIABLE = "FEDSIFT_REAL_DATA_TESTS"
REPOSITORY = Path(__file__).resolve().parents[1]


def real_data_enabled():
    """True when the tests that read the packaged dataset records are switched on."""
    return os.environ.get(REAL_DATA_VARIABLE) == "1"


def pytest_collection_modifyitems(config, items):
    if real_data_enabled():
        return
    skip = pytest.mark.skip(reason=f"reads the dataset records (set {REAL_DATA_VARIABLE}=1)")
    for item in items:
        if "real_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def repository_root():
    """The root folder of the repository (the folder that holds src/, scripts/ and tests/)."""
    return REPOSITORY
