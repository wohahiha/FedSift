"""Packaged resource files and the data folder.

The package ships its inputs under fedsift/resources: data/ (the six dataset files), schedules/ (the Pima/Debrecen
candidate rosters, the common initial parameters and the PRV noise tables) and design.json (the evaluation design).
The dataset folder can be replaced: data_dir gives the folder named by the --data-dir option, else the folder named
by the environment variable FEDSIFT_DATA_DIR, else the packaged resources/data. Every file is SHA-256 checked by its
reader, wherever it comes from.
"""

from __future__ import annotations

import importlib.resources
import os
from pathlib import Path

RESOURCES = Path(str(importlib.resources.files("fedsift").joinpath("resources")))
DATA_DIR_ENV = "FEDSIFT_DATA_DIR"


def data_dir(override=None):
    """The folder of the dataset files: `override` (the --data-dir option), else $FEDSIFT_DATA_DIR, else the packaged
    resources/data. It holds raw/ and splits/ (Clinical and Survey), pima.csv and debrecen.arff."""
    if override:
        return Path(override)
    folder = os.environ.get(DATA_DIR_ENV)
    return Path(folder) if folder else RESOURCES / "data"


def resource(*parts):
    """A packaged resource file, e.g. resource('schedules', 'prv_pima.json')."""
    return RESOURCES.joinpath(*parts)
