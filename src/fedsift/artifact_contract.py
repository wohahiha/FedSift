"""Registered wire-format identities and random seed namespaces.

These values belong to the recorded experiment. Keeping them separate from
Python names permits API cleanup without changing hashes or random streams.
"""

from .paths import RESOURCE_ROOT
import json

_PATH = RESOURCE_ROOT / "contracts" / "artifact_identities.json"
_IDENTITIES = json.loads(_PATH.read_text(encoding="utf-8"))


def identity(name: str) -> str:
    return _IDENTITIES[name]
