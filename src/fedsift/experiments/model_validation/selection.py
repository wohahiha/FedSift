"""Identify the saved reference and adopted model comparisons."""
from .common import PARENT, FAMILY, read
PREFIX = "final_validation_20261009_"

def parent_jobs():
    links = read(PARENT / "stages/confirm_outer.links.json")
    return [row for row in links if row["scope"].rsplit("/", 1)[1]
            in ("P_dp_fedavg", FAMILY[row["scope"].split("/")[0]])]
