"""Edge report of one server-learning-rate calibration round of a Clinical or Survey budget.

On Clinical and Survey the server learning rate of each candidate setting is chosen from a grid by calibration runs on
V_ctrl (paper Section 4.5). A round campaign '<b0 tag>-rate-round<k>' (an evaluation definition of kind rate_grid_round)
runs the calibrations of FedSift and the four comparison methods on the round's grid; it is started with
'scripts/plan_experiments.py calibrations'. This script writes one report file whose bytes are the canonical JSON of the
report (config.canonical_json), so the file's SHA-256 is the report's (experiment_plan.rate_grid_report_sha256).

Per arm, the report records whether each edge of the grid fires: an edge fires when the arm picks it in at least 10 of
its 20 calibrations and its mean calibration score is at least 0.1% below that of the next inner rate. The report also
holds the round's grid steps, the round campaign's manifest SHA-256 and the SHA-256 of every calibration record it read.

The report decides nothing by itself: experiment_plan.rate_grid_state applies the extension rule to the hashed reports
of the budget (only FedSift and the four comparison methods vote; each grid edge is extended by at most two factor-2
steps within the caps of the protocol; at most two rounds follow the first). The file is created exclusively and never
replaced, so the script refuses to write it while any calibration of the round has neither completed nor failed
(experiment_plan.rate_grid_round_unfinished). A failed calibration leaves its arm's read incomplete, which keeps the
budget's learning-rate pass from finishing (experiment_plan.rate_grid_state). Prints the report's SHA-256, byte count
and the per-arm firing flags. Run: python scripts/rate_edge_report.py --campaign DIR --out FILE
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src")]

from fedsift import execution as CA  # noqa: E402
from fedsift import config as C  # noqa: E402
from fedsift import experiment_plan as EP  # noqa: E402
from fedsift import runner as RU  # noqa: E402
from fedsift.constants import EVALUATION_SEED_ROOT  # noqa: E402

EDGE_MIN_PICKS = 10          # of an arm's 20 calibration runs
EDGE_MIN_GAIN = 0.001        # the edge's mean calibration score at least 0.1% below the next inner rate's


def edge_reads(rows):
    """Per arm and grid edge: the picks, and the mean calibration scores at the edge and at its inner neighbour."""
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        grid = mine[0]["grid"]
        if any(r["grid"] != grid for r in mine):
            raise SystemExit(f"{arm}: its calibrations have different grids")
        done = [r for r in mine if r["record"] is not None]
        entry = dict(family=mine[0]["family"], calibrations=len(mine), completed=len(done), grid=grid, edges={})
        for side, edge, inner in (("low", grid[0], grid[1]), ("high", grid[-1], grid[-2])):
            picks = sum(1 for r in done if float(r["record"]["server_learning_rate"]) == edge)
            scored = all(repr(edge) in r["record"]["eta_scores"] and repr(inner) in r["record"]["eta_scores"]
                         for r in done)
            if len(done) == len(mine) and done and scored:
                at_edge = math.fsum(float(r["record"]["eta_scores"][repr(edge)]) for r in done) / len(done)
                at_inner = math.fsum(float(r["record"]["eta_scores"][repr(inner)]) for r in done) / len(done)
                beats = at_edge <= at_inner * (1 - EDGE_MIN_GAIN)
            else:
                at_edge = at_inner = None
                beats = None
            entry["edges"][side] = dict(edge=edge, inner=inner, picks=picks, mean_score_edge=at_edge,
                                        mean_score_inner=at_inner, beats_inner_by_min_gain=beats,
                                        fires=None if beats is None else bool(picks >= EDGE_MIN_PICKS and beats))
        out[arm] = entry
    return out


def calibration_rows(campaign):
    """One row per calibration node of a learning-rate round campaign; 'record' is None when the calibration has not
    run."""
    campaign = Path(campaign)
    manifest = CA.read_json(campaign / CA.MANIFEST_NAME)
    spec = manifest["definition"]
    if not spec.get("evaluation") or spec.get("kind") != EP.RATE_GRID_ROUND_KIND:
        raise SystemExit(f"{manifest['run_tag']} is no learning-rate round campaign")
    rows = []
    for n in manifest["nodes"]:
        if n["kind"] != CA.CALIBRATION_NODE:
            raise SystemExit(f"{manifest['run_tag']} holds a {n['kind']} node; a learning-rate round holds calibrations only")
        config = CA._candidates(campaign, n["candidates_key"])[n["candidate_index"]]["config"]
        path = campaign / "calibrations" / f"{n['node']}.json"
        record = CA.read_json(path) if path.exists() else None
        rows.append(dict(run_tag=manifest["run_tag"], dataset=n["dataset"], epsilon=n["task"]["epsilon"], arm=n["arm"],
                         family=CA.rate_family(config), fold=n["fold"], block=n["block"],
                         candidate=n["candidate_index"], node=n["node"],
                         grid=[float(g) for g in config["server_moments"]["server_learning_rate_grid"]], record=record,
                         record_sha256=RU.file_sha256(path) if path.exists() else None))
    return manifest, rows


def build_report(campaign):
    """The edge report of one round campaign, as a dict (see the module docstring)."""
    campaign = Path(campaign)
    manifest, rows = calibration_rows(campaign)
    spec = manifest["definition"]
    return dict(schema=EP.RATE_GRID_REPORT_SCHEMA, seed_root=spec["seed_root"], dataset=spec["datasets"][0],
                epsilon=float(spec["epsilon"]), round=int(spec["rate_grid_round"]), run_tag=manifest["run_tag"],
                manifest_sha256=RU.file_sha256(campaign / CA.MANIFEST_NAME),
                server_rate_steps={f: list(s) for f, s in spec["server_rate_steps"].items()},
                reads=edge_reads(rows),
                calibration_record_sha256={r["node"]: r["record_sha256"] for r in rows},
                rule=dict(edge_min_picks=EDGE_MIN_PICKS, edge_min_gain=EDGE_MIN_GAIN,
                          voting_arms=list(EP.P.RATE_GRID_VOTING_ARMS)))


def report_bytes(report):
    """The report's canonical JSON bytes, which are the report file's exact bytes."""
    return C.canonical_json(report).encode("utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--campaign", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    EP.refuse_test_hooks()
    seed_root = EVALUATION_SEED_ROOT
    unfinished = EP.rate_grid_round_unfinished(a.campaign)
    if unfinished:   # the file is never replaced, so it is written only once every calibration has completed or failed
        raise SystemExit(f"refused: {len(unfinished)} calibration(s) of the round have not completed or failed")
    report = build_report(a.campaign)
    if report["seed_root"] != seed_root:
        raise SystemExit("the round campaign was planned from another seed root")
    data = report_bytes(report)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as stream:   # created once, never replaced
        stream.write(data)
    print(json.dumps(dict(report=str(out), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                          fires={arm: {side: e["edges"][side]["fires"] for side in ("low", "high")}
                                 for arm, e in report["reads"].items()}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
