"""Evaluation command line: plan, run and collect the evaluation tasks (module fedsift.experiment_plan).

Every command first refuses to run while a fit-entry test hook is set (FEDSIFT_ENTRIES_TEST_SOURCE,
FEDSIFT_ENTRIES_TEST_RECORDS), then reads its inputs from hashed files only: the evaluation design file through
seeds.design_checked (the packaged resources/design.json, its SHA-256 checked against constants.DESIGN_SHA256), the
server-learning-rate reports given with --rate-grid-report (each file must be its report's canonical JSON, so its
SHA-256 is the report's), and the manifest SHA-256 of every evaluation folder under --root. The seed root is
constants.EVALUATION_SEED_ROOT. It then builds every evaluation definition with experiment_plan.evaluation_definitions
and registers them in this process.

Common inputs: --root DIR [--design FILE] [--rate-grid-report FILE ...] [--reduction S] [--b0-cap N]. --root holds one
folder per evaluation campaign, named by its run tag. The commands that run fits (calibrations, run) also take
--data-dir DIR, the folder of the dataset files (default: $FEDSIFT_DATA_DIR, else the packaged files); it reaches the
worker processes through FEDSIFT_DATA_DIR.

  plan          --run-tag TAG
                Builds the plan of TAG (execution.build_plan, seeds from seeds.seed_rows of the seed root) and writes
                ROOT/TAG/CAMPAIGN_MANIFEST.json. A tag that the inputs do not define yet is refused with the reason (an
                open learning-rate pass, a missing source manifest).
  calibrations  --run-tag TAG --fit M:F --calibration M:F --workers N
                Runs the calibration nodes of a learning-rate round campaign '<b0 tag>-rate-round<k>'; any other
                campaign kind, or a manifest without calibration nodes, is refused.
  rate-grid     --dataset D --epsilon E
                Prints the learning-rate state of one budget from its reports (experiment_plan.rate_grid_state) and,
                while the pass is open, the next round's steps.
  run           --run-tag TAG --fit M:F --calibration M:F --workers N [--only ID ...] [--attack-entry M:F]
                execution.run_campaign: a started or failed node is never rerun; attack_fit nodes run through
                fedsift.attack_evaluation:fit.
  collect       --run-tag TAG
                execution.collect (COMPLETION_REPORT.json).

Prints counts and identities only.
Run: python scripts/plan_experiments.py <command> ...
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import os  # noqa: E402

# the fit-entry test hooks are refused before anything is imported or read
for _hook in ("FEDSIFT_ENTRIES_TEST_SOURCE", "FEDSIFT_ENTRIES_TEST_RECORDS"):
    if os.environ.get(_hook):
        raise SystemExit(f"refused: {_hook} is set; evaluation commands never run with a fit-entry test hook")

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"   # one compute thread per process

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src")]

from fedsift import execution as CA  # noqa: E402
from fedsift import config as C  # noqa: E402
from fedsift import experiment_plan as EP  # noqa: E402
from fedsift import protocol as P  # noqa: E402
from fedsift import runner as RU  # noqa: E402
from fedsift.constants import DESIGN_SHA256, EVALUATION_SEED_ROOT  # noqa: E402


def read_report(path):
    """A learning-rate report read from a file whose bytes must be the report's canonical JSON."""
    data = Path(path).read_bytes()
    report = json.loads(data.decode("utf-8"))
    if C.canonical_json(report).encode("utf-8") != data:
        raise SystemExit(f"{path}: a learning-rate report file must be the report's canonical JSON")
    return report


def load_inputs(args, design_sha256=DESIGN_SHA256):
    """Design, learning-rate reports and source manifests from hashed files; every evaluation definition registered."""
    EP.refuse_test_hooks()
    seeds = EP._seeds()
    seed_root = EVALUATION_SEED_ROOT
    design_file = seeds.design_checked(args.design, design_sha256)
    reports = {}
    for path in args.rate_grid_report or []:
        r = read_report(path)
        reports.setdefault(EP.rate_grid_key(r["dataset"], r["epsilon"]), []).append(r)
    for key in reports:
        reports[key].sort(key=lambda r: r["round"])
    root = Path(args.root)
    sources = {}
    if root.is_dir():
        for folder in sorted(p for p in root.iterdir() if (p / CA.MANIFEST_NAME).is_file()):
            manifest = CA.read_json(folder / CA.MANIFEST_NAME)
            definition = manifest["definition"]
            if definition.get("evaluation") and definition.get("seed_root") == seed_root and folder.name == manifest["run_tag"]:
                sources[folder.name] = RU.file_sha256(folder / CA.MANIFEST_NAME)
    reduction = None if args.reduction is None else float(args.reduction)
    b0_cap = None if args.b0_cap is None else int(args.b0_cap)
    definitions = EP.evaluation_definitions(seed_root, design_file, reports, reduction, b0_cap, sources)
    EP.register_evaluation(definitions)
    pending = EP.evaluation_pending(seed_root, design_file, reports, reduction, b0_cap, sources)
    return dict(seed_root=seed_root, design_file=design_file, reports=reports, sources=sources, definitions=definitions, pending=pending)


def campaign_dir(args, inputs):
    """The folder of the requested run tag; a tag that the inputs do not define is refused with the reason."""
    if args.run_tag not in inputs["definitions"]:
        reason = inputs["pending"].get(args.run_tag, "no evaluation campaign has this tag")
        raise SystemExit(f"{args.run_tag}: not defined by the hashed inputs ({reason})")
    return Path(args.root) / args.run_tag


def cmd_plan(args):
    inputs = load_inputs(args)
    out = campaign_dir(args, inputs)
    plan, candidates = CA.build_plan(args.run_tag)
    manifest = CA.write_manifest(out, plan, candidates)
    print(json.dumps(dict(run_tag=args.run_tag, nodes=len(manifest["nodes"]), counts=manifest["counts"],
                          manifest=str(out / CA.MANIFEST_NAME),
                          manifest_sha256=RU.file_sha256(out / CA.MANIFEST_NAME)), indent=1))
    return 0


def _run(args, only, out=None):
    """Run the nodes of one campaign (all, or `only`) with the given fit and calibration entries."""
    if args.data_dir:
        os.environ["FEDSIFT_DATA_DIR"] = str(Path(args.data_dir).resolve())   # read by fits in every worker
    out = out or campaign_dir(args, load_inputs(args))
    if args.entry_path:
        sys.path.insert(0, str(Path(args.entry_path).resolve()))   # workers inherit sys.path
    outcomes = CA.run_campaign(out, args.fit, args.calibration, args.workers, only=only,
                               memory_pause_gib=args.memory_pause_gib, attack_entry=getattr(args, "attack_entry", None))
    failed = sum(1 for o in outcomes.values() if o.get("failed") or o.get("refused") or o.get("materialization_failed")
                 or o.get("search_failed"))
    print(json.dumps(dict(run_tag=args.run_tag, nodes_finished=len(outcomes), failed_or_refused=failed), indent=1))
    return 0


def cmd_calibrations(args):
    """Calibration nodes of a learning-rate round campaign only; any other campaign, or one without calibration nodes,
    is refused (experiment_plan.rate_grid_round_calibration_ids), so an empty list never turns into a run of every node.
    """
    out = campaign_dir(args, load_inputs(args))
    try:
        ids = EP.rate_grid_round_calibration_ids(out)
    except CA.CampaignError as error:
        raise SystemExit(f"refused: {error}")
    return _run(args, ids, out)


def cmd_run(args):
    return _run(args, args.only or None)


def cmd_rate_grid(args):
    """Print the learning-rate state of one Clinical or Survey budget and, while its pass is open, the steps of the next
    round."""
    inputs = load_inputs(args)
    eps = float(args.epsilon)
    key = EP.rate_grid_key(args.dataset, eps)
    reports = inputs["reports"].get(key, [])
    state = EP.rate_grid_state(args.dataset, eps, reports, inputs["seed_root"])
    root = EP._root(inputs["seed_root"])
    tag_campaigns = [Path(args.root) / t for t in P.campaign_tags(root, args.dataset)
                     if f"-eps{eps:g}" in t and not t.endswith("-reference")]
    out = dict(epsilon_tag=key, rounds=len(reports), final=state["final"], incomplete=state["incomplete"],
               steps={f: list(s) for f, s in state["steps"].items()}, history=state["history"])
    if state["incomplete"] is not None:
        out["pending"] = EP.incomplete_reason(args.dataset, eps, state["incomplete"])
    elif not state["final"]:
        steps = EP.rate_grid_steps(args.dataset, eps, reports, private_started=EP.private_started(tag_campaigns),
                                seed_root=inputs["seed_root"])
        out["next_round"] = dict(run_tag=EP.rate_grid_round_tag(root, args.dataset, eps, state["next_round"]),
                                 steps={f: list(s) for f, s in steps.items()})
    print(json.dumps(out, indent=1))
    return 0


def cmd_collect(args):
    out = campaign_dir(args, load_inputs(args))
    report = CA.collect(out)
    print(json.dumps({k: report[k] for k in ("run_tag", "nodes", "states", "finished")}, indent=1))
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--design", help="the evaluation design file (default: the packaged resources/design.json)")
        p.add_argument("--root", required=True, help="folder of the evaluation campaign folders, one per run tag")
        p.add_argument("--rate-grid-report", nargs="*", help="hashed learning-rate reports (scripts/rate_edge_report.py)")
        p.add_argument("--reduction", help=f"design reduction factor, one of {list(P.REDUCTION_FACTORS)}")
        p.add_argument("--b0-cap", help="block cap of the B0 item, a value of protocol.DESIGN_BLOCK_GRID")

    def running(p):
        p.add_argument("--run-tag", required=True)
        p.add_argument("--fit", required=True, help="fit entry as module:function")
        p.add_argument("--calibration", required=True, help="calibration entry as module:function")
        p.add_argument("--workers", type=int, required=True, help="number of worker processes")
        p.add_argument("--memory-pause-gib", type=float, default=CA.MEMORY_PAUSE_GIB,
                       help="pause starting new tasks while free memory is below this many GiB")
        p.add_argument("--entry-path", help="folder to import the fit entries from (runs on synthetic data)")
        p.add_argument("--data-dir", help="folder of the dataset files (default: $FEDSIFT_DATA_DIR, else the "
                                          "packaged files)")

    p = sub.add_parser("plan")
    common(p)
    p.add_argument("--run-tag", required=True)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("calibrations")
    common(p)
    running(p)
    p.set_defaults(func=cmd_calibrations)
    p = sub.add_parser("rate-grid")
    common(p)
    p.add_argument("--dataset", required=True, choices=P.MLP_DATASETS)
    p.add_argument("--epsilon", required=True)
    p.set_defaults(func=cmd_rate_grid)
    p = sub.add_parser("run")
    common(p)
    running(p)
    p.add_argument("--only", nargs="*", help="run only these node ids")
    p.add_argument("--attack-entry", default=None, help="entry of the attack_fit nodes as module:function")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("collect")
    common(p)
    p.add_argument("--run-tag", required=True)
    p.set_defaults(func=cmd_collect)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
