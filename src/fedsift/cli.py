"""The fedsift command.

    fedsift check-data [--data-dir DIR] [--brfss2025 ZIP]
    fedsift tags --dataset {clinical,survey,pima,debrecen}
    fedsift plan | calibrations | rate-grid | run | collect ...    (scripts/plan_experiments.py)
    fedsift rate-report ...                                        (scripts/rate_edge_report.py)
    fedsift seed-table ...                                         (scripts/make_seed_table.py)
    fedsift extract ...                                            (scripts/extract_results.py)
    fedsift analyze ...                                            (scripts/analyze_results.py)
    fedsift attack-reads ...                                       (scripts/run_attack_reads.py)
    fedsift analyze-attacks ...                                    (scripts/analyze_attacks.py)
    fedsift brfss2025 score | analyze ...                          (scripts/analyze_brfss2025.py)

check-data compares every packaged resource file and every dataset file with its recorded SHA-256 and loads the
schedules and the evaluation design through their own readers. tags prints the run tags of one dataset's evaluation
campaigns. Every other command runs the named script of the repository in a new interpreter (python -I -B) with the
remaining arguments unchanged; the scripts are part of a clone installed with `pip install -e .`.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True   # the package tree stays free of bytecode caches

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"   # one compute thread per process, as in every published run

import argparse
import subprocess
from pathlib import Path

# command -> (script under scripts/, arguments placed before the command-line arguments)
SCRIPT_COMMANDS = {
    "plan": ("plan_experiments.py", ["plan"]),
    "calibrations": ("plan_experiments.py", ["calibrations"]),
    "rate-grid": ("plan_experiments.py", ["rate-grid"]),
    "run": ("plan_experiments.py", ["run"]),
    "collect": ("plan_experiments.py", ["collect"]),
    "rate-report": ("rate_edge_report.py", []),
    "seed-table": ("make_seed_table.py", []),
    "extract": ("extract_results.py", []),
    "analyze": ("analyze_results.py", []),
    "attack-reads": ("run_attack_reads.py", []),
    "analyze-attacks": ("analyze_attacks.py", []),
    "brfss2025": ("analyze_brfss2025.py", []),
}

SCRIPT_HELP = {
    "plan": "write the task manifest of one evaluation campaign",
    "calibrations": "run the server-learning-rate calibration runs of a rate-grid round",
    "rate-grid": "print the learning-rate state of one Clinical or Survey budget and its next round",
    "run": "run the planned tasks of one evaluation campaign",
    "collect": "write the completion report of one evaluation campaign",
    "rate-report": "write the report of one finished rate-grid round",
    "seed-table": "write the evaluation's seed table",
    "extract": "collect the final-model rows of the evaluation campaigns",
    "analyze": "compute the comparisons, intervals and ablation results from the extracted rows",
    "attack-reads": "run membership inference and attribute reconstruction on the target models",
    "analyze-attacks": "summarize the membership, reconstruction and malicious-client results",
    "brfss2025": "score the Survey models on the 2025 BRFSS and analyze the scores",
}


def scripts_dir():
    """The scripts/ folder of the clone this package is installed from."""
    return Path(__file__).resolve().parents[2] / "scripts"


def run_script(command, arguments):
    script_name, prefix = SCRIPT_COMMANDS[command]
    script = scripts_dir() / script_name
    if not script.is_file():
        raise SystemExit(f"fedsift {command} runs {script_name} from the repository's scripts folder; install the "
                         "package from a clone with `python -m pip install -e .`")
    return subprocess.call([sys.executable, "-I", "-B", str(script), *prefix, *arguments])


def check_data(data_dir=None, brfss2025=None):
    """Compare the packaged resources and the dataset files with their recorded SHA-256 and load the schedules and the
    design through their readers. Returns the number of files that differ."""
    from fedsift import constants as K
    from fedsift.data import common
    from fedsift.package_files import RESOURCES, data_dir as resolve_data_dir

    problems = 0

    def check(label, path, expected):
        nonlocal problems
        try:
            common.require_sha256(path, expected)
            print(f"ok       {label}")
        except (OSError, common.DataIdentityError) as error:
            problems += 1
            print(f"DIFFERS  {label}: {error}")

    for name, digest in sorted(K.RESOURCE_SHA256.items()):
        if not name.startswith("data/"):
            check(f"resources/{name}", RESOURCES / name, digest)
    folder = resolve_data_dir(data_dir)
    for name, digest in sorted(K.RESOURCE_SHA256.items()):
        if name.startswith("data/"):
            relative = name[len("data/"):]
            check(f"data/{relative}", folder / relative, digest)

    from fedsift import public_reference, search, seeds
    from fedsift.accounting import prv_tables
    readers = [("candidate rosters", search.load_rosters), ("common initial parameters",
               public_reference.load_common_initial), ("evaluation design", seeds.design_checked)]
    readers += [(f"PRV table {dataset}", lambda d=dataset: prv_tables.load_table(d)) for dataset in prv_tables.DATASETS]
    for label, reader in readers:
        try:
            reader()
            print(f"ok       {label} (payload)")
        except Exception as error:   # every reader raises its own error type on a payload mismatch
            problems += 1
            print(f"DIFFERS  {label}: {error}")

    if brfss2025:
        check("BRFSS 2025 download", Path(brfss2025), K.BRFSS2025_ZIP_SHA256)
    print(f"data folder: {folder}")
    print("all files match their recorded SHA-256" if problems == 0 else f"{problems} file(s) differ")
    return problems


def print_tags(dataset):
    from fedsift import protocol, seeds
    for tag in protocol.campaign_tags(seeds.root_tag(), dataset):
        print(tag)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="fedsift", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check-data", help="check the packaged resources and dataset files against their SHA-256")
    p.add_argument("--data-dir", help="folder of the dataset files (default: $FEDSIFT_DATA_DIR, else the packaged files)")
    p.add_argument("--brfss2025", metavar="ZIP", help="the downloaded LLCP2025XPT.zip, checked as well")
    p = sub.add_parser("tags", help="print the run tags of one dataset's evaluation campaigns")
    p.add_argument("--dataset", required=True, choices=("clinical", "survey", "pima", "debrecen"))
    for command in SCRIPT_COMMANDS:
        sub.add_parser(command, help=SCRIPT_HELP[command], add_help=False)

    if argv and argv[0] in SCRIPT_COMMANDS:
        return run_script(argv[0], argv[1:])
    args = parser.parse_args(argv)
    if args.command == "check-data":
        return 1 if check_data(args.data_dir, args.brfss2025) else 0
    return print_tags(args.dataset)


if __name__ == "__main__":
    sys.exit(main())
