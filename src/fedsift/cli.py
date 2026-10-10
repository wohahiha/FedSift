"""Training examples, benchmark validation, figures and saved-result reproduction."""
import argparse
import json
from pathlib import Path
import sys

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'replay-models':
        from .commands.replay_models import main as replay
        return replay(argv[1:])
    if argv and argv[0] == 'reproduce':
        from .commands.reproduce import main as reproduce
        return reproduce(argv[1:])
    parser = argparse.ArgumentParser(prog="fedsift", description="FedSift training and reproduction tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-data", help="Validate packaged Pima and Debrecen datasets")
    demo = commands.add_parser("demo", help="Train a small synthetic example")
    demo.add_argument("--rounds", type=int, default=3)
    demo.add_argument("--seed", type=int, default=17)
    demo.add_argument("--output", type=Path)
    figures = commands.add_parser("figures", help="Generate vector paper figures from saved plotting values")
    figures.add_argument("--output", type=Path, required=True)
    commands.add_parser("verify-source", help="Verify installed source and resource checksums")
    commands.add_parser("replay-models", help="Recompute saved model results or compare retrained models")
    runtime = commands.add_parser("capture-runtime", help="Record the Linux numerical process configuration")
    runtime.add_argument("--output", type=Path, required=True)
    reproduction = commands.add_parser("reproduce", help="Recompute externally supplied reference records")
    reproduction.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "check-data":
        from .dataset_registry import REGISTERED_DATASETS, load_registered_dataset
        from .paths import RESOURCE_ROOT
        result = []
        for name in REGISTERED_DATASETS:
            rows = load_registered_dataset(RESOURCE_ROOT, name)
            result.append({"dataset": name, "records": len(rows.row_ids), "features": len(rows.feature_names),
                           "positive_labels": sum(rows.labels), "sha256": rows.source_sha256})
        print(json.dumps(result, indent=2))
    elif args.command == "demo":
        if not 1 <= args.rounds <= 50:
            parser.error("--rounds must be between 1 and 50")
        from .demo import run
        result = run(args.rounds, args.seed)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    elif args.command == "figures":
        from .figures.build import main as build
        build(["--output", str(args.output)])
    elif args.command == "verify-source":
        from .experiment_io import verify_release_sources
        print(json.dumps(verify_release_sources()))
    elif args.command == "capture-runtime":
        from .runtime_environment import observe_environment
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(observe_environment(), indent=2), encoding="utf-8")
        print(json.dumps({"runtime_contract": str(args.output.resolve())}))
    else:
        from .commands.reproduce import main as reproduce
        reproduce(args.arguments)

if __name__ == "__main__":
    main()
