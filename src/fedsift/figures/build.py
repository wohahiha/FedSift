"""Generate all paper figures with installed plotting dependencies."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    versions = {name: importlib.metadata.version(name) for name in ("matplotlib", "numpy", "pillow")}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["FEDSIFT_FIGURE_OUTPUT"] = str(output)
    for module in ("draw_flowcharts", "draw_results"):
        subprocess.run([sys.executable, "-B", "-m", "fedsift.figures." + module], env=environment, check=True)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("fig*.*"))}
    (output / "generation.json").write_text(json.dumps({"versions": versions, "files": files}, indent=2), encoding="utf-8")
    print(json.dumps({"figures": 8, "output": str(output), "versions": versions}))

if __name__ == "__main__":
    main()
