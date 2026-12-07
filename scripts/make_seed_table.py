"""make_seed_table: write the evaluation's seed table once.

    python scripts/make_seed_table.py --out FILE [--design FILE]

The command:
  * refuses to start while a fit-entry test hook is set (seeds.refuse_test_hooks);
  * uses the seed root of constants.EVALUATION_SEED_ROOT;
  * reads the block counts N and scenario N from the evaluation design file only after its SHA-256 check
    (seeds.design_checked);
  * writes, per dataset, the seed rows of the run root R = seeds.root_tag(seed root) (seeds.seed_rows) for the outer
    folds 0-4, the repetitions 0-2 on Pima and Debrecen and the blocks 0 .. max(N, scenario N) - 1, then the bootstrap
    rows (fedsift-bootstrap|R|<dataset>|record_group and |attack; brfss2025 record_group), in the seed table's columns;
  * creates the output exclusively (an existing file is never replaced) and refuses a path inside the package.
It prints the output's SHA-256 and the canonical rows digest. Every evaluation plan checks its seeds against this table.
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src")]

from fedsift import runner as RU  # noqa: E402
from fedsift import protocol as P  # noqa: E402
from fedsift import seeds as SS  # noqa: E402
from fedsift.constants import EVALUATION_SEED_ROOT  # noqa: E402
from fedsift.config import canonical_json  # noqa: E402

TABLE_SCHEMA = "fedsift-seed-table"


def table_rows(seed_root, design_file):
    """Every row of the seed table for one seed root and design file: the per-split seed rows, then the bootstrap rows.
    """
    root = SS.root_tag(seed_root)
    rows = []
    for dataset in P.DATASETS:
        blocks = max(P.n_blocks(dataset, design_file), P.scenario_n(dataset, design_file))
        reps = P.LR_REPS if dataset in P.LR_DATASETS else None
        rows += SS.seed_rows(root, dataset, P.OUTER_FOLDS, blocks, reps)[0]
    for purpose in P.BOOTSTRAP_PURPOSES:
        for dataset in SS.BOOTSTRAP_DATASETS[purpose]:
            text = SS.bootstrap_seed_string(seed_root, dataset, purpose)
            seed = RU.seed_from_string(text)
            rows.append(dict(run_tag=root, dataset=dataset, kind=f"bootstrap_{purpose}", rep="", fold="", block="",
                             seed_string=text, seed_uint64=str(seed), seed_hex=f"{seed:016x}"))
    return rows


def table_bytes(rows):
    """The CSV bytes of the seed table."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(SS.SEED_ROW_COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def write_table(design_path, out, design_sha256=SS.DESIGN_SHA256):
    """Check the inputs, build the table and write it once to `out`; returns its path, row count and digests."""
    SS.refuse_test_hooks()
    out = Path(out).resolve()
    if out == PKG.resolve() or PKG.resolve() in out.parents:
        raise SS.SeedInputError("the seed table is written outside the package")
    seed_root = EVALUATION_SEED_ROOT
    design_file = SS.design_checked(design_path, design_sha256)
    rows = table_rows(seed_root, design_file)
    payload = table_bytes(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as stream:   # written once; an existing table is never replaced
        stream.write(payload)
    digest = hashlib.sha256(canonical_json({"schema": TABLE_SCHEMA, "rows": rows}).encode("utf-8")).hexdigest()
    return dict(out=str(out), rows=len(rows), file_sha256=hashlib.sha256(payload).hexdigest(), rows_sha256=digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", help="the evaluation design file (default: the packaged resources/design.json)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = write_table(args.design, args.out)
    for key in ("out", "rows", "file_sha256", "rows_sha256"):
        print(f"{key}: {result[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
