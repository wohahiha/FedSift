"""Extract one row per formal fit of the evaluation campaigns, and one dataset file per dataset.

The rows follow the schema fedsift-formal-row. For every named campaign folder the script reads
run/results/formal/*.json and *.npz (completed formal fits), run/failures/*.json (failed fits) and
run/task_status/*.json. A formal task whose status says it started, and that has neither a result nor a failure record,
stopped after it started and counts as a failed fit; it is never retried. Nothing is refitted. The script refuses a
campaign whose run tag is no evaluation tag of the seed root (constants.EVALUATION_SEED_ROOT), a record whose seed tag
is not that root, a record whose data_source is not package_loaders, a record whose array SHA-256 differs from its file,
a test fold whose row ids differ from the evaluation partition's, and a fold log loss that the record's own predictions
do not reproduce (tolerance 1e-9).

Dataset files (one .npz file per dataset, and datasets.json naming their SHA-256 values): the records' row ids and
labels, the record group of each record and whether the group holds a positive (the resampling unit and stratum of the
record-group bootstrap), each record's outer test fold per repetition, and each (repetition, fold)'s test records, test
positives and training-side positive rate. The training-side rate is the positive share of the development part of the
outer split (every record outside the test fold); it defines the constant prediction behind the divergence flag. These
values come from fits.dataset_state(dataset, seed_root), the one computation of the evaluation partitions.

Run: python scripts/extract_results.py --campaign DIR [DIR ...] --out-rows ROWS.csv --dataset-dir DIR
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src")]

import numpy as np  # noqa: E402

from fedsift import protocol as P  # noqa: E402
from fedsift import statistics as ST  # noqa: E402
from fedsift.constants import EVALUATION_SEED_ROOT  # noqa: E402

ROW_SCHEMA = "fedsift-formal-row"
DATASET_SCHEMA = "fedsift-dataset-file"
MANIFEST_NAME = "CAMPAIGN_MANIFEST.json"
REAL_SOURCE = "package_loaders"
LOSS_TOLERANCE = 1e-9
FIELDS = ["run_tag", "seed_tag", "campaign_kind", "dataset", "arm", "role", "epsilon", "scenario", "rep", "fold",
          "block", "draw", "attack", "node", "task_id", "status", "failure_code", "divergent", "candidate_id",
          "config_sha256", "noise_owner", "data_source", "test_records", "test_positives", "train_positive_rate",
          "constant_predictor_log_loss", "log_loss", "log_loss_definition", "log_loss_scored", "brier", "brier_scored",
          "auroc", "average_precision", "threshold", "threshold_candidate_set", "recall", "specificity", "precision",
          "f1", "balanced_accuracy", "tp", "fn", "tn", "fp", "sensitivity_threshold", "sensitivity_recall",
          "selection_recall", "oe_ratio", "calibration_intercept", "calibration_slope", "record_path",
          "record_sha256", "arrays_path", "arrays_sha256"]
SORT_KEY = ("run_tag", "dataset", "arm", "scenario", "rep", "fold", "block", "draw", "attack")
INT_FIELDS = ("rep", "fold", "block", "draw", "test_records", "test_positives", "tp", "fn", "tn", "fp")
FLOAT_FIELDS = ("epsilon", "train_positive_rate", "constant_predictor_log_loss", "log_loss", "log_loss_scored", "brier",
                "brier_scored", "auroc", "average_precision", "threshold", "recall", "specificity", "precision", "f1",
                "balanced_accuracy", "sensitivity_threshold", "sensitivity_recall", "selection_recall", "oe_ratio",
                "calibration_intercept", "calibration_slope")


# ---------------------------------------------------------------------------
# Tags and roles
# ---------------------------------------------------------------------------

def tag_map(root):
    """{run tag: (dataset, kind, epsilon, scenario)} of every evaluation campaign of the root (protocol.campaign_tag).
    """
    out = {}
    for d in P.DATASETS:
        for kind in P.CAMPAIGN_KINDS:
            spec = P.ITEMS[kind]
            if d not in spec["datasets"]:
                continue
            for eps in spec["budgets"]:
                for s in (P.SCENARIOS if spec["scenarios"] else (None,)):
                    out[P.campaign_tag(root, d, kind, eps, s)] = (d, kind, eps, s or "B0")
    return out


def role_of(arm, kind, attack):
    """The role of an arm in the rows file: claimant (FedSift), native (a comparison method), control, sensitivity (the
    full-step curvature control), reference (FedAvg), ablation, guard (the output-weight gradient scaling ablation),
    descriptive (FedSift without initialization and curvature) or attacked."""
    if attack:
        return "attacked"
    if arm == P.CLAIMANT:
        return "claimant"
    if arm in P.NATIVE_ARMS:
        return "native"
    if arm in P.CONTROL_ARMS:
        return "control"
    if arm == P.CURVATURE_FULL:
        return "sensitivity"
    if arm == P.FEDAVG:
        return "reference"
    if arm in P.ABLATION_ARMS:
        return "ablation"
    if arm == P.GRADIENT_SCALING_ABLATION:
        return "guard"
    if arm == P.BASE_ABLATION_ARM:
        return "descriptive"
    raise SystemExit(f"arm {arm} is no evaluation arm (campaign kind {kind})")


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def sha256_file(path):
    """The SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text(value):
    """CSV cell: floats with repr, booleans true/false, None empty."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SystemExit(f"non-finite value {value!r}")
        return repr(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def parse_row(raw):
    """A CSV row as typed values (the inverse of text)."""
    out = {}
    for k in FIELDS:
        v = raw.get(k, "")
        if k in INT_FIELDS:
            out[k] = None if v == "" else int(v)
        elif k in FLOAT_FIELDS:
            out[k] = None if v == "" else float(v)
        elif k == "divergent":
            out[k] = {"true": True, "false": False, "": None}[v]
        else:
            out[k] = v
    out["draw"] = 0 if out["draw"] is None else out["draw"]
    return out


def read_rows(path):
    """The typed rows of a rows file; a file whose header differs from FIELDS is refused."""
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise SystemExit(f"{path}: the header is not the {ROW_SCHEMA} header")
        return [parse_row(r) for r in reader]


def _sort_value(row, k):
    v = row.get(k)
    if v is None or v == "":
        return (0, "")
    return (1, v) if isinstance(v, (int, float)) else (2, str(v))


def write_rows(rows, path):
    """Write the rows in SORT_KEY order to a new CSV file; returns the row count."""
    rows = sorted(rows, key=lambda r: tuple(_sort_value(r, k) for k in SORT_KEY))
    with open(path, "x", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(FIELDS)
        for r in rows:
            w.writerow([text(r.get(k)) for k in FIELDS])
    return len(rows)


# ---------------------------------------------------------------------------
# Dataset files
# ---------------------------------------------------------------------------

def dataset_arrays(dataset, records, partitions):
    """The dataset file's arrays from the records (row_ids ascending, y, group_table()) and the evaluation partitions.
    """
    row_ids = np.asarray(records.row_ids, dtype=np.int64)
    if not np.all(np.diff(row_ids) > 0):
        raise SystemExit(f"{dataset}: row ids are not ascending")
    y = np.asarray(records.y, dtype=np.int64)
    group = np.full(len(row_ids), -1, dtype=np.int64)
    positive = np.zeros(len(row_ids), dtype=np.int8)
    for k, (g, (idx, _n, pos)) in enumerate(records.group_table().items()):
        group[np.asarray(idx)] = k
        positive[np.asarray(idx)] = 1 if pos > 0 else 0
    if np.any(group < 0):
        raise SystemExit(f"{dataset}: a record has no group")
    reps = P.LR_REPS if dataset in P.LR_DATASETS else (None,)
    test_fold = np.full((len(reps), len(row_ids)), -1, dtype=np.int8)
    rate = np.zeros((len(reps), len(P.OUTER_FOLDS)))
    n_test = np.zeros((len(reps), len(P.OUTER_FOLDS)), dtype=np.int64)
    k_test = np.zeros((len(reps), len(P.OUTER_FOLDS)), dtype=np.int64)
    for part in partitions:
        r = 0 if part.rep is None else reps.index(part.rep)
        test = np.asarray(part.test, dtype=bool)
        if np.any(test_fold[r, test] != -1):
            raise SystemExit(f"{dataset}: a record is in two test folds of repetition {part.rep}")
        test_fold[r, test] = part.fold
        rate[r, part.fold] = float(y[~test].mean())
        n_test[r, part.fold] = int(test.sum())
        k_test[r, part.fold] = int(y[test].sum())
    if np.any(test_fold < 0):
        raise SystemExit(f"{dataset}: a record is in no test fold")
    return dict(row_ids=row_ids, labels=y, group=group, group_positive=positive, test_fold=test_fold,
                train_positive_rate=rate, test_records=n_test, test_positives=k_test)


def write_dataset_files(datasets, seed_root, out_dir, state_of):
    """Write one .npz file per dataset and datasets.json, each created exclusively; state_of(dataset, seed_root) returns
    a dict with the records and partitions (fits.dataset_state)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=DATASET_SCHEMA, seed_root=seed_root, datasets={})
    for d in datasets:
        state = state_of(d, seed_root)
        arrays = dataset_arrays(d, state["records"], state["partitions"])
        path = out_dir / f"dataset_{d}.npz"
        with open(path, "xb") as handle:
            np.savez(handle, **arrays)
        manifest["datasets"][d] = dict(file=path.name, sha256=sha256_file(path), records=int(len(arrays["row_ids"])))
    with open(out_dir / "datasets.json", "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, sort_keys=True, indent=1) + "\n")
    return manifest


def load_dataset_files(dataset_dir, datasets=None):
    """{dataset: arrays} after the SHA-256 check against datasets.json, and the manifest."""
    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "datasets.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != DATASET_SCHEMA:
        raise SystemExit("datasets.json: unknown schema")
    out = {}
    for d, entry in manifest["datasets"].items():
        if datasets is not None and d not in datasets:
            continue
        path = dataset_dir / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise SystemExit(f"{path.name}: SHA-256 differs from datasets.json")
        with np.load(path, allow_pickle=False) as z:
            out[d] = {k: z[k] for k in z.files}
    return out, manifest


def fold_info(info, dataset, rep, fold):
    """One test fold of a dataset file: its row ids, labels, training-side positive rate, and test record and positive
    counts."""
    reps = P.LR_REPS if dataset in P.LR_DATASETS else (None,)
    r = reps.index(rep)
    mask = info["test_fold"][r] == fold
    return dict(row_ids=info["row_ids"][mask], labels=info["labels"][mask],
                train_positive_rate=float(info["train_positive_rate"][r, fold]),
                test_records=int(info["test_records"][r, fold]), test_positives=int(info["test_positives"][r, fold]))


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

def _task_fields(task, tags, root, rel):
    """The row fields taken from a formal task, after checking its run tag, seed tag, stage, dataset, scenario and
    epsilon."""
    tag = task.get("run_tag")
    if tag not in tags:
        raise SystemExit(f"{rel}: run tag {tag} is no evaluation campaign of this seed root")
    if task.get("seed_tag") != root:
        raise SystemExit(f"{rel}: seed tag {task.get('seed_tag')} is not the evaluation root")
    if task.get("stage") != "formal":
        raise SystemExit(f"{rel}: stage {task.get('stage')} is no formal fit")
    d, kind, eps, scenario = tags[tag]
    if task.get("dataset") != d or (task.get("scenario") or "B0") != scenario:
        raise SystemExit(f"{rel}: dataset or scenario differs from its run tag")
    task_eps = task.get("epsilon")
    if (eps is None) != (task_eps is None) or (eps is not None and float(task_eps) != float(eps)):
        raise SystemExit(f"{rel}: epsilon {task_eps} differs from its run tag")
    attack = task.get("attack") or ""
    return dict(run_tag=tag, seed_tag=root, campaign_kind=kind, dataset=d, arm=task["arm"],
                role=role_of(task["arm"], kind, attack), epsilon=None if eps is None else float(eps),
                scenario=scenario, rep=task.get("rep"), fold=int(task["fold"]), block=int(task["block"]),
                draw=int(task.get("draw", 0) or 0), attack=attack, candidate_id=task.get("candidate"))


def completed_row(record_path, tags, root, info):
    """The row of a completed formal fit: test metrics from its record, checked against its array file, its predictions
    and the evaluation partition, plus calibration and the divergence flag."""
    record_path = Path(record_path)
    rel = record_path.name
    record = json.loads(record_path.read_text(encoding="utf-8"))
    row = _task_fields(record["task"], tags, root, rel)
    if record.get("data_source") != REAL_SOURCE:
        raise SystemExit(f"{rel}: data_source {record.get('data_source')!r} is not {REAL_SOURCE}")
    arrays_path = record_path.with_suffix(".npz")
    arrays_sha = sha256_file(arrays_path)
    if arrays_sha != record.get("array_sha256"):
        raise SystemExit(f"{rel}: the array file's SHA-256 differs from the record's")
    with np.load(arrays_path, allow_pickle=False) as z:
        ids = np.asarray(z["test_row_ids"], dtype=np.int64)
        y = np.asarray(z["test_labels"], dtype=np.int64)
        p = np.asarray(z["test_probabilities"], dtype=np.float64)
    fi = fold_info(info, row["dataset"], row["rep"], row["fold"])
    if not np.array_equal(np.sort(ids), fi["row_ids"]):
        raise SystemExit(f"{rel}: the test rows differ from the evaluation partition's fold")
    test = record["test"]
    loss = float(test["log_loss"])
    recomputed = float(np.mean(ST.record_losses(y, p)))
    if abs(recomputed - loss) > LOSS_TOLERANCE:
        raise SystemExit(f"{rel}: the predictions give log loss {recomputed!r}, the record {loss!r}")
    point = test.get("at_primary_threshold") or {}
    sens = test.get("at_sensitivity_threshold") or {}
    const = ST.constant_predictor_loss(test["records"], test["positives"], fi["train_positive_rate"])
    cal = ST.calibration(y, p)
    noise = record.get("noise") or {}
    tp, fn, tn, fp = (int(point[k]) for k in ("tp", "fn", "tn", "fp"))
    cm = ST.count_metrics(tp, fn, tn, fp)
    row.update(node=record["task_id"], task_id=record["task_id"], status="completed", failure_code="",
               divergent=ST.is_divergent(loss, const), config_sha256=record.get("config_sha256"),
               noise_owner=noise.get("owner") or noise.get("kind"), data_source=record["data_source"],
               test_records=int(test["records"]), test_positives=int(test["positives"]),
               train_positive_rate=fi["train_positive_rate"], constant_predictor_log_loss=const, log_loss=loss,
               log_loss_definition=test.get("log_loss_definition"), log_loss_scored=loss, brier=float(test["brier"]),
               brier_scored=float(test["brier"]), auroc=float(test["auroc"]),
               average_precision=float(test["average_precision"]), threshold=float(point["threshold"]),
               threshold_candidate_set=point.get("candidate_set"), recall=cm["recall"],
               specificity=cm["specificity"], precision=cm["precision"], f1=cm["f1"],
               balanced_accuracy=cm["balanced_accuracy"], tp=tp, fn=fn, tn=tn, fp=fp,
               sensitivity_threshold=None if not sens else float(sens["threshold"]),
               sensitivity_recall=None if not sens else float(sens["recall"]),
               selection_recall=(((record.get("thresholds") or {}).get("primary") or {}).get("selected") or {})
               .get("recall"),
               oe_ratio=cal["oe_ratio"], calibration_intercept=cal["calibration_intercept"],
               calibration_slope=cal["calibration_slope"], record_path=str(record_path),
               record_sha256=sha256_file(record_path), arrays_path=str(arrays_path), arrays_sha256=arrays_sha)
    for k in ("recall", "specificity", "precision"):
        if point.get(k) is not None and abs(float(point[k]) - row[k]) > 1e-12:
            raise SystemExit(f"{rel}: {k} differs from its confusion counts")
    return row


def failed_row(task, task_id, code, tags, root, info, record_path=None):
    """The row of a failed formal fit, scored at the clipped maximum loss and Brier score."""
    row = _task_fields(task, tags, root, task_id)
    fi = fold_info(info, row["dataset"], row["rep"], row["fold"])
    row.update(node=task_id, task_id=task_id, status="failed", failure_code=code, divergent=False,
               test_records=fi["test_records"], test_positives=fi["test_positives"],
               train_positive_rate=fi["train_positive_rate"],
               constant_predictor_log_loss=ST.constant_predictor_loss(fi["test_records"], fi["test_positives"],
                                                                      fi["train_positive_rate"]),
               log_loss_scored=P.FAILED_FIT_LOG_LOSS, brier_scored=P.FAILED_FIT_BRIER,
               record_path="" if record_path is None else str(record_path),
               record_sha256="" if record_path is None else sha256_file(record_path))
    return row


def campaign_rows(folder, tags, root, infos):
    """Every formal row of one campaign folder: completed, failed and stopped-after-start nodes."""
    folder = Path(folder)
    manifest = folder / MANIFEST_NAME
    tag = json.loads(manifest.read_text(encoding="utf-8"))["run_tag"] if manifest.is_file() else folder.name
    if tag not in tags:
        raise SystemExit(f"{folder}: run tag {tag} is no evaluation campaign of this seed root")
    info = infos[tags[tag][0]]
    run = folder / "run" if (folder / "run").is_dir() else folder
    rows, seen = [], set()
    for p in sorted((run / "results" / "formal").glob("*.json")):
        row = completed_row(p, tags, root, info)
        if row["run_tag"] != tag:
            raise SystemExit(f"{p.name} is no formal fit of {tag}")
        rows.append(row)
        seen.add(row["task_id"])
    for p in sorted((run / "failures").glob("*.json")) if (run / "failures").is_dir() else []:
        failure = json.loads(p.read_text(encoding="utf-8"))
        task = failure.get("task") or {}
        if task.get("stage") != "formal":
            continue
        if failure["task_id"] in seen:
            raise SystemExit(f"{p.name}: a failure record beside a completed record")
        rows.append(failed_row(task, failure["task_id"], "error", tags, root, info, p))
        seen.add(failure["task_id"])
    task_status = run / "task_status"
    for p in sorted(task_status.glob("*.json")) if task_status.is_dir() else []:
        entry = json.loads(p.read_text(encoding="utf-8"))
        task = entry.get("task") or {}
        if task.get("stage") != "formal" or entry.get("task_id") in seen:
            continue
        if entry.get("state") in ("started", "failed_after_start"):
            rows.append(failed_row(task, entry["task_id"], "stopped_after_start", tags, root, info, p))
            seen.add(entry["task_id"])
    return rows


def extract(campaigns, seed_root, infos):
    """Every formal row of the given campaign folders; a task id in two campaigns is refused."""
    from fedsift import seeds as evaluation_seeds
    root = evaluation_seeds.root_tag(seed_root)
    tags = tag_map(root)
    rows = []
    for folder in campaigns:
        rows += campaign_rows(folder, tags, root, infos)
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("a task id appears in two campaigns")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--campaign", nargs="+", required=True)
    p.add_argument("--out-rows", required=True)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--data-dir", help="folder of the dataset files (default: $FEDSIFT_DATA_DIR, else the packaged files)")
    a = p.parse_args(argv)
    if a.data_dir:
        import os
        os.environ["FEDSIFT_DATA_DIR"] = str(Path(a.data_dir).resolve())
    from fedsift import fits as entries, seeds as evaluation_seeds
    evaluation_seeds.refuse_test_hooks()
    seed_root = EVALUATION_SEED_ROOT
    root = evaluation_seeds.root_tag(seed_root)
    tags = tag_map(root)
    datasets = sorted({tags[json.loads((Path(c) / MANIFEST_NAME).read_text(encoding="utf-8"))["run_tag"]][0]
                       for c in a.campaign})
    dataset_dir = Path(a.dataset_dir)
    if not (dataset_dir / "datasets.json").exists():
        write_dataset_files(datasets, seed_root, dataset_dir, entries.dataset_state)
    infos, manifest = load_dataset_files(dataset_dir, datasets)
    if manifest["seed_root"] != seed_root:
        raise SystemExit("the dataset files were built under another seed root")
    rows = extract(a.campaign, seed_root, infos)
    n = write_rows(rows, a.out_rows)
    print(json.dumps({"rows": n, "out": a.out_rows, "sha256": sha256_file(a.out_rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
