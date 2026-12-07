"""Membership-inference and attribute-reconstruction reads on the attack target models (paper Section 5.3).

  --targets DIR [DIR ...]   the clean campaigns that hold the target models (b0, controls, reference)
  --attacks DIR [DIR ...]   the attack and attack_reference campaigns (their attack_fit nodes name the targets)
  --out DIR

The targets are exactly the clean formal fits whose seed view an attack_fit node repeats (attack_evaluation.target_key):
the models of FedSift and DP-FedAvg at epsilon 4, 8 and 12 in the main comparison, of the full-step control (controls)
and of FedAvg (reference), in every attacked block. For each completed target the script builds the split's attack data
(attack_evaluation.attack_data on fits.load_split, record groups from fits.dataset_state(dataset, seed_root)) and runs
both membership attacks with the study seeds.attack_study(seed_root), which gives every arm and block of a split the
same membership sample; on Pima and Debrecen it also runs the attribute reconstruction. The reads train nothing and
spend no privacy budget; the read of each target's test fold is a non-private read, counted per target in the index.

Output (written once; the folder must not exist):
  <dataset>/samples/rep<r>_fold<f>.json       the membership sample of the split (row, group, label, member,
                                              split), shared by every arm and block; its SHA-256 is checked against
                                              every target's sample
  <dataset>/membership/<task_id>.json, .npz   per target: metrics, cutoff and fitted attack per variant; the
                                              scores of every sample record per variant (npz)
  <dataset>/reconstruction/<task_id>.json     per Pima/Debrecen target: harness metrics, public-mean comparator,
                                              per-record values
  <dataset>/bootstrap_groups.json             {group: stratum} of every group in the reads: Clinical/Survey
                                              'fold<f>|pos<0|1>' (the group's outer test fold and whether it holds a
                                              positive), Pima/Debrecen 'pos<0|1>'
  target_metrics.csv                          one row per target and variant (the inputs of the pooled table)
  READS_INDEX.json                            seed root, run root, study, every file's SHA-256, failed targets, and
                                              the test-fold records read per target
A failed target has no model to attack; it is listed with status failed and no read.
Run: python scripts/run_attack_reads.py ...
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src")]

import numpy as np  # noqa: E402

from fedsift import execution as CA  # noqa: E402
from fedsift import runner as RU  # noqa: E402
from fedsift import attack_evaluation as SA  # noqa: E402
from fedsift.constants import EVALUATION_SEED_ROOT  # noqa: E402
from fedsift import protocol as P  # noqa: E402
from fedsift.attacks import AttackError, MEMBERSHIP_VARIANTS  # noqa: E402

INDEX_SCHEMA = "fedsift-attack-reads"
INDEX_NAME = "READS_INDEX.json"
METRIC_COLUMNS = ("auroc", "maximum_advantage", "tpr_at_fpr_001", "tpr_at_fpr_005", "calibrated_tpr",
                  "calibrated_fpr", "calibrated_advantage", "balanced_accuracy")


# ---------------------------------------------------------------------------
# Campaign folders (shared with analyze_attacks.py)
# ---------------------------------------------------------------------------

def read_json(path):
    """A UTF-8 JSON file as a Python value."""
    return json.loads(Path(path).read_bytes().decode("utf-8"))


def campaign_nodes(campaign, kinds):
    """Every manifest node of the given kinds in one campaign folder, and the manifest."""
    campaign = Path(campaign)
    manifest = read_json(campaign / CA.MANIFEST_NAME)
    return [n for n in manifest["nodes"] if n["kind"] in kinds], manifest


def load_fit(campaign, node, with_arrays=True):
    """A fit view of one formal or attack_fit node: task, task_id, status, config, config_sha256, metadata, arrays.
    completed: the result record exists; failed: a failure record, or a start entry without a result (a node that
    started and stopped is a failed fit); a node that never started is refused (the attack design is incomplete)."""
    campaign, ident = Path(campaign), node["node"]
    run = campaign / "run"
    meta = run / "results" / node["task"]["stage"] / f"{ident}.json"
    view = dict(task=node["task"], task_id=ident, campaign=str(campaign))
    if meta.is_file():
        record, arrays_path, record_path = read_json(meta), meta.with_suffix(".npz"), meta
        metadata, config = record, record["config"]
        view.update(status="completed", config=config, config_sha256=RU.config_sha256(config), metadata=metadata,
                    record_path=str(record_path), record_sha256=RU.file_sha256(record_path))
        if with_arrays:
            with np.load(arrays_path) as z:
                view["arrays"] = {k: z[k] for k in z.files}
        return view
    if (run / "failures" / f"{ident}.json").is_file() or (run / "task_status" / f"{ident}.json").is_file():
        return dict(view, status="failed")
    raise AttackError(f"node {ident} of {campaign.name} never started; the attack design is incomplete")


def attack_targets(target_dirs, attack_dirs, root):
    """{target_key: (campaign, node)} of every clean target an attack_fit node names, and the attack nodes [(campaign,
    node)]. A target that no clean campaign holds, or that two hold, and any task outside the evaluation root are
    refused."""
    attacks, wanted = [], set()
    for directory in attack_dirs:
        nodes, _ = campaign_nodes(directory, ("attack_fit",))
        for node in nodes:
            SA.parse_attack(node["task"].get("attack"))
            key = SA.target_key(node["task"])
            if key[0] != root:
                raise AttackError(f"attack node {node['node']} has seed root {key[0]}, not {root}")
            attacks.append((Path(directory), node))
            wanted.add(key)
    found = {}
    for directory in target_dirs:
        nodes, _ = campaign_nodes(directory, ("formal",))
        for node in nodes:
            if "attack" in node["task"]:
                continue
            key = SA.target_key(node["task"])
            if key in wanted:
                if key in found:
                    raise AttackError(f"two clean fits share the seed view {key}")
                found[key] = (Path(directory), node)
    missing = wanted - set(found)
    if missing:
        raise AttackError(f"{len(missing)} attack targets have no clean formal node, e.g. {sorted(missing, key=repr)[0]}")
    return found, attacks


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------

def _json_bytes(value):
    """Sorted, indented JSON bytes with a final newline; non-finite numbers are refused."""
    return (json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n").encode("utf-8")


def _write_once(path, data):
    """Write bytes to a new file (an existing file is never replaced) and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)
    return RU.file_sha256(path)


def _npz(arrays):
    """The bytes of an uncompressed .npz archive of the arrays."""
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _group_strata(dataset, positive, test_fold):
    """The bootstrap stratum of every record group: whether it holds a positive, and on Clinical and Survey also its
    outer test fold."""
    out = {}
    for g in sorted(positive):
        pos = f"pos{int(positive[g])}"
        if dataset in P.LR_DATASETS:
            out[g] = pos
        else:
            out[g] = f"fold{test_fold[g]}|{pos}" if g in test_fold else f"fold-none|{pos}"
    return out


def run_reads(target_dirs, attack_dirs, out, *, seed_root, root, study, split_loader, groups_of):
    """Run every read and write the output folder (see the module docstring). split_loader(task, config) returns the
    SplitData of a formal task (fits.load_split); groups_of(dataset) maps row ids to record-group ids."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; the reads are written once")
    targets, _ = attack_targets(target_dirs, attack_dirs, root)
    index = dict(schema=INDEX_SCHEMA, seed_root=seed_root, root=root, study=study, targets=[], samples={}, groups={},
                 counts=dict(targets=len(targets), completed=0, failed=0, membership=0, reconstruction=0))
    table, positive, test_fold, sample_sha = [], {}, {}, {}
    order = sorted(targets.items(), key=lambda kv: (kv[0][1], repr(kv[0][6]), kv[0][7], kv[0][2], repr(kv[0][5]),
                                                     kv[0][8]))
    for key, (campaign, node) in order:
        view = load_fit(campaign, node)
        t = view["task"]
        entry = dict(task_id=view["task_id"], campaign=campaign.name, status=view["status"],
                     **{k: t.get(k) for k in SA.TARGET_KEY_FIELDS})
        index["targets"].append(entry)
        if view["status"] != "completed":
            index["counts"]["failed"] += 1
            continue
        index["counts"]["completed"] += 1
        dataset = t["dataset"]
        split = split_loader(SA.clean_task(t), view["config"])
        data = SA.attack_data(split, groups_of(dataset), dict(dataset=dataset, rep=t.get("rep"), fold=t["fold"]))
        groups_pos = positive.setdefault(dataset, {})
        for name in SA.CLIENT_ROLES + (SA.EVALUATION_ROLE,):
            role = data["roles"][name]
            for g, y in zip(role["group_ids"], role["labels"]):
                groups_pos[g] = groups_pos.get(g, 0) or int(y)
        for g in data["roles"][SA.EVALUATION_ROLE]["group_ids"]:
            if test_fold.setdefault(dataset, {}).setdefault(g, t["fold"]) != t["fold"] and dataset not in P.LR_DATASETS:
                raise AttackError(f"group {g} lies in two Clinical/Survey test folds")
        m = SA.membership_read(view, data, study)
        split_name = f"rep{t.get('rep') or 0}_fold{t['fold']}"
        sample_path = out / dataset / "samples" / f"{split_name}.json"
        if (dataset, split_name) not in sample_sha:
            sample_sha[(dataset, split_name)] = m["sample_sha256"]
            index["samples"][f"{dataset}/{split_name}"] = dict(
                sample_sha256=m["sample_sha256"],
                file_sha256=_write_once(sample_path, _json_bytes(dict(schema=SA.READ_SCHEMA, dataset=dataset,
                                                                      rep=t.get("rep"), fold=t["fold"], study=study,
                                                                      sample=m["sample"]))))
        elif sample_sha[(dataset, split_name)] != m["sample_sha256"]:
            raise AttackError(f"{view['task_id']}: the membership sample differs from its split's")
        scores = {v: m["variants"][v]["scores"] for v in MEMBERSHIP_VARIANTS}
        body = dict(schema=m["schema"], kind=m["kind"], target=m["target"], study=study, model=m["model"],
                    sample=f"{dataset}/samples/{split_name}.json", sample_sha256=m["sample_sha256"],
                    variants={v: {k: x for k, x in m["variants"][v].items() if k != "scores"} for v in scores},
                    test_records_read=m["test_records_read"])
        base = out / dataset / "membership" / view["task_id"]
        entry["membership"] = dict(scores_sha256=_write_once(base.with_suffix(".npz"), _npz(scores)))
        body["scores_sha256"] = entry["membership"]["scores_sha256"]
        entry["membership"]["record_sha256"] = _write_once(base.with_suffix(".json"), _json_bytes(body))
        entry["test_records_read"] = m["test_records_read"]
        index["counts"]["membership"] += 1
        for v in MEMBERSHIP_VARIANTS:
            table.append(dict(dataset=dataset, arm=t["arm"], epsilon="" if t["epsilon"] is None else t["epsilon"],
                              rep="" if t.get("rep") is None else t["rep"], fold=t["fold"], block=t["block"],
                              task_id=view["task_id"], variant=v,
                              **{c: m["variants"][v]["metrics"][c] for c in METRIC_COLUMNS}))
        if dataset in P.RECONSTRUCTION_DATASETS:
            r = SA.reconstruction_read(view, data, study)
            for g, y in zip(r["per_record"]["group_ids"], r["per_record"]["labels"]):
                groups_pos[g] = groups_pos.get(g, 0) or int(y)
            path = out / dataset / "reconstruction" / f"{view['task_id']}.json"
            entry["reconstruction"] = dict(record_sha256=_write_once(path, _json_bytes(r)))
            index["counts"]["reconstruction"] += 1
    for dataset in sorted(positive):
        strata = _group_strata(dataset, positive[dataset], test_fold.get(dataset, {}))
        index["groups"][dataset] = dict(groups=len(strata), file_sha256=_write_once(
            out / dataset / "bootstrap_groups.json", _json_bytes(strata)))
    buffer = io.StringIO()
    columns = ["dataset", "arm", "epsilon", "rep", "fold", "block", "task_id", "variant", *METRIC_COLUMNS]
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({k: repr(v) if isinstance(v, float) else v for k, v in row.items()})
    index["target_metrics_sha256"] = _write_once(out / "target_metrics.csv", buffer.getvalue().encode("utf-8"))
    index_sha = _write_once(out / INDEX_NAME, _json_bytes(index))
    return index, index_sha


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--attacks", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-dir", help="folder of the dataset files (default: $FEDSIFT_DATA_DIR, else the packaged files)")
    args = parser.parse_args(argv)
    if args.data_dir:
        import os
        os.environ["FEDSIFT_DATA_DIR"] = str(Path(args.data_dir).resolve())
    from fedsift import fits as E
    from fedsift import seeds as SS
    SS.refuse_test_hooks()
    seed_root = EVALUATION_SEED_ROOT
    root = SS.root_tag(seed_root)
    cache = {}

    def groups_of(dataset):
        if dataset not in cache:
            records = E.dataset_state(dataset, seed_root)["records"]
            cache[dataset] = {int(r): str(g) for r, g in zip(records.row_ids, records.groups)}
        return cache[dataset]

    index, sha = run_reads(args.targets, args.attacks, args.out, seed_root=seed_root, root=root,
                           study=SS.attack_study(seed_root), split_loader=E.load_split, groups_of=groups_of)
    print(json.dumps(dict(out=args.out, index_sha256=sha, **index["counts"]), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
