"""Attack analysis: membership inference, attribute reconstruction and malicious clients (Sections 5.3, 6.3, 6.4).

  --reads DIR                the output folder of scripts/run_attack_reads.py
  --targets DIR [DIR ...]    the clean campaigns that hold the target models (b0, controls, reference)
  --attacks DIR [DIR ...]    the attack and attack_reference campaigns
  [--design PATH] --out DIR
  [--reduction S] [--b0-cap N]   the block-count reduction the campaigns were planned with (protocol.item_blocks)

One run covers the four datasets and the three privacy budgets together; every dataset and budget must be present.

Membership inference (descriptive): per dataset, budget, attacked arm and attack variant, the AUROC and the
true-positive rates at false-positive rates of at most 1% and 5% (also at 0.1% where at least 1,000 distinct non-members
resolve it, and at the lowest resolvable rate), computed on the attack-evaluation halves with the scores pooled over the
arm's target models, with the pooled and distinct non-member counts. The 95% intervals come from 2,000 record-group
bootstrap resamples drawn with seed seeds.bootstrap_seed(seed root, dataset, 'attack'), the same resamples for every
arm, budget and read. Every pairwise arm contrast at each budget gets its interval; non-private FedAvg, which has no
budget, joins the set of every budget.

Attribute reconstruction (Pima and Debrecen, descriptive): the normalized mean absolute error, the mean feature
correlation, the categorical accuracy, the public-mean comparator and the matching-failure rate, each pooled over the
arm's targets with the same bootstrap, beside the mean over targets of the per-target metrics.

Malicious clients: per dataset, attack, budget, client position and arm, the block mean of the loss increase
(attack_evaluation.loss_increase, averaged over the block's repetitions and folds). FedSift is compared with DP-FedAvg
by a paired t-test on block means with Holm correction over the 15 (position, budget) comparisons of a dataset and
attack; a difference counts when the corrected test is significant and its size is at least the minimum lead Delta_m/2
(Delta_m from the evaluation design file). The comparison with the full-step control is computed the same way as a
supplementary result. Each comparison also gets a summary sentence that counts the cells in which FedSift's loss
increase is smaller or larger.

Output (written once): attack_units.csv (one row per malicious-client unit), attack_blocks.csv (block means) and
ATTACK_ANALYSIS.json (every table above, the SHA-256 of each input and the bootstrap seeds).
Run: python scripts/analyze_attacks.py ...
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src"), str(PKG / "scripts")]

import numpy as np  # noqa: E402

from fedsift import attacks as A  # noqa: E402
from fedsift import attack_evaluation as SA  # noqa: E402
from fedsift import protocol as P  # noqa: E402
from fedsift import runner as RU  # noqa: E402
from fedsift.constants import EVALUATION_SEED_ROOT  # noqa: E402
import run_attack_reads as READS  # noqa: E402

ANALYSIS_SCHEMA = "fedsift-attack-analysis"
ANALYSIS_NAME = "ATTACK_ANALYSIS.json"
DELTA_M_TOLERANCE = 1e-12


def _eps(value):
    return None if value is None else float(value)


def _label(eps):
    return "none" if eps is None else f"{eps:g}"


# ---------------------------------------------------------------------------
# Malicious clients
# ---------------------------------------------------------------------------

def unit_rows(target_dirs, attack_dirs, root, groups_of):
    """The loss increase of every attack_fit node over its clean target model."""
    targets, attacks = READS.attack_targets(target_dirs, attack_dirs, root)
    rows, clean_cache = [], {}
    for campaign, node in sorted(attacks, key=lambda a: (repr(SA.target_key(a[1]["task"])), a[1]["node"])):
        key = SA.target_key(node["task"])
        if key not in clean_cache:
            clean_cache.clear()
            clean_cache[key] = READS.load_fit(*targets[key])
        attacked = READS.load_fit(campaign, node)
        rows.append(SA.loss_increase(attacked, clean_cache[key], groups_of(node["task"]["dataset"])))
    return rows


def expected_unit_keys(datasets):
    """Every (dataset, arm, budget, attack, position) unit that the protocol defines for the attack items."""
    out = set()
    for d in datasets:
        for item in ("attack", "attack_reference"):
            for eps in P.item_budgets(item):
                for arm in P.item_arms(item, d, eps):
                    for attack in P.MALICIOUS_ATTACKS:
                        for position in P.MALICIOUS_POSITIONS:
                            out.add((d, arm, _eps(eps), attack, position))
    return out


def malicious_tables(rows, design, delta_m, datasets):
    """Block means of the loss increases, the Holm-corrected comparisons of FedSift with DP-FedAvg and with the
    full-step control, and their summary sentences. A set of units that differs from the protocol's is refused."""
    increases = SA.block_increases(rows, design)
    want = expected_unit_keys(datasets)
    have = {k for k in increases if k[0] in datasets}
    if have != want:
        raise A.AttackError(f"attack units: {len(want - have)} (dataset, arm, budget, unit) sets missing, "
                            f"{len(have - want)} outside the protocol")
    blocks = []
    for (d, arm, eps, attack, position), by_block in sorted(increases.items(), key=lambda kv: repr(kv[0])):
        values = np.asarray(list(by_block.values()))
        blocks.append(dict(dataset=d, arm=arm, epsilon=eps, attack=attack, position=position, blocks=len(values),
                           mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)) if len(values) > 1 else None))
    attribution, control = [], []
    for attack in P.MALICIOUS_ATTACKS:
        for d in datasets:
            attribution.append(SA.attribution(increases, d, attack, delta_m[d], P.ATTACK_CONTRAST[1]))
            control.append(SA.attribution(increases, d, attack, delta_m[d], P.ATTACK_SUPPLEMENT_CONTRAST[1]))
    return increases, dict(block_means=blocks, attribution=attribution, control_supplement=control,
                           setting_summary=SA.setting_summary_cells(increases, P.ATTACK_CONTRAST[1], datasets),
                           setting_summary_control_supplement=SA.setting_summary_cells(
                               increases, P.ATTACK_SUPPLEMENT_CONTRAST[1], datasets))


# ---------------------------------------------------------------------------
# Membership inference and reconstruction
# ---------------------------------------------------------------------------

def _reads_of(reads, dataset, kind):
    folder = Path(reads) / dataset / kind
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def membership_stats(reads, dataset, bootstrap):
    """The pooled ROC of each (arm, budget, variant) over the attack-evaluation halves of the dataset's membership
    reads, and the counts behind each. Every sample and score file is checked against its SHA-256 before use."""
    pools, samples = {}, {}
    for path in _reads_of(reads, dataset, "membership"):
        record = READS.read_json(path)
        if record["sample"] not in samples:
            sample_path = Path(reads) / record["sample"]
            sample = READS.read_json(sample_path)["sample"]
            if A.digest(sample) != record["sample_sha256"]:
                raise A.AttackError(f"{sample_path}: the sample differs from the one its reads used")
            samples = {record["sample"]: sample}
        sample = samples[record["sample"]]
        if RU.file_sha256(path.with_suffix(".npz")) != record["scores_sha256"]:
            raise A.AttackError(f"{path.with_suffix('.npz')}: SHA-256 differs from its read record")
        with np.load(path.with_suffix(".npz")) as z:
            scores = {v: z[v] for v in A.MEMBERSHIP_VARIANTS}
        evaluation = np.asarray([row["split"] == "evaluation" for row in sample])
        members = np.asarray([row["member"] for row in sample])[evaluation]
        groups = bootstrap.group_index([row["group"] for row in sample])[evaluation]
        rows = np.asarray([row["row"] for row in sample])[evaluation]
        t = record["target"]
        for v in A.MEMBERSHIP_VARIANTS:
            part = pools.setdefault((t["arm"], _eps(t["epsilon"]), v), dict(m=[], s=[], g=[], r=[], targets=0))
            part["m"].append(members)
            part["s"].append(np.asarray(scores[v])[evaluation])
            part["g"].append(groups)
            part["r"].append(rows)
            part["targets"] += 1
    stats, counts = {}, {}
    for key, part in pools.items():
        stats[key] = SA.PooledROC(np.concatenate(part["m"]), np.concatenate(part["s"]), np.concatenate(part["g"]),
                                  np.concatenate(part["r"]))
        counts[key] = dict(targets=part["targets"], pooled_members=stats[key].pooled_members,
                           pooled_nonmembers=stats[key].pooled_nonmembers,
                           distinct_nonmembers=stats[key].distinct_nonmembers)
        point = stats[key].metrics()
        members, scores = np.concatenate(part["m"]), np.concatenate(part["s"])
        harness = A.roc_auc_score(members, scores)
        if point["auroc"] != harness and not (math.isnan(point["auroc"]) and math.isnan(harness)):
            raise A.AttackError("pooled AUROC differs from attacks.roc_auc_score")   # the pooled ROC is the harness's
    return stats, counts


def reconstruction_stats(reads, dataset, bootstrap):
    """Pooled reconstruction metrics per (arm, budget), and the mean over targets of each target's own metrics."""
    by_key = {}
    for path in _reads_of(reads, dataset, "reconstruction"):
        record = READS.read_json(path)
        t = record["target"]
        by_key.setdefault((t["arm"], _eps(t["epsilon"])), []).append(record)
    stats = {k: SA.PooledReconstruction(v, bootstrap) for k, v in by_key.items()}
    per_target = {}
    for k, records in by_key.items():
        cols = {}
        for name in ("normalized_mae", "mean_feature_correlation", "categorical_accuracy",
                     "optimization_failure_rate"):
            values = [r["metrics"][name] for r in records if r["metrics"][name] is not None]
            cols[name] = float(np.mean(values)) if values else None
        cols["public_mean_normalized_mae"] = float(np.mean([r["public_mean"]["normalized_mae"] for r in records]))
        per_target[k] = dict(targets=len(records), mean_over_targets=cols)
    return stats, per_target


def bootstrap_all(bootstrap, stats, batch):
    """Bootstrap replicates of every statistic from the same draws, computed in batches of `batch` statistics; each
    batch repeats the same seeded draws, so every statistic sees identical resamples."""
    names = list(stats)
    out = {}
    for start in range(0, len(names), batch):
        chunk = {n: stats[n] for n in names[start:start + batch]}
        out.update(SA.bootstrap_replicates(bootstrap, chunk))
    return out


def _intervals(replicates, columns):
    return {c: SA.percentile_interval([r[c] for r in replicates]) for c in columns}


def _difference(rep_a, rep_b, column):
    out = []
    for a, b in zip(rep_a, rep_b):
        x, y = a[column], b[column]
        out.append(math.nan if x is None or y is None else x - y)
    return out


def membership_tables(reads, dataset, bootstrap, batch):
    """The membership rows of one dataset with their intervals, and every pairwise arm contrast at each budget."""
    stats, counts = membership_stats(reads, dataset, bootstrap)
    replicates = bootstrap_all(bootstrap, stats, batch)
    rows = []
    for key in sorted(stats, key=repr):
        arm, eps, variant = key
        rows.append(dict(dataset=dataset, arm=arm, epsilon=eps, variant=variant, **counts[key],
                         point=stats[key].metrics(), intervals=_intervals(replicates[key], SA.MEMBERSHIP_METRICS)))
    contrasts = []
    for eps in P.BUDGETS:
        arms = [(P.FEDAVG, None)] + [(a, eps) for a in P.item_arms("attack", dataset, eps)]
        for variant in A.MEMBERSHIP_VARIANTS:
            for (a, ea), (b, eb) in itertools.combinations(arms, 2):
                ka, kb = (a, ea, variant), (b, eb, variant)
                if ka not in stats or kb not in stats:
                    raise A.AttackError(f"{dataset}: membership reads of {ka} or {kb} are missing")
                pa, pb = stats[ka].metrics(), stats[kb].metrics()
                entry = dict(dataset=dataset, epsilon=eps, variant=variant, arm_a=a, epsilon_a=ea, arm_b=b,
                             epsilon_b=eb, label=f"{a} - {b}")
                for column in ("auroc", "tpr_at_fpr_001", "tpr_at_fpr_005"):
                    entry[column] = dict(difference=pa[column] - pb[column],
                                         **SA.percentile_interval(_difference(replicates[ka], replicates[kb], column)))
                contrasts.append(entry)
    return rows, contrasts


def reconstruction_tables(reads, dataset, bootstrap, batch):
    """The reconstruction rows of one dataset with their intervals."""
    stats, per_target = reconstruction_stats(reads, dataset, bootstrap)
    replicates = bootstrap_all(bootstrap, stats, batch)
    return [dict(dataset=dataset, arm=k[0], epsilon=k[1], **per_target[k], records=stats[k].n,
                 point=stats[k].metrics(), intervals=_intervals(replicates[k], SA.PooledReconstruction.COLUMNS))
            for k in sorted(stats, key=repr)]


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def _csv_bytes(rows, columns):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if v is None else repr(v) if isinstance(v, float) else v) for k, v in row.items()})
    return buffer.getvalue().encode("utf-8")


def run_analysis(reads, target_dirs, attack_dirs, out, *, seed_root, root, delta_m, design, groups_of, bootstrap_seeds,
                 datasets=P.DATASETS, resamples=P.BOOTSTRAP_RESAMPLES, batch=8):
    """Compute every output described in the module docstring and write it once to `out`. design: {dataset:
    attack_evaluation.unit_design(...)}; delta_m: {dataset: Delta_m}; bootstrap_seeds: {dataset: seed}."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; the analysis is written once")
    index_path = Path(reads) / READS.INDEX_NAME
    index = READS.read_json(index_path)
    if index.get("schema") != READS.INDEX_SCHEMA or index.get("seed_root") != seed_root or index.get("root") != root:
        raise A.AttackError("the reads were made under another seed root")
    rows = unit_rows(target_dirs, attack_dirs, root, groups_of)
    datasets = tuple(datasets)
    _, malicious = malicious_tables(rows, design, delta_m, datasets)
    membership, contrasts, reconstruction, seeds = [], [], [], {}
    for d in datasets:
        strata = READS.read_json(Path(reads) / d / "bootstrap_groups.json")
        if RU.file_sha256(Path(reads) / d / "bootstrap_groups.json") != index["groups"][d]["file_sha256"]:
            raise A.AttackError(f"{d}: bootstrap_groups.json differs from the reads index")
        bootstrap = SA.GroupBootstrap(strata, bootstrap_seeds[d], resamples)
        seeds[d] = dict(seed=int(bootstrap_seeds[d]), resamples=resamples, groups=len(strata),
                        strata=bootstrap.strata)
        m_rows, m_contrasts = membership_tables(reads, d, bootstrap, batch)
        membership += m_rows
        contrasts += m_contrasts
        if d in P.RECONSTRUCTION_DATASETS:
            reconstruction += reconstruction_tables(reads, d, bootstrap, batch)
    unit_columns = ["dataset", "arm", "epsilon", "rep", "fold", "block", "attack", "position", "mean", "group_count",
                    "records", "attacked_status", "clean_status", "scored", "task_id", "attacked_task_id"]
    flat_units = [dict(r["target"], attack=r["attack"], position=r["position"], mean=r["mean"],
                       group_count=r["group_count"], records=r["records"], attacked_status=r["attacked_status"],
                       clean_status=r["clean_status"], scored=r["scored"], attacked_task_id=r["attacked_task_id"])
                  for r in rows]
    files = {}
    out.mkdir(parents=True)
    files["attack_units.csv"] = READS._write_once(out / "attack_units.csv", _csv_bytes(flat_units, unit_columns))
    files["attack_blocks.csv"] = READS._write_once(
        out / "attack_blocks.csv", _csv_bytes(malicious["block_means"], ["dataset", "arm", "epsilon", "attack",
                                                                         "position", "blocks", "mean", "sd"]))
    result = dict(schema=ANALYSIS_SCHEMA, seed_root=seed_root, root=root, datasets=list(datasets),
                  budgets=list(P.BUDGETS), reads_index_sha256=RU.file_sha256(index_path),
                  delta_m={d: float(delta_m[d]) for d in datasets}, bootstrap=seeds,
                  units=dict(count=len(rows), failed_attacked=sum(r["attacked_status"] == "failed" for r in rows),
                             failed_clean=sum(r["clean_status"] == "failed" for r in rows)),
                  membership=dict(rows=membership, pairwise_contrasts=contrasts,
                                  label="descriptive; scores pooled over each arm's target models"),
                  reconstruction=dict(rows=reconstruction, label="descriptive; Pima and Debrecen"),
                  malicious={k: v for k, v in malicious.items() if k != "block_means"}, files=files)
    sha = READS._write_once(out / ANALYSIS_NAME, READS._json_bytes(result))
    return result, sha


def delta_m_from_design(design_file, datasets):
    """Delta_m per dataset from the evaluation design file; the Clinical and Survey values must equal the fixed values
    of protocol.DELTA_M_KEPT."""
    out = {}
    for d in datasets:
        value = float(design_file["datasets"][d]["delta_m"]["value"])
        if d in P.DELTA_M_KEPT and abs(value - P.DELTA_M_KEPT[d]) > DELTA_M_TOLERANCE:
            raise A.AttackError(f"{d}: design-file Delta_m {value!r} differs from the fixed {P.DELTA_M_KEPT[d]!r}")
        out[d] = value
    return out


def protocol_design(dataset, design_file, reduction=None, b0_cap=None):
    """The malicious-client unit design of one dataset; the attack and attack_reference items must have the same block
    count."""
    blocks = {P.item_blocks(item, dataset, design_file, reduction, b0_cap) for item in ("attack", "attack_reference")}
    if len(blocks) != 1:
        raise A.AttackError(f"{dataset}: the attack items have different block counts {sorted(blocks)}")
    return SA.unit_design(dataset, blocks.pop())


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reads", required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--attacks", nargs="+", required=True)
    parser.add_argument("--design", help="the evaluation design file (default: the packaged resources/design.json)")
    parser.add_argument("--reduction", type=float, choices=P.REDUCTION_FACTORS)
    parser.add_argument("--b0-cap", type=int, choices=P.DESIGN_BLOCK_GRID)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    from fedsift import fits as E
    from fedsift import seeds as SS
    SS.refuse_test_hooks()
    seed_root = EVALUATION_SEED_ROOT
    design_file = SS.design_checked(args.design)
    cache = {}

    def groups_of(dataset):
        if dataset not in cache:
            records = E.dataset_state(dataset, seed_root)["records"]
            cache[dataset] = {int(r): str(g) for r, g in zip(records.row_ids, records.groups)}
        return cache[dataset]

    result, sha = run_analysis(
        args.reads, args.targets, args.attacks, args.out, seed_root=seed_root, root=SS.root_tag(seed_root),
        delta_m=delta_m_from_design(design_file, P.DATASETS),
        design={d: protocol_design(d, design_file, args.reduction, args.b0_cap) for d in P.DATASETS},
        groups_of=groups_of, bootstrap_seeds={d: SS.bootstrap_seed(seed_root, d, "attack") for d in P.DATASETS})
    print(json.dumps(dict(out=args.out, analysis_sha256=sha, units=result["units"],
                          setting_summary=result["malicious"]["setting_summary"]["sentence"]), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
