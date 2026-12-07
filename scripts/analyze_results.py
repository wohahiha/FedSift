"""Analysis of the four internal datasets at epsilon 4, 8 and 12 in one run (paper Sections 5.2 and 6).

The (dataset, epsilon) cells are analysed together and presented in protocol.PRESENTATION_ORDER. Every budget has equal
standing: the run refuses a rows file in which a dataset or an item is missing, or in which an item that runs at three
budgets lacks one of them, so no partial analysis is written. The 2025 external test is scripts/analyze_brfss2025.py
and the attack analysis is scripts/analyze_attacks.py; attacked-unit rows are counted here and otherwise left to it.

Inputs, all from hashed files: the evaluation design file (seeds.design_checked), the rows file of
scripts/extract_results.py and its dataset files (SHA-256 checked). The seed root is constants.EVALUATION_SEED_ROOT.

What it computes (statistics holds the tests; protocol holds the families, sizes and constants):
  - the block values of every metric for every arm of every cell, with failed fits scored at the clipped maximum loss,
    and the counts of failed and divergent fits;
  - every comparison family of protocol.comparison_families() except the external one. Per comparison: the four pass
    conditions of Section 5.2 (Holm-corrected one-sided paired t-test on log loss, a mean lead of at least the minimum
    lead Delta_m/2, no failed and no excess divergent FedSift fits, the AUROC and recall checks) and the near-ceiling
    flag. Per cell: the cell rule, and over the 24 Clinical and Survey comparisons the joint statement. The Brier
    families and their named disagreements;
  - the record-group bootstrap (2,000 resamples, seed seeds.bootstrap_seed(seed root, dataset, 'record_group'), the same
    draws for every arm, block, repetition and fold): the pointwise intervals of every compared metric and the max-|t|
    simultaneous interval over each dataset's 12 comparisons with its scope label;
  - superiority, non-inferiority and the reporting level per cell; whether FedSift's calibration slope is closer to 1;
    on Pima and Debrecen the lead condition at each budget's own Delta_m as a sensitivity row; the divergence counts
    pooled over the budgets beside the per-cell ones;
  - the ablations (two-sided loss family of 60, failure family of 21, a label per mechanism), the consent scenarios
    (one statement per (dataset, budget) cell from its 16 bounds), the mechanism controls (FedSift against the
    full-step control, minimum-public-loss selection and the full-step curvature control), the FedAvg reference and
    the descriptive row without initialization and curvature;
  - the threshold sensitivity grids and the exploratory items, each labelled;
  - the list behind the abstract and conclusions, as data.

Outputs (in a new folder, created exclusively): results.json (canonical JSON), contrasts.csv, failures.csv, blocks.csv.
Two runs on the same inputs write identical bytes.

Run: python scripts/analyze_results.py --rows ROWS.csv --dataset-dir DIR --out OUT_DIR [--design DESIGN]
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import argparse  # noqa: E402
import csv  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src")]

import numpy as np  # noqa: E402

from fedsift import protocol as P  # noqa: E402
from fedsift import statistics as ST  # noqa: E402
from fedsift.constants import EVALUATION_SEED_ROOT  # noqa: E402

RESULTS_SCHEMA = "fedsift-results"
F = P.CLAIMANT


def _load_extract():
    spec = importlib.util.spec_from_file_location("extract_results", PKG / "scripts" / "extract_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EX = _load_extract()


def ekey(eps):
    """The text key of a budget: 'none' for FedAvg, otherwise the epsilon in %g form."""
    return "none" if eps is None else f"{float(eps):g}"


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def budget_problems(rows, require_complete=True):
    """The reasons to refuse a rows file: a dataset of the protocol without rows, an item of a dataset without rows, an
    item present at fewer than all of its budgets, or a row at a budget its item does not run."""
    problems = []
    present = {}
    for r in rows:
        kind = r["campaign_kind"]
        if kind not in P.ITEMS:
            problems.append(f"unknown campaign kind {kind}")
            continue
        eps = r["epsilon"]
        if eps not in P.item_budgets(kind):
            problems.append(f"{r['dataset']}/{kind}: a row at epsilon {eps}, which the item does not run")
        present.setdefault((r["dataset"], kind), set()).add(eps)
    datasets = sorted({d for d, _ in present})
    if require_complete:
        problems += [f"no rows of dataset {d}" for d in P.DATASETS if d not in datasets]
    for d in (P.DATASETS if require_complete else datasets):
        for kind, spec in P.ITEMS.items():
            if d not in spec["datasets"]:
                continue
            have = present.get((d, kind), set())
            if not have and not require_complete:
                continue
            missing = [ekey(e) for e in spec["budgets"] if e not in have]
            if missing:
                problems.append(f"{d}/{kind}: rows lack epsilon {', '.join(missing)}")
    return sorted(set(problems))


def index_rows(rows):
    """{(dataset, kind, epsilon, scenario, arm): [rows]} of the clean (non-attacked) formal rows."""
    out = {}
    for r in rows:
        if r["attack"]:
            continue
        out.setdefault((r["dataset"], r["campaign_kind"], r["epsilon"], r["scenario"], r["arm"]), []).append(r)
    return out


def design_reading(index, design_file):
    """The block counts run per dataset and item, and the block-count reduction (reduction factor, B0 cap) that
    reproduces them through protocol.item_blocks. Counts that no reduction reproduces, or that differ between the
    budgets, scenarios or arms of one item, are refused."""
    blocks = {}
    for (d, kind, eps, scen, arm), rs in index.items():
        got = sorted({r["block"] for r in rs})
        if got != list(range(len(got))):
            raise SystemExit(f"{d}/{kind}/{ekey(eps)}/{scen}/{arm}: blocks are not 0..n-1")
        blocks.setdefault((d, kind), set()).add(len(got))
    out = {}
    for d in sorted({k[0] for k in blocks}):
        counts = {}
        for (dd, kind), ns in blocks.items():
            if dd != d:
                continue
            if len(ns) != 1:
                raise SystemExit(f"{d}/{kind}: unequal block counts {sorted(ns)} (N is equal across budgets)")
            counts[kind] = ns.pop()
        found = None
        for reduction in (None,) + P.REDUCTION_FACTORS:
            for cap in (None,) + P.DESIGN_BLOCK_GRID:
                try:
                    want = {k: P.item_blocks(k, d, design_file, reduction, cap) for k in counts}
                except ValueError:
                    continue
                if want == counts:
                    found = dict(reduction=reduction, b0_cap=cap)
                    break
            if found:
                break
        if found is None:
            raise SystemExit(f"{d}: no block-count reduction of the design file gives the block counts {counts}")
        out[d] = dict(found, blocks=counts, underpowered=found["b0_cap"] is not None)
    return out


# ---------------------------------------------------------------------------
# One arm in one cell
# ---------------------------------------------------------------------------

def fold_arrays(row, info, arrays_of):
    """The test-fold arrays of one row: its predictions, or for a failed fit the failed-fit predictions (probability
    1e-7 on the true class)."""
    if row["status"] == "failed":
        fi = EX.fold_info(info, ST._design_dataset(row["dataset"]), row["rep"], row["fold"])
        p = ST.failed_predictions(fi["labels"])
        return dict(row_ids=fi["row_ids"], labels=fi["labels"], probabilities=p, threshold=ST.FAILED_THRESHOLD,
                    sensitivity_threshold=ST.FAILED_THRESHOLD)
    a = arrays_of(row)
    return dict(a, threshold=row["threshold"],
                sensitivity_threshold=row["threshold"] if row["sensitivity_threshold"] is None
                else row["sensitivity_threshold"])


def arm_summary(rows, info, arrays_of, keep_units=False, record_vectors=False):
    """Block values of every metric of one arm in one cell, failure counts, per-fold losses, and optionally the pooled
    units (for the ranked bootstrap) and the record-level mean loss and Brier (for the linear bootstrap)."""
    dataset, arm = rows[0]["dataset"], rows[0]["arm"]
    ll = ST.block_losses(rows, "log_loss")
    br = ST.block_losses(rows, "brier")
    blocks = dict(log_loss=ll["values"], brier=br["values"])
    blocks.update(ST.block_count_metrics(rows))
    grouped = ST._group_units(rows, dataset, arm)
    unit_values, units, unit_blocks = {}, [], []
    thresholds = ST.decision_thresholds()
    n = len(info["row_ids"])
    rec = {}
    per_fold = {}
    for b, us in sorted(grouped.items()):
        if record_vectors:
            rec[b] = [np.zeros(n), np.zeros(n), 0]
        for (draw, rep), folds in sorted(us.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None
                                                                     else kv[0][1])):
            fa = [fold_arrays(folds[f], info, arrays_of) for f in P.OUTER_FOLDS]
            unit = ST.pooled_unit(fa)
            if not np.array_equal(unit["row_ids"], info["row_ids"]):
                raise SystemExit(f"{dataset}/{arm} block {b}: the pooled folds do not cover the dataset's records")
            sens = np.concatenate([np.asarray(a["probabilities"]) >= float(a["sensitivity_threshold"])
                                   for a in fa])[np.argsort(np.concatenate([a["row_ids"] for a in fa]),
                                                            kind="stable")]
            vals = ST.unit_metrics(unit, sens)
            vals["net_benefit"] = ST.net_benefit(unit["labels"], unit["probabilities"], thresholds)
            unit_values.setdefault(b, {})[(draw, rep)] = vals
            if keep_units:
                units.append(unit)
                unit_blocks.append(b)
            if record_vectors:
                # per record: its fold's loss and Brier, a failed fold scored exactly at the caps
                for f, a in zip(P.OUTER_FOLDS, fa):
                    pos = np.searchsorted(info["row_ids"], a["row_ids"])
                    if folds[f]["status"] == "failed":
                        rec[b][0][pos] += P.FAILED_FIT_LOG_LOSS
                        rec[b][1][pos] += P.FAILED_FIT_BRIER
                    else:
                        rec[b][0][pos] += ST.record_losses(a["labels"], a["probabilities"])
                        rec[b][1][pos] += ST.record_brier(a["labels"], a["probabilities"])
                rec[b][2] += 1
            for f in P.OUTER_FOLDS:
                per_fold.setdefault((b, rep, f), []).append(ST.scored(folds[f], "log_loss"))
    nb = {b: {k: v.pop("net_benefit") for k, v in us.items()} for b, us in unit_values.items()}
    averaged = ST.average_units(unit_values)
    blocks.update({m: v for m, v in averaged.items()})
    curve = []
    for i in range(len(thresholds)):
        per_block = []
        for b, us in sorted(nb.items()):
            by_draw = {}
            for (draw, rep), v in us.items():
                by_draw.setdefault(draw, []).append(v[i])
            per_block.append(ST._mean([ST._mean(v) for _, v in sorted(by_draw.items())]))
        curve.append(ST._mean(per_block))
    out = dict(dataset=dataset, arm=arm, blocks=blocks, fits=ll["fits"], failed=ll["failed"],
               divergent=ll["divergent"], per_fold={k: ST._mean(v) for k, v in per_fold.items()},
               decision_curve=dict(thresholds=thresholds, net_benefit=curve, label=P.LABEL_EXPLORATORY))
    if keep_units:
        out["units"] = units
        out["unit_blocks"] = unit_blocks
    if record_vectors:
        # per block: the record-level loss and Brier averaged over the block's draws and repetitions
        out["record_blocks"] = {b: (v[0] / v[2], v[1] / v[2]) for b, v in rec.items()}
    return out


def record_mean(summary, metric, blocks=None):
    """The record-level mean of log loss (metric 'log_loss') or Brier over the arm's blocks, or over the given subset:
    each record's value averaged over blocks, repetitions and draws."""
    j = 0 if metric == "log_loss" else 1
    keys = sorted(summary["record_blocks"]) if blocks is None else sorted(blocks)
    return sum(summary["record_blocks"][b][j] for b in keys) / len(keys)


def arm_table(summary):
    """Block means and SDs of every metric of one arm (the descriptive rows)."""
    out = {}
    for m, values in sorted(summary["blocks"].items()):
        vs = [v for _, v in sorted(values.items())]
        if any(v is None for v in vs):
            out[m] = None
            continue
        mean = ST._mean(vs)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in vs) / (len(vs) - 1)) if len(vs) > 1 else None
        out[m] = dict(mean=mean, sd=sd, blocks=len(vs))
    return dict(metrics=out, fits=summary["fits"], failed=summary["failed"], divergent=summary["divergent"])


def metric_contrasts(a, b, subset=None):
    """a - b (FedSift minus the other arm) on every metric, paired by block; the one-sided test is 'less' for
    lower-is-better metrics and 'greater' otherwise. subset: restrict a to b's blocks (a control run on fewer blocks
    than the main comparison)."""
    out = {}
    for m in sorted(set(a["blocks"]) & set(b["blocks"])):
        av, bv = a["blocks"][m], b["blocks"][m]
        if subset:
            av = {k: v for k, v in av.items() if k in bv}
        if any(v is None for v in list(av.values()) + list(bv.values())):
            out[m] = None
            continue
        diffs = ST.paired(av, bv)
        out[m] = ST.paired_t_one_sided(diffs, "less" if m in ST.LOWER_IS_BETTER else "greater")
    return out


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------

def _strata(dataset, info):
    """Bootstrap strata of the records: whether the record group holds a positive, and on Clinical and Survey also the
    outer test fold."""
    if dataset in P.MLP_DATASETS:
        return info["test_fold"][0].astype(np.int64) * 2 + info["group_positive"].astype(np.int64)
    return info["group_positive"].astype(np.int64)


def _design_entry(design_file, dataset):
    """The design-file entry of a dataset and its minimum lead Delta_m/2, checked against the fixed Clinical and Survey
    values."""
    entry = design_file["datasets"][dataset]
    half = float(entry["half_delta_m"])
    if dataset in P.HALF_DELTA_M_KEPT and abs(half - P.HALF_DELTA_M_KEPT[dataset]) > 1e-15:
        raise SystemExit(f"the design file's Delta_m/2 on {dataset} differs from the fixed value")
    return entry, half


def _checks_in_force(design_file, dataset, eps, comparator):
    """The AUROC and recall checks in force for one comparison: both on Clinical and Survey, and on Pima and Debrecen
    the checks that the design file retains."""
    if dataset in P.SECONDARY_FROM_DESIGN:
        kept = (design_file["datasets"][dataset].get("margins_retained") or {}).get(ekey(eps))
        if kept is None or comparator not in kept:
            raise SystemExit(f"no AUROC/recall checks in the design file for {dataset} eps {ekey(eps)} {comparator}")
        return {"auroc": bool(kept[comparator]["auroc"]), "recall": bool(kept[comparator]["recall"])}
    return {"auroc": True, "recall": True}


def _nc(design_file, dataset, eps, comparator):
    """Whether the comparison method is near the ceiling in this cell, as the design file classes it; such a method is
    judged by non-inferiority."""
    classes = (design_file["datasets"][dataset].get("nc_classes") or {}).get(ekey(eps))
    if classes is None:
        raise SystemExit(f"the design file holds no near-ceiling classes for {dataset} epsilon {ekey(eps)}")
    return comparator in classes


def analyze(rows, design_file, infos, arrays_of, seeds, require_complete=True):
    """The whole internal analysis as a JSON-ready dictionary, plus the table rows (contrasts, failures, blocks)."""
    problems = budget_problems(rows, require_complete)
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    index = index_rows(rows)
    design = design_reading(index, design_file)
    datasets = [d for d in P.DATASETS if d in design]
    results = dict(schema=RESULTS_SCHEMA, protocol_schema=P.PROTOCOL_SCHEMA, design_schema=design_file.get("schema"),
                   evidence_label=ST.EVIDENCE_LABEL, presentation_order=[ekey(e) for e in P.PRESENTATION_ORDER],
                   design=design, datasets={}, families={}, labels=dict(
                       exploratory=P.LABEL_EXPLORATORY,
                       supplementary=P.LABEL_SUPPLEMENTARY, descriptive_not_run=P.LABEL_DESCRIPTIVE_NOT_RUN))
    tables = dict(contrasts=[], failures=[], blocks=[])
    summaries, contrast_inputs, boot = {}, {}, {}
    claimant_failed = {}
    for d in datasets:
        info = infos[d]
        entry, half = _design_entry(design_file, d)
        claimant_failed[d] = sum(r["status"] == "failed" for r in rows
                                 if r["dataset"] == d and r["campaign_kind"] == "b0" and r["arm"] == F
                                 and not r["attack"])
        dres = dict(half_delta_m=half, partition_wording=(P.PARTITION_WORDING if d in P.PARTITION_WORDING_DATASETS
                                                          else None),
                    selection_error=entry.get("selection_error"), power_labels=entry.get("power_labels"),
                    no_failed_fits=dict(claimant_failed_fits=claimant_failed[d], holds=claimant_failed[d] == 0,
                               scope=P.DIVERGENCE_SCOPE), cells={}, arms={}, attacked_rows=sum(
                        1 for r in rows if r["dataset"] == d and r["attack"]))
        ref_rows = index.get((d, "reference", None, "B0", P.FEDAVG))
        ref = arm_summary(ref_rows, info, arrays_of, keep_units=True, record_vectors=True)
        dres["arms"]["reference"] = {P.FEDAVG: arm_table(ref)}
        columns, column_names = [], []
        ranked_units = {}
        for eps in P.BUDGETS:
            cell_arms = {}
            for kind in ("b0", "controls", "curvfull", "ablations"):
                for arm in P.item_arms(kind, d, eps) if d in P.ITEMS[kind]["datasets"] else ():
                    rs = index.get((d, kind, eps, "B0", arm))
                    if rs is None:
                        raise SystemExit(f"{d}/{kind}/{ekey(eps)}/{arm}: no rows")
                    main = kind in ("b0", "controls", "curvfull")
                    cell_arms[arm] = arm_summary(rs, info, arrays_of, keep_units=main, record_vectors=main)
                    for r in rs:
                        if r["status"] == "failed" or r["divergent"]:
                            tables["failures"].append(_failure_row(r))
                    _block_rows(tables, d, kind, eps, "B0", cell_arms[arm])
            cell_arms[P.FEDAVG] = ref
            summaries[(d, eps)] = cell_arms
            cell = dict(arms={a: arm_table(s) for a, s in sorted(cell_arms.items())})
            # contrasts: family members and mechanism controls, every metric
            others = list(P.NATIVE_ARMS) + [c for _, c in P.MECHANISM_CONTRASTS if c in cell_arms] + [P.FEDAVG]
            cell["contrasts"] = {}
            fa = cell_arms[F]
            units_here = {}
            for c in others:
                blocks_c = set(cell_arms[c]["blocks"]["log_loss"])
                reduced = blocks_c != set(fa["blocks"]["log_loss"])   # a control on fewer blocks: FedSift on those
                mc = metric_contrasts(fa, cell_arms[c], subset=reduced)
                cell["contrasts"][c] = dict(metrics=mc, blocks=len(blocks_c), role=(
                    "family" if c in P.NATIVE_ARMS else "reference" if c == P.FEDAVG else "mechanism_control"))
                for metric in ("log_loss", "brier"):
                    columns.append(record_mean(fa, metric, blocks_c) - record_mean(cell_arms[c], metric))
                    column_names.append((ekey(eps), c, metric))
                units_here[(F, len(blocks_c))] = [u for u, b in zip(fa["units"], fa["unit_blocks"]) if b in blocks_c]
                if c != P.FEDAVG:
                    units_here[(c, len(blocks_c))] = cell_arms[c]["units"]
            for c in P.NATIVE_ARMS:
                contrast_inputs[(d, float(eps), F, c)] = _contrast_input(cell_arms, d, eps, c, design_file, claimant_failed[d])
            ranked_units[ekey(eps)] = units_here
            dres["cells"][ekey(eps)] = cell
        ranked_units["reference"] = {(P.FEDAVG, len(ref["blocks"]["log_loss"])): ref["units"]}
        for e in P.BUDGETS:
            for s in summaries[(d, e)].values():
                if s is not ref:
                    s.pop("units", None)
        # record-group bootstrap: the same draws for every column
        strata = _strata(d, info)
        rb = ST.record_group_bootstrap(np.column_stack(columns), info["group"], strata, seeds[d])
        boot[d] = {name: dict(effect=float(rb["effect"][j]), low=float(rb["low"][j]), high=float(rb["high"][j]),
                              sd=float(rb["sd"][j]), draws=rb["draws"][:, j]) for j, name in enumerate(column_names)}
        ranked = {}
        for key, units in ranked_units.items():
            ranked[key] = ST.ranked_bootstrap(units, info["group"], strata, seeds[d])
        for eps in P.BUDGETS:
            cell = dres["cells"][ekey(eps)]
            for c, entry_c in cell["contrasts"].items():
                rg = {}
                for metric in ("log_loss", "brier"):
                    b = boot[d][(ekey(eps), c, metric)]
                    rg[metric] = dict(effect=b["effect"], low=b["low"], high=b["high"], sd=b["sd"])
                n_c = entry_c["blocks"]
                cdraws = (ranked["reference"][(P.FEDAVG, n_c)] if c == P.FEDAVG else ranked[ekey(eps)][(c, n_c)])
                fdraws = ranked[ekey(eps)][(F, n_c)]
                for metric in ("auroc", "average_precision", "recall", "specificity"):
                    diff = fdraws[metric] - cdraws[metric]
                    lo, hi = np.quantile(diff, [P.ALPHA / 2, 1 - P.ALPHA / 2])
                    rg[metric] = dict(low=float(lo), high=float(hi))
                entry_c["record_group"] = dict(rg, seed=int(seeds[d]), resamples=P.BOOTSTRAP_RESAMPLES,
                                               groups=int(rb["groups"]), stratified_by=(
                                                   "outer fold x positive-containing group"
                                                   if d in P.MLP_DATASETS else "positive-containing group"))
        # simultaneous max-|t| interval over the dataset's 12 comparisons
        members = P.simultaneous_interval_sets()[d]
        sim = ST.max_t_simultaneous({c: boot[d][(ekey(c[1]), c[3], "log_loss")] for c in members}, members)
        dres["simultaneous"] = dict(critical=sim["critical"], members=[P.contrast_id(c) for c in members],
                                    intervals={P.contrast_id(c): list(v) for c, v in sim["intervals"].items()})
        for c in members:
            contrast_inputs[c]["simultaneous"] = sim["intervals"][c]
            contrast_inputs[c]["scope_label"] = ST.SCOPE_LABEL if sim["below_zero"][c] else None
        dres["exploratory"] = _exploratory(d, summaries, half)
        dres["descriptive_base_row"] = ({ekey(e): arm_table(summaries[(d, e)][P.BASE_ABLATION_ARM]) for e in P.BUDGETS}
                                        if P.INCLUDE_BASE_ABLATION_ARM and d in P.BASE_ABLATION_DATASETS else None)
        results["datasets"][d] = dres
    # comparison families
    fam_results = {}
    for fam in P.comparison_families():
        if any(c[0] not in datasets for c in fam["members"]):
            continue
        rows_in = {c: contrast_inputs[c] for c in fam["members"]}
        halves = {d: _design_entry(design_file, d)[1] for d in datasets}
        fam_results[fam["name"]] = ST.pass_conditions(rows_in, halves, fam)
    results["families"] = {k: _family_json(v) for k, v in fam_results.items()}
    _cell_verdicts(results, fam_results, contrast_inputs, datasets, design_file)
    # ablations, consent scenarios and the summary over datasets
    results["ablations"] = _ablation_results(index, summaries, design_file, datasets, infos, arrays_of)
    results["consent_scenarios"] = _consent_scenarios(index, summaries, design_file, datasets, infos, arrays_of, results)
    results["datasets_led"] = _datasets_led(fam_results, datasets)
    results["abstract"] = _abstract(results, datasets)
    results["descriptive_uniformsift"] = dict(run=P.DESCRIPTIVE_UNIFORMSIFT_RUN, label=P.LABEL_DESCRIPTIVE_NOT_RUN)
    tables["contrasts"] = _contrast_table(results, datasets)
    return results, tables


def _contrast_input(cell_arms, d, eps, c, design_file, claimant_failed):
    """The inputs of one family comparison: block differences of log loss and Brier, the near-ceiling flag, failure and
    divergence counts, AUROC and recall differences, the checks in force and the calibration-slope gaps."""
    a, b = cell_arms[F], cell_arms[c]
    mc = metric_contrasts(a, b)
    return dict(log_loss=ST.paired(a["blocks"]["log_loss"], b["blocks"]["log_loss"]),
                brier=ST.paired(a["blocks"]["brier"], b["blocks"]["brier"]),
                nc=_nc(design_file, d, eps, c), claimant_failed=claimant_failed, claimant_divergent=a["divergent"],
                comparator_divergent=b["divergent"], comparator_failed=b["failed"],
                auroc=mc["auroc"]["mean"], recall=mc["recall"]["mean"],
                checks=_checks_in_force(design_file, d, eps, c),
                slope_gap=ST.slope_gap(a["blocks"]["calibration_slope"], b["blocks"]["calibration_slope"]))


def _cell_verdicts(results, fam_results, contrast_inputs, datasets, design_file):
    """Per cell: the cell rule, superiority, non-inferiority, the reporting level, Brier agreement, the
    calibration-slope comparison and the lead condition at the other margins."""
    primary = {d: ("primary_cs" if d in P.PRIMARY_JOINT_DATASETS else f"primary_{d}") for d in datasets}
    for d in datasets:
        fam = fam_results.get(primary[d])
        brier = fam_results.get("brier_" + primary[d].replace("primary_", ""))
        if fam is None:
            continue
        entry, half = _design_entry(design_file, d)
        for eps in P.BUDGETS:
            cell = results["datasets"][d]["cells"][ekey(eps)]
            verdicts = {}
            for c in P.NATIVE_ARMS:
                key = (d, float(eps), F, c)
                v = fam["members"][key]
                bv = brier["members"][key] if brier else None
                inp = contrast_inputs[key]
                t = v["test"]
                slope_comparison = ST.slope_comparison(inp["slope_gap"])
                row = dict(contrast=P.contrast_id(key), nc=v["nc"], superior=v["superior"],
                           non_inferior=v["non_inferior"], meets_rule=v["meets_rule"], significant=v["significant"],
                           lead_reached=v["lead_reached"], no_excess_failures=v["no_excess_failures"],
                           no_failed_fits=v["no_failed_fits"],
                           divergence_within_comparator=v["divergence_within_comparator"],
                           secondary_checks_pass=v["secondary_checks_pass"], secondary_checks=v["secondary_checks"],
                           holm_adjusted_p=v["holm_adjusted_p"], d=t["mean"],
                           r_percent=None, simultaneous=list(inp["simultaneous"]), scope_label=inp["scope_label"],
                           ni=v["ni"], comparator_flag=v["comparator_flag"],
                           brier_significant=None if bv is None else bv["significant"],
                           brier_holm_adjusted_p=None if bv is None else bv["holm_adjusted_p"],
                           brier_disagreement=(None if bv is None or v["significant"] is None
                                               or bv["significant"] is None
                                               else bool(v["significant"]) != bool(bv["significant"])),
                           slope_closer=slope_comparison["holds"], slope_comparison=slope_comparison["test"],
                           divergent_fits_pooled=dict(
                               claimant=sum(contrast_inputs[(d, float(e), F, c)]["claimant_divergent"]
                                            for e in P.BUDGETS),
                               comparator=sum(contrast_inputs[(d, float(e), F, c)]["comparator_divergent"]
                                              for e in P.BUDGETS)))
                comp_mean = cell["arms"][c]["metrics"]["log_loss"]["mean"]
                row["r_percent"] = 100.0 * t["mean"] / comp_mean if comp_mean else None
                if d in P.PER_BUDGET_SENSITIVITY_DATASETS:
                    per = (entry["delta_m"].get("per_budget") or {}).get(ekey(eps))
                    row["lead_per_budget_sensitivity"] = (None if per is None else
                                                          dict(threshold=per / 2, holds=-t["mean"] >= per / 2))
                row["lead_exploratory_shares"] = {
                    f"{s:g}": dict(threshold=half * s / P.DELTA_M_SHARE, holds=-t["mean"] >= half * s / P.DELTA_M_SHARE,
                                   label=P.LABEL_EXPLORATORY) for s in P.EXPLORATORY_MARGIN_SHARES}
                verdicts[c] = row
            pc = fam["cells"][(d, float(eps))]
            level = ST.reporting_level(dict(pc=pc, comparators={c: dict(superior=v["superior"],
                                                                        non_inferior=v["non_inferior"], nc=v["nc"])
                                                                 for c, v in verdicts.items()}))
            cell["verdicts"] = verdicts
            cell["primary"] = dict(rule=P.family(primary[d])["rule"], holds=pc)
            cell["main_statement_holds"] = level <= 2
            cell["level"] = level
            cell["unfavourable"] = _unfavourable(cell, verdicts, level)
    if "primary_cs" in fam_results:
        results["clinical_survey_joint"] = dict(holds=all(fam_results["primary_cs"]["members"][c]["superior"]
                                                          for c in P.family("primary_cs")["members"]),
                                                contrasts=len(P.family("primary_cs")["members"]))


def _unfavourable(cell, verdicts, level):
    """Every unfavourable result of a cell by name: any comparison in which FedSift is worse (every comparison of the
    cell, that is, family members, mechanism controls and the FedAvg reference, with block mean difference d > 0 on log
    loss or on the co-primary Brier score), a comparison whose two-sided block interval or simultaneous record-group
    interval lies entirely above zero, a failed AUROC or recall check and a Brier disagreement; at reporting level 5,
    every comparison that failed non-inferiority, with d and its bound."""
    out = []
    for c, entry in cell["contrasts"].items():
        for metric in ("log_loss", "brier"):
            t = entry["metrics"].get(metric)
            if t is not None and t["mean"] > 0:
                out.append(dict(comparator=c, role=entry["role"], metric=metric, kind="FedSift worse (d > 0)",
                                d=t["mean"], interval=[t["ci_low"], t["ci_high"]]))
        t = entry["metrics"]["log_loss"]
        if t is not None and t["ci_low"] > 0:
            out.append(dict(comparator=c, kind="higher log loss (block interval above zero)", d=t["mean"],
                            interval=[t["ci_low"], t["ci_high"]]))
    for c, v in verdicts.items():
        if v["simultaneous"] and v["simultaneous"][0] > 0:
            out.append(dict(comparator=c, kind="higher log loss (simultaneous record-group interval above zero)",
                            d=v["d"], interval=v["simultaneous"]))
        for m, ch in v["secondary_checks"].items():
            if ch["in_force"] and not ch["passed"]:
                out.append(dict(comparator=c, kind=f"{m} margin check failed", value=ch["mean_difference"]))
        if v["brier_disagreement"]:
            out.append(dict(comparator=c, kind="Brier disagrees with log loss", log_loss_significant=v["significant"],
                            brier_significant=v["brier_significant"]))
    if level == 5:
        out += non_inferiority_failures(verdicts)
    return out


def non_inferiority_failures(verdicts):
    """Level 5: the comparisons that failed non-inferiority, named with d and their bounds (the one-sided upper block
    bound against +Delta_m/2, with the failure and AUROC/recall conditions beside it)."""
    return [dict(comparator=c, contrast=v["contrast"], kind="not non-inferior (level 5)", d=v["d"],
                 upper_one_sided=v["ni"]["upper_one_sided"], margin=v["ni"]["margin"], ni_holds=v["ni"]["holds"],
                 no_excess_failures=v["no_excess_failures"], secondary_checks_pass=v["secondary_checks_pass"])
            for c, v in verdicts.items() if not v["non_inferior"]]


def _exploratory(d, summaries, half):
    """The exploratory items, labelled: per-fold and per-repetition differences, the decision curves and the threshold
    sensitivity grid."""
    out = dict(label=P.LABEL_EXPLORATORY, per_fold={}, per_repetition={})
    for eps in P.BUDGETS:
        arms = summaries[(d, eps)]
        for c in P.NATIVE_ARMS:
            a, b = arms[F]["per_fold"], arms[c]["per_fold"]
            if set(a) != set(b):
                continue
            by_fold, by_rep = {}, {}
            for (blk, rep, f), v in a.items():
                by_fold.setdefault(f, []).append(v - b[(blk, rep, f)])
                if rep is not None:
                    by_rep.setdefault(rep, []).append(v - b[(blk, rep, f)])
            out["per_fold"][f"{ekey(eps)}|{c}"] = {str(f): ST._mean(v) for f, v in sorted(by_fold.items())}
            if by_rep:
                out["per_repetition"][f"{ekey(eps)}|{c}"] = {str(r): ST._mean(v) for r, v in sorted(by_rep.items())}
    out["per_client"] = ("not examined: outer test records belong to no client (every partition holds the test "
                         "fold out of the five clients), so test records carry no client label")
    out["decision_curves"] = {ekey(e): {a: s["decision_curve"]["net_benefit"] for a, s in sorted(summaries[(d, e)]
                                                                                              .items())}
                              for e in P.BUDGETS}
    out["decision_curve_thresholds"] = ST.decision_thresholds()
    out["sensitivity_grid"] = dict(grid=P.THRESHOLD_SENSITIVITY_GRIDS[d], label="pre-registered sensitivity analysis",
                                   arms={ekey(e): {a: dict(recall=_mean_of(s, "sensitivity_recall"),
                                                           specificity=_mean_of(s, "sensitivity_specificity"))
                                                   for a, s in sorted(summaries[(d, e)].items())}
                                         for e in P.BUDGETS})
    return out


def _mean_of(summary, metric):
    """The mean over blocks of one metric of an arm, or None when a block has no value."""
    vals = summary["blocks"].get(metric)
    if not vals or any(v is None for v in vals.values()):
        return None
    return ST._mean([v for _, v in sorted(vals.items())])


def _unit_bad(rows):
    """{(block): bad} for one arm's rows of one budget: a failed or divergent formal fit in the block."""
    out = {}
    for r in rows:
        out[r["block"]] = out.get(r["block"], False) or r["status"] == "failed" or bool(r["divergent"])
    return out


def _ablation_results(index, summaries, design_file, datasets, infos, arrays_of):
    """The ablations: the loss family (ablation minus FedSift per mechanism, dataset and budget, two-sided, Holm over
    60), the failure family (sign test on the blocks with a failed or divergent fit, Holm over 21) and a label per
    mechanism."""
    loss_rows, fail_rows = {}, {}
    for (m, d, eps) in P.family("ablation_loss")["members"]:
        if d not in datasets:
            continue
        half = _design_entry(design_file, d)[1]
        abl = summaries[(d, eps)][P.ablation_arm(m)]["blocks"]["log_loss"]
        fed = summaries[(d, eps)][F]["blocks"]["log_loss"]
        loss_rows[(m, d, eps)] = dict(diffs=ST.paired(abl, {k: fed[k] for k in abl}), half=half)
    for (m, d) in P.family("ablation_failure")["members"]:
        if d not in datasets:
            continue
        half = _design_entry(design_file, d)[1]
        units = []
        for eps in P.BUDGETS:
            arm = P.ablation_arm(m)
            a_bad = _unit_bad(index[(d, "ablations", eps, "B0", arm)])
            f_bad = _unit_bad(index[(d, "b0", eps, "B0", F)])
            a_loss = summaries[(d, eps)][arm]["blocks"]["log_loss"]
            f_loss = summaries[(d, eps)][F]["blocks"]["log_loss"]
            for b in sorted(a_bad):
                clean = not a_bad[b] and not f_bad[b]
                units.append((a_bad[b], f_bad[b], f_loss[b] - a_loss[b] if clean else None))
        fail_rows[(m, d)] = dict(units=units, half=half)
    if len(loss_rows) != len(P.family("ablation_loss")["members"]):
        return dict(complete=False)
    lv = ST.ablation_verdicts(loss_rows, P.family("ablation_loss"))
    fv = ST.ablation_verdicts(fail_rows, P.family("ablation_failure"))
    labels = ST.module_labels(lv, fv)
    return dict(complete=True, loss_family=dict(k=len(lv["members"]), members={
        f"{m}|{d}|eps{ekey(e)}": dict(mean=v["mean"], holm_adjusted_p=v["holm_adjusted_p"], verdict=v["verdict"],
                                      two_sided_p=v["test"]["p_two_sided"], ci=[v["test"]["ci_low"],
                                                                                 v["test"]["ci_high"]])
        for (m, d, e), v in lv["members"].items()}),
        failure_family=dict(k=len(fv["members"]), members={
            f"{m}|{d}": {k: v[k] for k in ("discordant_ablated_only", "discordant_claimant_only", "p",
                                           "holm_adjusted_p", "significant", "clean_units", "ni",
                                           "prevents_failures")} for (m, d), v in fv["members"].items()}),
        modules=labels["modules"], objective2_met=labels["objective2_met"])


def _consent_scenarios(index, summaries, design_file, datasets, infos, arrays_of, results):
    """The consent scenarios per (dataset, budget) cell: the 16 one-sided upper bounds of FedSift minus each comparison
    method under each scenario, the cell's statement, and the exploratory per-arm changes from consent scenario B0."""
    rows_in, changes, means = {}, {}, {}
    ref_cache = {}
    for d in datasets:
        info = infos[d]
        for eps in P.BUDGETS:
            cell = {}
            for s in P.SCENARIOS:
                sums = {a: arm_summary(index[(d, "scenario", eps, s, a)], info, arrays_of)
                        for a in P.SCENARIO_ARMS}
                if (d, s) not in ref_cache:
                    ref_cache[(d, s)] = arm_summary(index[(d, "scenario_reference", None, s, P.FEDAVG)], info,
                                                    arrays_of)
                for a, sm in list(sums.items()) + [(P.FEDAVG, ref_cache[(d, s)])]:
                    means[f"{d}|eps{ekey(eps)}|{s}|{a}"] = arm_table(sm)["metrics"]["log_loss"]
                for c in P.NATIVE_ARMS:
                    cell[(s, c)] = ST.paired(sums[F]["blocks"]["log_loss"], sums[c]["blocks"]["log_loss"])
                for a, sm in sums.items():
                    b0 = summaries[(d, eps)][a]["blocks"]["log_loss"]
                    sv = sm["blocks"]["log_loss"]
                    changes[f"{d}|eps{ekey(eps)}|{s}|{a}"] = ST._mean([sv[k] - b0[k] for k in sorted(sv)])
            rows_in[(d, float(eps))] = cell
    bounds = ST.consent_scenario_bounds(rows_in, {d: _design_entry(design_file, d)[1] for d in datasets})
    return dict(cells={f"{d}|eps{ekey(e)}": dict(sentence_holds=v["sentence_holds"], sentence=v["sentence"],
                                                 failed_bounds=v["failed_bounds"],
                                                 bounds={f"{b[0]}|{b[1]}": dict(d_s=x["d_s"],
                                                                                upper_one_sided=x["upper_one_sided"],
                                                                                holds=x["holds"], blocks=x["blocks"])
                                                         for b, x in v["bounds"].items()})
                        for (d, e), v in bounds.items()},
                changes_from_b0=dict(label=P.LABEL_EXPLORATORY, values=changes),
                arm_means=means,
                rule="per (dataset, budget) cell, 16 bounds, unadjusted, no dataset-wide conjunction")


def _datasets_led(fam_results, datasets):
    """Per comparison method and budget, the number of datasets on which FedSift leads, estimated by a Bonferroni
    partial-conjunction test over the per-dataset Holm-adjusted p-values (exploratory, supplement only)."""
    out = {}
    for c in P.NATIVE_ARMS:
        for eps in P.BUDGETS:
            ps = []
            for d in datasets:
                fam = fam_results.get("primary_cs" if d in P.PRIMARY_JOINT_DATASETS else f"primary_{d}")
                v = fam["members"][(d, float(eps), F, c)] if fam else None
                if v is not None and v["holm_adjusted_p"] is not None:
                    ps.append(v["holm_adjusted_p"])
            out[f"{c}|eps{ekey(eps)}"] = dict(k_hat=ST.partial_conjunction(ps), datasets=len(ps))
    return dict(label=P.LABEL_EXPLORATORY, values=out)


def _abstract(results, datasets):
    """The list behind the abstract and conclusions, as data: per cell the rule, level, failed comparisons, the Uniform
    Sift and full-step numbers, Brier agreement and unfavourable results; the ablation labels; the consent-scenario
    statements."""
    out = []
    for d in datasets:
        dres = results["datasets"][d]
        for eps in P.PRESENTATION_ORDER:
            cell = dres["cells"][ekey(eps)]
            if "verdicts" not in cell:
                continue
            entry = dict(dataset=d, epsilon=ekey(eps), primary=cell["primary"], level=cell["level"],
                         failed_contrasts=[v["contrast"] for v in cell["verdicts"].values() if not v["meets_rule"]],
                         uniformsift=_numbers(cell, P.NATIVE_UNIFORMSIFT), full=_numbers(cell, P.FULL_STEP_CONTROL),
                         brier=[dict(contrast=v["contrast"], brier_significant=v["brier_significant"],
                                     disagreement=v["brier_disagreement"]) for v in cell["verdicts"].values()],
                         unfavourable=cell["unfavourable"], wording=dres["partition_wording"])
            if d in P.CURVATURE_FULL_DATASETS:
                entry["curvature_full"] = _numbers(cell, P.CURVATURE_FULL)
            out.append(entry)
    ablations = results.get("ablations", {})
    return dict(cells=out, objective2=dict(met=ablations.get("objective2_met"),
                                           modules={m: v["label"] for m, v in (ablations.get("modules") or {}).items()}),
                consent_scenarios=[dict(cell=k, sentence_holds=v["sentence_holds"], failed_bounds=v["failed_bounds"])
                     for k, v in results["consent_scenarios"]["cells"].items()],
                clinical_survey_joint=results.get("clinical_survey_joint"), malicious_clients="scripts/analyze_attacks.py",
                brfss2025="scripts/analyze_brfss2025.py")


def _numbers(cell, c):
    """The log-loss difference of FedSift against one arm in a cell, with its block and record-group intervals."""
    entry = cell["contrasts"].get(c)
    if entry is None:
        return None
    t = entry["metrics"]["log_loss"]
    return dict(comparator=c, d=t["mean"], ci=[t["ci_low"], t["ci_high"]],
                record_group=entry.get("record_group", {}).get("log_loss"))


def _family_json(fam):
    """A comparison family's verdicts in JSON form, keyed by comparison id."""
    return dict(family=fam["family"], endpoint=fam["endpoint"], size=len(fam["members"]),
                holm_members=[P.contrast_id(c) for c in fam["holm_members"]],
                cells={f"{d}|eps{ekey(e)}": v for (d, e), v in fam["cells"].items()},
                members={P.contrast_id(c): dict(holm_adjusted_p=v["holm_adjusted_p"], significant=v["significant"],
                                                one_sided_p=v["test"]["p"], mean=v["test"]["mean"], nc=v["nc"],
                                                in_holm_family=v["in_holm_family"],
                                                **({k: v[k] for k in ("lead_reached", "no_excess_failures",
                                                                      "secondary_checks_pass", "superior",
                                                                      "non_inferior", "meets_rule")}
                                                   if "lead_reached" in v else {}))
                         for c, v in fam["members"].items()})


def _failure_row(r):
    return dict(run_tag=r["run_tag"], dataset=r["dataset"], arm=r["arm"], epsilon=ekey(r["epsilon"]),
                scenario=r["scenario"], rep="" if r["rep"] is None else r["rep"], fold=r["fold"], block=r["block"],
                draw=r["draw"], status=r["status"], failure_code=r["failure_code"], divergent=bool(r["divergent"]),
                log_loss="" if r["log_loss"] is None else repr(r["log_loss"]),
                constant_predictor_log_loss=repr(r["constant_predictor_log_loss"]))


def _block_rows(tables, d, kind, eps, scen, summary):
    for b in sorted(summary["blocks"]["log_loss"]):
        tables["blocks"].append(dict(dataset=d, campaign_kind=kind, epsilon=ekey(eps), scenario=scen,
                                     arm=summary["arm"], block=b,
                                     **{m: _cell(summary["blocks"].get(m, {}).get(b))
                                        for m in ("log_loss", "brier", "auroc", "average_precision", "recall",
                                                  "specificity", "calibration_slope")}))


def _cell(v):
    return "" if v is None else repr(float(v))


def _contrast_table(results, datasets):
    out = []
    for d in datasets:
        for eps in P.PRESENTATION_ORDER:
            cell = results["datasets"][d]["cells"][ekey(eps)]
            for c, entry in cell["contrasts"].items():
                for m, t in sorted(entry["metrics"].items()):
                    if t is None:
                        continue
                    v = cell.get("verdicts", {}).get(c, {})
                    out.append(dict(dataset=d, epsilon=ekey(eps), claimant=F, comparator=c, role=entry["role"],
                                    metric=m, n=t["n"], mean=repr(t["mean"]), sd=repr(t["sd"]),
                                    ci_low=repr(t["ci_low"]), ci_high=repr(t["ci_high"]), p_one_sided=repr(t["p"]),
                                    holm_adjusted_p=("" if m != "log_loss" or v.get("holm_adjusted_p") is None
                                                     else repr(v["holm_adjusted_p"])),
                                    meets_rule="" if m != "log_loss" or not v else str(v["meets_rule"]).lower()))
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _clean(value):
    """JSON-ready: tuple keys and tuples as strings and lists, non-finite floats as strings, numpy scalars as Python."""
    if isinstance(value, dict):
        return {(k if isinstance(k, str) else "|".join(map(str, k)) if isinstance(k, tuple) else str(k)): _clean(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def write_outputs(results, tables, out_dir):
    """Write results.json and the CSV tables into a new folder; every file is created exclusively."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=False, exist_ok=False)
    with open(out_dir / "results.json", "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(_clean(results), sort_keys=True, indent=1, ensure_ascii=True) + "\n")
    for name, rows in tables.items():
        with open(out_dir / f"{name}.csv", "x", encoding="utf-8", newline="") as handle:
            if not rows:
                handle.write("\n")
                continue
            w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow(r)


def npz_arrays_of(row):
    """The test arrays of a completed row from its array file, after the SHA-256 check."""
    path = Path(row["arrays_path"])
    if EX.sha256_file(path) != row["arrays_sha256"]:
        raise SystemExit(f"{path.name}: SHA-256 differs from the rows file")
    with np.load(path, allow_pickle=False) as z:
        ids = np.asarray(z["test_row_ids"], dtype=np.int64)
        return dict(row_ids=ids, labels=np.asarray(z["test_labels"], dtype=np.int64),
                    probabilities=np.asarray(z["test_probabilities"], dtype=np.float64))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--design", help="the evaluation design file (default: the packaged resources/design.json)")
    p.add_argument("--rows", required=True)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from fedsift import seeds as evaluation_seeds
    evaluation_seeds.refuse_test_hooks()
    seed_root = EVALUATION_SEED_ROOT
    design_file = evaluation_seeds.design_checked(a.design)
    rows = EX.read_rows(a.rows)
    infos, manifest = EX.load_dataset_files(a.dataset_dir)
    if manifest["seed_root"] != seed_root:
        raise SystemExit("the dataset files were built under another seed root")
    seeds = {d: evaluation_seeds.bootstrap_seed(seed_root, d, "record_group") for d in P.DATASETS}
    results, tables = analyze(rows, design_file, infos, npz_arrays_of, seeds)
    results["inputs"] = dict(rows_sha256=EX.sha256_file(a.rows), dataset_files=manifest["datasets"],
                             seeds={d: int(s) for d, s in seeds.items()},
                             seed_strings={d: evaluation_seeds.bootstrap_seed_string(seed_root, d, "record_group")
                                           for d in P.DATASETS})
    write_outputs(results, tables, a.out)
    print(json.dumps({"out": a.out, "results_sha256": EX.sha256_file(Path(a.out) / "results.json")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
