"""External test: the Survey models applied to the 2025 BRFSS survey without refitting (Sections 5.1, 5.2).

Scored models: every Survey model of every arm, per block, fold and budget, that is, the formal fits of every item that
runs neither consent scenarios nor attacks (the main comparison, the controls, the FedAvg reference and the ablations).
Each model applies its own preprocessing fitted on V_ctrl and its own threshold selected on V_sel; nothing is refitted
or recalibrated on the 2025 rows.

Aggregation: each fold model is scored on all rebuilt 2025 rows, and a block's metric is the mean over its five fold
models. Arms with three noise draws are averaged per draw and then over the draws (statistics pool "fold_mean"). A
failed Survey fit is scored at the clipped maximum loss on every 2025 row.

Intervals: the two-sided 95% block t interval, and the record-group bootstrap over groups of 2025 respondents with
identical features (2,000 resamples, stratified by whether a group holds a positive record) with the simultaneous
max-|t| interval over the 12 comparisons.

Decision rule (Section 5.2): the 2025 survey is its own Holm family of 12 comparisons, the four comparison methods at
three budgets. A comparison passes when the one-sided paired block t-test on log loss is significant after Holm
correction, the mean lead is at least Survey's minimum lead Delta_m/2, FedSift has no failed Survey fit and no more
divergent fits than the comparison method (counted on the same Survey fits), and the AUROC and recall differences are at
least -0.002 and -0.01. A fit whose 2025 log loss exceeds that of the constant prediction at its 2015 training
prevalence is reported as divergent on 2025, descriptively. A comparison method near the ceiling, as classed on Survey
in the design file, is judged by non-inferiority within Delta_m/2. A comparison whose simultaneous record-group interval
lies below zero carries the label "also holds over resampled 2025 respondents". The Brier score is tested the same way
in its own family, and a disagreement with log loss is named. Beside the verdicts: superiority and non-inferiority per
comparison, whether FedSift's calibration slope is closer to 1, each method's change from its internal Survey loss
(descriptive) and the scope statements of the external test. Exploratory: the survey-weighted (_LLCPWT) log loss and the
per-feature count of respondents excluded as unmapped.

Two steps. In score, the downloaded zip is hashed and compared with constants.BRFSS2025_ZIP_SHA256 before it is opened;
then LLCP2025.XPT is extracted once into the new scored folder, checked against constants.BRFSS2025_XPT_SHA256 and
scored. Both SHA-256 values go into brfss2025_scored.json.
  score    python scripts/analyze_brfss2025.py score --rows ROWS.csv --zip LLCP2025XPT.zip --out SCORED_DIR
               [--data-dir DIR]
  analyze  python scripts/analyze_brfss2025.py analyze --rows ROWS.csv --scored SCORED_DIR --out OUT_DIR
               [--design DESIGN]
--zip is the path of the downloaded LLCP2025XPT.zip from the CDC BRFSS 2025 page; --data-dir is the folder of the
dataset files (default: $FEDSIFT_DATA_DIR, else the packaged files); --design defaults to the packaged
resources/design.json.
"""

import sys

sys.dont_write_bytecode = True   # keep the source tree free of __pycache__ folders

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

PKG = Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(PKG / "src")]

import numpy as np  # noqa: E402

from fedsift import protocol as P  # noqa: E402
from fedsift import statistics as ST  # noqa: E402
from fedsift.constants import (BRFSS2025_XPT_MEMBER, BRFSS2025_XPT_SHA256, BRFSS2025_ZIP_SHA256,  # noqa: E402
                               EVALUATION_SEED_ROOT)

SCORED_SCHEMA = "fedsift-brfss2025-scored"
RESULTS_SCHEMA = "fedsift-brfss2025-results"
F = P.CLAIMANT
MODEL_KIND = "mlp16_tanh"
D = P.BRFSS2025
SOURCE = "survey"
SENSITIVITY_METRICS = ("sensitivity_recall", "sensitivity_specificity")
LABEL_SENSITIVITY = "pre-registered sensitivity analysis"   # label of the threshold sensitivity analysis
XPT_MEMBER = BRFSS2025_XPT_MEMBER        # the zip's data member


def _load(name):
    spec = importlib.util.spec_from_file_location(name, PKG / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EX = _load("extract_results")
AN = _load("analyze_results")


def scored_kinds():
    """The items whose Survey formal fits are scored on the 2025 rows: every item on Survey without consent scenarios
    and attacks."""
    return tuple(k for k, v in P.ITEMS.items() if SOURCE in v["datasets"] and not v["scenarios"] and not v["attack"])


def identical_feature_groups(features):
    """Record groups of the 2025 table: respondents with identical 21-feature rows, the paper's record-group definition.
    """
    _, inverse = np.unique(np.asarray(features), axis=0, return_inverse=True)
    return np.asarray(inverse, dtype=np.int64).ravel()


# ---------------------------------------------------------------------------
# Step 1: scoring
# ---------------------------------------------------------------------------

def zip_checked(zip_path, want=BRFSS2025_ZIP_SHA256):
    """The 2025 zip's SHA-256 after its check against `want` (constants.BRFSS2025_ZIP_SHA256). Nothing in the zip is
    opened before this check."""
    got = EX.sha256_file(zip_path)
    if got != want:
        raise SystemExit(f"the 2025 zip's SHA-256 differs from {want}")
    return got


def extract_xpt(zip_path, out_dir):
    """Extract the zip's single LLCP2025.XPT member once into out_dir, which this call creates (it must not exist), with
    an exclusive create of the XPT file. A trailing blank in the member name is tolerated (CDC zips have carried one);
    no member or several are refused. Returns (path, SHA-256 of the extracted bytes)."""
    out_dir = Path(out_dir)
    with zipfile.ZipFile(zip_path) as z:
        members = [i for i in z.infolist() if not i.is_dir() and i.filename.rstrip().upper() == XPT_MEMBER]
        if len(members) != 1:
            raise SystemExit(f"the 2025 zip holds {len(members)} {XPT_MEMBER} members, not one")
        out_dir.mkdir(parents=False, exist_ok=False)
        target = out_dir / XPT_MEMBER
        h = hashlib.sha256()
        with z.open(members[0]) as src, open(target, "xb") as dst:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                h.update(chunk)
                dst.write(chunk)
    return target, h.hexdigest()


def model_of(row, load_split):
    """The model dict of one completed Survey fit for data.brfss2025.score_model. The record and array files are checked
    against the SHA-256 values of the rows file before either is parsed or used."""
    if EX.sha256_file(row["record_path"]) != row["record_sha256"]:
        raise SystemExit(f"{row['task_id']}: record SHA-256 differs from the rows file")
    if EX.sha256_file(row["arrays_path"]) != row["arrays_sha256"]:
        raise SystemExit(f"{row['task_id']}: array SHA-256 differs from the rows file")
    record = json.loads(Path(row["record_path"]).read_text(encoding="utf-8"))
    split = load_split(record["task"], record["config"])
    prep = split.reference.preparation
    with np.load(row["arrays_path"], allow_pickle=False) as z:
        parameters = np.asarray(z["final"], dtype=np.float64)
    return dict(model=MODEL_KIND, parameters=parameters, threshold=row["threshold"],
                preprocessing=dict(numeric_count=int(prep["numeric_count"]),
                                   mean=[float(v) for v in prep["mean"]], sd=[float(v) for v in prep["sd"]]))


def sensitivity_at(y, prob, threshold):
    """The threshold sensitivity analysis on the 2025 rows: recall and specificity at the fit's own V_sel threshold from
    the 101-point grid (the Survey row's sensitivity_threshold), transferred unchanged and never re-chosen on 2025 rows.
    A failed fit is scored at statistics.FAILED_THRESHOLD on its failed-fit predictions, as in analyze_results."""
    if threshold is None:
        return dict(sensitivity_threshold=None, sensitivity_recall=None, sensitivity_specificity=None)
    pred = np.asarray(prob) >= float(threshold)
    pos, neg = y == 1, y == 0
    return dict(sensitivity_threshold=float(threshold),
                sensitivity_recall=int(np.sum(pred & pos)) / int(np.sum(pos)),
                sensitivity_specificity=int(np.sum(~pred & neg)) / int(np.sum(neg)))


def score(survey_rows, table, scorer, model_of):
    """Score every selected Survey fit on the rebuilt 2025 table. scorer(model) -> (metrics, probability) applies the
    model's own 2015 preparation and threshold (data.brfss2025.score_model); model_of(row) -> the model dict
    (parameters, preprocessing, threshold, model). Returns (rows, vectors): the rows follow the formal-row schema with
    dataset brfss2025, plus the field sensitivity_specificity, which the scored manifest carries; vectors maps (kind,
    epsilon key, arm) to {block: (mean record loss, mean record Brier)} over each block's fold models and draws."""
    y = np.asarray(table["label"], dtype=np.int64)
    n, k = len(y), int(y.sum())
    sums, out = {}, []
    for r in sorted(survey_rows, key=lambda r: tuple(EX._sort_value(r, x) for x in EX.SORT_KEY)):
        if r["dataset"] != SOURCE or r["campaign_kind"] not in scored_kinds() or r["attack"]:
            continue
        row = dict(r, dataset=D, test_records=n, test_positives=k, record_path=r["record_path"],
                   record_sha256=r["record_sha256"], arrays_path="", arrays_sha256="")
        const = ST.constant_predictor_loss(n, k, r["train_positive_rate"])
        row["constant_predictor_log_loss"] = const
        for m in EX.FIELDS:
            if m in ("log_loss", "brier", "auroc", "average_precision", "threshold", "recall", "specificity",
                     "precision", "f1", "balanced_accuracy", "tp", "fn", "tn", "fp", "oe_ratio",
                     "calibration_intercept", "calibration_slope", "sensitivity_threshold", "sensitivity_recall",
                     "selection_recall", "log_loss_definition", "threshold_candidate_set"):
                row[m] = None
        if r["status"] == "failed":
            # a failed fit predicts probability 1e-7 for the true class on every 2025 row (the clipped maximum loss)
            prob = ST.failed_predictions(y)
            losses = np.full(n, P.FAILED_FIT_LOG_LOSS)
            brier = np.full(n, P.FAILED_FIT_BRIER)
            rk = ST.ranked_metrics(y, prob)
            cal = ST.calibration(y, prob)
            row.update(status="failed", divergent=False, log_loss_scored=P.FAILED_FIT_LOG_LOSS,
                       brier_scored=P.FAILED_FIT_BRIER, **rk, **cal, **sensitivity_at(y, prob, ST.FAILED_THRESHOLD))
        else:
            model = model_of(r)
            metrics, prob = scorer(model)
            losses = ST.record_losses(y, prob)
            brier = ST.record_brier(y, prob)
            pred = prob >= float(model["threshold"])
            tp = int(np.sum(pred & (y == 1)))
            fp = int(np.sum(pred & (y == 0)))
            cm = ST.count_metrics(tp, k - tp, n - k - fp, fp)
            ll = float(np.mean(losses))
            if abs(ll - float(metrics["loss"])) > EX.LOSS_TOLERANCE:
                raise SystemExit(f"{r['task_id']}: 2025 log loss {ll!r} differs from the scorer's {metrics['loss']!r}")
            row.update(log_loss=ll, log_loss_definition="probability-clipped log loss on 2025 rows",
                       log_loss_scored=ll, brier=float(np.mean(brier)), brier_scored=float(np.mean(brier)),
                       auroc=float(metrics["auroc"]), average_precision=float(metrics["average_precision"]),
                       threshold=float(model["threshold"]), tp=tp, fn=k - tp, tn=n - k - fp, fp=fp,
                       oe_ratio=float(metrics["observed_to_expected"]),
                       calibration_intercept=float(metrics["calibration_intercept"]),
                       calibration_slope=float(metrics["calibration_slope"]),
                       divergent=ST.is_divergent(ll, const), weighted_log_loss=metrics.get("weighted_log_loss"),
                       **cm, **sensitivity_at(y, prob, r["sensitivity_threshold"]))
        key = (r["campaign_kind"], AN.ekey(r["epsilon"]), r["arm"])
        acc = sums.setdefault(key, {}).setdefault(r["block"], [np.zeros(n), np.zeros(n), 0])
        acc[0] += losses
        acc[1] += brier
        acc[2] += 1
        out.append(row)
    vectors = {key: {b: (v[0] / v[2], v[1] / v[2]) for b, v in blocks.items()} for key, blocks in sums.items()}
    return out, vectors


def write_scored(out_dir, rows, vectors, table, xpt_sha, zip_sha=None, new_dir=True):
    """Write the scored rows, vectors and manifest; every file is created exclusively. new_dir=False when extract_xpt
    has already created out_dir for this scoring."""
    out_dir = Path(out_dir)
    if new_dir:
        out_dir.mkdir(parents=False, exist_ok=False)
    elif not out_dir.is_dir():
        raise SystemExit(f"{out_dir}: the scored directory does not exist")
    EX.write_rows(rows, out_dir / "brfss2025_rows.csv")
    arrays = dict(labels=np.asarray(table["label"], dtype=np.int64),
                  groups=identical_feature_groups(table["features"]))
    names = []
    for (kind, e, arm), blocks in sorted(vectors.items()):
        for b, (ll, br) in sorted(blocks.items()):
            name = f"{kind}|{e}|{arm}|{b}"
            names.append(name)
            arrays[f"ll_{len(names) - 1}"] = ll
            arrays[f"br_{len(names) - 1}"] = br
    with open(out_dir / "brfss2025_vectors.npz", "xb") as handle:
        np.savez(handle, **arrays)
    manifest = dict(schema=SCORED_SCHEMA, xpt_sha256=xpt_sha, zip_sha256=zip_sha,
                    counts=table["counts"], vector_names=names,
                    rows_sha256=EX.sha256_file(out_dir / "brfss2025_rows.csv"),
                    vectors_sha256=EX.sha256_file(out_dir / "brfss2025_vectors.npz"),
                    weighted_log_loss={r["task_id"]: r.get("weighted_log_loss") for r in rows},
                    sensitivity_specificity={r["task_id"]: r.get("sensitivity_specificity") for r in rows})
    with open(out_dir / "brfss2025_scored.json", "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(AN._clean(manifest), sort_keys=True, indent=1) + "\n")


def load_scored(scored_dir):
    scored_dir = Path(scored_dir)
    manifest = json.loads((scored_dir / "brfss2025_scored.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCORED_SCHEMA:
        raise SystemExit("brfss2025_scored.json: unknown schema")
    for name, key in (("brfss2025_rows.csv", "rows_sha256"), ("brfss2025_vectors.npz", "vectors_sha256")):
        if EX.sha256_file(scored_dir / name) != manifest[key]:
            raise SystemExit(f"{name}: SHA-256 differs from brfss2025_scored.json")
    rows = EX.read_rows(scored_dir / "brfss2025_rows.csv")
    spec = manifest.get("sensitivity_specificity")
    if not isinstance(spec, dict) or set(spec) != {r["task_id"] for r in rows}:
        raise SystemExit("brfss2025_scored.json: the sensitivity specificities do not match the rows")
    for r in rows:   # the row schema has no specificity field at the sensitivity threshold; the manifest carries it
        r["sensitivity_specificity"] = spec[r["task_id"]]
    with np.load(scored_dir / "brfss2025_vectors.npz", allow_pickle=False) as z:
        labels, groups = z["labels"], z["groups"]
        vectors = {}
        for i, name in enumerate(manifest["vector_names"]):
            kind, e, arm, b = name.split("|")
            vectors.setdefault((kind, e, arm), {})[int(b)] = (z[f"ll_{i}"], z[f"br_{i}"])
    return rows, vectors, labels, groups, manifest


# ---------------------------------------------------------------------------
# Step 2: the external comparison
# ---------------------------------------------------------------------------

def _arm_rows(rows, kind, eps, arm):
    return [r for r in rows if r["campaign_kind"] == kind and r["epsilon"] == eps and r["arm"] == arm
            and not r["attack"]]


def _blocks(rows, metric):
    if metric in ST.LINEAR_METRICS:
        return ST.block_losses(rows, metric, pool="fold_mean")["values"]
    if metric in ST.COUNT_METRICS:
        return ST.block_count_metrics(rows, pool="fold_mean")[metric]
    out = {}
    for r in rows:   # ranked metrics and calibration: the mean over fold models, per draw, then over draws
        out.setdefault(r["block"], {}).setdefault(r["draw"], []).append(r[metric])
    return {b: (None if any(x is None for v in by.values() for x in v)
                else ST._mean([ST._mean(v) for _, v in sorted(by.items())])) for b, by in sorted(out.items())}


def null_at_prevalence(labels):
    """The null model at the observed 2025 prevalence pi: Brier pi(1 - pi) and log loss -(pi ln pi + (1 - pi) ln(1 -
    pi)). Scaled Brier = 1 - Brier / null Brier and McFadden R^2 = 1 - log loss / null log loss, per block from the
    block's mean over its fold models."""
    pi = float(np.mean(np.asarray(labels, dtype=np.float64)))
    if not 0.0 < pi < 1.0:
        raise SystemExit("the 2025 rows need both classes")
    return dict(prevalence=pi, brier=pi * (1.0 - pi), log_loss=-(pi * math.log(pi) + (1.0 - pi) * math.log(1.0 - pi)))


def _block_mean(values):
    return None if any(v is None for v in values.values()) else ST._mean([v for _, v in sorted(values.items())])


def unfavourable_2025(cell, verdicts, level):
    """Every unfavourable 2025 result by name, as in analyze_results._unfavourable: any comparison in which FedSift is
    worse on 2025 (d > 0 on log loss or Brier), a simultaneous record-group interval entirely above zero, a failed AUROC
    or recall check and a Brier disagreement; at reporting level 5 also the comparisons that failed non-inferiority,
    with d and their bounds."""
    out = []
    for c in P.NATIVE_ARMS:
        for metric in ("log_loss", "brier"):
            t = cell["contrasts"][c].get(metric)
            if t is not None and t["mean"] > 0:
                out.append(dict(comparator=c, metric=metric, kind="FedSift worse (d > 0)", d=t["mean"],
                                interval=[t["ci_low"], t["ci_high"]]))
        v = verdicts[c]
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
        out += AN.non_inferiority_failures(verdicts)
    return out


def analyze_external(brfss_rows, survey_rows, vectors, labels, groups, design_file, seed):
    """The external family of 12 comparisons and its Brier counterpart, the per-cell verdicts (superiority,
    non-inferiority, calibration slope, change from the internal Survey loss), the record-group intervals, the scope
    label and the scope statements of the external test."""
    survey_entry, half = AN._design_entry(design_file, SOURCE)
    null = null_at_prevalence(labels)
    if abs(half - P.HALF_DELTA_M_KEPT[P.EXTERNAL_DELTA_M_FROM]) > 1e-15:
        raise SystemExit("the external test uses Survey's Delta_m/2, and the design file holds another value")
    problems = [f"brfss2025 rows lack epsilon {AN.ekey(e)}" for e in P.BUDGETS
                if not any(r["campaign_kind"] == "b0" and r["epsilon"] == e for r in brfss_rows)]
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    claimant_failed = sum(r["status"] == "failed" for r in survey_rows
                          if r["dataset"] == SOURCE and r["campaign_kind"] == "b0" and r["arm"] == F
                          and not r["attack"])
    contrast_rows, cells, columns, names = {}, {}, [], []
    for eps in P.BUDGETS:
        arms = {a: _arm_rows(brfss_rows, "b0", eps, a) for a in (F,) + P.NATIVE_ARMS}
        internal = {a: [r for r in survey_rows if r["dataset"] == SOURCE and r["campaign_kind"] == "b0"
                        and r["epsilon"] == eps and r["arm"] == a and not r["attack"]] for a in arms}
        blk = {a: {m: _blocks(rs, m) for m in ("log_loss", "brier", "auroc", "recall", "specificity",
                                               "calibration_slope", "oe_ratio", "calibration_intercept")}
               for a, rs in arms.items()}
        for a in blk:   # scaled Brier and McFadden R^2 against the null model at the observed 2025 prevalence
            blk[a]["scaled_brier"] = {b: (None if v is None else 1.0 - v / null["brier"])
                                      for b, v in blk[a]["brier"].items()}
            blk[a]["mcfadden_r2"] = {b: (None if v is None else 1.0 - v / null["log_loss"])
                                     for b, v in blk[a]["log_loss"].items()}
        sens = {a: {m: _blocks(rs, m) for m in SENSITIVITY_METRICS} for a, rs in arms.items()}
        survey_ll = {a: ST.block_losses(rs, "log_loss")["values"] for a, rs in internal.items()}
        cell = dict(arms={}, contrasts={}, divergent_2025={a: sum(bool(r["divergent"]) for r in rs)
                                                            for a, rs in arms.items()},
                    sensitivity=dict(label=LABEL_SENSITIVITY, grid=P.THRESHOLD_SENSITIVITY_GRIDS[D],
                                     threshold="each fit's own V_sel grid101 threshold, transferred", arms={},
                                     contrasts={}))
        for a in arms:
            cell["sensitivity"]["arms"][a] = {m: _block_mean(sens[a][m]) for m in SENSITIVITY_METRICS}
        for a in arms:
            cell["arms"][a] = {m: (None if any(v is None for v in vals.values()) else ST._mean(list(vals.values())))
                               for m, vals in blk[a].items()}
            cell["arms"][a]["change_from_internal_survey"] = (cell["arms"][a]["log_loss"]
                                                              - ST._mean(list(survey_ll[a].values())))
        for c in P.NATIVE_ARMS:
            key = (D, float(eps), F, c)
            ll = ST.paired(blk[F]["log_loss"], blk[c]["log_loss"])
            br = ST.paired(blk[F]["brier"], blk[c]["brier"])
            div_f = sum(bool(r["divergent"]) for r in internal[F])
            div_c = sum(bool(r["divergent"]) for r in internal[c])
            contrast_rows[key] = dict(
                log_loss=ll, brier=br, nc=AN._nc(design_file, SOURCE, eps, c), claimant_failed=claimant_failed,
                claimant_divergent=div_f, comparator_divergent=div_c,
                comparator_failed=sum(r["status"] == "failed" for r in internal[c]),
                auroc=ST._mean(ST.paired(blk[F]["auroc"], blk[c]["auroc"])),
                recall=ST._mean(ST.paired(blk[F]["recall"], blk[c]["recall"])),
                checks={"auroc": True, "recall": True},
                slope_gap=ST.slope_gap(blk[F]["calibration_slope"], blk[c]["calibration_slope"]))
            cell["contrasts"][c] = {m: ST.paired_t_one_sided(ST.paired(blk[F][m], blk[c][m]),
                                                             "less" if m in ST.LOWER_IS_BETTER else "greater")
                                    for m in blk[F] if all(v is not None for v in blk[F][m].values())
                                    and all(v is not None for v in blk[c][m].values())}
            cell["sensitivity"]["contrasts"][c] = {
                m: (ST.paired_t_one_sided(ST.paired(sens[F][m], sens[c][m]), "greater")
                    if all(v is not None for v in list(sens[F][m].values()) + list(sens[c][m].values())) else None)
                for m in SENSITIVITY_METRICS}
            vf = vectors[("b0", AN.ekey(eps), F)]
            vc = vectors[("b0", AN.ekey(eps), c)]
            for j, metric in enumerate(("log_loss", "brier")):
                columns.append(sum(vf[b][j] for b in sorted(vf)) / len(vf) - sum(vc[b][j] for b in sorted(vc))
                               / len(vc))
                names.append((AN.ekey(eps), c, metric))
        cells[AN.ekey(eps)] = cell
    strata = np.zeros(len(groups), dtype=np.int64)
    pos_groups = np.unique(groups[labels == 1])
    strata[np.isin(groups, pos_groups)] = 1                      # stratified by class: groups holding a positive
    rb = ST.record_group_bootstrap(np.column_stack(columns), groups, strata, seed)
    boot = {nm: dict(effect=float(rb["effect"][j]), low=float(rb["low"][j]), high=float(rb["high"][j]),
                     sd=float(rb["sd"][j]), draws=rb["draws"][:, j]) for j, nm in enumerate(names)}
    members = P.simultaneous_interval_sets()[D]
    sim = ST.max_t_simultaneous({c: boot[(AN.ekey(c[1]), c[3], "log_loss")] for c in members}, members)
    fam = ST.pass_conditions(contrast_rows, half, P.family("external"))
    bfam = ST.pass_conditions(contrast_rows, half, P.family("brier_external"))
    for eps in P.BUDGETS:
        cell = cells[AN.ekey(eps)]
        verdicts = {}
        for c in P.NATIVE_ARMS:
            key = (D, float(eps), F, c)
            v, bv = fam["members"][key], bfam["members"][key]
            slope_comparison = ST.slope_comparison(contrast_rows[key]["slope_gap"])
            verdicts[c] = dict(contrast=P.contrast_id(key), nc=v["nc"], significant=v["significant"],
                               lead_reached=v["lead_reached"], no_excess_failures=v["no_excess_failures"],
                               secondary_checks_pass=v["secondary_checks_pass"],
                               secondary_checks=v["secondary_checks"], superior=v["superior"],
                               non_inferior=v["non_inferior"], meets_rule=v["meets_rule"],
                               holm_adjusted_p=v["holm_adjusted_p"],
                               d=v["test"]["mean"], ni=v["ni"], simultaneous=list(sim["intervals"][key]),
                               scope_label=ST.SCOPE_LABEL_BRFSS2025 if sim["below_zero"][key] else None,
                               record_group={m: {k: boot[(AN.ekey(eps), c, m)][k] for k in ("effect", "low", "high")}
                                             for m in ("log_loss", "brier")},
                               brier_significant=bv["significant"],
                               brier_disagreement=(None if v["significant"] is None or bv["significant"] is None
                                                   else bool(v["significant"]) != bool(bv["significant"])),
                               slope_closer=slope_comparison["holds"], slope_comparison=slope_comparison["test"],
                               change_from_internal_survey=dict(claimant=cell["arms"][F]["change_from_internal_survey"],
                                               comparator=cell["arms"][c]["change_from_internal_survey"],
                                               label="descriptive"))
        cell["verdicts"] = verdicts
        cell["external_cell"] = fam["cells"][(D, float(eps))]
        cell["level"] = ST.reporting_level(dict(pc=cell["external_cell"], comparators={
            c: dict(superior=v["superior"], non_inferior=v["non_inferior"], nc=v["nc"]) for c, v in verdicts.items()}))
        cell["unfavourable"] = unfavourable_2025(cell, verdicts, cell["level"])
    return dict(schema=RESULTS_SCHEMA, label=ST.BRFSS2025_LABEL, half_delta_m=half, family=AN._family_json(fam),
                null_at_2025_prevalence=null,
                brier_family=AN._family_json(bfam), cells=cells,
                simultaneous=dict(critical=sim["critical"],
                                  intervals={P.contrast_id(c): list(v) for c, v in sim["intervals"].items()}),
                bootstrap=dict(seed=int(seed), resamples=P.BOOTSTRAP_RESAMPLES, groups=int(rb["groups"]),
                               stratified_by="positive-containing group (class)"),
                no_failed_fits=dict(claimant_failed_survey_fits=claimant_failed, holds=claimant_failed == 0),
                limits=["the 2025 comparison had no operating characteristic before the evaluation, because no 2025 "
                        "record was read",
                        "its near-ceiling classes come from Survey (2015) headroom",
                        "the failure condition is shared with Survey, so one failed Survey fit removes the 2025 "
                        "comparison at all budgets",
                        "Survey and BRFSS 2025 are separate families at 0.05 each, so a joint statement has a bound "
                        "of 0.10"],
                abstract=[dict(epsilon=AN.ekey(e), external=cells[AN.ekey(e)]["external_cell"], level=cells[AN.ekey(e)]["level"],
                               failed=[v["contrast"] for v in cells[AN.ekey(e)]["verdicts"].values()
                                       if not v["meets_rule"]],
                               unfavourable=cells[AN.ekey(e)]["unfavourable"],
                               d={c: v["d"] for c, v in cells[AN.ekey(e)]["verdicts"].items()},
                               simultaneous={c: v["simultaneous"] for c, v in cells[AN.ekey(e)]["verdicts"].items()})
                          for e in P.PRESENTATION_ORDER])


def exploratory_2025(rows, manifest):
    """The exploratory 2025 items, labelled: the survey-weighted (_LLCPWT) log loss per (epsilon, arm) of the
    main-comparison fits as the mean over the completed fits (a failed fit has no weighted loss and is counted beside
    it), and the per-feature count of respondents excluded as unmapped (from build_table's counts)."""
    weighted = manifest.get("weighted_log_loss") or {}
    out = {}
    for r in rows:
        if r["campaign_kind"] != "b0":
            continue
        cell = out.setdefault(AN.ekey(r["epsilon"]), {}).setdefault(r["arm"], dict(values=[], failed=0))
        value = weighted.get(r["task_id"])
        if r["status"] == "failed" or value is None:
            cell["failed"] += 1
        else:
            cell["values"].append(float(value))
    table = {e: {a: dict(mean=(ST._mean(v["values"]) if v["values"] else None), fits=len(v["values"]),
                         without_value=v["failed"]) for a, v in sorted(arms.items())}
             for e, arms in sorted(out.items(), key=lambda kv: float(kv[0]))}
    counts = manifest.get("counts") or {}
    return dict(label=P.LABEL_EXPLORATORY, weighted_log_loss=table,
                unmapped_by_feature=counts.get("unmapped_by_feature"), unmapped_label=counts.get("unmapped_label"),
                respondents=counts.get("respondents"), kept=counts.get("kept"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="step", required=True)
    s = sub.add_parser("score")
    for name in ("--rows", "--zip", "--out"):
        s.add_argument(name, required=True)
    s.add_argument("--data-dir", help="folder of the dataset files (default: $FEDSIFT_DATA_DIR, else the packaged "
                                      "files)")
    a_ = sub.add_parser("analyze")
    for name in ("--rows", "--scored", "--out"):
        a_.add_argument(name, required=True)
    a_.add_argument("--design", help="the evaluation design file (default: the packaged resources/design.json)")
    a = p.parse_args(argv)
    from fedsift import seeds as evaluation_seeds
    evaluation_seeds.refuse_test_hooks()
    seed_root = EVALUATION_SEED_ROOT
    if a.step == "score":
        if a.data_dir:
            import os
            os.environ["FEDSIFT_DATA_DIR"] = str(Path(a.data_dir).resolve())
        zip_sha = zip_checked(a.zip)   # before the zip or any row is read
        survey_rows = [r for r in EX.read_rows(a.rows) if r["dataset"] == SOURCE]
        from fedsift import fits as entries
        from fedsift.data import brfss2025
        xpt_path, xpt_sha = extract_xpt(a.zip, a.out)
        if xpt_sha != BRFSS2025_XPT_SHA256:
            raise SystemExit(f"the extracted {XPT_MEMBER}'s SHA-256 differs from {BRFSS2025_XPT_SHA256}")
        table = brfss2025.build_table(brfss2025.read_columns(xpt_path))
        encoded = brfss2025.encode(table)
        rows, vectors = score(survey_rows, table, lambda m: brfss2025.score_model(table, encoded, m),
                              lambda row: model_of(row, entries.load_split))
        write_scored(a.out, rows, vectors, table, xpt_sha, zip_sha=zip_sha, new_dir=False)
        print(json.dumps({"scored": len(rows), "out": str(a.out), "zip_sha256": zip_sha, "xpt_sha256": xpt_sha}))
        return 0
    survey_rows = [r for r in EX.read_rows(a.rows) if r["dataset"] == SOURCE]
    design_file = evaluation_seeds.design_checked(a.design)
    rows, vectors, labels, groups, manifest = load_scored(a.scored)
    results = analyze_external(rows, survey_rows, vectors, labels, groups, design_file,
                          evaluation_seeds.bootstrap_seed(seed_root, D, "record_group"))
    results["exploratory"] = exploratory_2025(rows, manifest)
    results["inputs"] = dict(scored=manifest, survey_rows_sha256=EX.sha256_file(a.rows),
                             seed_string=evaluation_seeds.bootstrap_seed_string(seed_root, D, "record_group"))
    out = Path(a.out)
    out.mkdir(parents=False, exist_ok=False)
    with open(out / "results_brfss2025.json", "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(AN._clean(results), sort_keys=True, indent=1) + "\n")
    print(json.dumps({"out": str(out), "sha256": EX.sha256_file(out / "results_brfss2025.json")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
