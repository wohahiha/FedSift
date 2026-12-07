"""Statistics of the evaluation (paper Section 5.2): pure functions without file input or output.

Every family, minimum lead, budget and threshold comes from protocol or from the evaluation design file the caller
passes in.

  block aggregation   per block, for each noise draw and repetition, the out-of-fold predictions of the five outer
                      folds are pooled (log loss and Brier score: the record-weighted mean of the fold values; ranked
                      and threshold metrics: computed on the pooled predictions and the pooled confusion counts, each
                      fold model at its own threshold); then the mean over repetitions; then the mean over the draws of
                      a method with three noise draws. Predictions are never averaged over draws. On the 2025 survey
                      every fold model scores the same respondents, and a block's metric is the mean over its fold
                      models (pool="fold_mean").
  failure scoring     a failed fit has probability 1e-7 on the true class for every test record of its fold: log loss
                      16.11809565095832, Brier score 1, every record misranked; its threshold metrics follow from those
                      predictions (every positive below and every negative at or above 0.5: tp = tn = 0). A failed draw
                      is scored the same way and averaged, never dropped.
  divergent fit       test log loss above the fold's loss of a constant prediction at the training prevalence
                      (constant_predictor_loss).
  pass conditions     pass_conditions: the four conditions of a comparison of FedSift with one comparison method, and the
                      non-inferiority bound for a comparison method near the ceiling (nc_bound).
  Holm                Holm (1979) step-down at P.ALPHA: holm.
  intervals           paired block t intervals (paired_t_one_sided); the stratified record-group bootstrap with the same
                      draws for every method, block, repetition and fold (record_group_bootstrap, group_multiplicities,
                      ranked_bootstrap); simultaneous max-|t| intervals over the protocol's sets (max_t_simultaneous).
  ablations           the mechanism verdicts at the minimum lead and the failure sign test: ablation_verdicts, module_labels.
  consent scenarios   the one-sided upper bounds under non-random consent: consent_scenario_bounds.
  reporting level     reporting_level: the strongest statement a (dataset, epsilon) cell supports.
  calibration         observed-to-expected ratio, calibration intercept (slope fixed at 1) and calibration slope
                      (Section 3.3), computed by data.brfss2025.calibration.

Record-group bootstrap. Each resample draws, within every stratum, as many groups as the stratum holds, uniformly with
replacement; every record of a drawn group gets the group's multiplicity, and a record-level column's resampled value is
the multiplicity-weighted mean. Strata are fixed per group (a group in two strata is refused). The draws of resample
batch k come from numpy.random.default_rng([seed, k]) in a fixed order (strata ascending, then resamples), so every
caller regenerates the same draws for every method, block, repetition and fold. Pointwise interval: the 2.5% and 97.5%
quantiles (numpy's default linear interpolation). Simultaneous interval (max-|t|): with s_j the bootstrap SD of member
j, c is the (1 - ALPHA) quantile over resamples of max_j |theta*_bj - theta_j| / s_j, and the interval is
theta_j +/- c s_j (a member with s_j = 0 is degenerate at theta_j and is left out of the maximum).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as _stats

from . import protocol as P

STATS_SCHEMA = "fedsift-statistics"
PROBABILITY_FLOOR = 1e-7                       # log-loss clip (Section 3.3) and a failed fit's true-class probability
FAILED_THRESHOLD = 0.5                         # a failed fit's predictions classify every record wrongly at 0.5
BOOTSTRAP_BATCH = 64                           # resamples per generator batch; changing it changes the draws
EVIDENCE_LABEL = "internal repeated evaluation on previously studied records"   # results on the four datasets
BRFSS2025_LABEL = "untouched; temporal external validation"                     # results on the 2025 survey
SCOPE_LABEL = "also holds over resampled records"                               # simultaneous interval below 0
SCOPE_LABEL_BRFSS2025 = "also holds over resampled 2025 respondents"            # the same on the 2025 survey
DECISION_CURVE_STEP = 0.01                     # exploratory reporting resolution over P.DECISION_CURVE_RANGE
LINEAR_METRICS = ("log_loss", "brier")
COUNT_METRICS = ("recall", "specificity", "precision", "f1", "balanced_accuracy")
RANKED_METRICS = ("auroc", "average_precision")
LOWER_IS_BETTER = frozenset({"log_loss", "brier"})
SECONDARY_CHECKS = {"auroc": P.SECONDARY_AUROC_MIN_DIFF, "recall": P.SECONDARY_RECALL_MIN_DIFF}


# ---------------------------------------------------------------------------
# Tests and corrections
# ---------------------------------------------------------------------------

def holm(pvalues, alpha=P.ALPHA):
    """Holm's step-down procedure over one family: {member: (adjusted p, reject)}. Ties are ordered by the member's
    string form (the adjusted values of tied members are equal, so the order changes no result)."""
    items = sorted(pvalues.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
    m, running, out = len(items), 0.0, {}
    for i, (member, p) in enumerate(items):
        p = float(p)
        if not 0.0 <= p <= 1.0 or math.isnan(p):
            raise ValueError(f"p-value {p!r} of {member!r} is outside [0, 1]")
        running = max(running, min(1.0, (m - i) * p))
        out[member] = (running, running <= alpha)
    return out


def paired_t_one_sided(differences, alternative="less"):
    """Paired block t-test on the differences (claimant minus comparator, or as the caller defines them): the
    one-sided p-value for `alternative` ('less': mean below 0; 'greater': above 0), the two-sided p-value, the two-sided
    (1 - ALPHA) interval and the one-sided (1 - ALPHA) bounds (Student t on n - 1 degrees of freedom). With zero SD the
    p-values are 0 when the mean lies strictly on the alternative's side and 1 otherwise, and the bounds equal the
    mean."""
    d = [float(x) for x in differences]
    if alternative not in ("less", "greater"):
        raise ValueError(f"alternative {alternative!r}")
    n = len(d)
    if n < 2:
        raise ValueError("a paired t-test needs at least two blocks")
    if not all(math.isfinite(x) for x in d):
        raise ValueError("a block difference is not finite")
    mean = math.fsum(d) / n
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    df = n - 1
    t2 = float(_stats.t.ppf(1 - P.ALPHA / 2, df))
    t1 = float(_stats.t.ppf(1 - P.ALPHA, df))
    if se == 0.0:
        t = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        side = mean < 0.0 if alternative == "less" else mean > 0.0
        p_one, p_two = (0.0 if side else 1.0), (0.0 if mean != 0.0 else 1.0)
    else:
        t = mean / se
        p_one = float(_stats.t.cdf(t, df)) if alternative == "less" else float(_stats.t.sf(t, df))
        p_two = float(min(1.0, 2.0 * _stats.t.sf(abs(t), df)))
    return dict(n=n, mean=mean, sd=sd, se=se, t=t, df=df, alternative=alternative, p=p_one, p_two_sided=p_two,
                ci_low=mean - t2 * se, ci_high=mean + t2 * se, upper_one_sided=mean + t1 * se,
                lower_one_sided=mean - t1 * se)


def nc_bound(differences, half_delta_m):
    """Non-inferiority within the minimum lead: the one-sided (1 - ALPHA) upper block bound of d (claimant minus
    comparator log loss) at or below +half_delta_m; unadjusted."""
    t = paired_t_one_sided(differences, "less")
    return dict(mean=t["mean"], upper_one_sided=t["upper_one_sided"], margin=float(half_delta_m),
                holds=t["upper_one_sided"] <= float(half_delta_m))


def sign_test_greater(n_plus, n_minus):
    """One-sided exact sign test on discordant units (the ablation failure test): P(X >= n_plus),
    X ~ Binomial(n_plus + n_minus, 1/2); 1 when there is no discordant unit."""
    n = int(n_plus) + int(n_minus)
    if n == 0:
        return 1.0
    return float(_stats.binomtest(int(n_plus), n, 0.5, alternative="greater").pvalue)


# ---------------------------------------------------------------------------
# Fits, folds and blocks
# ---------------------------------------------------------------------------

def constant_predictor_loss(test_records, test_positives, train_positive_rate):
    """Log loss on a test fold of the constant predictor at the training-side positive rate, the reference of a
    divergent run; probabilities clipped to [1e-7, 1 - 1e-7] as in every log loss (Section 3.3)."""
    q = min(max(float(train_positive_rate), PROBABILITY_FLOOR), 1.0 - PROBABILITY_FLOOR)
    n, k = int(test_records), int(test_positives)
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"test fold of {n} records with {k} positives")
    return -(k * math.log(q) + (n - k) * math.log1p(-q)) / n


def is_divergent(log_loss, constant_loss):
    """A run is divergent when its test log loss exceeds the constant predictor's."""
    return float(log_loss) > float(constant_loss)


def failed_predictions(labels):
    """A failed fit's predictions: probability 1e-7 on the true class for every record."""
    y = np.asarray(labels, dtype=np.int64)
    return np.where(y == 1, PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)


def record_losses(labels, probabilities):
    """Per-record log loss with probabilities clipped to [1e-7, 1 - 1e-7] (Section 3.3)."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.clip(np.asarray(probabilities, dtype=np.float64), PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    return -(y * np.log(p) + (1.0 - y) * np.log1p(-p))


def record_brier(labels, probabilities):
    """Per-record squared difference between the probability and the label (Brier score terms)."""
    y = np.asarray(labels, dtype=np.float64)
    return (np.asarray(probabilities, dtype=np.float64) - y) ** 2


def scored(row, metric):
    """A fit's value of a linear metric; a failed fit scores the clipped maximum (protocol.FAILED_FIT_*)."""
    if row["status"] == "failed":
        return P.FAILED_FIT_LOG_LOSS if metric == "log_loss" else P.FAILED_FIT_BRIER
    if row["status"] != "completed":
        raise ValueError(f"status {row['status']!r}")
    value = row[metric]
    if value is None or not math.isfinite(float(value)):
        raise ValueError(f"completed fit {row.get('task_id')} has no finite {metric}")
    return float(value)


def counts_of(row):
    """(tp, fn, tn, fp) of a fit at its primary threshold; a failed fit misclassifies every record."""
    if row["status"] == "failed":
        pos, n = int(row["test_positives"]), int(row["test_records"])
        return 0, pos, 0, n - pos
    return tuple(int(row[k]) for k in ("tp", "fn", "tn", "fp"))


def count_metrics(tp, fn, tn, fp):
    """Recall, specificity, precision, F1 and balanced accuracy from confusion counts (Section 3.3)."""
    pos, neg = tp + fn, tn + fp
    return dict(recall=tp / pos if pos else None, specificity=tn / neg if neg else None,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
                balanced_accuracy=(tp / pos + tn / neg) / 2 if pos and neg else None)


def ranked_metrics(labels, probabilities):
    """AUROC (average ranks) and average precision, the package's arithmetic (evaluation.binary_metrics)."""
    from . import evaluation as EV
    m = EV.binary_metrics(np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64), 0.5)
    return dict(auroc=m["auroc"], average_precision=m["average_precision"])


def calibration(labels, probabilities):
    """Observed-to-expected ratio, calibration intercept (slope fixed at 1) and calibration slope (Section 3.3),
    computed by data.brfss2025.calibration."""
    from .data import brfss2025
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=np.float64)
    oe = float(y.sum() / p.sum())
    try:
        with np.errstate(all="ignore"):
            out = brfss2025.calibration(y, p)
    except np.linalg.LinAlgError:
        out = None
    if out is None or not all(math.isfinite(out[k]) for k in ("calibration_intercept", "calibration_slope")):
        # the logistic recalibration has no finite maximum (for example a failed fit, every record misranked with
        # probability 1e-7 on its true class): intercept and slope are reported as None
        return dict(oe_ratio=oe, calibration_intercept=None, calibration_slope=None)
    return dict(oe_ratio=out["observed_to_expected"], calibration_intercept=out["calibration_intercept"],
                calibration_slope=out["calibration_slope"])


def slope_gap(a, b):
    """Block differences |slope(a) - 1| - |slope(b) - 1| of the calibration slope, or None when a block's slope
    is not estimable."""
    if set(a) != set(b) or any(v is None for v in list(a.values()) + list(b.values())):
        return None
    return paired({k: abs(v - 1.0) for k, v in a.items()}, {k: abs(v - 1.0) for k, v in b.items()})


def slope_comparison(gaps):
    """Calibration-slope comparison: holds when the one-sided (1 - ALPHA) upper bound of the paired block
    difference of |slope - 1| lies below 0; None when a slope is not estimable."""
    if gaps is None:
        return dict(holds=None, test=None, reason="a calibration slope is not estimable in some block")
    t = paired_t_one_sided(gaps, "less")
    return dict(holds=t["upper_one_sided"] < 0, test=t)


def net_benefit(labels, probabilities, thresholds):
    """Decision-curve net benefit TP/n - FP/n * t / (1 - t) at each threshold (exploratory)."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        out.append(tp / n - fp / n * t / (1.0 - t))
    return out


def decision_thresholds():
    """The decision-curve thresholds over protocol.DECISION_CURVE_RANGE in steps of DECISION_CURVE_STEP."""
    lo, hi = P.DECISION_CURVE_RANGE
    k = int(round((hi - lo) / DECISION_CURVE_STEP))
    return [round(lo + i * DECISION_CURVE_STEP, 10) for i in range(k + 1)]


def _design_dataset(dataset):
    """The dataset whose design a row follows: 2025 survey rows are Survey fits."""
    return "survey" if dataset == P.BRFSS2025 else dataset


def expected_units(dataset, arm):
    """(draws, reps) of one arm's block on one dataset; BRFSS 2025 rows are Survey fits."""
    d = _design_dataset(dataset)
    reps = P.LR_REPS if d in P.LR_DATASETS else (None,)
    return tuple(range(P.draws(d, arm))), reps


def _group_units(rows, dataset, arm):
    """{block: {(draw, rep): {fold: row}}} of one arm's rows, refusing a duplicate, a foreign row or an incomplete
    block (a node that never ran is missing; a failed node has a row)."""
    draws, reps = expected_units(dataset, arm)
    blocks = {}
    for r in rows:
        if r["arm"] != arm or r["dataset"] != dataset:
            raise ValueError(f"row of {r['dataset']}/{r['arm']} in the rows of {dataset}/{arm}")
        key = (int(r["draw"]), r["rep"])
        cell = blocks.setdefault(int(r["block"]), {}).setdefault(key, {})
        if int(r["fold"]) in cell:
            raise ValueError(f"two rows for {dataset}/{arm} block {r['block']} draw {r['draw']} rep {r['rep']} "
                             f"fold {r['fold']}")
        cell[int(r["fold"])] = r
    missing = []
    for b, units in sorted(blocks.items()):
        for draw in draws:
            for rep in reps:
                folds = units.get((draw, rep), {})
                missing += [(b, draw, rep, f) for f in P.OUTER_FOLDS if f not in folds]
        extra = set(units) - {(dr, rp) for dr in draws for rp in reps}
        if extra:
            raise ValueError(f"{dataset}/{arm} block {b}: unexpected draw or repetition {sorted(map(str, extra))}")
    if missing:
        raise ValueError(f"{dataset}/{arm}: {len(missing)} formal fits missing, first {missing[:5]}")
    return blocks


def _mean(values):
    return math.fsum(values) / len(values)


def block_losses(rows, metric="log_loss", pool="records"):
    """Block values of a linear metric (log loss or Brier) of one arm in one cell, with failure scoring and draw
    averaging. rows: the formal rows of one dataset, item, budget, scenario and arm (every block complete). pool
    'records': the folds pooled by test records; 'fold_mean' (2025 survey): the mean over the fold models. Returns
    dict(values={block: value}, fits, failed, divergent)."""
    if metric not in LINEAR_METRICS:
        raise ValueError(f"block_losses takes {LINEAR_METRICS}, not {metric}")
    if not rows:
        raise ValueError("no rows")
    dataset, arm = rows[0]["dataset"], rows[0]["arm"]
    blocks = _group_units(rows, dataset, arm)
    values = {}
    for b, units in sorted(blocks.items()):
        per_draw = []
        for draw in sorted({k[0] for k in units}):
            per_rep = []
            for (dr, rep), folds in sorted(units.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None
                                                                            else kv[0][1])):
                if dr != draw:
                    continue
                fs = [folds[f] for f in P.OUTER_FOLDS]
                if pool == "records":
                    w = [int(r["test_records"]) for r in fs]
                    per_rep.append(math.fsum(wi * scored(r, metric) for wi, r in zip(w, fs)) / sum(w))
                elif pool == "fold_mean":
                    per_rep.append(_mean([scored(r, metric) for r in fs]))
                else:
                    raise ValueError(f"pool {pool!r}")
            per_draw.append(_mean(per_rep))
        values[b] = _mean(per_draw)
    return dict(values=values, fits=len(rows), failed=sum(r["status"] == "failed" for r in rows),
                divergent=sum(bool(r["divergent"]) for r in rows if r["status"] == "completed"))


def block_count_metrics(rows, pool="records"):
    """Block values of the threshold metrics (recall, specificity, precision, F1, balanced accuracy): per draw and
    repetition from the pooled confusion counts of the five fold models at their own thresholds, then the mean over
    repetitions and draws; 'fold_mean' (2025 survey) averages the fold models' metrics. {metric: {block: value}}."""
    dataset, arm = rows[0]["dataset"], rows[0]["arm"]
    blocks = _group_units(rows, dataset, arm)
    out = {m: {} for m in COUNT_METRICS}
    for b, units in sorted(blocks.items()):
        per_draw = {m: {} for m in COUNT_METRICS}
        for (draw, rep), folds in units.items():
            fs = [folds[f] for f in P.OUTER_FOLDS]
            if pool == "records":
                tot = [sum(c) for c in zip(*(counts_of(r) for r in fs))]
                vals = count_metrics(*tot)
            else:
                each = [count_metrics(*counts_of(r)) for r in fs]
                vals = {m: (None if any(e[m] is None for e in each) else _mean([e[m] for e in each]))
                        for m in COUNT_METRICS}
            for m in COUNT_METRICS:
                per_draw[m].setdefault(draw, []).append(vals[m])
        for m in COUNT_METRICS:
            draws = [v for v in per_draw[m].values()]
            if any(x is None for v in draws for x in v):
                out[m][b] = None
            else:
                out[m][b] = _mean([_mean(v) for v in draws])
    return out


def pooled_unit(fold_arrays):
    """Concatenate one (block, draw, repetition) unit's five fold arrays: fold_arrays is a list of dicts with
    row_ids, labels, probabilities, threshold (a failed fold carries probabilities from failed_predictions and
    threshold FAILED_THRESHOLD). Returns dict(row_ids, labels, probabilities, predicted)."""
    ids = np.concatenate([np.asarray(a["row_ids"], dtype=np.int64) for a in fold_arrays])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("a record appears in two test folds of one unit")
    order = np.argsort(ids, kind="stable")
    y = np.concatenate([np.asarray(a["labels"], dtype=np.int64) for a in fold_arrays])[order]
    p = np.concatenate([np.asarray(a["probabilities"], dtype=np.float64) for a in fold_arrays])[order]
    pred = np.concatenate([np.asarray(a["probabilities"], dtype=np.float64) >= float(a["threshold"])
                           for a in fold_arrays])[order]
    return dict(row_ids=ids[order], labels=y, probabilities=p, predicted=pred)


def unit_metrics(unit, sensitivity=None):
    """Ranked metrics, calibration and the pooled threshold metrics of one pooled unit; with sensitivity (a pooled
    boolean 'predicted' vector at each fold's sensitivity-grid threshold) also recall and specificity there."""
    y, p = unit["labels"], unit["probabilities"]
    out = dict(ranked_metrics(y, p))
    out.update(calibration(y, p))
    if sensitivity is not None:
        tp = int(np.sum(sensitivity & (y == 1)))
        tn = int(np.sum(~sensitivity & (y == 0)))
        out["sensitivity_recall"] = tp / int(np.sum(y == 1))
        out["sensitivity_specificity"] = tn / int(np.sum(y == 0))
    return out


def average_units(unit_values):
    """{block: {(draw, rep): {metric: value}}} -> {metric: {block: mean over repetitions, then over draws}}."""
    out = {}
    for b, units in sorted(unit_values.items()):
        metrics = sorted({m for v in units.values() for m in v})
        for m in metrics:
            by_draw = {}
            for (draw, rep), v in units.items():
                by_draw.setdefault(draw, []).append(v[m])
            out.setdefault(m, {})[b] = (None if any(x is None for v in by_draw.values() for x in v)
                                        else _mean([_mean(v) for _, v in sorted(by_draw.items())]))
    return out


def paired(a, b):
    """Block-paired differences a - b over the common blocks (block values dicts); refuses unequal block sets."""
    if set(a) != set(b):
        raise ValueError(f"block sets differ: {sorted(set(a) ^ set(b))[:5]}")
    return [a[k] - b[k] for k in sorted(a)]


# ---------------------------------------------------------------------------
# One comparison family: the four pass conditions and non-inferiority
# ---------------------------------------------------------------------------

def _half(half_delta_m, dataset):
    """The minimum lead of a dataset from a number or a {dataset: value} dict."""
    return float(half_delta_m[dataset] if isinstance(half_delta_m, dict) else half_delta_m)


def pass_conditions(contrast_rows, half_delta_m, family):
    """The verdicts of one comparison family of protocol.families() (Section 5.2). For log loss four keys hold the
    four pass conditions: 'significant' (the Holm-corrected one-sided paired t-test rejects), 'lead_reached' (a mean
    lead of at least the minimum lead), 'no_excess_failures' (no failed FedSift run on the dataset, 'no_failed_fits',
    and no more divergent runs than the comparison method, 'divergence_within_comparator') and
    'secondary_checks_pass' (the AUROC and recall checks in force). 'ni' is the non-inferiority bound and
    'non_inferior' is non-inferiority together with conditions 3 and 4. The Brier-score family checks 'significant'
    alone.
    contrast_rows: {contrast (dataset, epsilon, claimant, comparator): dict(
        log_loss=[block d], brier=[block d]  (claimant minus comparator, paired by block),
        nc=bool                              (the comparator is near the ceiling in this cell, from the design file),
        claimant_failed=int                  (failed claimant formal fits of the dataset at every budget),
        claimant_divergent=int, comparator_divergent=int, comparator_failed=int   (this cell),
        auroc=float, recall=float            (mean block differences, claimant minus comparator),
        checks={"auroc": bool, "recall": bool}   (the checks in force: both on Clinical, Survey and the 2025
                                                   survey; the design file's retained checks on Pima and Debrecen))}
    half_delta_m: the minimum lead, a number or {dataset: value}. The members must equal the family's exactly.
    Holm runs over the members that stay in the family: every member when family['nc'] == 'stays' (a near-ceiling
    comparator adds statements and stays in the family), otherwise the members whose comparator is not near the
    ceiling."""
    members = tuple(family["members"])
    if set(contrast_rows) != set(members) or len(contrast_rows) != len(members):
        raise ValueError(f"family {family['name']}: contrasts differ from its {len(members)} members")
    endpoint = family["endpoint"]
    tests = {c: paired_t_one_sided(contrast_rows[c][endpoint], "less") for c in members}
    leaves = family["nc"] == "leaves_cell"
    in_family = tuple(c for c in members if not (leaves and contrast_rows[c]["nc"]))
    adjusted = holm({c: tests[c]["p"] for c in in_family}) if in_family else {}
    out = {}
    for c in members:
        row, t = contrast_rows[c], tests[c]
        half = _half(half_delta_m, c[0])
        v = dict(contrast=c, endpoint=endpoint, test=t, nc=bool(row["nc"]), in_holm_family=c in adjusted,
                 holm_adjusted_p=adjusted[c][0] if c in adjusted else None,
                 significant=adjusted[c][1] if c in adjusted else None)
        if endpoint == "log_loss":
            v["lead_reached"] = -t["mean"] >= half
            v["lead_threshold"] = half
            v["no_failed_fits"] = int(row["claimant_failed"]) == 0
            v["divergence_within_comparator"] = int(row["claimant_divergent"]) <= int(row["comparator_divergent"])
            v["no_excess_failures"] = v["no_failed_fits"] and v["divergence_within_comparator"]
            checks = {}
            for m, bound in SECONDARY_CHECKS.items():
                value = row[m]
                passed = value is not None and value >= bound
                checks[m] = dict(mean_difference=value, minimum=bound, in_force=bool(row["checks"][m]),
                                 passed=passed)
            v["secondary_checks"] = checks
            v["secondary_checks_pass"] = all(ch["passed"] for ch in checks.values() if ch["in_force"])
            ni = nc_bound(row["log_loss"], half)
            v["ni"] = ni
            v["superior"] = (bool(v["significant"]) and v["lead_reached"] and v["no_excess_failures"]
                             and v["secondary_checks_pass"])
            # non-inferior, with conditions 3 and 4
            v["non_inferior"] = ni["holds"] and v["no_excess_failures"] and v["secondary_checks_pass"]
            v["comparator_flag"] = dict(failed=int(row["comparator_failed"]),
                                        divergent=int(row["comparator_divergent"]),
                                        flagged=int(row["comparator_failed"]) + int(row["comparator_divergent"]) > 0)
            # a comparison passes with all four conditions; a near-ceiling comparator outside the Holm family passes
            # with non-inferiority and conditions 3 and 4
            v["meets_rule"] = v["non_inferior"] if (leaves and v["nc"]) else v["superior"]
        out[c] = v
    return dict(family=family["name"], endpoint=endpoint, members=out, holm_members=list(in_family),
                cells=_cells_of(family, out))


def _cells_of(family, verdicts):
    """Per (dataset, epsilon) cell: whether every member passes (log loss) or every Brier test is significant (Brier score)."""
    cells = {}
    for c, v in verdicts.items():
        key = (c[0], c[1])
        ok = v.get("meets_rule") if v["endpoint"] == "log_loss" else bool(v["significant"])
        cells.setdefault(key, []).append(bool(ok))
    return {k: all(v) for k, v in sorted(cells.items())}


# ---------------------------------------------------------------------------
# Record-group bootstrap and simultaneous intervals
# ---------------------------------------------------------------------------

def _group_index(groups, strata):
    """(record -> group index, group -> stratum index, group count); refuses a group in two strata."""
    g = np.asarray(groups)
    s = np.asarray(strata)
    if g.ndim != 1 or s.shape != g.shape:
        raise ValueError("groups and strata must be 1-D arrays of the records")
    ids, member = np.unique(g, return_inverse=True)
    gs = np.full(len(ids), -1, dtype=np.int64)
    s_ids, s_index = np.unique(s, return_inverse=True)
    for i, k in zip(member, s_index):
        if gs[i] == -1:
            gs[i] = k
        elif gs[i] != k:
            raise ValueError(f"group {ids[i]!r} lies in two strata")
    return member, gs, len(ids)


def group_multiplicities(groups, strata, seed, resamples=P.BOOTSTRAP_RESAMPLES, batch=BOOTSTRAP_BATCH):
    """Yield (start, M, member): M (b x G) the group multiplicities of resamples start .. start + b - 1, member the
    record -> group index. Within each stratum (ascending) every resample draws the stratum's group count uniformly
    with replacement; batch k uses numpy.random.default_rng([seed, k])."""
    member, gs, n_groups = _group_index(groups, strata)
    strata_groups = [np.flatnonzero(gs == k) for k in range(int(gs.max()) + 1)]
    seed = int(seed)
    if seed < 0:
        raise ValueError("the bootstrap seed is a non-negative integer")
    for k, start in enumerate(range(0, int(resamples), int(batch))):
        stop = min(start + int(batch), int(resamples))
        rng = np.random.default_rng([seed, k])
        m = np.zeros((stop - start, n_groups), dtype=np.int64)
        for sg in strata_groups:
            if len(sg) == 0:
                continue
            draws = rng.integers(0, len(sg), size=(stop - start, len(sg)))
            for row in range(stop - start):
                m[row, sg] += np.bincount(draws[row], minlength=len(sg))
        yield start, m, member


def record_group_bootstrap(predictions, groups, strata, seed, resamples=P.BOOTSTRAP_RESAMPLES):
    """Record-group bootstrap of record-level linear columns. predictions: (records,) or (records,
    columns) values whose record-weighted mean is the estimate (for log loss: each record's loss difference already
    averaged over blocks, repetitions and draws). Returns dict(effect, low, high, sd, draws (resamples x columns),
    groups, resamples, seed)."""
    values = np.asarray(predictions, dtype=np.float64)
    one = values.ndim == 1
    values = values[:, None] if one else values
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("predictions must be finite record-level values")
    if len(values) != len(np.asarray(groups)):
        raise ValueError("predictions and groups differ in length")
    draws = np.empty((int(resamples), values.shape[1]), dtype=np.float64)
    totals = counts = None
    n_groups = 0
    for start, m, member in group_multiplicities(groups, strata, seed, resamples):
        if totals is None:
            n_groups = m.shape[1]
            totals = np.zeros((n_groups, values.shape[1]), dtype=np.float64)
            np.add.at(totals, member, values)
            counts = np.bincount(member, minlength=n_groups).astype(np.float64)
        draws[start:start + len(m)] = (m @ totals) / (m @ counts)[:, None]
    effect = values.mean(axis=0)
    low, high = np.quantile(draws, [P.ALPHA / 2, 1 - P.ALPHA / 2], axis=0)
    sd = draws.std(axis=0, ddof=1)
    if one:
        return dict(effect=float(effect[0]), low=float(low[0]), high=float(high[0]), sd=float(sd[0]),
                    draws=draws[:, 0], groups=n_groups, resamples=int(resamples), seed=int(seed))
    return dict(effect=effect, low=low, high=high, sd=sd, draws=draws, groups=n_groups, resamples=int(resamples),
                seed=int(seed))


def _weighted_ranked(order_y, order_p, w):
    """AUROC (ties at half) and average precision of predictions sorted by descending probability, with record
    weights w (b x n, in the same order)."""
    pos = (order_y == 1)
    wp = w * pos
    wn = w * (~pos)
    total_p = wp.sum(axis=1)
    total_n = wn.sum(axis=1)
    # tie blocks of equal probability (descending order)
    boundary = np.r_[np.flatnonzero(np.diff(order_p) != 0), len(order_p) - 1]
    cp = np.cumsum(wp, axis=1)[:, boundary]
    cn = np.cumsum(wn, axis=1)[:, boundary]
    dp = np.diff(np.c_[np.zeros(len(w)), cp], axis=1)
    dn = np.diff(np.c_[np.zeros(len(w)), cn], axis=1)
    before_n = cn - dn                              # negatives strictly above each tie block
    # AUROC = P(score_pos > score_neg) + 0.5 P(tie): positives in a block beat every negative below the block
    below_n = total_n[:, None] - cn
    auc = (dp * below_n + 0.5 * dp * dn).sum(axis=1) / (total_p * total_n)
    precision = cp / np.maximum(cp + cn, 1e-300)
    ap = (dp * precision).sum(axis=1) / total_p
    del before_n
    return auc, ap


def ranked_bootstrap(units, groups_of_rows, strata_of_rows, seed, resamples=P.BOOTSTRAP_RESAMPLES):
    """Pointwise record-group resampling of the per-unit ranked and threshold metrics (recomputed per unit on the
    resampled predictions with each model's fixed threshold, then averaged). units: {name: list of pooled
    units (pooled_unit), each covering the same records}, the list of one arm's (block, draw, repetition) units in the
    order the arm averages them (equal weights). groups_of_rows / strata_of_rows: the group and stratum of each record
    in ascending row-id order (the order of a pooled unit). Returns {name: {metric: (resamples,) array}} of the arm's
    resampled mean over its units; metrics auroc, average_precision, recall, specificity."""
    prepared = {}
    for name, us in units.items():
        prepared[name] = []
        for u in us:
            order = np.argsort(-u["probabilities"], kind="stable")
            prepared[name].append((order, u["labels"][order], u["probabilities"][order], u["predicted"][order]))
    out = {name: {m: np.empty(int(resamples)) for m in ("auroc", "average_precision", "recall", "specificity")}
           for name in units}
    for start, m, member in group_multiplicities(groups_of_rows, strata_of_rows, seed, resamples):
        w_records = m[:, member].astype(np.float64)
        stop = start + len(m)
        for name, us in prepared.items():
            acc = {k: np.zeros(len(m)) for k in out[name]}
            for order, y, p, pred in us:
                w = w_records[:, order]
                auc, ap = _weighted_ranked(y, p, w)
                pos = y == 1
                rec = (w * (pos & pred)).sum(axis=1) / (w * pos).sum(axis=1)
                spec = (w * (~pos & ~pred)).sum(axis=1) / (w * ~pos).sum(axis=1)
                acc["auroc"] += auc
                acc["average_precision"] += ap
                acc["recall"] += rec
                acc["specificity"] += spec
            for k in acc:
                out[name][k][start:stop] = acc[k] / len(us)
    return out


def max_t_simultaneous(estimates, members):
    """Simultaneous (1 - ALPHA) max-|t| intervals over exactly `members` (protocol.simultaneous_interval_sets()):
    estimates {member: dict(effect, draws)} from one record-group bootstrap (the same resamples for every member).
    Returns dict(critical, intervals {member: (low, high)}, below_zero {member: bool}, members)."""
    members = tuple(members)
    if set(estimates) != set(members):
        raise ValueError("the simultaneous set differs from the protocol's members")
    effect = np.array([float(estimates[k]["effect"]) for k in members])
    draws = np.column_stack([np.asarray(estimates[k]["draws"], dtype=np.float64) for k in members])
    sd = draws.std(axis=0, ddof=1)
    live = sd > 0
    if np.any(live):
        tmax = np.max(np.abs(draws[:, live] - effect[live]) / sd[live], axis=1)
        critical = float(np.quantile(tmax, 1 - P.ALPHA))
    else:
        critical = 0.0
    intervals, below = {}, {}
    for j, k in enumerate(members):
        lo, hi = effect[j] - critical * sd[j], effect[j] + critical * sd[j]
        intervals[k] = (float(lo), float(hi))
        below[k] = bool(hi < 0)
    return dict(critical=critical, intervals=intervals, below_zero=below, members=list(members))


# ---------------------------------------------------------------------------
# Mechanism verdicts of the ablations
# ---------------------------------------------------------------------------

def ablation_verdicts(rows, family):
    """One ablation family (protocol.family('ablation_loss') or family('ablation_failure')), Section 5.2.
    ablation_loss rows: {(module, dataset, epsilon): dict(diffs=[block d], half=the dataset's minimum lead)},
      d_b = loss(ablated, b) - loss(FedSift, b); two-sided t-test, Holm over the family; contributes: significant,
      mean d > 0 and d >= half; harms: significant, mean d < 0 and -d >= half; small harm: significant and
      0 < -d < half.
    ablation_failure rows: {(module, dataset): dict(units=[(ablated_bad, claimant_bad, d or None)], half)}, one unit per
      (block, budget): bad = a failed or divergent formal fit in the unit; d = loss(FedSift) - loss(ablated) on a unit
      where neither is bad (None otherwise). One-sided exact sign test on the discordant units, Holm over the family;
      prevents failures: significant and the one-sided upper bound of d over the clean units <= +half."""
    members = tuple(family["members"])
    if set(rows) != set(members) or len(rows) != len(members):
        raise ValueError(f"{family['name']}: rows differ from the family's {len(members)} members")
    out = {}
    if family["name"] == "ablation_loss":
        tests = {k: paired_t_one_sided(rows[k]["diffs"], "greater") for k in members}
        adjusted = holm({k: tests[k]["p_two_sided"] for k in members})
        for k in members:
            t, half = tests[k], float(rows[k]["half"])
            sig = adjusted[k][1]
            mean = t["mean"]
            if sig and mean > 0 and mean >= half:
                verdict = "contributes"
            elif sig and mean < 0 and -mean >= half:
                verdict = "harms"
            elif sig and mean < 0:
                verdict = "small harm below Delta_m/2"
            else:
                verdict = "no detected effect"
            out[k] = dict(member=k, mean=mean, test=t, half=half, holm_adjusted_p=adjusted[k][0], significant=sig,
                          verdict=verdict)
        return dict(family=family["name"], members=out)
    if family["name"] == "ablation_failure":
        counts = {}
        for k in members:
            units = rows[k]["units"]
            n_plus = sum(1 for a, c, _ in units if a and not c)
            n_minus = sum(1 for a, c, _ in units if c and not a)
            clean = [d for a, c, d in units if not a and not c]
            counts[k] = (n_plus, n_minus, clean)
        adjusted = holm({k: sign_test_greater(*counts[k][:2]) for k in members})
        for k in members:
            n_plus, n_minus, clean = counts[k]
            half = float(rows[k]["half"])
            ni = nc_bound(clean, half) if len(clean) >= 2 else dict(mean=None, upper_one_sided=None, margin=half,
                                                                   holds=False)
            prevents = adjusted[k][1] and ni["holds"]
            out[k] = dict(member=k, discordant_ablated_only=n_plus, discordant_claimant_only=n_minus,
                          p=sign_test_greater(n_plus, n_minus), holm_adjusted_p=adjusted[k][0],
                          significant=adjusted[k][1], clean_units=len(clean), ni=ni, prevents_failures=prevents)
        return dict(family=family["name"], members=out)
    raise ValueError(f"{family['name']} is not an ablation family")


def module_labels(loss_verdicts, failure_verdicts):
    """Per mechanism the reporting label (protocol.module_label): contribution settings are the loss-route
    contribution cells (dataset, epsilon) plus one setting (dataset, 'all budgets') per failure-route prevention;
    harm cells are the loss-route harms. Also the cells by verdict and the mean effect over the mechanism's cells.
    objective2_met is True when every mechanism is 'supported'."""
    modules = list(P.ABLATION_MODULES) + ([P.GRADIENT_SCALING_MODULE] if P.INCLUDE_GRADIENT_SCALING_ABLATION else [])
    out = {}
    for mod in modules:
        loss = {k: v for k, v in loss_verdicts["members"].items() if k[0] == mod}
        fail = {k: v for k, v in failure_verdicts["members"].items() if k[0] == mod}
        contributes = [(k[1], k[2]) for k, v in loss.items() if v["verdict"] == "contributes"]
        prevents = [(k[1], "all budgets") for k, v in fail.items() if v["prevents_failures"]]
        harms = [(k[1], k[2]) for k, v in loss.items() if v["verdict"] == "harms"]
        small = [(k[1], k[2]) for k, v in loss.items() if v["verdict"] == "small harm below Delta_m/2"]
        none = [(k[1], k[2]) for k, v in loss.items() if v["verdict"] == "no detected effect"]
        label = P.module_label(len(contributes) + len(prevents), len(harms))
        out[mod] = dict(label=label, contribution_cells=contributes, failure_route_datasets=prevents,
                        harm_cells=harms, small_harm_cells=small, no_effect_cells=none,
                        mean_effect_over_active_cells=(_mean([v["mean"] for v in loss.values()]) if loss else None))
    return dict(modules=out, objective2_met=all(v["label"] == "supported" for v in out.values()))


# ---------------------------------------------------------------------------
# Bounds under non-random consent
# ---------------------------------------------------------------------------

def consent_scenario_bounds(rows, half_delta_m):
    """Non-random consent (Section 5.2). rows: {(dataset, epsilon): {(scenario, comparator): [block d_s]}},
    d_s = loss(FedSift) - loss(C) under scenario s. Per cell: each bound holds when the one-sided (1 - ALPHA) upper
    block bound of d_s is at most the minimum lead (unadjusted); the cell's statement needs all 16 bounds of the cell
    (protocol.consent_scenario_cells()) to hold; every failed bound is named with d_s and its bound. Each cell is judged on its
    own."""
    cells = P.consent_scenario_cells()
    out = {}
    for cell, bounds in sorted(rows.items()):
        key = (cell[0], float(cell[1]))
        if key not in cells or set(bounds) != set(cells[key]) or len(bounds) != len(cells[key]):
            raise ValueError(f"consent cell {key}: bounds differ from the protocol's {P.SCENARIO_BOUNDS_PER_CELL}")
        half = _half(half_delta_m, key[0])
        results = {}
        for b in cells[key]:
            t = paired_t_one_sided(bounds[b], "less")
            results[b] = dict(scenario=b[0], comparator=b[1], d_s=t["mean"], upper_one_sided=t["upper_one_sided"],
                              margin=half, holds=t["upper_one_sided"] <= half, blocks=t["n"])
        failed = [dict(scenario=v["scenario"], comparator=v["comparator"], d_s=v["d_s"], bound=v["upper_one_sided"])
                  for v in results.values() if not v["holds"]]
        out[key] = dict(bounds=results, sentence_holds=not failed, failed_bounds=failed,
                        sentence=("FedSift stayed within Delta_m/2 of every comparator under the simulated consent "
                                  "biases B1 to B3" if not failed else None))
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def reporting_level(verdicts):
    """The highest reporting level of one (dataset, epsilon) cell.
    verdicts: dict(pc=bool, comparators={comparator: dict(superior=bool, non_inferior=bool, nc=bool)}).
      1  the cell's primary comparison passes (pc);
      2  superior to DP-FedAvg, DP-FedAdam and DP-FedYogi (non-inferior in place of superior for a near-ceiling
         DP comparator) and non-inferior within the minimum lead to Uniform Sift;
      3  superior to some comparators and non-inferior to every other comparator;
      4  non-inferior to every comparator;
      5  none of these."""
    comps = verdicts["comparators"]
    if set(comps) != set(P.NATIVE_ARMS):
        raise ValueError("a cell's verdicts must name the four comparison methods")
    if verdicts["pc"]:
        return 1
    ni = {c: bool(v["non_inferior"] or v["superior"]) for c, v in comps.items()}
    sup = {c: bool(v["superior"]) for c, v in comps.items()}
    level_two = (all(sup[c] or (comps[c]["nc"] and ni[c]) for c in P.SUPERIOR_TO)
                 and all(ni[c] for c in P.NONINFERIOR_TO))
    if level_two:
        return 2
    if any(sup.values()) and all(sup[c] or ni[c] for c in comps):
        return 3
    if all(ni.values()):
        return 4
    return 5


def partial_conjunction(pvalues, alpha=P.ALPHA):
    """Bonferroni partial conjunction (Dror et al. 2017): from n per-dataset p-values, p^{u/n} = (n - u + 1)
    p_(u); k-hat is the largest u whose running maximum of p^{v/n} (v <= u) is at most alpha. Exploratory."""
    p = sorted(float(x) for x in pvalues)
    n = len(p)
    running, k = 0.0, 0
    for u in range(1, n + 1):
        running = max(running, min(1.0, (n - u + 1) * p[u - 1]))
        if running <= alpha:
            k = u
    return k
