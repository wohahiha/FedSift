"""Attacks on trained models: membership inference, attribute reconstruction and malicious clients
(paper Section 5.3).

  membership inference
      Members are the clients' private training records and non-members the records of the outer test
      fold. One record is taken from each record group, members and non-members are balanced within each
      class, and the records are ordered by a keyed digest; alternate records go to the attack-fitting and
      the attack-evaluation halves, which therefore hold disjoint record groups. Two attacks score the
      records: a loss threshold, and a logistic regression on the probability of the true class, the
      predictive entropy and the loss. For logistic regression the target probability is
      ``clip(expit([x, 1] @ w), 1e-7, 1 - 1e-7)``; for the network (Clinical and Survey) it is UniformSift's
      ``predict_probability`` on the prepared inputs, clipped the same way.
  attribute reconstruction (Pima and Debrecen)
      An Adam search, inside the box of the public feature ranges, for inputs whose logistic-regression
      prediction matches the target record's predicted probability.
  malicious clients
      One of the five clients is malicious: it flips its training labels, or it multiplies its released
      message, privacy noise included, by -3. For logistic regression the attack sits in the client step of
      ``clients_lr``, so an attacked fit runs the same training code as a clean one; for the network,
      ``AttackedMLPClient`` applies the same attacks to UniformSift's protected client messages.
      ``paired_loss_increase`` is the per-record loss increase of the attacked fit over the matched clean
      fit, averaged within record groups and then over the groups.

ROC curves and the attack classifier follow scikit-learn 1.7.2 exactly and are written here with numpy and
scipy: ``roc_curve`` with ``drop_intermediate=True``, ``roc_auc_score`` for binary labels, and
``LogisticRegression(solver='liblinear')``, the L2-regularised logistic regression that liblinear solves in
the primal with the trust-region Newton method TRON. The implementation keeps liblinear's regularised
intercept column, its class ordering, its stopping tolerance ``tol * max(min(pos, neg), 1) / l`` and its
summation order; ``exp`` and ``log`` are the C library's (Python's ``math``), and the vector operations are
the BLAS routines liblinear calls (``ddot``, ``daxpy``, ``dscal``, ``dnrm2``, through ``scipy.linalg.blas``).

Attack seeds. ``attack_seed`` hashes [study, purpose, dataset, outer_repeat, outer_fold]; the evaluation
passes its own study string (``seeds.attack_study``).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import blas as _blas
from scipy.special import expit

from .clients_lr import ATTACKS, SIGN_FLIP_FACTOR, digest
from .constants import ATTACK_PURPOSE_INIT, ATTACK_PURPOSE_MEMBERSHIP, ATTACK_PURPOSE_RECORDS

MEMBERSHIP_VARIANTS = ("loss_threshold", "logistic_confidence_entropy_loss")
PROBABILITY_CLIP = 1e-7          # probabilities are clipped to [1e-7, 1 - 1e-7], as for the log loss
MLP_MODEL = "mlp16_tanh"


class AttackError(ValueError):
    """An attack cannot run on the given inputs."""


def attack_seed(data, purpose, study):
    """The integer value of the first 8 hex digits of digest([study, purpose, dataset, outer_repeat, outer_fold])."""
    return int(digest([study, purpose, data["dataset"], data["outer_repeat"], data["outer_fold"]])[:8], 16)


# ---------------------------------------------------------------------------
# ROC curve and AUROC, computed as scikit-learn 1.7.2 computes them
# ---------------------------------------------------------------------------

def _binary_labels(y_true):
    """The labels as a flat array; refuses anything other than 0 and 1."""
    y = np.asarray(y_true).ravel()
    values = set(np.unique(y).tolist())
    if not values <= {0, 1}:
        raise AttackError("ROC labels must be 0 or 1")
    return y


def _binary_clf_curve(y_true, y_score):
    """False and true positive counts at each distinct score, highest score first (scikit-learn's
    ``_binary_clf_curve`` without sample weights, positive label 1)."""
    y_true = _binary_labels(y_true)
    y_score = np.asarray(y_score).ravel()
    if len(y_true) != len(y_score):
        raise AttackError("one score per label is required")
    if not np.all(np.isfinite(y_score)):
        raise AttackError("ROC scores must be finite")
    y_true = y_true == 1
    desc_score_indices = np.argsort(y_score, kind="mergesort")[::-1]
    y_score = y_score[desc_score_indices]
    y_true = y_true[desc_score_indices]
    weight = 1.0
    distinct_value_indices = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]
    tps = np.cumsum(y_true * weight, dtype=np.float64)[threshold_idxs]   # stable_cumsum
    fps = 1 + threshold_idxs - tps
    return fps, tps, y_score[threshold_idxs]


def roc_curve(y_true, y_score):
    """``roc_curve(y_true, y_score)`` with drop_intermediate=True: (fpr, tpr, thresholds)."""
    fps, tps, thresholds = _binary_clf_curve(y_true, y_score)
    if len(fps) > 2:
        optimal_idxs = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps = fps[optimal_idxs]
        tps = tps[optimal_idxs]
        thresholds = thresholds[optimal_idxs]
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[np.inf, thresholds]
    fpr = np.repeat(np.nan, fps.shape) if fps[-1] <= 0 else fps / fps[-1]
    tpr = np.repeat(np.nan, tps.shape) if tps[-1] <= 0 else tps / tps[-1]
    return fpr, tpr, thresholds


def auc(x, y):
    """``sklearn.metrics.auc``: trapezoidal area with the direction check."""
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    if x.shape[0] < 2:
        raise AttackError("at least 2 points are needed to compute an area")
    direction = 1
    dx = np.diff(x)
    if np.any(dx < 0):
        if np.all(dx <= 0):
            direction = -1
        else:
            raise AttackError("x is neither increasing nor decreasing")
    return float(direction * trapezoid(y, x))


def roc_auc_score(y_true, y_score):
    """``roc_auc_score`` for binary 0/1 labels (NaN when only one class is present, as scikit-learn)."""
    y_true = _binary_labels(y_true)
    if len(np.unique(y_true)) != 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return auc(fpr, tpr)


# ---------------------------------------------------------------------------
# L2-regularised logistic regression solved by liblinear's TRON in the primal, as scikit-learn 1.7.2 calls it
# ---------------------------------------------------------------------------

def _cmin(x, y):
    return x if x < y else y      # liblinear's min


def _cmax(x, y):
    return x if x > y else y      # liblinear's max


def _exp(value):
    try:
        return math.exp(value)
    except OverflowError:          # C's exp returns +inf where Python raises
        return math.inf


class _L2LogisticObjective:
    """liblinear's objective ``l2r_lr_fun``: f(w) = w'w/2 + sum_i C_i log(1 + exp(-y_i w'x_i)), with its
    gradient and Hessian-vector product.

    x holds the rows in liblinear's class-grouped order with the bias column; zero entries are skipped,
    as liblinear's sparse rows skip them."""

    def __init__(self, x, y, c):
        self.x = np.asarray(x, dtype=np.float64)
        self.mask = self.x != 0
        self.y = [float(v) for v in y]
        self.c = [float(v) for v in c]
        self.n = self.x.shape[1]
        self.z = None
        self.d = None

    def xv(self, v):
        """Xv: each row's sum over its nonzero entries, starting from 0, in column order."""
        acc = np.zeros(self.x.shape[0])
        for j in range(self.n):
            acc = np.where(self.mask[:, j], acc + v[j] * self.x[:, j], acc)
        return acc

    def xtv(self, v):
        """XTv: each column's sum over the rows in order; a skipped entry adds -0.0 (no change)."""
        terms = np.where(self.mask, np.asarray(v)[:, None] * self.x, -0.0)
        return np.cumsum(np.vstack((np.zeros((1, self.n)), terms)), axis=0)[-1]

    def fun(self, w):
        self.z = self.xv(w).tolist()
        f = 0.0
        for value in w.tolist():
            f += value * value
        f /= 2.0
        for yi, zi, ci in zip(self.y, self.z, self.c):
            yz = yi * zi
            if yz >= 0:
                f += ci * math.log(1 + _exp(-yz))
            else:
                f += ci * (-yz + math.log(1 + _exp(yz)))
        return f

    def grad(self, w):
        z, d = [], []
        for yi, zi, ci in zip(self.y, self.z, self.c):
            value = 1 / (1 + _exp(-yi * zi))
            d.append(value * (1 - value))
            z.append(ci * (value - 1) * yi)
        self.d = d
        g = self.xtv(np.asarray(z))
        return w + g

    def hv(self, s):
        wa = self.xv(s).tolist()
        wa = np.asarray([ci * di * wi for ci, di, wi in zip(self.c, self.d, wa)])
        return s + self.xtv(wa)


def _tron(function, eps, max_iter):
    """liblinear's trust-region Newton method TRON started from w = 0: (w, iterations)."""
    nrm2, dot, axpy, scal = _blas.dnrm2, _blas.ddot, _blas.daxpy, _blas.dscal
    eta0, eta1, eta2 = 1e-4, 0.25, 0.75
    sigma1, sigma2, sigma3 = 0.25, 0.5, 4
    n = function.n
    w = np.zeros(n)
    f = function.fun(w)
    g = function.grad(w)
    delta = nrm2(g)
    gnorm1 = delta
    gnorm = gnorm1
    search = not (gnorm <= eps * gnorm1)
    iteration = 1
    while iteration <= max_iter and search:
        s, r = _trcg(function, delta, g, nrm2, dot, axpy, scal)
        w_new = axpy(s, w.copy(), a=1.0)
        gs = dot(g, s)
        prered = -0.5 * (gs - dot(s, r))
        fnew = function.fun(w_new)
        actred = f - fnew
        snorm = nrm2(s)
        if iteration == 1:
            delta = _cmin(delta, snorm)
        if fnew - f - gs <= 0:
            alpha = sigma3
        else:
            alpha = _cmax(sigma1, -0.5 * (gs / (fnew - f - gs)))
        if actred < eta0 * prered:
            delta = _cmin(_cmax(alpha, sigma1) * snorm, sigma2 * delta)
        elif actred < eta1 * prered:
            delta = _cmax(sigma1 * delta, _cmin(alpha * snorm, sigma2 * delta))
        elif actred < eta2 * prered:
            delta = _cmax(sigma1 * delta, _cmin(alpha * snorm, sigma3 * delta))
        else:
            delta = _cmax(delta, _cmin(alpha * snorm, sigma3 * delta))
        if actred > eta0 * prered:
            iteration += 1
            w = w_new
            f = fnew
            g = function.grad(w)
            gnorm = nrm2(g)
            if gnorm <= eps * gnorm1:
                break
        if f < -1.0e+32:
            break
        if abs(actred) <= 0 and prered <= 0:
            break
        if abs(actred) <= 1.0e-12 * abs(f) and abs(prered) <= 1.0e-12 * abs(f):
            break
    return w, iteration - 1


def _trcg(function, delta, g, nrm2, dot, axpy, scal):
    """TRON's conjugate-gradient step inside the trust region of radius delta: (step s, residual r)."""
    s = np.zeros(function.n)
    r = -g
    d = r.copy()
    cgtol = 0.1 * nrm2(g)
    rtr = dot(r, r)
    while True:
        if nrm2(r) <= cgtol:
            break
        hd = function.hv(d)
        alpha = rtr / dot(d, hd)
        s = axpy(d, s, a=alpha)
        if nrm2(s) > delta:
            alpha = -alpha
            s = axpy(d, s, a=alpha)
            std = dot(s, d)
            sts = dot(s, s)
            dtd = dot(d, d)
            dsq = delta * delta
            rad = math.sqrt(std * std + dtd * (dsq - sts))
            if std >= 0:
                alpha = (dsq - sts) / (std + rad)
            else:
                alpha = (rad - std) / dtd
            s = axpy(d, s, a=alpha)
            alpha = -alpha
            r = axpy(hd, r, a=alpha)
            break
        alpha = -alpha
        r = axpy(hd, r, a=alpha)
        rnew = dot(r, r)
        beta = rnew / rtr
        d = scal(beta, d)
        d = axpy(r, d, a=1.0)
        rtr = rnew
    return s, r


class LiblinearLogisticRegression:
    """``LogisticRegression(solver='liblinear', C=C, tol=tol, max_iter=max_iter)`` for binary 0/1
    targets: fit gives coef_ (1 x p), intercept_ (1,) and n_iter_ (1,); predict_positive gives
    ``predict_proba(X)[:, 1]``. The primal solver is deterministic, so no random state enters."""

    def __init__(self, C=1.0, tol=1e-4, max_iter=1000, intercept_scaling=1.0):
        self.C, self.tol, self.max_iter, self.intercept_scaling = float(C), float(tol), int(max_iter), float(intercept_scaling)

    def fit(self, x, y):
        x = np.ascontiguousarray(x, dtype=np.float64)
        labels = _binary_labels(y)
        if x.ndim != 2 or len(x) != len(labels):
            raise AttackError("one feature row per target is required")
        if len(np.unique(labels)) != 2:
            raise AttackError("the attack classifier needs both classes")
        # liblinear's class grouping: rows of class 0 first, each class in its input order;
        # class 0 gets y = -1 and class 1 gets y = +1.
        perm = np.r_[np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)]
        rows = np.column_stack((x[perm], np.full(len(perm), self.intercept_scaling)))
        signs = np.where(labels[perm] == 1, 1.0, -1.0)
        pos = int(np.sum(signs > 0))
        neg = len(signs) - pos
        primal_solver_tol = self.tol * _cmax(_cmin(pos, neg), 1) / len(signs)   # liblinear's primal stopping tolerance
        weights = [1.0 * self.C] * len(signs)   # W_i * Cp or W_i * Cn, unit sample and class weights
        w, iterations = _tron(_L2LogisticObjective(rows, signs, weights), primal_solver_tol, self.max_iter)
        raw = np.asfortranarray(w.reshape(1, -1))
        self.coef_ = raw[:, :-1]
        self.intercept_ = self.intercept_scaling * raw[:, -1]
        self.n_iter_ = np.asarray([iterations], dtype=np.intc)
        return self

    def predict_positive(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        prob = (x @ self.coef_.T + self.intercept_).reshape(-1)
        expit(prob, out=prob)
        return prob


# ---------------------------------------------------------------------------
# Membership inference
# ---------------------------------------------------------------------------

def membership_sample(data, study, member_roles=None):
    """Class-balanced sample of members and non-members, split alternately into the attack-fitting
    ('calibration') and attack-evaluation halves. Members come from member_roles (the five clients by
    default), non-members from data['evaluation_role']; each record group contributes its first record.
    Refuses a class with fewer than six records on either side and any group shared by the two halves."""
    member_roles = [f"client_{k}" for k in range(5)] if member_roles is None else list(member_roles)
    seed = attack_seed(data, ATTACK_PURPOSE_MEMBERSHIP, study)
    rows = []
    for member, names in ((1, member_roles), (0, [data["evaluation_role"]])):
        groups = {}
        for name in names:
            role = data["roles"][name]
            for rid, gid, label, x in zip(role["row_ids"], role["group_ids"], role["labels"], role["features"]):
                groups.setdefault(str(gid), (rid, gid, label, x))
        for label in (0, 1):
            part = [dict(row=rid, group=gid, label=y, x=x, member=member)
                    for rid, gid, y, x in groups.values() if y == label]
            part.sort(key=lambda v: digest([seed, member, label, v["group"]]))
            rows.append(part)
    chosen = []
    for label in (0, 1):
        member, other = rows[label], rows[2 + label]
        count = min(len(member), len(other))
        if count < 6:
            raise AttackError("Membership stratum needs calibration and evaluation groups")
        for part in (member[:count], other[:count]):
            for index, row in enumerate(part):
                chosen.append({**row, "split": "calibration" if index % 2 == 0 else "evaluation"})
    cg = {str(v["group"]) for v in chosen if v["split"] == "calibration"}
    eg = {str(v["group"]) for v in chosen if v["split"] == "evaluation"}
    if cg & eg:
        raise AttackError("Membership calibration/evaluation group overlap")
    return chosen


def attack_metrics(labels, scores, cutoff):
    """AUROC, maximum TPR - FPR, TPR at FPR <= 1% and 5%, and the TPR, FPR and balanced accuracy at the
    cutoff fitted on the attack-fitting half."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    decision = scores >= cutoff
    operating_tpr = float(decision[labels == 1].mean())
    operating_fpr = float(decision[labels == 0].mean())
    return dict(auroc=float(roc_auc_score(labels, scores)), maximum_advantage=float(np.max(tpr - fpr)),
                tpr_at_fpr_001=float(np.max(tpr[fpr <= .01])), tpr_at_fpr_005=float(np.max(tpr[fpr <= .05])),
                calibrated_tpr=operating_tpr, calibrated_fpr=operating_fpr,
                calibrated_advantage=operating_tpr - operating_fpr,
                balanced_accuracy=float(np.mean(decision == labels)))


def target_probabilities(features, parameters, model):
    """The target model's positive-class probabilities clipped to [1e-7, 1 - 1e-7]: the sigmoid of
    [x, 1] @ w for logistic regression (Eq. (4)), UniformSift's predict_probability on the prepared inputs
    for the network (Eq. (5))."""
    x = np.asarray(features, dtype=np.float64)
    if model == "lr":
        xx = np.column_stack((x, np.ones(len(x))))
        return np.clip(expit(xx @ parameters), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    if model == MLP_MODEL:
        from uniformsift.models import predict_probability
        return np.clip(predict_probability(np.asarray(parameters, dtype=np.float64), x, MLP_MODEL),
                       PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    raise AttackError(f"unknown target model {model}")


def membership(data, parameters, variant, *, study, model="lr", member_roles=None):
    """One membership-inference attack on the final model `parameters`. The attack's cutoff maximizes
    TPR - FPR on the attack-fitting half; the metrics are computed on the attack-evaluation half. Returns
    the metrics, the cutoff, the fitted attack classifier (logistic-regression attack) and the per-record
    sample, scores, probabilities, confidence, entropy and losses."""
    sample = membership_sample(data, study, member_roles)
    yy = np.asarray([v["label"] for v in sample])
    target = np.asarray([v["member"] for v in sample])
    prob = target_probabilities(np.asarray([v["x"] for v in sample]), parameters, model)
    loss = -(yy * np.log(prob) + (1 - yy) * np.log1p(-prob))
    entropy = -(prob * np.log(prob) + (1 - prob) * np.log1p(-prob))
    confidence = np.where(yy, prob, 1 - prob)
    calibration = np.asarray([v["split"] == "calibration" for v in sample])
    fitted = None
    if variant == "loss_threshold":
        score = -loss
    elif variant == "logistic_confidence_entropy_loss":
        features = np.column_stack((confidence, entropy, loss))
        classifier = LiblinearLogisticRegression(C=1., max_iter=1000)
        classifier.fit(features[calibration], target[calibration])
        score = classifier.predict_positive(features)
        fitted = dict(coefficients=classifier.coef_.tolist(), intercept=classifier.intercept_.tolist(),
                      iterations=classifier.n_iter_.tolist())
    else:
        raise AttackError("Membership attack variant")
    fpr, tpr, thresholds = roc_curve(target[calibration], score[calibration])
    # The leading infinite threshold represents the empty decision region.
    eligible = np.flatnonzero(np.isfinite(thresholds))
    best = int(eligible[np.argmax((tpr - fpr)[eligible])])
    cutoff = float(thresholds[best])
    evaluation = ~calibration
    return dict(metrics=attack_metrics(target[evaluation], score[evaluation], cutoff),
                attack=variant, cutoff=cutoff, fitted_attack=fitted,
                sample=[{k: v for k, v in row.items() if k != "x"} for row in sample],
                scores=score.tolist(), probabilities=prob.tolist(), confidence=confidence.tolist(),
                entropy=entropy.tolist(), losses=loss.tolist(), members=target.tolist(),
                evaluation_mask=evaluation.tolist(),
                calibration_groups=sorted({str(v["group"]) for v in sample if v["split"] == "calibration"}),
                evaluation_groups=sorted({str(v["group"]) for v in sample if v["split"] == "evaluation"}))


# ---------------------------------------------------------------------------
# Attribute reconstruction (logistic regression)
# ---------------------------------------------------------------------------

def reconstruction(data, parameters, *, study, count=32, restarts=3, steps=200):
    """Reconstruct `count` outer-test records from the logistic-regression parameters and each record's
    predicted probability. The search runs Adam (learning rate 0.08, `steps` steps, `restarts` random
    starts) on a sigmoid parametrization of the box between the public minimum and maximum of each
    feature, with a small pull toward the public mean, and keeps per record the start whose probability
    is closest to the target. Reports the normalized mean absolute error, the mean feature correlation,
    the accuracy on the discrete features (at most 20 public values), the probability error and the
    matching-failure rate (probability error above 0.001)."""
    role = data["roles"][data["evaluation_role"]]
    order = sorted(range(len(role["row_ids"])),
                   key=lambda i: digest([attack_seed(data, ATTACK_PURPOSE_RECORDS, study),
                                         role["group_ids"][i], role["row_ids"][i]]))[:count]
    truth = np.asarray(role["features"])[order]
    pool = np.asarray(data["public_pool"]["features"])
    low, high = np.min(pool, axis=0), np.max(pool, axis=0)
    span = np.maximum(high - low, 1e-8)
    center = np.mean((pool - low) / span, axis=0)
    w = np.asarray(parameters)
    if w.shape != (truth.shape[1] + 1,):
        raise AttackError("reconstruction needs LR parameters with one weight per feature and a bias")
    targets = expit(truth @ w[:-1] + w[-1])
    best_error = np.full(len(order), np.inf)
    best = np.zeros_like(truth)
    rng = np.random.default_rng(attack_seed(data, ATTACK_PURPOSE_INIT, study))
    for _ in range(restarts):
        z = rng.normal(size=truth.shape)
        first, second = np.zeros_like(z), np.zeros_like(z)
        for t in range(1, steps + 1):
            q = expit(z)
            guess = low + span * q
            p = expit(guess @ w[:-1] + w[-1])
            gradient = (2 * (p - targets) * p * (1 - p))[:, None] * w[:-1] * span * q * (1 - q)
            gradient += (2e-5 / truth.shape[1]) * (q - center) * q * (1 - q)
            first = .9 * first + .1 * gradient
            second = .999 * second + .001 * gradient ** 2
            z -= .08 * (first / (1 - .9 ** t)) / (np.sqrt(second / (1 - .999 ** t)) + 1e-8)
        guess = low + span * expit(z)
        error = np.abs(expit(guess @ w[:-1] + w[-1]) - targets)
        better = error < best_error
        best[better], best_error[better] = guess[better], error[better]
    mae = np.mean(np.abs(best - truth) / span, axis=1)
    correlations = []
    for j in range(truth.shape[1]):
        if np.std(truth[:, j]) > 0 and np.std(best[:, j]) > 0:
            correlations.append(float(np.corrcoef(truth[:, j], best[:, j])[0, 1]))
    discrete = [j for j in range(pool.shape[1]) if len(np.unique(pool[:, j])) <= 20]
    categorical_accuracy = None
    if discrete:
        correct = []
        for j in discrete:
            support = np.unique(pool[:, j])
            recovered = support[np.argmin(np.abs(best[:, j, None] - support), axis=1)]
            correct.extend(np.isclose(recovered, truth[:, j], atol=1e-8).tolist())
        categorical_accuracy = float(np.mean(correct))
    metrics = dict(normalized_mae=float(np.mean(mae)),
                   mean_feature_correlation=float(np.mean(correlations)) if correlations else None,
                   categorical_accuracy=categorical_accuracy, mean_probability_error=float(np.mean(best_error)),
                   optimization_failure_rate=float(np.mean(best_error > .001)),
                   target_outside_public_range_fraction=float(np.mean((truth < low) | (truth > high))))
    return dict(metrics=metrics, attacker_access="model_parameters_and_target_prediction",
                prior_source="public_control_features", low=low.tolist(), high=high.tolist(),
                center=center.tolist(), discrete_features=discrete, record_ids=[role["row_ids"][i] for i in order],
                group_ids=[role["group_ids"][i] for i in order], truth=truth.tolist(), reconstructed=best.tolist(),
                target_probabilities=targets.tolist(), probability_errors=best_error.tolist(), per_record_mae=mae.tolist(),
                restarts=restarts, steps=steps, learning_rate=.08)


# ---------------------------------------------------------------------------
# Malicious clients
# ---------------------------------------------------------------------------


def check_attack(attack, client_count):
    """The validated attack {'kind', 'client'} of a fit, or None for a clean fit."""
    if attack is None:
        return None
    if set(attack) != {"kind", "client"} or attack["kind"] not in ATTACKS:
        raise AttackError(f"an attack is {{'kind': one of {ATTACKS}, 'client': index}}")
    client = attack["client"]
    if isinstance(client, bool) or not isinstance(client, (int, np.integer)) or not 0 <= client < client_count:
        raise AttackError("the malicious client must be one of the fit's clients")
    return {"kind": attack["kind"], "client": int(client)}


@lru_cache(maxsize=1)
def _attacked_mlp_client_class():
    from uniformsift.secure_aggregation import privatize_sum
    from .clients_mlp import DEFAULT_OTHER_LIMIT, MLPClient, nonprivate_sum

    class AttackedMLPClient(MLPClient):
        """A network client that flips its training labels or sends -3 times its protected training
        message. The label flip acts on the private training role (role 1); the sign flip multiplies
        the client's noisy fixed-point message after the noise is added, so the server receives -3 times
        the noisy increment."""

        attack_kind = None

        @classmethod
        def from_arrays(cls, client_id, session, x, y, roles, *, attack_kind, preparation=None, **kwargs):
            if attack_kind not in ATTACKS:
                raise AttackError(f"attack kind must be one of {ATTACKS}")
            self = super().from_arrays(client_id, session, x, y, roles, **kwargs)
            self.attack_kind = attack_kind
            if preparation is not None:
                self.configure(preparation)
            return self

        def configure(self, preparation):
            super().configure(preparation)
            if self.attack_kind == "label_flip":
                features, labels = self._role_data[1]
                self._role_data[1] = (features, 1.0 - labels)

        def _protected_message(self, value, radius, sigma, query, purpose):
            # MLPClient._protected_message with the sign flip applied to the training message.
            self._query_counts[purpose] = self._query_counts.get(purpose, 0) + 1
            if self._query_counts[purpose] > self._query_limits.get(purpose, DEFAULT_OTHER_LIMIT):
                raise ValueError("Client query limit exceeded")
            if sigma == 0:   # a non-private fit (FedAvg) sends the exact sum, as in MLPClient
                integer, receipt = nonprivate_sum(value, radius)
            else:
                integer, receipt = privatize_sum(value, radius, sigma, self._noise)
            if self.attack_kind == "sign_flip" and purpose == "training":
                integer = np.asarray(integer, dtype=np.int64) * np.int64(SIGN_FLIP_FACTOR)
                receipt = dict(receipt, attack="sign_flip", attack_factor=SIGN_FLIP_FACTOR)
            self._receipts.append({"query": query, "purpose": purpose, **receipt})
            return self.mask_key.seal(integer, query, purpose)

    return AttackedMLPClient


def __getattr__(name):
    # AttackedMLPClient imports UniformSift's secure aggregation, which needs the cryptography
    # package, when it is first used; the rest of this module imports without it.
    if name == "AttackedMLPClient":
        return _attacked_mlp_client_class()
    raise AttributeError(name)


def record_log_losses(labels, probabilities):
    """Per-record log loss with probabilities clipped to [1e-7, 1 - 1e-7] (Section 3.3)."""
    y = np.asarray(labels)
    q = np.clip(np.asarray(probabilities), 1e-7, 1 - 1e-7)
    return -y * np.log(q) - (1 - y) * np.log1p(-q)


def paired_loss_increase(labels, attacked_probabilities, clean_probabilities, group_ids):
    """Per-record loss of the attacked fit minus that of the clean fit on the same evaluation records,
    and the mean over record groups of the per-group mean increase."""
    loss = record_log_losses(labels, attacked_probabilities)
    old = record_log_losses(labels, clean_probabilities)
    if len(group_ids) != len(loss):
        raise AttackError("one group id per evaluation record is required")
    per_record = [float(lv - old[i]) for i, lv in enumerate(loss)]
    groups = {}
    for gid, value in zip(group_ids, per_record):
        groups.setdefault(str(gid), []).append(value)
    means = [float(np.mean(v)) for v in groups.values()]
    return dict(per_record=per_record, losses=loss.tolist(), clean_losses=old.tolist(),
                group_means=means, group_count=len(means), mean=float(np.mean(means)))
