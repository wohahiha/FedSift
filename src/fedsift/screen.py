"""Loss-difference screening of the scaling coefficient (paper Section 4.4, Eqs. (17)-(19), Algorithm 4).

On every query round, (t + 1) mod h = 0 with t counted from 0, the round loop (kernel.run_rounds) forms the candidate
models w^t(alpha) = w^t + alpha d^t for alpha in Omega and calls a screen hook
hook(t, raw, candidates) -> (index, receipt). ScreenHook is that hook. It reads the control set V_ctrl and nothing else.

Rule kappa_z_se (FedSift):
  the loss of control record i under candidate alpha is l_i(alpha) = -log q or -log(1 - q), with
  q = clip(p_i(w(alpha)), c, 1 - c) and c = loss_difference_screening.probability_clip (1e-7); means are taken with
  math.fsum. For each alpha != 1 the paired differences are g_i = l_i(1) - l_i(alpha), the mean improvement is
  gain = mean g and its standard error is SE = sd(g, ddof 1) / sqrt(n). A coefficient is accepted when gain > kappa
  and the lower confidence bound gain - z * SE is positive. Among accepted coefficients the one with the lowest mean
  control loss wins, ties going to the larger alpha; when none is accepted the full step alpha = 1 is kept (Eq. (19)).
Rule argmin (the minimum-public-loss control): the coefficient with the lowest mean control loss over all of Omega,
  ties going to the larger alpha.

Each query returns a receipt: per candidate its alpha, mean loss, paired improvement, standard error, lower bound and
whether it passed; then the accepted set, the chosen index and alpha, the status, the number of control records and
SHA-256 hashes of the control row ids, the labels and each candidate's losses. When the chosen alpha is below 1 the
receipt also keeps the per-record differences g.

Weighted guarantee (Eq. (20)). For an accepted alpha the weighted improvement sum_i pi_i g_i stays positive for every
weighting with sum pi = 1 in the ball n sum_i (pi_i - 1/n)^2 <= z^2 / (n - 1). Its minimum over that ball is
gain - z * SE, reached at pi* = 1/n - sqrt(z^2 / (n (n - 1))) (g - gain) / |g - gain|.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from uniformsift import models as uniformsift_models

MLP_MODEL = "mlp16_tanh"
RULES = ("kappa_z_se", "argmin")


class ScreenError(ValueError):
    """An invalid screening input, or a screening result that breaks the rule's own conditions."""


def _sha(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest()


def _floats_sha(array):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array, dtype=np.float64)).tobytes()).hexdigest()


def probabilities(point, x, model):
    """Predicted probabilities of the model at `point`: expit(x w) for logistic regression, and the tanh network's
    forward pass (uniformsift.models.predict_probability) for the neural network."""
    if model == "lr":
        from scipy.special import expit
        return expit(x @ point)
    return uniformsift_models.predict_probability(point, x, MLP_MODEL)


def control_losses(point, x, y, model, clip):
    """Per-record log loss on the control set, with probabilities clipped to [clip, 1 - clip]."""
    p = np.clip(probabilities(point, x, model), clip, 1 - clip)
    return np.asarray([-math.log(q) if label else -math.log1p(-q) for q, label in zip(p, y)])


class ScreenHook:
    """The loss-difference screening hook that kernel.run_rounds calls on one fit's control set.

    x: prepared V_ctrl features with the intercept column, y: their labels, model "lr" or "mlp".
    rule: "kappa_z_se" or "argmin"; kappa, z and probability_clip come from loss_difference_screening.
    row_ids: the V_ctrl row ids hashed into each receipt. keep_differences: keep the per-record differences g in the
    receipt when the chosen alpha is below 1."""

    def __init__(self, x, y, model, *, rule="kappa_z_se", kappa=0.0, z=1.6448536269514722,
                 probability_clip=1e-7, row_ids=None, keep_differences=True):
        if rule not in RULES:
            raise ScreenError(f"unknown screen rule {rule}")
        if model not in ("lr", "mlp"):
            raise ScreenError("model must be lr or mlp")
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.int64)
        if self.x.ndim != 2 or len(self.x) != len(self.y) or len(self.y) == 0:
            raise ScreenError("V_ctrl needs one feature row per label")
        self.model, self.rule = model, rule
        self.kappa, self.z, self.clip = float(kappa), float(z), float(probability_clip)
        self.keep_differences = keep_differences
        ids = list(range(len(self.y))) if row_ids is None else [int(r) for r in row_ids]
        if len(ids) != len(self.y):
            raise ScreenError("one row id per V_ctrl record")
        self.evidence = {"control_row_count": len(self.y), "control_row_ids_sha256": _sha(ids),
                         "control_labels_sha256": _sha(self.y.tolist())}
        self.queries = 0

    def __call__(self, t, raw, candidates):
        alphas = [float(c["alpha"]) for c in candidates]
        if 1.0 not in alphas:
            raise ScreenError("Omega must contain the full step alpha = 1")
        losses = [control_losses(c["point"], self.x, self.y, self.model, self.clip) for c in candidates]
        means = [math.fsum(v) / len(v) for v in losses]
        rows = [{"order": i, "alpha": a, "mean_log_loss": means[i],
                 "losses_sha256": _floats_sha(losses[i])} for i, (a, c) in enumerate(zip(alphas, candidates))]
        receipt = {"round": t + 1, "rule": self.rule, "kappa": self.kappa, "z": self.z,
                   "probability_clip": self.clip, **self.evidence, "candidates": rows}
        if self.rule == "argmin":
            index = min(range(len(alphas)), key=lambda i: (means[i], -alphas[i]))
            receipt.update(accepted=list(range(len(alphas))), selected=index, alpha=alphas[index],
                           status="selected_public_mean_logloss_argmin")
            self.queries += 1
            return index, receipt
        full = alphas.index(1.0)
        n = len(self.y)
        accepted = []
        for i, a in enumerate(alphas):
            row = rows[i]
            diff = losses[full] - losses[i]
            gain = math.fsum(diff) / n
            if n > 1:
                se = math.sqrt(math.fsum((float(v) - gain) ** 2 for v in diff) / (n - 1) / n)
                lower = gain - self.z * se
                passes = bool(a != 1 and gain > self.kappa and lower > 0)
            else:
                se = lower = None
                passes = False
            row.update(paired_improvement_vs_full=gain, paired_standard_error=se, lower_margin=lower,
                       passes=passes)
            if passes:
                accepted.append(i)
        index = min(accepted, key=lambda i: (means[i], -alphas[i])) if accepted else full
        status = "selected_by_paired_loss_screen" if accepted else "fallback_full_step_no_supported_override"
        receipt.update(accepted=accepted, selected=index, alpha=alphas[index], status=status)
        if index != full and self.keep_differences:
            receipt["accepted_differences"] = np.asarray(losses[full] - losses[index], dtype=np.float64)
        self.queries += 1
        return index, receipt


def screen_hook_from_config(config, x_ctrl, y_ctrl, row_ids=None, keep_differences=True):
    """A ScreenHook with the rule, kappa, z and probability clip of loss_difference_screening, on the control set that
    public_reference.prepare_reference prepared."""
    screen_cfg = config["loss_difference_screening"]
    if screen_cfg["records"] != "V_ctrl":
        raise ScreenError("the loss_difference_screening screen reads V_ctrl")
    return ScreenHook(x_ctrl, y_ctrl, config["model"]["kind"], rule=screen_cfg["rule"], kappa=screen_cfg["kappa"], z=screen_cfg["z"],
                      probability_clip=screen_cfg["probability_clip"], row_ids=row_ids, keep_differences=keep_differences)
