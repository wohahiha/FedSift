"""Step control of every arm on the shared kernel.

Every arm runs through kernel.run_rounds with the hooks of the public reference set (public_reference.reference_hooks);
the arms differ in their configuration (config.arm_config) and in the hook that controls the step size:

  arm                          server rule                  step control
  fedsift and its ablations    FedAdam with the short-memory loss-difference screen on guarded candidates
                               direction, curvature, head   (screen.ScreenHook)
                               support and output selection
  uniform-sift (MLP)           FedAdam, UniformSift order   UniformSift's J screen on V_ctrl, computed exactly
                                                            (ExactUniformSiftScreen)
  uniform-sift (LR)            FedAdam, proposal order      UniformSift's Pima control rule on V_ctrl
                                                            (the kappa / z * SE screen), constant sigma
  full-step-control            FedAdam                      none (alpha = 1)
  full-step-curvature          FedAdam with curvature       none (alpha = 1)
  min-public-loss-control      FedAdam                      lowest V_ctrl loss over Omega
  dp-fedadam / dp-fedyogi / dp-fedavg                       none
  fedavg                       FedAvg, non-private          none

fit_hooks() returns the keyword arguments of run_rounds for one arm; fit() runs one fit.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import config as C
from . import kernel as K
from . import server as S
from .public_reference import reference_hooks
from .screen import ScreenHook

UNIFORMSIFT_METHOD = "paired_se"   # UniformSift's own step rule: paired loss differences with their standard error

ARMS = {arm: dict(kind="fedsift" if C.is_fedsift_arm(arm) else "comparator") for arm in C.ARMS}


class ComparatorError(ValueError):
    """An arm cannot run under the given configuration."""


# ---------------------------------------------------------------------------
# Uniform Sift on the neural network (Clinical, Survey): the J screen on V_ctrl, computed exactly
# ---------------------------------------------------------------------------

def exact_uniformsift_screen_sum(parameters, direction, x_ctrl, y_ctrl, radii, feature_count, model=K.MLP_MODEL):
    """UniformSift's screening statistic on V_ctrl without noise.

    The per-record arithmetic of the UniformSift client's screening message: loss differences against the full step
    for alpha in {0, .25, .5, .75}, each divided by its radius, the sensitivity check, the clip to [-1, 1] and the
    8 sums (differences and squares); then UniformSift's fixed-point encoding of a private sum with sigma = 0,
    decoded as the secure sum decodes it. The server holds V_ctrl itself, so there is one encoded message."""
    from uniformsift import models
    from uniformsift.privacy import FIXED_POINT_SCALE
    from uniformsift.selection import STEP_GRID
    labels = np.asarray(y_ctrl, dtype=np.float64)
    full_loss = models.record_losses(parameters + direction, x_ctrl, labels, model)
    differences = np.column_stack([
        (full_loss - models.record_losses(parameters + alpha * direction, x_ctrl, labels, model)) / radius
        for alpha, radius in zip(STEP_GRID[:4], radii)
    ])
    if np.max(np.abs(differences), initial=0) > 1 + 1e-8:
        raise ComparatorError("Paired sensitivity bound exceeded")
    differences = np.clip(differences, -1, 1)
    value = np.r_[differences.sum(axis=0), (differences * differences).sum(axis=0)]
    if not np.all(np.isfinite(value)):
        raise ComparatorError("A finite screening vector is required")
    encoded = np.rint(FIXED_POINT_SCALE * value)
    return encoded.astype(np.int64).astype(np.float64) / FIXED_POINT_SCALE


class ExactUniformSiftScreen(K.UniformSiftScreen):
    """UniformSift's J screen for kernel.run_rounds (server_moments.arithmetic = uniformsift).

    The radii, the full-step and smallest-radius rules and select_private_step are UniformSift's own
    (kernel.UniformSiftScreen); the protected sum is exact_uniformsift_screen_sum on V_ctrl, the capacity is
    |V_ctrl| and sigma_screen is 0, so the noise term of the standard error is zero."""

    def __init__(self, x_ctrl, y_ctrl, feature_count, *, method=UNIFORMSIFT_METHOD, tight=False, model=K.MLP_MODEL):
        x = np.asarray(x_ctrl, dtype=np.float64)
        y = np.asarray(y_ctrl, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(y) or len(y) < 2:
            raise ComparatorError("UniformSift's screen needs at least two V_ctrl records")
        super().__init__(np.zeros((0, 8)), len(y), 0.0, method, feature_count, model=model, tight=tight)
        self.x, self.y = x, y
        self.queries = 0

    def protected_sum(self, t, raw, direction, radii):
        """The decoded screening sum of round t on V_ctrl; counts the query."""
        self.queries += 1
        return exact_uniformsift_screen_sum(raw, direction, self.x, self.y, radii, self.feature_count, self.model)


# ---------------------------------------------------------------------------
# Uniform Sift on the logistic model (Pima, Debrecen): UniformSift's Pima control rule
# ---------------------------------------------------------------------------

def server_settings(config):
    """The kernel's server settings of one arm.

    Uniform Sift on the logistic model runs UniformSift's Pima control rule (uniformsift_step_rule on with rule
    pima_control_rule, loss_difference_screening off). UniformSift's Pima training applies this rule to the public
    control set, and the rule is the kappa / z * SE screen on V_ctrl. The kernel therefore runs its screen path with
    the values of uniformsift_step_rule: the query interval h and the step candidates Omega are set here, and kappa,
    z and the probability clip in uniformsift_lr_screen."""
    settings = S.ServerSettings.from_config(config)
    if config["arm"] == "uniform-sift" and config["model"]["kind"] == "lr":
        step_rule = config["uniformsift_step_rule"]
        if not step_rule["on"] or step_rule["rule"] != "pima_control_rule" or config["loss_difference_screening"]["on"]:
            raise ComparatorError("UniformSift on the logistic model runs uniformsift_step_rule (rule pima_control_rule) "
                                  "with loss_difference_screening off")
        settings = dataclasses.replace(settings, screen=True, uniformsift_screen=False,
                                       screen_every=int(step_rule["query_every_rounds"]),
                                       step_candidates=tuple(float(a) for a in step_rule["step_candidates"])).validate()
    return settings


def uniformsift_lr_screen(config, arrays):
    """UniformSift's Pima control rule on V_ctrl: kappa/z*SE with the candidate's kappa, z and clip (uniformsift_step_rule)."""
    step_rule = config["uniformsift_step_rule"]
    return ScreenHook(arrays.x_ctrl, arrays.y_ctrl, "lr", rule="kappa_z_se", kappa=step_rule["kappa"], z=step_rule["z"],
                      probability_clip=step_rule["probability_clip"], row_ids=arrays.ctrl_rows)


# ---------------------------------------------------------------------------
# Hooks and one fit
# ---------------------------------------------------------------------------

def fit_hooks(config, arrays, *, uniformsift_method=UNIFORMSIFT_METHOD):
    """Keyword arguments of kernel.run_rounds for one arm: settings, curvature_hook, screen_hook and
    uniformsift_hook as the arm needs them. arrays: the fit's public_reference.ReferenceArrays."""
    arm = config["arm"]
    if arm not in ARMS:
        raise ComparatorError(f"unknown arm {arm}")
    kwargs = dict(settings=server_settings(config))
    if arm == "uniform-sift":
        if config["model"]["kind"] == "mlp":
            kwargs["uniformsift_hook"] = ExactUniformSiftScreen(
                arrays.x_ctrl, arrays.y_ctrl, config["model"]["inputs"], method=uniformsift_method,
                tight=config["dataset"] == "clinical")
        else:
            kwargs["screen_hook"] = uniformsift_lr_screen(config, arrays)
        return kwargs
    kwargs.update(reference_hooks(config, arrays))
    return kwargs


def fit(config, arrays, initial, sigmas, source, **extra):
    """One fit of any arm: kernel.run_rounds with the arm's hooks."""
    kwargs = fit_hooks(config, arrays)
    kwargs.update(extra)
    return K.run_rounds(config, initial, sigmas, source, **kwargs)
