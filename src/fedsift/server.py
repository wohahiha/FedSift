"""Server step of FedSift and of the methods it is compared with (paper Section 4.3, Algorithm 3).

The server turns the released aggregate increment of one round into the next model. kernel.py calls the pieces below
in this order:

  1. the float64 view of the released increment                               released_delta
  2. FedAdam moments and direction, or FedYogi or FedAvg (server_moments;
     Eqs. (9)-(10))                                                           direction
  3. short-memory direction with the length of the FedAdam direction
     (short_memory_direction; Eq. (11))                                       direction
  4. curvature transformation of the direction, d <- |u| M u / |M u|
     (curvature_transformation; Eq. (13))                                     curve
  5. the candidate models w + alpha d                                          candidate
  6. loss-difference screening of the candidates (a hook of kernel.run_rounds; Section 4.4)
  7. running average of the iterates (output_selection; Eq. (22)) and the
     delivered model                                                          ema_update, delivered

Arithmetic order per model class. Three orders exist, and each is kept exactly as the published results computed it:
  direct       FedSift and the DP-FedAdam/FedYogi/FedAvg comparators on the neural network:
               lr * (m / (sqrt(v) + tau)), second moment (1 - b2) * (d * d).
  uniformsift  the Uniform Sift comparator on the neural network (Uniform Sift's own FedAdam direction):
               lr * m / (sqrt(v) + tau), second moment ((1 - b2) * d) * d.
  proposal     every method on logistic regression: the server forms the proposal w + lr * m / (sqrt(v) + tau) and every
               later step works on the difference proposal - w.
The orders give the same value up to the last bit of a float64 result; the bit-level differences propagate through
training, so each method keeps its own order.

Every number comes from the configuration (config.py); none is a constant here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

ARITHMETIC = ("direct", "uniformsift", "proposal")
RULES = ("fedadam", "fedyogi", "fedavg")


class ServerError(ValueError):
    """A server setting is inconsistent, or a server state breaks a condition the update relies on."""


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------

def scaled_norm(x):
    """Euclidean norm computed on x / max|x| and scaled back, so it neither overflows nor underflows."""
    a = np.asarray(x, dtype=np.float64)
    scale = float(np.max(np.abs(a), initial=0.0))
    if scale == 0:
        return 0.0
    return scale * math.sqrt(float(np.dot(a / scale, a / scale)))


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ServerSettings:
    """The server's view of one configuration (config.py). Built by from_config()."""

    model: str                          # "mlp" | "lr"
    rule: str                           # server_moments.rule: fedadam, fedyogi or fedavg
    arithmetic: str                     # server_moments.arithmetic: direct, uniformsift or proposal
    server_learning_rate: float         # server_moments.server_learning_rate (FedAvg on the logistic model: unused)
    beta1: float
    beta2: float
    tau: float
    short_memory: bool                  # short_memory_direction.on (Eq. (11))
    short_coefficient: float            # short_memory_direction.coefficient beta_3 (the average is updated every round)
    curvature: bool                     # curvature_transformation.on
    curvature_refresh: int              # curvature_transformation.refresh
    ema: bool                           # output_selection.on
    ema_coefficient: float              # output_selection.coefficient beta_e
    screen: bool                        # loss_difference_screening.on
    screen_every: int                   # loss_difference_screening.query_every_rounds (h)
    step_candidates: tuple              # loss_difference_screening.step_candidates (Omega)
    uniformsift_screen: bool            # uniformsift_step_rule.on

    @classmethod
    def from_config(cls, config):
        moments_cfg = config["server_moments"]
        settings = cls(
            model=config["model"]["kind"],
            rule=moments_cfg["rule"],
            arithmetic=moments_cfg["arithmetic"],
            server_learning_rate=None if moments_cfg["server_learning_rate"] is None else float(moments_cfg["server_learning_rate"]),
            beta1=float(moments_cfg["beta1"]),
            beta2=float(moments_cfg["beta2"]),
            tau=float(moments_cfg["tau"]),
            short_memory=bool(config["short_memory_direction"]["on"]),
            short_coefficient=float(config["short_memory_direction"]["coefficient"]),
            curvature=bool(config["curvature_transformation"]["on"]),
            curvature_refresh=int(config["curvature_transformation"]["refresh"]),
            ema=bool(config["output_selection"]["on"]),
            ema_coefficient=float(config["output_selection"]["coefficient"]),
            screen=bool(config["loss_difference_screening"]["on"]),
            screen_every=int(config["loss_difference_screening"]["query_every_rounds"]),
            step_candidates=tuple(float(a) for a in config["loss_difference_screening"]["step_candidates"]),
            uniformsift_screen=bool(config["uniformsift_step_rule"]["on"]),
        )
        return settings.validate()

    def validate(self):
        problems = []
        if self.rule not in RULES:
            problems.append(f"unknown server rule {self.rule}")
        if self.arithmetic not in ARITHMETIC:
            problems.append(f"unknown arithmetic order {self.arithmetic}")
        proposal_avg = self.arithmetic == "proposal" and self.rule == "fedavg"
        if self.server_learning_rate is None and not proposal_avg:
            problems.append("the server learning rate is unresolved")
        if self.rule in ("fedadam", "fedyogi") and not self.tau > 0:
            problems.append("an adaptive server rule needs tau > 0")
        if self.short_memory and self.rule == "fedavg":
            problems.append("FedAvg has no adaptive short-memory direction")
        if self.arithmetic == "uniformsift":
            # Uniform Sift's own update: plain FedAdam, with the step chosen by its own step rule.
            if self.rule != "fedadam" or any([self.short_memory, self.curvature, self.ema, self.screen]):
                problems.append("UniformSift's operation order runs plain FedAdam without FedSift modules")
        if self.uniformsift_screen and self.screen:
            problems.append("the UniformSift step rule and loss-difference screening cannot both be on")
        if self.model == "mlp" and self.arithmetic == "proposal":
            problems.append("the proposal order is the logistic model's order")
        if self.model == "lr" and self.arithmetic != "proposal":
            problems.append("the logistic model uses the proposal order")
        if not 0 < self.ema_coefficient < 1:
            problems.append("the EMA coefficient must lie in (0, 1)")
        if self.screen:
            omega = list(self.step_candidates)
            if omega != sorted(set(omega)) or 1.0 not in omega or omega[0] < 0 or omega[-1] > 1:
                problems.append("Omega must be strictly increasing in [0, 1] and contain 1")
            if self.screen_every < 1:
                problems.append("the query interval must be at least 1")
        if problems:
            raise ServerError("; ".join(problems))
        return self


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class ServerState:
    raw: np.ndarray            # w^t
    ema: np.ndarray            # running average bar w^t (equals raw when output_selection is off)
    m: np.ndarray              # first moment
    v: np.ndarray              # second moment
    shadow: np.ndarray         # short-memory average tilde m^t
    rounds: int = 0
    metric: object = None      # curvature matrix M_t (2-D) or diagonal (1-D); None until first built
    metric_info: dict = field(default_factory=dict)


def initial_state(parameters, settings):
    """Initial state m^0 = 0, v^0 = tau^2 (FedAvg in the direct order: 0), tilde m^0 = 0, bar w^1 = w^1."""
    p = np.asarray(parameters, dtype=np.float64).copy()
    zeros = np.zeros_like(p)
    if settings.arithmetic == "direct":
        v0 = np.full_like(p, settings.tau ** 2) if settings.rule in ("fedadam", "fedyogi") else zeros.copy()
    else:
        # the Uniform Sift and proposal orders start v at tau^2 for every server rule
        v0 = np.full_like(p, settings.tau ** 2)
    return ServerState(p, p.copy(), zeros.copy(), v0, zeros.copy(), 0)


def delivered(state, settings):
    """The running average when output_selection is on, else the last iterate."""
    return state.ema if settings.ema else state.raw


# ---------------------------------------------------------------------------
# Steps 1-3: released increment, moments, direction
# ---------------------------------------------------------------------------

def released_delta(delta, settings):
    """The float64 view of the released delta. The neural-network delta arrives as float32; the logistic deltas
    are float64 already."""
    if settings.arithmetic == "direct":
        effective = np.asarray(delta).copy()
        return effective.astype(np.float64)
    if settings.arithmetic == "uniformsift":
        return np.asarray(delta).astype(np.float64)
    return np.asarray(delta, dtype=np.float64)


def direction(state, d, settings):
    """Moments and the server direction before the curvature transformation (Eqs. (9)-(11)).

    Returns (new_m, new_v, new_shadow, step, info). step is the vector the server would add to w^t at alpha = 1: in
    the direct and Uniform Sift orders the requested step itself, in the proposal order the difference proposal - w
    with proposal = w + requested. With the short-memory direction on, the requested step is the short-memory
    direction rescaled to the length of the FedAdam direction."""
    lr = settings.server_learning_rate
    c = settings.short_coefficient
    info = {}
    if settings.arithmetic == "direct":
        if settings.rule == "fedavg":
            new_m, new_v = d, state.v
            anchor = lr * d
            shadow = c * state.shadow + (1 - c) * d
            short = None
        else:
            new_m = settings.beta1 * state.m + (1 - settings.beta1) * d
            d2 = d * d
            if settings.rule == "fedyogi":
                new_v = state.v + (1 - settings.beta2) * np.sign(d2 - state.v) * d2
            else:
                new_v = settings.beta2 * state.v + (1 - settings.beta2) * d2
            if np.any(new_v < 0):
                raise FloatingPointError("Second moment became negative")
            base = new_m / (np.sqrt(new_v) + settings.tau)
            shadow = c * state.shadow + (1 - c) * d
            anchor = lr * base
            short = lr * shadow / (np.sqrt(new_v) + settings.tau)
        if settings.short_memory:
            requested = (short * (scaled_norm(anchor) / scaled_norm(short)) if scaled_norm(short) > 0
                         else np.zeros_like(short))
        else:
            requested = anchor
        info["requested_norm"] = scaled_norm(requested)
        return new_m, new_v, shadow, requested, info

    if settings.arithmetic == "uniformsift":                # Uniform Sift's FedAdam direction
        first = settings.beta1 * state.m + (1 - settings.beta1) * d
        second = settings.beta2 * state.v + (1 - settings.beta2) * d * d
        step = settings.server_learning_rate * first / (np.sqrt(second) + settings.tau)
        info["requested_norm"] = float(np.linalg.norm(step))
        return first, second, state.shadow, step, info

    # proposal order (logistic regression)
    w = state.raw
    shadow = c * state.shadow + (1 - c) * d
    if settings.rule == "fedavg":
        proposal = w + d
        first, second = state.m, state.v
    else:
        first = settings.beta1 * state.m + (1 - settings.beta1) * d
        if settings.rule == "fedyogi":
            second = state.v - (1 - settings.beta2) * d ** 2 * np.sign(state.v - d ** 2)
        else:
            second = settings.beta2 * state.v + (1 - settings.beta2) * d ** 2
        if np.any(second < 0):
            raise ValueError("Negative second moment")
        requested = lr * first / (np.sqrt(second) + settings.tau)
        if settings.short_memory:
            short = lr * shadow / (np.sqrt(second) + settings.tau)
            requested = (short * (scaled_norm(requested) / scaled_norm(short)) if scaled_norm(short) > 0
                         else np.zeros_like(short))
        proposal = w + requested
    step = proposal - w
    info["requested_norm"] = float(np.linalg.norm(step))
    return first, second, shadow, step, info


# ---------------------------------------------------------------------------
# Step 4: curvature on the direction (curvature_transformation)
# ---------------------------------------------------------------------------

def transform(d, m):
    """d <- |d| M d / |M d| (Eq. (13)): the curvature matrix applied to d, with the length of d kept.

    m is a d x d matrix or, for a diagonal metric kept as a vector, its diagonal. A zero direction stays zero; a
    vanishing or non-finite M d falls back to d."""
    md = m @ d if np.ndim(m) == 2 else np.asarray(m) * d
    dn = float(np.linalg.norm(d))
    mn = float(np.linalg.norm(md))
    if dn == 0:
        return d.copy(), dict(parent_norm=0., raw_norm=0., cosine=None, fallback=False)
    if mn <= np.finfo(float).tiny or not np.isfinite(md).all():
        return d.copy(), dict(parent_norm=dn, raw_norm=mn, cosine=None, fallback=True)
    out = md * dn / mn
    return out, dict(parent_norm=dn, raw_norm=mn, cosine=float(np.dot(d, out) / (dn * np.linalg.norm(out))),
                     fallback=False)


def refresh_due(state, round_index, settings):
    """Whether the curvature matrix is rebuilt in this round: at the first round and, when refresh > 0, at every
    round t with t % refresh == 0 (t counted from 0)."""
    return state.metric is None or (settings.curvature_refresh > 0 and round_index % settings.curvature_refresh == 0)


def curve(raw, step, metric, settings):
    """d <- |u| M u / |M u|. In the proposal order the server forms proposal = w + transform(proposal - w) and
    continues with proposal - w."""
    adjusted, info = transform(step, metric)
    if settings.arithmetic == "proposal":
        proposal = raw + adjusted
        return proposal - raw, info
    return adjusted, info


# ---------------------------------------------------------------------------
# Step 5: candidate models
# ---------------------------------------------------------------------------

def candidate(raw, step, alpha):
    """One candidate model w^t(alpha) = w^t + alpha * d^t. Returns (point, used) with used = alpha * d^t."""
    proposed = alpha * step
    with np.errstate(over="ignore", invalid="ignore"):
        point = raw + proposed
    return point, proposed


# ---------------------------------------------------------------------------
# Step 7: running average and checks
# ---------------------------------------------------------------------------

def ema_update(state, new_raw, settings):
    """bar w^{t+1} = beta_e bar w^t + (1 - beta_e) w^{t+1} when output_selection is on (Eq. (22)), else
    bar w^{t+1} = w^{t+1}."""
    if settings.ema:
        beta = settings.ema_coefficient
        return beta * state.ema + (1 - beta) * new_raw
    return new_raw.copy()


def check_finite(new_raw, new_m, new_v, settings):
    if settings.arithmetic == "proposal":
        if not all(np.isfinite(z).all() for z in (new_raw, new_m, new_v)):
            raise FloatingPointError('Non-finite model/moment')
    elif not np.isfinite(new_raw).all() or not np.isfinite(new_v).all():
        raise FloatingPointError("Non-finite server state")
