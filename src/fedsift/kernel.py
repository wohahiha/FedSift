"""The round loop of one fit, for both model classes (paper Algorithm 1).

run_rounds() runs the T rounds of one fit. Per round t (counted from 0):

  delta        the released aggregate increment sum_k p_k Delta_k (MLPClientsSource for the neural network through
               secure aggregation, LRClientsSource for logistic regression, or a calibration source)
  moments      server_moments: FedAdam, FedYogi or FedAvg (Eqs. (8)-(10))                 server.direction
  short memory short_memory_direction (Eq. (11))                                         server.direction
  curvature    curvature_transformation: M_t from curvature_hook every `refresh` rounds,
               applied to the direction (Eqs. (12)-(13))                                 server.curve
  candidates   w(alpha) = w + alpha d for alpha in Omega on a query round, alpha = 1 otherwise
  screen       loss_difference_screening every h rounds on the candidates (Section 4.4) screen_hook
  w^{t+1}      the chosen candidate
  average      output_selection: the running average of the iterates (Eq. (22))          server.ema_update

On a round without a screen query only the alpha = 1 candidate is formed.

The Uniform Sift comparator (server_moments.arithmetic = "uniformsift") keeps UniformSift's own order: moments,
direction, the step alpha from its J screen (uniformsift_hook), then w + alpha * direction.

The loop never reads client data itself:
  * a delta source gives the released delta of round t: source.delta(t, raw, sigma) -> 1-D array (float32 for the
    neural network, float64 for the logistic model);
  * curvature_hook(raw) -> (metric, info): metric a d x d array or the diagonal as a 1-D array; it reads V_ctrl;
  * screen_hook(t, raw, candidates) -> (index, receipt): candidates is a list of dicts with keys alpha, point
    (w(alpha), float64) and step (point - raw as used); index selects one of them; it reads V_ctrl;
  * uniformsift_hook(t, raw, direction) -> (alpha, receipt).
"""

from __future__ import annotations

import math
import time

import numpy as np

from uniformsift.artifacts import array_sha256

from . import server as S


MLP_MODEL = "mlp16_tanh"


class KernelError(ValueError):
    """A fit cannot start or continue under its configuration."""


# ---------------------------------------------------------------------------
# Delta sources
# ---------------------------------------------------------------------------

class MLPClientsSource:
    """The neural-network clients, combined by secure aggregation (clients_mlp.training_round).
    settings: clients_mlp.mlp_settings(config). The released delta is float32(-eta_l * gradient_sum / capacity); the
    block scales of output-weight gradient scaling are kept for every round in which they apply."""

    def __init__(self, clients, server, settings, capacity, query_prefix):
        self.clients, self.server, self.settings = list(clients), server, settings
        self.capacity, self.query_prefix = capacity, query_prefix
        self.shapes = []

    def delta(self, t, raw, sigma):
        from .clients_mlp import training_round   # loads secure aggregation (cryptography) only when it is used
        s = self.settings
        delta, _, shape = training_round(self.clients, self.server, raw, s["mechanism"], s["clip_norm"], sigma,
                                         f"{self.query_prefix}:gradient:{t}", s["local_learning_rate"],
                                         self.capacity, s["feature_count"])
        self.shapes.append(shape)
        return delta


class LRClientsSource:
    """The logistic-regression clients (clients_lr.aggregate_round): sum_k p_k Delta_k in client order (Eq. (8)).
    settings: clients_lr.lr_settings(config); noise: a clients_lr.LRNoise; attack: the malicious client of an attack
    fit, or None. The per-round diagnostics are kept."""

    def __init__(self, clients, settings, noise, attack=None):
        self.clients, self.settings, self.noise = list(clients), settings, noise
        self.attack = attack
        self.diagnostics = []

    def delta(self, t, raw, sigma):
        from .clients_lr import aggregate_round
        delta, diagnostic = aggregate_round(self.clients, raw, self.settings, sigma, t + 1, self.noise,
                                            attack=self.attack)
        self.diagnostics.append(diagnostic)
        return delta


# ---------------------------------------------------------------------------
# Uniform Sift's step rule (uniformsift_step_rule)
# ---------------------------------------------------------------------------

class UniformSiftScreen:
    """Uniform Sift's per-round step choice for the Uniform Sift comparator: contrast radii from the current state and
    direction; alpha = 1 when the method is full_step or the smallest radius is at most 1e-14, otherwise
    select_private_step on the protected screening sum that protected_sum() returns (a subclass computes it; this class
    reads it from a given array)."""

    def __init__(self, protected_screen_sums, screen_capacity, sigma_screen, method, feature_count,
                 model=MLP_MODEL, tight=False):
        from uniformsift.privacy import fixed_point_sensitivity
        from uniformsift.selection import method_name
        self.sums = np.asarray(protected_screen_sums)
        self.capacity, self.sigma, self.method = screen_capacity, sigma_screen, method
        self.full_step = method_name(method) == "full_step"
        self.feature_count, self.model, self.tight = feature_count, model, tight
        self.sensitivity = fixed_point_sensitivity(math.sqrt(8), 8)

    def protected_sum(self, t, raw, direction, radii):
        return self.sums[t]

    def __call__(self, t, raw, direction):
        from uniformsift.selection import STEP_GRID, contrast_radii, select_private_step
        radii = contrast_radii(raw, direction, self.model, self.feature_count, tight=self.tight)
        receipt = {"radii": radii.tolist(), "queried": False}
        if self.full_step or np.min(radii) <= 1e-14:
            receipt["protected_sum"] = np.zeros(8).tolist()
            return 1.0, receipt
        protected = self.protected_sum(t, raw, direction, radii)
        winner, detail = select_private_step(protected, self.capacity, radii, self.sigma, self.sensitivity,
                                             self.method)
        receipt.update(queried=True, protected_sum=np.asarray(protected).tolist(), selection=detail)
        return float(STEP_GRID[winner]), receipt


# ---------------------------------------------------------------------------
# Round loop
# ---------------------------------------------------------------------------

class FitTrace:
    """What run_rounds returns: the final state, the released deltas, the chosen alphas, the receipts and the
    per-round state hashes."""

    def __init__(self, settings, initial):
        self.settings = settings
        self.initial = np.asarray(initial, dtype=np.float64).copy()
        self.deltas, self.alphas, self.receipts = [], [], []
        self.raw_hashes, self.state_hashes = [], []
        self.screen_receipts, self.curvature_receipts = [], []
        self.state = None
        self.seconds = None

    @property
    def delivered(self):
        return S.delivered(self.state, self.settings)

    def arrays(self):
        dtype = np.float32 if self.settings.model == "mlp" else np.float64
        out = {"initial": self.initial, "final": self.delivered, "raw_final": self.state.raw,
               "ema_final": self.state.ema, "noisy_deltas": np.array(self.deltas, dtype=dtype),
               "alphas": np.array(self.alphas, dtype=np.float64)}
        return out

    def summary(self):
        r = self.receipts
        return {
            "rounds": len(r), "raw_hashes": self.raw_hashes,
            "screen_queries": int(sum(x.get("queried", False) for x in r)),
            "accepted_below_one": int(sum(x.get("queried", False) and x["alpha"] < 1 for x in r)),
            "curvature_refreshes": len(self.curvature_receipts),
            "seconds": self.seconds,
        }


def _snapshot(state):
    return [array_sha256(state.raw), array_sha256(state.m), array_sha256(state.v)]


def run_rounds(config, initial, sigmas, source, *, curvature_hook=None, screen_hook=None, uniformsift_hook=None,
               observer=None, settings=None):
    """Run the T = len(sigmas) rounds of one fit from the initial parameters.

    config: a validated configuration (config.py); every server number is read from it.
    sigmas: the per-round noise multipliers handed to the source (schedule.py, or a PRV table).
    observer(t, state, receipt) is called after each round.
    """
    started = time.time()
    settings = settings or S.ServerSettings.from_config(config)
    if len(sigmas) != config["rounds"]:
        raise KernelError(f"{len(sigmas)} sigmas for {config['rounds']} rounds")
    if settings.curvature and curvature_hook is None:
        raise KernelError("the curvature transformation is on but no curvature hook (public_reference.reference_hooks) was given")
    if settings.screen and screen_hook is None:
        raise KernelError("loss-difference screening is on but no screen hook (public_reference.reference_hooks) was given")
    if settings.uniformsift_screen and uniformsift_hook is None:
        raise KernelError("the UniformSift step rule is on but no UniformSift screen hook was given")
    if uniformsift_hook is not None and settings.arithmetic != "uniformsift":
        raise KernelError("the UniformSift screen hook belongs to UniformSift's operation order")
    state = S.initial_state(initial, settings)
    trace = FitTrace(settings, state.raw)
    for t, sigma in enumerate(sigmas):
        raw_delta = source.delta(t, state.raw, sigma)
        trace.deltas.append(np.array(raw_delta, copy=True))
        if settings.arithmetic == "uniformsift":
            state, receipt = _uniformsift_round(state, raw_delta, settings, t, uniformsift_hook)
        else:
            state, receipt = _fedsift_round(state, raw_delta, settings, t, curvature_hook, screen_hook, trace)
        trace.alphas.append(receipt["alpha"])
        trace.receipts.append(receipt)
        trace.raw_hashes.append(array_sha256(state.raw))
        trace.state_hashes.append(_snapshot(state))
        if observer is not None:
            observer(t, state, receipt)
    trace.state = state
    trace.seconds = time.time() - started
    return trace


def _uniformsift_round(state, raw_delta, settings, t, hook):
    d = S.released_delta(raw_delta, settings)
    first, second, _, direction, info = S.direction(state, d, settings)
    alpha, screen = (1.0, None) if hook is None else hook(t, state.raw, direction)
    norm = float(np.linalg.norm(direction))
    parameters = state.raw + alpha * direction
    if not np.all(np.isfinite(parameters)) or not np.all(np.isfinite(second)):
        raise FloatingPointError("Non-finite server state")
    receipt = {"round": t + 1, "alpha": float(alpha), "queried": bool(screen and screen.get("queried")),
               "requested_norm": norm, "step_norm": alpha * norm, "screen": screen}
    new = S.ServerState(parameters, parameters.copy(), first, second, state.shadow, state.rounds + 1)
    return new, receipt


def _fedsift_round(state, raw_delta, settings, t, curvature_hook, screen_hook, trace):
    raw = state.raw
    receipt = {"round": t + 1, "queried": False}
    d = S.released_delta(raw_delta, settings)
    new_m, new_v, shadow, step, info = S.direction(state, d, settings)
    receipt["requested_norm"] = info["requested_norm"]
    metric, metric_info = state.metric, state.metric_info
    if settings.curvature:
        if S.refresh_due(state, t, settings):
            metric, metric_info = curvature_hook(raw)
            trace.curvature_receipts.append(dict(round=t + 1, **(metric_info or {})))
        step, transform_info = S.curve(raw, step, metric, settings)
        receipt["curvature"] = transform_info
    queried = settings.screen and (t + 1) % settings.screen_every == 0
    alphas = settings.step_candidates if queried else (1.0,)
    candidates = []
    for alpha in alphas:
        point, used = S.candidate(raw, step, alpha)
        candidates.append({"alpha": float(alpha), "point": point, "step": used})
    if queried:
        index, screen_receipt = screen_hook(t, raw, candidates)
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(candidates):
            raise KernelError("the screen hook must return the index of one candidate")
        chosen = candidates[int(index)]
        receipt["queried"] = True
        receipt["screen"] = screen_receipt
        trace.screen_receipts.append(dict(round=t + 1, alpha=chosen["alpha"], receipt=screen_receipt))
    else:
        chosen = candidates[0]
    new_raw = chosen["point"]
    receipt["alpha"] = chosen["alpha"]
    S.check_finite(new_raw, new_m, new_v, settings)
    new_ema = S.ema_update(state, new_raw, settings)
    receipt["step_norm"] = S.scaled_norm(new_raw - raw)
    new = S.ServerState(new_raw, new_ema, new_m, new_v, shadow, state.rounds + 1, metric, metric_info)
    return new, receipt
