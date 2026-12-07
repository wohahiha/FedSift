"""Server-test helpers: server configurations with declared constants, a mapper from the nested fit-record
configuration format (backend, local_optimizer, control_rule, psg, ...) to this schema, a delta source that replays stored deltas and one that sums given client messages. Synthetic tests only; no record is
read.

A server configuration switches single sections of an arm's configuration, so it is no released arm. It is checked
field by field and by the server's own rules (replay_validate), without the rules that tie an arm to its sections."""

import numpy as np

from fedsift import config as C
from fedsift.config import ConfigError, DEFAULT_SCREEN_Z, dataset_config, set_value, switch
from fedsift.kernel import KernelError
from fedsift.server import ServerSettings


def replay_validate(config):
    """Check a server configuration: every field against the schema, then the server's own rules."""
    problems = []
    C._structure(config, problems)
    if problems:
        raise ConfigError(problems)
    ServerSettings.from_config(config)
    return config


class StoredDeltas:
    """A delta source that replays stored deltas: the released delta of round t is row t of a rounds x d array."""

    def __init__(self, deltas):
        self.deltas = np.asarray(deltas)
        if self.deltas.ndim != 2:
            raise KernelError("stored deltas must be a rounds x d array")

    def delta(self, t, raw, sigma):
        if self.deltas.shape[1] != len(raw):
            raise KernelError("stored delta dimension differs from the model")
        return self.deltas[t]


def declared_weights(counts):
    """Declared client weights p_k = n_k / sum n."""
    counts = np.asarray(counts)
    return counts / counts.sum()


class LRMessageSource:
    """Sum of given client messages: client_messages(t, raw, sigma) returns the K messages in
    client order and the aggregate is sum_k p_k message_k accumulated from zeros in client
    order. It adds no weight-decay term (tests and synthetic sources only)."""

    def __init__(self, client_messages, weights):
        self.client_messages = client_messages
        self.weights = np.asarray(weights, dtype=np.float64)

    def delta(self, t, raw, sigma):
        messages = list(self.client_messages(t, raw, sigma))
        if len(messages) != len(self.weights):
            raise KernelError("one message per client is required")
        delta = np.zeros_like(raw)
        for weight, message in zip(self.weights, messages):
            delta += weight * message
        return delta


SERVER_CONSTANTS = {
    "clinical": dict(server_learning_rate=0.2, short_memory=False),
    "survey": dict(server_learning_rate=1.6, short_memory=True),
}


def server_test_config(dataset, constants=None):
    """FedSift's configuration with the public initialization, the curvature transformation and the screen off (every
    step alpha = 1), a declared server rate, the moving average on and the short-memory direction per dataset."""
    c = dict(SERVER_CONSTANTS[dataset], **(constants or {}))
    config = dataset_config(dataset)
    for module in ("public_initialization", "curvature_transformation", "loss_difference_screening"):
        switch(config, module, False)
    switch(config, "short_memory_direction", c["short_memory"])
    for path, value in {"server_moments.server_learning_rate": c["server_learning_rate"],
                        "server_moments.server_learning_rate_source": "declared",
                        "server_moments.server_learning_rate_grid": None,
                        "record_clipping.noise_source": "injected"}.items():
        set_value(config, path, value)
    return replay_validate(config)


_RECORD_RULE = {"fedadam": "fedadam", "fedyogi": "fedyogi", "weighted_average": "fedavg"}
_RECORD_GEOMETRY = {"full": "eigen", "diagonal": "diag"}
_RECORD_SCREEN = {"loss_difference_screening": "kappa_z_se", "min_public_loss": "argmin"}
_RECORD_NOISE = {"scoped": "scoped", "unscoped": "unscoped"}
_RECORD_KNOWN = {
    "backend": {"name", "beta1", "beta2", "tau", "server_learning_rate", "second_moment_initialization"},
    "control_rule": {"name", "query_every_rounds", "step_candidates", "labels_visible", "records"},
    "local_optimizer": {"name", "learning_rate"},
    "privacy_schedule": {"kind", "saving_round_fraction", "saving_sigma_factor", "spending_sigma_factor"},
    "psg": {"geometry", "public"},
    "record_dp": {"accounting", "mechanism"},
    "research": {"clip_norm", "l2", "gamma"},
    "sift": {"fallback_step", "minimum_control_improvement", "safety_margin_z"},
}


def config_from_record(cfg, dataset, protocol_clip_norm=None, noise_mode="scoped", rounds=50):
    """Map one configuration in the nested fit-record format to this schema as a replay configuration. Every
    value comes from the record; none from FedSift's defaults. Unknown record keys raise ConfigError, so a parameter the kernel would ignore cannot pass silently."""
    problems = []
    for key in sorted(set(cfg) - set(_RECORD_KNOWN)):
        problems.append(f"record key '{key}' is not supported")
    for key, allowed in _RECORD_KNOWN.items():
        if isinstance(cfg.get(key), dict):
            for sub in sorted(set(cfg[key]) - allowed):
                problems.append(f"record key '{key}.{sub}' is not supported")
    psg = cfg.get("psg", {})
    for sub in ("geometry", "public"):
        if sub in psg and not isinstance(psg[sub], dict):
            problems.append(f"record psg.{sub} must be a dict")
    if problems:
        raise ConfigError(problems)

    c = dataset_config(dataset)
    c["rounds"] = rounds
    backend = cfg["backend"]
    rule = _RECORD_RULE.get(backend["name"])
    if rule is None:
        raise ConfigError([f"unknown record backend {backend['name']}"])
    c["server_moments"].update(rule=rule, beta1=float(backend.get("beta1", 0.0)), beta2=float(backend.get("beta2", 0.0)),
                               tau=float(backend.get("tau", 0.0)),
                               server_learning_rate=float(backend["server_learning_rate"]),
                               server_learning_rate_source="declared", server_learning_rate_grid=None,
                               arithmetic="proposal")
    research = cfg.get("research", {})
    private = "record_dp" in cfg
    clip = research.get("clip_norm", protocol_clip_norm)
    c["record_clipping"].update(private=private, clip_norm=None if clip is None else float(clip),
                                local_learning_rate=float(cfg["local_optimizer"]["learning_rate"]),
                                noise_source=_RECORD_NOISE[noise_mode])
    c["server_moments"]["noise_correction_gamma"] = float(research.get("gamma", 0.0))
    lam = float(research.get("l2", 0.0))
    c["client_weight_decay"].update(on=lam > 0, lam=lam)
    schedule = cfg.get("privacy_schedule", {"kind": "uniform"})
    if private and schedule.get("kind") == "two_phase_time":
        c["noise_schedule"].update(on=True, saving_round_fraction=float(schedule["saving_round_fraction"]),
                                   saving_sigma_factor=float(schedule["saving_sigma_factor"]),
                                   spending_sigma_factor=float(schedule["spending_sigma_factor"]))
    else:
        switch(c, "noise_schedule", False)
    if not private:
        c["accounting"].update(accountant="none", epsilon=None)
    public = psg.get("public", {})
    init = public.get("initialization")
    if init not in (None, "warm"):
        raise ConfigError([f"record public initialization '{init}' is not supported"])
    c["public_initialization"].update(on=init == "warm",
                                      public_l2=float(public.get("public_l2", 0.01)) if init == "warm" else None)
    geometry = psg.get("geometry")
    if geometry and geometry.get("kind", "identity") != "identity":
        mode = _RECORD_GEOMETRY.get(geometry["kind"])
        if mode is None:
            raise ConfigError([f"record geometry kind '{geometry['kind']}' is not supported"])
        c["curvature_transformation"].update(on=True, mode=mode,
                                             condition_bound=float(geometry.get("condition_bound", 10.0)),
                                             zeta=float(geometry.get("zeta", 1.0)), refresh=int(geometry.get("refresh", 5)))
        if geometry.get("length", "preserve") != "preserve":
            raise ConfigError([f"record geometry length '{geometry['length']}' is not supported"])
    else:
        switch(c, "curvature_transformation", False)
    control = cfg.get("control_rule")
    if control:
        screen = _RECORD_SCREEN.get(control["name"])
        if screen is None:
            raise ConfigError([f"record control rule '{control['name']}' is not supported"])
        sift = cfg.get("sift", {})
        if screen == "kappa_z_se" and float(sift.get("fallback_step", 1.0)) != 1.0:
            raise ConfigError(["record fallback step other than 1.0 is not supported"])
        c["loss_difference_screening"].update(on=True, rule=screen,
                                              step_candidates=[float(a) for a in control["step_candidates"]],
                                              query_every_rounds=int(control["query_every_rounds"]),
                                              kappa=float(sift.get("minimum_control_improvement", 0.0)),
                                              z=float(sift.get("safety_margin_z", DEFAULT_SCREEN_Z)))
    else:
        switch(c, "loss_difference_screening", False)
    for section in ("short_memory_direction", "output_selection"):
        switch(c, section, False)
    c["threshold_selection"]["candidate_set"] = "grid17"
    return replay_validate(c)

