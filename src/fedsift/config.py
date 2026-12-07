"""Configurations of FedSift and of the arms it is compared with.

One configuration is a plain nested dict. Its top level names the dataset, the arm, the stage, the number of rounds
and the number of clients; each further section holds the settings of one part of the method:

  model                      model class and size
  calibration                runs of the server-learning-rate calibration on V_ctrl
  preprocessing              preprocessing fitted on V_ctrl
  record_clipping            the DP-SGD client update: record clipping and Gaussian noise
  output_weight_scaling      gradients scaled by the output weights instead of clipping (neural network)
  client_weight_decay        client weight decay of the logistic model, bias excluded
  noise_schedule             two-phase noise schedule (off: constant sigma)
  accounting                 privacy accounting (zCDP on Clinical/Survey, PRV on Pima/Debrecen)
  public_initialization      initialization fitted on the consented public records
  server_moments             the server optimizer (FedAdam, FedYogi or FedAvg) and its moments
  short_memory_direction     short-memory direction, norm-matched to the FedAdam direction
  curvature_transformation   public curvature transformation of the server step
  loss_difference_screening  step-coefficient screen on V_ctrl (kappa, z times the standard error)
  uniformsift_step_rule      UniformSift's own step rule (UniformSift arm only)
  configuration_search       the candidate search of each arm
  threshold_selection        decision threshold chosen on V_sel at a recall target
  aggregation_weights        aggregation weights from declared client counts
  output_selection           moving-average output and the choice of the delivered model on V_ctrl
  consent                    the consented public reference set and the consent scenarios

Every hyperparameter is a field of that dict. Fields that the search, the calibration run or the data fix later hold
None until then; validate() accepts None there and rejects it with resolved=True, which the runner requires before a
fit starts. The field defaults, and dataset_config(dataset), are FedSift's configuration as evaluated in the paper:
Section 4 describes its mechanisms, and Section 5.1 the comparison methods, the controls and the ablations.

arm_config(dataset, arm) builds the configuration of one arm; arm_fixed_values(arm) gives the values that hold after
every candidate row of the arm's search (search.candidate_configs).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math

from .constants import CALIBRATION_STAGE, CONSENT_NAMESPACE, CONSENT_SPLIT_NAMESPACE, FORMAL_STAGE, SCENARIOS, \
    SEARCH_STAGE, STAGES

SCHEMA = "fedsift-config"
DEFAULT_SCREEN_Z = 1.6448536269514722   # one-sided 95% normal quantile: the screen z the comparators start from
FEDSIFT_SCREEN_Z = 0.5                  # FedSift's screen z
FEDSIFT_QUERY_EVERY = 2                 # FedSift queries the screen every second round
COMPARATOR_QUERY_EVERY = 5              # the screen query interval the comparators start from
STEP_CANDIDATES = (0.0, 0.25, 0.5, 0.75, 1.0)
EIGEN_CURVATURE_MAX_DIMENSION = 512     # eigenvector curvature up to this model dimension, diagonal above it


class ConfigError(ValueError):
    """Raised by validate(); .problems lists every check that failed."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("Invalid configuration:\n  " + "\n  ".join(self.problems))


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

# inputs count the bias coordinate. Neural network: d = hidden * inputs + hidden + 1 (Clinical 4,417, Survey 369);
# logistic model: d = inputs (Pima 9, Debrecen 20).
DATASETS = {
    "clinical": dict(model="mlp", inputs=275, hidden_units=16, accountant="zcdp",
                     search_kind="in_budget_reference", search_candidates=4, search_rounds=20,
                     search_score="brier",
                     eta_grid=(0.05, 0.1, 0.2, 0.4), fedavg_eta_grid=(1.0, 2.0, 4.0, 8.0),
                     threshold_sensitivity_grid="grid101", pima_zeros_missing=False,
                     b2_covariate="number_inpatient", b3_client="client_0"),
    "survey": dict(model="mlp", inputs=22, hidden_units=16, accountant="zcdp",
                   search_kind="in_budget_reference", search_candidates=4, search_rounds=50,
                   search_score="log_loss",
                   eta_grid=(0.2, 0.4, 0.8, 1.6), fedavg_eta_grid=(1.0, 10.0, 30.0, 100.0),
                   threshold_sensitivity_grid="grid101", pima_zeros_missing=False,
                   b2_covariate="BMI", b3_client="client_0"),
    "pima": dict(model="lr", inputs=9, hidden_units=None, accountant="prv",
                 search_kind="roster_outside_epsilon", search_candidates=48, search_rounds=50,
                 search_score="inner_validation_log_loss",
                 eta_grid=None, fedavg_eta_grid=None,
                 threshold_sensitivity_grid="grid17", pima_zeros_missing=True,
                 b2_covariate="BMI", b3_client="positive_share_30"),
    "debrecen": dict(model="lr", inputs=20, hidden_units=None, accountant="prv",
                     search_kind="roster_outside_epsilon", search_candidates=48, search_rounds=50,
                     search_score="inner_validation_log_loss",
                     eta_grid=None, fedavg_eta_grid=None,
                     threshold_sensitivity_grid="grid17", pima_zeros_missing=False,
                     b2_covariate="2", b3_client="positive_share_30"),
}


def model_dimension(kind, inputs, hidden_units):
    if kind == "mlp":
        return hidden_units * inputs + hidden_units + 1
    return inputs


def curvature_mode(d):
    """Eigenvector curvature up to EIGEN_CURVATURE_MAX_DIMENSION parameters, diagonal curvature above it (the cost of
    an eigendecomposition grows with d^3): diagonal on Clinical (d = 4,417), eigenvectors on Survey, Pima and Debrecen."""
    return "eigen" if d <= EIGEN_CURVATURE_MAX_DIMENSION else "diag"


# ---------------------------------------------------------------------------
# Field schema
# ---------------------------------------------------------------------------

class F:
    """One field: kind in bool | int | float | enum | str | floats; nullable allows None."""

    def __init__(self, kind, default, low=None, high=None, low_open=False, high_open=False,
                 choices=None, nullable=False, fixed=False):
        self.kind, self.default, self.low, self.high = kind, default, low, high
        self.low_open, self.high_open, self.choices = low_open, high_open, choices
        self.nullable, self.fixed = nullable, fixed

    def problem(self, value):
        if value is None:
            return None if self.nullable else "must not be None"
        if self.kind == "bool":
            if not isinstance(value, bool):
                return "must be a bool"
        elif self.kind == "enum" or self.kind == "str":
            if not isinstance(value, str):
                return "must be a string"
            if self.choices is not None and value not in self.choices:
                return f"must be one of {list(self.choices)}"
        elif self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                return "must be an int"
            if self._range(value):
                return self._range(value)
        elif self.kind == "float":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return "must be a finite number"
            if self._range(value):
                return self._range(value)
        elif self.kind == "floats":
            if not isinstance(value, (list, tuple)) or not value:
                return "must be a non-empty list of numbers"
            for v in value:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    return "must hold finite numbers only"
                if self._range(v):
                    return "element " + self._range(v)
        if self.fixed and _canon(value) != _canon(self.default):
            return f"is fixed at {self.default!r}"
        return None

    def _range(self, v):
        if self.low is not None and (v < self.low or (self.low_open and v == self.low)):
            return f"must be {'>' if self.low_open else '>='} {self.low}"
        if self.high is not None and (v > self.high or (self.high_open and v == self.high)):
            return f"must be {'<' if self.high_open else '<='} {self.high}"
        return None


def _bool(default, **kw):
    return F("bool", default, **kw)


def _enum(default, choices, **kw):
    return F("enum", default, choices=tuple(choices), **kw)


def _float(default, **kw):
    return F("float", default, **kw)


def _int(default, **kw):
    return F("int", default, **kw)


# None marks a value set later by the search, the calibration run or the data. "fixed" fields take only their default.
FIELDS = {
    "_top": {
        "schema": _enum(SCHEMA, (SCHEMA,)),
        "dataset": _enum("clinical", DATASETS),
        "arm": F("str", "fedsift"),
        "stage": _enum(FORMAL_STAGE, STAGES),
        "rounds": _int(50, low=1),
        "clients": _int(5, low=1),
    },
    "model": {
        "kind": _enum("mlp", ("mlp", "lr")),
        "inputs": _int(275, low=1),
        "hidden_units": _int(16, low=1, nullable=True),
        "activation": _enum("tanh", ("tanh", "none")),
        "d": _int(4417, low=1),
    },
    "calibration": {   # reads V_ctrl only (and V_sel for the server learning rate on Clinical/Survey)
        "runs": _int(3, low=1),
    },
    "preprocessing": {
        "on": _bool(True, fixed=True),
        "fit_on": _enum("V_ctrl", ("V_ctrl",)),
        "lr_imputation": _enum("median", ("median",)),
        "lr_standardize": _bool(True),
        "zeros_as_missing": _bool(False),
        "mlp_encoding": _enum("bounded", ("bounded",)),
        "mlp_clip_value": _float(5.0, fixed=True),
        "mlp_row_norm": _float(math.sqrt(24.0), fixed=True),
        "mlp_input_bound": _float(5.0, fixed=True),
    },
    "record_clipping": {
        "on": _bool(True, fixed=True),
        "private": _bool(True),
        "clip_norm": _float(None, low=0.0, low_open=True, nullable=True),
        "local_learning_rate": _float(None, low=0.0, low_open=True, nullable=True),
        "local_optimizer": _enum("sgd", ("sgd",)),
        # keyed: the neural-network clients' keyed streams (noise.client_noises); scoped and unscoped: the logistic
        # clients' keys with and without the study and repetition (clients_lr.noise_key); uniformsift_pima:
        # UniformSift's Pima key; injected: a stored table of normals
        "noise_source": _enum("keyed", ("keyed", "scoped", "unscoped", "uniformsift_pima", "injected")),
        "noise_stream": _enum("independent", ("independent",)),
    },
    "output_weight_scaling": {
        "on": _bool(False),
        "bound": _float(5.0, fixed=True),
    },
    "client_weight_decay": {
        "on": _bool(False),
        "lam": _float(0.0, low=0.0),
        "exclude_bias": _bool(True, fixed=True),
    },
    "noise_schedule": {
        "on": _bool(False),
        "saving_round_fraction": _float(0.4, low=0.0, high=1.0, low_open=True, high_open=True),
        "saving_sigma_factor": _float(1.35, low=0.0, low_open=True),
        "spending_sigma_factor": _float(0.85, low=0.0, low_open=True),
    },
    "accounting": {
        "on": _bool(True, fixed=True),
        "accountant": _enum("zcdp", ("zcdp", "prv", "none")),
        "epsilon": _float(8.0, low=0.0, low_open=True, nullable=True),
        "delta": _float(1e-5, low=0.0, high=1.0, low_open=True, high_open=True),
        "search_inside_epsilon": _bool(True),
        "search_reference_epsilon": _float(4.0, low=0.0, low_open=True),
        "search_rho_fraction": _float(0.5, low=0.0, high=1.0, low_open=True, high_open=True),
    },
    "public_initialization": {
        "on": _bool(True),
        "public_l2": _float(None, low=0.0, low_open=True, nullable=True),
        # the start when the public initialization is off; lr_common_random: the common random start of the
        # logistic comparators
        "off_init": _enum("mlp_paired_nonzero", ("lr_zeros_logit_prevalence", "mlp_paired_nonzero", "mlp_zero_output",
                                                 "lr_common_random")),
        "lbfgs_maxiter": _int(1000, low=1),
        "lbfgs_gtol": _float(1e-8, low=0.0, low_open=True),
        "lbfgs_ftol": _float(1e-12, low=0.0, low_open=True),
        "lbfgs_maxls": _int(40, low=1),
    },
    "server_moments": {
        "on": _bool(True, fixed=True),
        "rule": _enum("fedadam", ("fedadam", "fedyogi", "fedavg")),
        "beta1": _float(0.9, low=0.0, high=1.0, high_open=True),
        "beta2": _float(0.99, low=0.0, high=1.0, high_open=True),
        "tau": _float(0.001, low=0.0),
        "second_moment_initialization": _enum("tau_squared", ("tau_squared",)),
        "server_learning_rate": _float(None, low=0.0, low_open=True, nullable=True),
        "server_learning_rate_source": _enum("calibration", ("calibration", "declared", "search")),
        "server_learning_rate_grid": F("floats", None, low=0.0, low_open=True, nullable=True),
        # direct: the server adds the requested step (neural network); uniformsift: UniformSift's FedAdam update;
        # proposal: the server forms w + step and continues with the difference (logistic model)
        "arithmetic": _enum("direct", ("direct", "uniformsift", "proposal")),
        "noise_correction_gamma": _float(0.0, fixed=True),
    },
    "short_memory_direction": {
        "on": _bool(True),
        "coefficient": _float(0.5, low=0.0, high=1.0, low_open=True, high_open=True),
        "norm_matched": _bool(True, fixed=True),
    },
    "curvature_transformation": {
        "on": _bool(True),
        "mode": _enum("eigen", ("eigen", "diag")),
        "condition_bound": _float(10.0, low=1.0),
        "zeta": _float(None, low=0.0, low_open=True, nullable=True),
        "refresh": _int(5, low=0),
    },
    "loss_difference_screening": {
        "on": _bool(True),
        "rule": _enum("kappa_z_se", ("kappa_z_se", "argmin")),
        "step_candidates": F("floats", list(STEP_CANDIDATES), low=0.0, high=1.0),
        "kappa": _float(0.0, low=0.0),
        "z": _float(FEDSIFT_SCREEN_Z, low=0.0),
        "query_every_rounds": _int(FEDSIFT_QUERY_EVERY, low=1),
        "fallback_step": _float(1.0, fixed=True),
        "probability_clip": _float(1e-7, low=0.0, high=0.5, low_open=True, high_open=True),
        "records": _enum("V_ctrl", ("V_ctrl",)),
    },
    "uniformsift_step_rule": {
        "on": _bool(False),
        "records": _enum("V_ctrl", ("V_ctrl",)),
        # the J screen on the neural network; on the logistic model UniformSift's Pima control rule, whose values are
        # the five fields below (None otherwise)
        "rule": _enum("j_screen", ("j_screen", "pima_control_rule")),
        "kappa": _float(None, low=0.0, nullable=True),
        "z": _float(None, low=0.0, nullable=True),
        "query_every_rounds": _int(None, low=1, nullable=True),
        "step_candidates": F("floats", None, low=0.0, high=1.0, nullable=True),
        "probability_clip": _float(None, low=0.0, high=0.5, low_open=True, high_open=True, nullable=True),
    },
    "configuration_search": {
        "on": _bool(True, fixed=True),
        "kind": _enum("in_budget_reference", ("in_budget_reference", "roster_outside_epsilon")),
        "candidates": _int(4, low=1),
        "search_rounds": _int(20, low=1),
        "score": _enum("brier", ("brier", "log_loss", "inner_validation_log_loss")),
        "tie_order": _enum("score_then_ties", ("score_then_ties",)),
    },
    "threshold_selection": {
        "on": _bool(True, fixed=True),
        "rule": _enum("recall_target", ("recall_target",)),
        "recall_target": _float(0.85, fixed=True),
        "candidate_set": _enum("observed_scores", ("observed_scores", "grid101", "grid17")),
        "records": _enum("V_sel", ("V_sel",)),
        "tie_order": _enum("precision_then_larger_threshold", ("precision_then_larger_threshold",)),
        "unreachable": _enum("highest_recall", ("highest_recall",)),
    },
    "aggregation_weights": {
        "on": _bool(True, fixed=True),
        "weights": _enum("declared_counts", ("declared_counts",)),
    },
    "output_selection": {
        "on": _bool(True),
        "coefficient": _float(0.9, low=0.0, high=1.0, low_open=True, high_open=True),
        # what a formal fit delivers at round T: "ema", the moving average e^T; "ctrl_min", whichever of e^T and the
        # raw iterate w^T has the lower noise-free mean log loss on V_ctrl, ties to e^T (fits.output_selection)
        "output": _enum("ema", ("ema", "ctrl_min")),
    },
    "consent": {
        "on": _bool(True),
        "consent_share": _float(0.2, fixed=True),
        "consent_namespace": _enum(CONSENT_NAMESPACE, (CONSENT_NAMESPACE,)),
        "split_namespace": _enum(CONSENT_SPLIT_NAMESPACE, (CONSENT_SPLIT_NAMESPACE,)),
        "stratum_rule": _enum("positive_containing", ("positive_containing",)),
        "scenario": _enum("B0", SCENARIOS),
        "b1_odds_ratio_positive": _float(2.0, fixed=True),
        "b1_odds_ratio_negative": _float(0.5, fixed=True),
        "b2_covariate": F("str", None, nullable=True),
        "b2_log_odds_per_sd": _float(-math.log(2.0), fixed=True),
        "b3_client": _enum("client_0", ("client_0", "positive_share_30")),
        "fallback": _enum("uniformsift_roles", ("uniformsift_roles",)),
    },
}
SECTIONS = tuple(s for s in FIELDS if s != "_top")
SWITCHED_SECTIONS = tuple(s for s in SECTIONS if "on" in FIELDS[s])
# fields held by omission at their default: blank_config leaves them out, validate accepts them absent, and
# config_sha256 hashes a present default like an absent one
OPTIONAL_FIELDS = frozenset({("output_selection", "output")})

# Fields that hold None until the search, the calibration run or the data fix them; resolved=True rejects None.
RESOLVE_LATER = {
    ("record_clipping", "clip_norm"): "search candidate (not used with output-weight scaling)",
    ("record_clipping", "local_learning_rate"): "search candidate",
    ("public_initialization", "public_l2"): "search candidate (used with the public initialization)",
    ("server_moments", "server_learning_rate"): "calibration run (Clinical/Survey) or roster (Pima/Debrecen)",
    ("curvature_transformation", "zeta"): "search candidate (used with the curvature transformation)",
}

# Off states that change a value; switch() writes them.
UNIFORMSIFT_CONTROL_FIELDS = ("kappa", "z", "query_every_rounds", "step_candidates", "probability_clip")
OFF_STATE = {"client_weight_decay": {"lam": 0.0},
             "uniformsift_step_rule": {"rule": "j_screen", **{field: None for field in UNIFORMSIFT_CONTROL_FIELDS}}}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _canon(value):
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    return value


def canonical_json(value):
    return json.dumps(_canon(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def normalize(config):
    """Copy with every float-typed field held as float (so 10 and 10.0 hash alike) and lists for tuples."""
    out = copy.deepcopy(config)
    for section, fields in FIELDS.items():
        block = out if section == "_top" else out.get(section)
        if not isinstance(block, dict):
            continue
        for key, spec in fields.items():
            value = block.get(key)
            if spec.kind == "float" and isinstance(value, int) and not isinstance(value, bool):
                block[key] = float(value)
            elif spec.kind == "floats" and isinstance(value, (list, tuple)):
                block[key] = [float(v) if isinstance(v, int) and not isinstance(v, bool) else v for v in value]
    for section, key in OPTIONAL_FIELDS:   # a present default hashes like an absent one
        block = out.get(section)
        if isinstance(block, dict) and key in block and block[key] == FIELDS[section][key].default:
            del block[key]
    return out


def config_sha256(config):
    """SHA-256 of the normalized configuration in canonical JSON."""
    return hashlib.sha256(canonical_json(normalize(config)).encode("utf-8")).hexdigest()


def get(config, path):
    section, _, field = path.rpartition(".")
    return config[section][field] if section else config[field]


def set_value(config, path, value):
    section, _, field = path.rpartition(".")
    if section:
        if section not in config or (field not in config[section] and (section, field) not in OPTIONAL_FIELDS):
            raise KeyError(f"Unknown configuration field {path}")
        config[section][field] = value
    else:
        if field not in config:
            raise KeyError(f"Unknown configuration field {path}")
        config[field] = value


def switch(config, section, on):
    """Set a section's switch and, when switching off, write its off-state values."""
    config[section]["on"] = bool(on)
    if not on:
        for field, value in OFF_STATE.get(section, {}).items():
            config[section][field] = value
    return config


def apply_values(config, values):
    """Apply dotted values in order; an 'on' path goes through switch()."""
    for path, value in values.items():
        section, _, field = path.rpartition(".")
        if field == "on" and section in SWITCHED_SECTIONS:
            switch(config, section, value)
        else:
            set_value(config, path, copy.deepcopy(value))
    return config


def output_rule(config):
    """output_selection.output of a configuration: "ema" when the field is absent."""
    return config["output_selection"].get("output", FIELDS["output_selection"]["output"].default)


def blank_config():
    config = {k: f.default for k, f in FIELDS["_top"].items()}
    for section in SECTIONS:
        config[section] = {k: copy.deepcopy(f.default) for k, f in FIELDS[section].items()
                           if (section, k) not in OPTIONAL_FIELDS}
    return config


def dataset_config(dataset):
    """FedSift's configuration on one dataset (arm 'fedsift', formal stage, consent scenario B0) before its search
    fixes the candidate values: the field defaults with the dataset's model size, accountant, search settings and
    consent covariates, the delivered model chosen on V_ctrl and the curvature mode of the model dimension. Every arm
    configuration starts from it."""
    card = DATASETS[dataset]
    config = blank_config()
    config["dataset"] = dataset
    m = config["model"]
    m["kind"], m["inputs"], m["hidden_units"] = card["model"], card["inputs"], card["hidden_units"]
    m["activation"] = "tanh" if card["model"] == "mlp" else "none"
    m["d"] = model_dimension(card["model"], card["inputs"], card["hidden_units"])
    config["preprocessing"]["zeros_as_missing"] = card["pima_zeros_missing"]
    config["accounting"]["accountant"] = card["accountant"]
    config["accounting"]["search_inside_epsilon"] = card["accountant"] == "zcdp"
    config["public_initialization"]["off_init"] = ("mlp_paired_nonzero" if card["model"] == "mlp"
                                                   else "lr_zeros_logit_prevalence")
    config["server_moments"]["arithmetic"] = "direct" if card["model"] == "mlp" else "proposal"
    if card["model"] == "mlp":
        config["server_moments"]["server_learning_rate_source"] = "calibration"
        config["server_moments"]["server_learning_rate_grid"] = list(card["eta_grid"])
        config["record_clipping"]["noise_source"] = "keyed"
    else:
        config["server_moments"]["server_learning_rate_source"] = "search"
        config["server_moments"]["server_learning_rate_grid"] = None
        config["record_clipping"]["noise_source"] = "scoped"
    s = config["configuration_search"]
    s["kind"], s["candidates"], s["search_rounds"] = card["search_kind"], card["search_candidates"], card["search_rounds"]
    s["score"] = card["search_score"]
    config["consent"]["b2_covariate"] = card["b2_covariate"]
    config["consent"]["b3_client"] = card["b3_client"]
    config["output_selection"]["output"] = "ctrl_min"
    config["curvature_transformation"]["mode"] = curvature_mode(config["model"]["d"])
    return config


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

ALL_DATASETS = tuple(DATASETS)
LR_ONLY = ("pima", "debrecen")
FEDSIFT = "fedsift"

# FedSift (dataset_config): FedAdam moments with the short-memory direction, public initialization, the curvature
# transformation, the loss-difference screen queried every second round at z = 0.5, constant sigma, and the delivered
# model chosen on V_ctrl. These values hold after every candidate row of its search.
FEDSIFT_VALUES = {
    "noise_schedule.on": False,
    "output_selection.output": "ctrl_min",
    "loss_difference_screening.query_every_rounds": FEDSIFT_QUERY_EVERY,
    "loss_difference_screening.z": FEDSIFT_SCREEN_Z,
}
GRADIENT_SCALING_CLIP_NORM = 8.0   # record clipping norm of FedSift without output-weight gradient scaling (Survey)

# The ablations of FedSift: each is FedSift with exactly one change (one of them, on Pima and Debrecen, with two).
# card_rows "clip8_for_scaled_rows": each search candidate that uses the output-weight gradient scaling is replaced by
# the candidate clipped at C = 8 with the same start and local learning rate (search.card_candidates).
FEDSIFT_ARMS = {
    "fedsift": dict(title="FedSift", datasets=ALL_DATASETS, values={}),
    "fedsift-no-public-init": dict(title="Without public initialization", datasets=ALL_DATASETS,
                                   values={"public_initialization.on": False}),
    "fedsift-no-short-memory": dict(title="Without short-memory direction", datasets=ALL_DATASETS,
                                    values={"short_memory_direction.on": False}),
    "fedsift-no-curvature": dict(title="Without curvature transformation", datasets=ALL_DATASETS,
                                 values={"curvature_transformation.on": False}),
    "fedsift-no-screening": dict(title="Without screening", datasets=ALL_DATASETS,
                                 values={"loss_difference_screening.on": False}),
    "fedsift-no-output-selection": dict(title="Without output selection", datasets=ALL_DATASETS,
                                        values={"output_selection.output": None}),
    "fedsift-no-gradient-scaling": dict(title="Without output-weight gradient scaling", datasets=("survey",),
                                        values={"output_weight_scaling.on": False,
                                                "record_clipping.clip_norm": GRADIENT_SCALING_CLIP_NORM},
                                        card_rows="clip8_for_scaled_rows"),
    "fedsift-no-init-no-curvature": dict(title="Without initialization and curvature", datasets=LR_ONLY,
                                         values={"public_initialization.on": False,
                                                 "curvature_transformation.on": False}),
}
# the section each single-section ablation removes
ABLATION_BY_SECTION = {
    "public_initialization": "fedsift-no-public-init",
    "curvature_transformation": "fedsift-no-curvature",
    "short_memory_direction": "fedsift-no-short-memory",
    "loss_difference_screening": "fedsift-no-screening",
    "output_selection": "fedsift-no-output-selection",
    "output_weight_scaling": "fedsift-no-gradient-scaling",
}

# Comparators. Each runs the same kernel with every FedSift server mechanism off. 'native' comparators start from
# their own initialization (public_initialization off) and run with constant sigma (noise_schedule off).
COMPARATOR_ARMS = {
    "dp-fedavg": dict(title="DP-FedAvg", rule="fedavg", native=True, datasets=ALL_DATASETS),
    "dp-fedadam": dict(title="DP-FedAdam", rule="fedadam", native=True, datasets=ALL_DATASETS),
    "dp-fedyogi": dict(title="DP-FedYogi", rule="fedyogi", native=True, datasets=ALL_DATASETS),
    "uniform-sift": dict(title="Uniform Sift", rule="fedadam", native=True, datasets=ALL_DATASETS),
    "full-step-control": dict(title="Full-step control", rule="fedadam", native=False, datasets=ALL_DATASETS),
    "min-public-loss-control": dict(title="Minimum public-loss control", rule="fedadam", native=False,
                                    datasets=ALL_DATASETS),
    "fedavg": dict(title="FedAvg (non-private)", rule="fedavg", native=False, datasets=ALL_DATASETS),
    "full-step-curvature": dict(title="Full step with curvature", rule="fedadam", native=False, datasets=LR_ONLY),
}
ARMS = {**{a: dict(e, kind="fedsift") for a, e in FEDSIFT_ARMS.items()},
        **{a: dict(e, kind="comparator") for a, e in COMPARATOR_ARMS.items()}}
NATIVE_ARMS = tuple(a for a, e in COMPARATOR_ARMS.items() if e["native"])
# the FedSift server mechanisms no comparator holds
FEDSIFT_SERVER_SECTIONS = ("short_memory_direction", "curvature_transformation", "output_selection")
# the values every comparator starts from before its own changes: the two-phase noise schedule field on (the native
# comparators and FedAvg switch it off), the screen fields at the comparators' values and the eigenvector curvature
# mode (used by the full step with curvature)
COMPARATOR_START_VALUES = {"noise_schedule.on": True,
                           "loss_difference_screening.query_every_rounds": COMPARATOR_QUERY_EVERY,
                           "loss_difference_screening.z": DEFAULT_SCREEN_Z,
                           "curvature_transformation.mode": "eigen"}
# the start of the native comparators on the neural network where it differs from the search candidate's:
# UniformSift's published Survey start
NATIVE_MLP_OFF_INIT = {("survey", "uniform-sift"): "mlp_zero_output"}
# the full step with curvature: the curvature transformation at zeta 0.1, refreshed every round
CURVATURE_CONTROL_VALUES = {"curvature_transformation.on": True, "curvature_transformation.zeta": 0.1,
                            "curvature_transformation.refresh": 1, "curvature_transformation.mode": "eigen",
                            "curvature_transformation.condition_bound": 10.0}


def is_fedsift_arm(arm):
    return arm in FEDSIFT_ARMS


def arm_datasets(arm):
    if arm not in ARMS:
        raise ConfigError([f"unknown arm {arm}"])
    return ARMS[arm]["datasets"]


def arm_fixed_values(arm):
    """The dotted values of an arm that hold after every candidate row of its search, in application order."""
    if arm in FEDSIFT_ARMS:
        out = dict(FEDSIFT_VALUES)
        for path, value in FEDSIFT_ARMS[arm]["values"].items():
            if path == "output_selection.output" and value is None:
                out.pop(path)
            else:
                out[path] = value
        return out
    if arm == "full-step-curvature":
        return dict(CURVATURE_CONTROL_VALUES)
    if arm in COMPARATOR_ARMS:
        return {}
    raise ConfigError([f"unknown arm {arm}"])


def _fedsift_config(dataset, arm):
    config = dataset_config(dataset)
    config["arm"] = arm
    if FEDSIFT_ARMS[arm]["values"].get("output_selection.output", "ctrl_min") is None:
        del config["output_selection"]["output"]   # absent: the moving average is delivered
    apply_values(config, arm_fixed_values(arm))
    return config


def _comparator_config(dataset, arm):
    entry = COMPARATOR_ARMS["full-step-control" if arm == "full-step-curvature" else arm]
    config = dataset_config(dataset)
    config["arm"] = arm
    del config["output_selection"]["output"]
    apply_values(config, COMPARATOR_START_VALUES)
    for section in FEDSIFT_SERVER_SECTIONS + ("loss_difference_screening", "output_weight_scaling"):
        switch(config, section, False)
    config["server_moments"]["rule"] = entry["rule"]
    mlp = config["model"]["kind"] == "mlp"
    if arm == "min-public-loss-control":
        switch(config, "loss_difference_screening", True)
        config["loss_difference_screening"]["rule"] = "argmin"
    if arm == "uniform-sift":
        config["uniformsift_step_rule"]["on"] = True
        if mlp:
            config["server_moments"]["arithmetic"] = "uniformsift"
        else:   # UniformSift's Pima control rule takes its own values (the screen defaults until a roster row sets them)
            config["uniformsift_step_rule"]["rule"] = "pima_control_rule"
            for field in UNIFORMSIFT_CONTROL_FIELDS:
                config["uniformsift_step_rule"][field] = copy.deepcopy(config["loss_difference_screening"][field])
    if entry["rule"] == "fedavg" and mlp:
        config["server_moments"]["server_learning_rate_grid"] = list(DATASETS[dataset]["fedavg_eta_grid"])
    if arm == "fedavg":
        config["record_clipping"]["private"] = False
        config["accounting"]["accountant"] = "none"
        config["accounting"]["epsilon"] = None
        switch(config, "noise_schedule", False)
    if entry["native"]:
        switch(config, "noise_schedule", False)
        switch(config, "public_initialization", False)
        if mlp:
            config["public_initialization"]["off_init"] = NATIVE_MLP_OFF_INIT.get(
                (dataset, arm), config["public_initialization"]["off_init"])
        else:
            config["public_initialization"]["off_init"] = "lr_common_random"
    if arm == "full-step-curvature":
        apply_values(config, CURVATURE_CONTROL_VALUES)
    return config


def arm_config(dataset, arm, overrides=None, validate_result=True):
    """The formal-stage configuration of one arm on one dataset (scenario B0, epsilon 8 where private), before its
    search fixes the candidate values."""
    if dataset not in arm_datasets(arm):
        raise ConfigError([f"the arm {arm} runs on {list(arm_datasets(arm))}"])
    config = _fedsift_config(dataset, arm) if arm in FEDSIFT_ARMS else _comparator_config(dataset, arm)
    for path, value in (overrides or {}).items():
        set_value(config, path, copy.deepcopy(value))
    return validate(config) if validate_result else config


def for_stage(config, stage):
    """The configuration of one stage. A search fit uses constant sigma and full steps (alpha_t = 1) over the
    dataset's search rounds; a calibration run reads the public reference set only and releases nothing private."""
    if stage not in STAGES:
        raise ConfigError([f"unknown stage {stage}"])
    out = copy.deepcopy(config)
    out["stage"] = stage
    if stage == SEARCH_STAGE:
        out["rounds"] = out["configuration_search"]["search_rounds"]
        switch(out, "noise_schedule", False)
        switch(out, "loss_difference_screening", False)
    return validate(out)


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

def _structure(config, problems):
    if not isinstance(config, dict):
        problems.append("configuration must be a dict")
        return False
    expected = set(FIELDS["_top"]) | set(SECTIONS)
    for key in sorted(set(config) - expected):
        problems.append(f"unknown top-level field '{key}'")
    for key in sorted(expected - set(config)):
        problems.append(f"missing top-level field '{key}'")
    for key, spec in FIELDS["_top"].items():
        if key in config:
            p = spec.problem(config[key])
            if p:
                problems.append(f"{key} {p}")
    for section in SECTIONS:
        block = config.get(section)
        if block is None:
            continue
        if not isinstance(block, dict):
            problems.append(f"{section} must be a dict")
            continue
        fields = FIELDS[section]
        for key in sorted(set(block) - set(fields)):
            problems.append(f"unknown field '{section}.{key}'")
        for key in sorted(set(fields) - set(block)):
            if (section, key) not in OPTIONAL_FIELDS:
                problems.append(f"missing field '{section}.{key}'")
        for key, spec in fields.items():
            if key in block:
                p = spec.problem(block[key])
                if p:
                    problems.append(f"{section}.{key} {p}")
    return not problems


def _rules(c, problems, resolved):
    def need(cond, message):
        if not cond:
            problems.append(message)

    dataset, card = c["dataset"], DATASETS[c["dataset"]]
    model = c["model"]
    mlp = model["kind"] == "mlp"
    private = c["record_clipping"]["private"]

    # dataset, model class and dimension
    need(model["kind"] == card["model"], f"{dataset} uses the {card['model']} model, not {model['kind']}")
    need(model["inputs"] == card["inputs"], f"{dataset} has {card['inputs']} inputs including the bias")
    need(model["hidden_units"] == card["hidden_units"], f"{dataset} has {card['hidden_units']} hidden units")
    if model["hidden_units"] is not None or not mlp:
        need(model["d"] == model_dimension(model["kind"], model["inputs"], model["hidden_units"] or 0),
             "model.d equals hidden * inputs + hidden + 1 (neural network) or inputs (logistic model)")
    need(model["activation"] == ("tanh" if mlp else "none"), "the neural network uses tanh; the logistic model none")

    # preprocessing
    need(c["preprocessing"]["zeros_as_missing"] == card["pima_zeros_missing"], "zeros are missing values on Pima only")

    # client update and noise
    if mlp:
        need(c["record_clipping"]["noise_source"] in ("keyed", "injected"),
             "neural-network clients draw keyed or injected noise")
    else:
        need(c["record_clipping"]["noise_source"] in ("scoped", "unscoped", "uniformsift_pima", "injected"),
             "logistic clients draw scoped, unscoped, UniformSift-Pima or injected noise")
    need(not c["output_weight_scaling"]["on"] or mlp, "output-weight scaling is defined for the neural network only")
    need(c["client_weight_decay"]["on"] or c["client_weight_decay"]["lam"] == 0.0,
         "client weight decay off means lambda = 0")

    # noise schedule and accounting
    need(private or not c["noise_schedule"]["on"], "a non-private fit has no noise schedule")
    if c["noise_schedule"]["on"]:
        split = int(round(c["rounds"] * c["noise_schedule"]["saving_round_fraction"]))
        need(1 <= split <= c["rounds"] - 1, "the two-phase split leaves at least one round in each phase")
    acc = c["accounting"]
    if private:
        need(acc["accountant"] == card["accountant"], f"{dataset} is accounted with {card['accountant']}")
        need(acc["epsilon"] is not None, "a private fit needs a target epsilon")
        need(acc["search_inside_epsilon"] == (card["accountant"] == "zcdp"),
             "the search is inside epsilon on Clinical/Survey and outside it on Pima/Debrecen")
    else:
        need(acc["accountant"] == "none" and acc["epsilon"] is None,
             "a non-private fit has accountant 'none' and no epsilon")

    # starts without public initialization
    init = c["public_initialization"]
    if mlp:
        need(init["off_init"] in ("mlp_paired_nonzero", "mlp_zero_output"),
             "the neural network starts paired-nonzero or zero-output")
    else:
        need(init["off_init"] == "lr_zeros_logit_prevalence"
             or (init["off_init"] == "lr_common_random" and c["arm"] in NATIVE_ARMS and not init["on"]),
             "the logistic model starts from zeros and the logit of the reference prevalence (native comparators: "
             "the common random start)")

    # server rule and operation order
    sm = c["server_moments"]
    if sm["rule"] in ("fedadam", "fedyogi"):
        need(sm["tau"] > 0, "an adaptive server rule needs tau > 0")
    if mlp:
        need(sm["arithmetic"] in ("direct", "uniformsift"), "the neural network uses the direct or UniformSift order")
    else:
        need(sm["arithmetic"] == "proposal", "the logistic model uses the proposal order")
        if sm["rule"] == "fedavg":
            need(sm["server_learning_rate"] in (None, 1.0),
                 "FedAvg on the logistic model applies the delta unscaled: server rate 1.0")
    if sm["server_learning_rate_source"] == "calibration":
        need(sm["server_learning_rate_grid"] is not None, "a calibrated server rate needs its grid")
    if sm["server_learning_rate_source"] == "declared":
        need(sm["server_learning_rate"] is not None, "a declared server rate needs its value")
    need(not (c["short_memory_direction"]["on"] and sm["rule"] == "fedavg"),
         "FedAvg has no adaptive short-memory direction")

    # screens
    sc = c["loss_difference_screening"]
    omega = list(sc["step_candidates"])
    need(omega == sorted(set(omega)), "screen step candidates are strictly increasing")
    need(1.0 in omega, "screen step candidates contain the full step 1")
    need(sc["query_every_rounds"] <= c["rounds"], "the screen's query interval is at most the number of rounds")
    us = c["uniformsift_step_rule"]
    need(not (us["on"] and sc["on"]), "UniformSift's step rule and the loss-difference screen exclude each other")
    if us["on"] and us["rule"] == "pima_control_rule":
        need(not mlp, "UniformSift's Pima control rule runs on the logistic model")
        need(all(us[f] is not None for f in UNIFORMSIFT_CONTROL_FIELDS),
             "UniformSift's Pima control rule needs kappa, z, query_every_rounds, step_candidates and "
             "probability_clip")
        if us["step_candidates"] is not None:
            omega_u = list(us["step_candidates"])
            need(omega_u == sorted(set(omega_u)) and 1.0 in omega_u,
                 "UniformSift's step candidates are strictly increasing and contain the full step 1")
        if us["query_every_rounds"] is not None:
            need(us["query_every_rounds"] <= c["rounds"],
                 "UniformSift's query interval is at most the number of rounds")
    else:
        need(all(us[f] is None for f in UNIFORMSIFT_CONTROL_FIELDS),
             "UniformSift's control-rule fields are set for its Pima control rule only")
        need(us["on"] or us["rule"] == "j_screen", "UniformSift's step rule off means rule j_screen")

    # search settings of the dataset
    s = c["configuration_search"]
    need(s["kind"] == card["search_kind"], f"{dataset} search kind is {card['search_kind']}")
    need(s["candidates"] == card["search_candidates"], f"{dataset} searches {card['search_candidates']} candidates")
    need(s["search_rounds"] == card["search_rounds"], f"{dataset} search fits run {card['search_rounds']} rounds")
    need(s["score"] == card["search_score"], f"{dataset} search score is {card['search_score']}")

    # threshold candidate set
    need(c["threshold_selection"]["candidate_set"] in ("observed_scores", card["threshold_sensitivity_grid"]),
         f"{dataset} thresholds use the observed V_sel scores, or {card['threshold_sensitivity_grid']} as sensitivity "
         "analysis")

    # output selection reads V_ctrl
    if output_rule(c) != "ema":
        need(c["output_selection"]["on"] and c["consent"]["on"],
             "output selection on V_ctrl needs the moving average and the consented reference set")

    # consent
    need(c["consent"]["on"], "every arm runs with the consented reference set")
    need(c["consent"]["b2_covariate"] == card["b2_covariate"], f"{dataset} B2 covariate is '{card['b2_covariate']}'")
    need(c["consent"]["b3_client"] == card["b3_client"], f"{dataset} B3 client is {card['b3_client']}")

    # stage
    if c["stage"] == SEARCH_STAGE:
        need(c["rounds"] == s["search_rounds"], "a search fit runs the dataset's search rounds")
        need(not c["noise_schedule"]["on"] and not sc["on"], "a search fit uses constant sigma and full steps")
    elif c["stage"] == FORMAL_STAGE:
        need(c["rounds"] == 50, "a formal fit runs T = 50 rounds")

    _arm_rules(c, need, mlp)

    # resolved values before a fit
    if resolved:
        for (section, field), why in RESOLVE_LATER.items():
            if c[section][field] is not None:
                continue
            used = {("record_clipping", "clip_norm"): not c["output_weight_scaling"]["on"],
                    ("public_initialization", "public_l2"): c["public_initialization"]["on"],
                    ("curvature_transformation", "zeta"): c["curvature_transformation"]["on"]}.get((section, field),
                                                                                              True)
            if used:
                problems.append(f"{section}.{field} is unresolved ({why})")


def _arm_rules(c, need, mlp):
    arm = c["arm"]
    if arm not in ARMS:
        need(False, f"unknown arm '{arm}'")
        return
    need(c["dataset"] in ARMS[arm]["datasets"], f"the arm {arm} runs on {list(ARMS[arm]['datasets'])}")
    search = c["stage"] == SEARCH_STAGE
    stage_off = ("noise_schedule", "loss_difference_screening") if search else ()
    if arm in COMPARATOR_ARMS:
        entry = COMPARATOR_ARMS["full-step-control" if arm == "full-step-curvature" else arm]
        admitted = ("curvature_transformation",) if arm == "full-step-curvature" else ()
        for section in FEDSIFT_SERVER_SECTIONS + ("output_weight_scaling",):
            if section not in admitted:
                need(not c[section]["on"], f"{section} is a FedSift mechanism and is off for the comparator {arm}")
        for path, value in arm_fixed_values(arm).items():
            need(_same_value(get(c, path), value), f"{arm} fixes {path} = {value!r}")
        need(c["server_moments"]["rule"] == entry["rule"], f"{arm} uses the {entry['rule']} server rule")
        if arm == "min-public-loss-control":
            need(c["loss_difference_screening"]["rule"] == "argmin",
                 "the minimum public-loss control takes the lowest V_ctrl loss over the step candidates")
            if not search:
                need(c["loss_difference_screening"]["on"],
                     "the minimum public-loss control takes the lowest V_ctrl loss over the step candidates")
        else:
            need(not c["loss_difference_screening"]["on"], f"{arm} has no loss-difference screen")
        need(c["uniformsift_step_rule"]["on"] == (arm == "uniform-sift"), "UniformSift's step rule is on for Uniform "
             "Sift only")
        if arm == "uniform-sift":
            need(c["uniformsift_step_rule"]["rule"] == ("j_screen" if mlp else "pima_control_rule"),
                 "Uniform Sift steps with its J screen on the neural network and its Pima control rule on the "
                 "logistic model")
            if mlp:
                need(c["server_moments"]["arithmetic"] == "uniformsift", "Uniform Sift keeps UniformSift's operation "
                     "order")
        need(c["record_clipping"]["private"] == (arm != "fedavg"), "FedAvg is the only non-private arm")
        if entry["native"]:
            for section in ("noise_schedule", "public_initialization"):
                need(not c[section]["on"], f"the comparator {arm} runs with {section} off")
            start = NATIVE_MLP_OFF_INIT.get((c["dataset"], arm))
            if start is not None:
                need(c["public_initialization"]["off_init"] == start, f"{arm} on {c['dataset']} starts from {start}")
        return
    # FedSift and its ablations
    need(c["record_clipping"]["private"], "FedSift is private")
    need(c["server_moments"]["rule"] == "fedadam", "FedSift uses FedAdam moments")
    need(c["loss_difference_screening"]["rule"] == "kappa_z_se", "FedSift screens with the kappa / z * SE rule")
    need(not c["uniformsift_step_rule"]["on"], "UniformSift's step rule is no part of FedSift")
    if mlp:
        need(c["server_moments"]["arithmetic"] == "direct", "FedSift on the neural network uses the direct order")
    fixed = arm_fixed_values(arm)
    expected_on = {s: True for s in ("noise_schedule", "public_initialization", "short_memory_direction",
                                     "curvature_transformation", "loss_difference_screening", "output_selection")}
    for path, value in fixed.items():
        section, _, field = path.rpartition(".")
        if field == "on":
            expected_on[section] = value
        else:
            current = output_rule(c) if path == "output_selection.output" else get(c, path)
            need(_same_value(current, value), f"{arm} fixes {path} = {value!r}")
    if "output_selection.output" not in fixed:
        need(output_rule(c) == "ema", f"{arm} delivers the moving average")
    for section, on in expected_on.items():
        if section in stage_off:
            continue
        need(c[section]["on"] == on, f"{arm}: {section} is {'on' if on else 'off'}")
    mode = curvature_mode(c["model"]["d"])
    need(c["curvature_transformation"]["mode"] == mode,
         f"{arm}: curvature mode {mode} at d = {c['model']['d']} (eigenvectors up to d = "
         f"{EIGEN_CURVATURE_MAX_DIMENSION})")


def _same_value(a, b):
    """Equal values, with an int and a float of one number counted equal (normalize's rule); bools are not numbers."""
    number = (int, float)
    if isinstance(a, number) and isinstance(b, number) and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return type(a) is type(b) and a == b


def validate(config, resolved=False):
    """Check a configuration; return it unchanged or raise ConfigError with every failed check.

    resolved=True also requires every value that the search, the calibration run or the data fix later
    (RESOLVE_LATER) to be present wherever its section uses it; the runner requires this."""
    problems = []
    if _structure(config, problems):
        _rules(config, problems, resolved)
    if problems:
        raise ConfigError(problems)
    return config


__all__ = ["ABLATION_BY_SECTION", "ARMS", "COMPARATOR_ARMS", "ConfigError", "DATASETS", "FEDSIFT", "FEDSIFT_ARMS",
           "FIELDS", "NATIVE_ARMS", "OPTIONAL_FIELDS", "SCENARIOS", "SECTIONS", "STAGES", "apply_values", "arm_config",
           "arm_datasets", "arm_fixed_values", "blank_config", "canonical_json", "config_sha256", "curvature_mode",
           "dataset_config", "for_stage", "get", "is_fedsift_arm", "normalize", "output_rule", "set_value", "switch",
           "validate"]
