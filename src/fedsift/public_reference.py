"""Server-side use of the consented public records (paper Sections 4.1, 4.3 and 4.5).

Every server-side read of consented records goes through this module. Each function that reads V_ctrl or V_sel takes
the prepared public arrays as an argument and never sees a client's private array; the private arrays are built by
private_client_rows / private_client_arrays, which refuse any consented row.

  consent                  consent_table_from_draw, load_consent, consent_intake: the consent table, checked against
                           constants.CONSENT_TABLE_SHA256; each record's status per consent scenario; the split of the
                           consented records into V_ctrl and V_sel
  preprocessing            input preparation fitted on V_ctrl. Logistic regression: per-feature median imputation,
                           then standardization by the mean and population standard deviation. Neural network: Uniform
                           Sift's bounded encoding with its preparation formula evaluated exactly on V_ctrl
  public_initialization    the initial model of Eq. (3): the L2-penalized mean log loss on V_ctrl, minimized with
                           L-BFGS-B, for logistic regression from zeros and for the network from its seeded random
                           start
  curvature_transformation the curvature matrix M_t of Eq. (12): the public logistic Hessian, or the Gauss-Newton
                           matrix of the network, as an eigendecomposition or its diagonal
  calibration              the server learning rate chosen from its grid by noise-simulated runs on V_ctrl, scored on
                           V_sel (Section 4.5)
  hooks                    reference_hooks(config, arrays) -> curvature_hook and screen_hook for kernel.run_rounds
                           (the curvature refreshed every curvature_transformation.refresh rounds, the screen queried
                           every h rounds)

Loss-difference screening is in screen.py and threshold selection in threshold.py; both read the arrays prepared here.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from uniformsift import models as uniformsift_models
from uniformsift.preprocessing import transform_features

from . import server as S
from .constants import CALIBRATION_NOISE_DOMAIN, CALIBRATION_STAGE, CONSENT_TABLE_SHA256
from .package_files import resource
from .screen import screen_hook_from_config

MLP_MODEL = "mlp16_tanh"
HIDDEN = 16
SCENARIO_COLUMN = {"B0": "b0", "B1+": "b1p", "B1-": "b1m", "B2": "b2", "B3": "b0"}
STATUSES = ("private", "ctrl", "sel")


class ReferenceLayerError(ValueError):
    """An input to the public-record computations is invalid, or one of their conditions fails."""


# ---------------------------------------------------------------------------
# Consent
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConsentTable:
    """One dataset's consent table: per record its group, label and status per scenario. sha256 is the SHA-256 of
    the table's CSV text (data.consent.table_csv)."""

    dataset: str
    row_ids: np.ndarray          # int64, ascending
    group_ids: tuple
    labels: np.ndarray           # int8
    status: dict                 # column ('b0', 'b1p', 'b1m', 'b2') -> array of 'private'|'ctrl'|'sel'
    union: np.ndarray            # bool: read without noise in some scenario B0-B3
    sha256: str

    def index_of(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        position = np.searchsorted(self.row_ids, rows)
        if np.any(position >= len(self.row_ids)) or np.any(self.row_ids[np.minimum(position, len(self.row_ids) - 1)] != rows):
            raise ReferenceLayerError("a row id of the development data is absent from the consent table")
        return position


def consent_table_from_draw(records, draw):
    """The ConsentTable of a dataset built from its consent draw (data.consent.table_rows, table_csv)."""
    from .data import consent as CO
    rows = CO.table_rows(records, draw)
    status = {c: np.asarray([r[6 + i] for r in rows]) for i, c in enumerate(("b0", "b1p", "b1m", "b2"))}
    return ConsentTable(records.dataset, np.asarray([int(r[0]) for r in rows], dtype=np.int64),
                        tuple(r[1] for r in rows), np.asarray([int(r[2]) for r in rows], dtype=np.int8), status,
                        np.asarray([r[10] == "1" for r in rows], dtype=bool),
                        hashlib.sha256(CO.table_csv(records, draw, rows)).hexdigest())


def load_consent(dataset, path, verify=True):
    """Read a consent table file (CSV, or gzip-compressed CSV when the name ends in .gz). With verify, the SHA-256 of
    its CSV text must equal constants.CONSENT_TABLE_SHA256[dataset]; the file holds row ids, group ids, labels, keys
    and statuses, no feature."""
    path = Path(path)
    payload = path.read_bytes()
    if path.suffix == ".gz":
        payload = gzip.decompress(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if verify and digest != CONSENT_TABLE_SHA256.get(dataset):
        raise ReferenceLayerError(f"{path.name}: the consent table of {dataset} differs from its recorded SHA-256")
    text = payload.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    rows, groups, labels, union = [], [], [], []
    status = {c: [] for c in ("b0", "b1p", "b1m", "b2")}
    for r in reader:
        rows.append(int(r["row_id"]))
        groups.append(r["group_id"])
        labels.append(int(r["label"]))
        union.append(r["union_b0_b3"] == "1")
        for c in status:
            if r[c] not in STATUSES:
                raise ReferenceLayerError(f"unknown consent status {r[c]!r}")
            status[c].append(r[c])
    row_ids = np.asarray(rows, dtype=np.int64)
    if np.any(np.diff(row_ids) <= 0):
        raise ReferenceLayerError("consent rows must be unique and ascending")
    return ConsentTable(dataset, row_ids, tuple(groups), np.asarray(labels, dtype=np.int8),
                        {c: np.asarray(v) for c, v in status.items()}, np.asarray(union, dtype=bool), digest)


@dataclass(frozen=True)
class ConsentIntake:
    """The consent roles of the development data of one partition under one consent scenario: the control set
    V_ctrl, the selection set V_sel, and each client's private and consented records."""

    dataset: str
    scenario: str
    v_ctrl: np.ndarray                 # row ids, ascending
    v_sel: np.ndarray                  # row ids, ascending
    private_by_client: tuple           # per client, its private row ids T_k, ascending
    consented_by_client: tuple         # per client, its consented row ids C_k (V_ref = union)
    b3_client: int | None
    consent_sha256: str

    @property
    def v_ref(self):
        return np.union1d(self.v_ctrl, self.v_sel)

    @property
    def declared_counts(self):
        """n_k: the private record count of each client, which sets the aggregation weights p_k."""
        return np.asarray([len(r) for r in self.private_by_client], dtype=np.int64)

    def assert_private(self, rows):
        """Refuse any consented row among rows: no consented record enters a client update."""
        clash = np.intersect1d(np.asarray(rows, dtype=np.int64), self.v_ref)
        if len(clash):
            raise ReferenceLayerError(f"{len(clash)} consented rows would enter a client array")

    def summary(self):
        return {"dataset": self.dataset, "scenario": self.scenario, "v_ctrl": int(len(self.v_ctrl)),
                "v_sel": int(len(self.v_sel)), "private": int(sum(len(r) for r in self.private_by_client)),
                "private_by_client": [int(len(r)) for r in self.private_by_client],
                "consented_by_client": [int(len(r)) for r in self.consented_by_client],
                "b3_client": self.b3_client, "consent_sha256": self.consent_sha256}


def consent_intake(table, scenario, development_rows, client_of, *, clients=5, b3_client=None):
    """Consent roles of the development data of one partition.

    development_rows: row ids of the partition's development data (every record outside its outer test fold).
    client_of: the client index of each development row (same order), from the dataset's own client assignment.
    Consented records become V_ctrl or V_sel by their status in the consent table; all other records stay private
    with their client. Under scenario B3 every record of client b3_client is private and the other clients keep the
    consent of B0. Record groups must lie wholly inside the development data."""
    if scenario not in SCENARIO_COLUMN:
        raise ReferenceLayerError(f"unknown consent scenario {scenario}")
    rows = np.asarray(development_rows, dtype=np.int64)
    owner = np.asarray(client_of, dtype=np.int64)
    if rows.ndim != 1 or owner.shape != rows.shape:
        raise ReferenceLayerError("one client index per development row is required")
    if len(np.unique(rows)) != len(rows):
        raise ReferenceLayerError("development rows must be unique")
    if np.any(owner < 0) or np.any(owner >= clients):
        raise ReferenceLayerError("client indices must lie in 0..K-1")
    if (scenario == "B3") != (b3_client is not None):
        raise ReferenceLayerError("B3 needs exactly its client; other scenarios take none")
    if b3_client is not None and not 0 <= int(b3_client) < clients:
        raise ReferenceLayerError("the B3 client must be one of the clients")
    order = np.argsort(rows, kind="stable")
    rows, owner = rows[order], owner[order]
    position = table.index_of(rows)
    _check_groups_whole(table, rows, position)
    status = table.status[SCENARIO_COLUMN[scenario]][position].copy()
    if scenario == "B3":
        status[owner == int(b3_client)] = "private"
    v_ctrl = rows[status == "ctrl"]
    v_sel = rows[status == "sel"]
    private = tuple(rows[(status == "private") & (owner == k)] for k in range(clients))
    consented = tuple(rows[(status != "private") & (owner == k)] for k in range(clients))
    intake = ConsentIntake(table.dataset, scenario, v_ctrl, v_sel, private, consented,
                           None if b3_client is None else int(b3_client), table.sha256)
    for k in range(clients):
        intake.assert_private(private[k])
    if len(np.intersect1d(v_ctrl, v_sel)):
        raise ReferenceLayerError("V_ctrl and V_sel overlap")
    total = len(v_ctrl) + len(v_sel) + sum(len(p) for p in private)
    if total != len(rows):
        raise ReferenceLayerError("consent roles do not partition the development part")
    return intake


def _check_groups_whole(table, rows, position):
    members = {}
    for gid in table.group_ids:
        members[gid] = members.get(gid, 0) + 1
    present = {}
    for p in position.tolist():
        gid = table.group_ids[p]
        present[gid] = present.get(gid, 0) + 1
    broken = [g for g, c in present.items() if c != members[g]]
    if broken:
        raise ReferenceLayerError(f"{len(broken)} record groups are split by the development part")


def private_client_rows(intake, client):
    """T_k of one client; the result passes intake.assert_private."""
    rows = intake.private_by_client[client]
    intake.assert_private(rows)
    return rows


def private_client_arrays(intake, store, client):
    """The raw private arrays (x, y, rows) of one client from a RowStore; no consented row enters."""
    rows = private_client_rows(intake, client)
    x, y = store.take(rows)
    return x, y, rows


@dataclass(frozen=True)
class RowStore:
    """Raw features and labels addressed by row id (built by the dataset loaders)."""

    row_ids: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def take(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        order = np.argsort(self.row_ids, kind="stable")
        sorted_ids = self.row_ids[order]
        position = np.searchsorted(sorted_ids, rows)
        if np.any(position >= len(sorted_ids)) or np.any(sorted_ids[np.minimum(position, len(sorted_ids) - 1)] != rows):
            raise ReferenceLayerError("a requested row id is absent from the store")
        index = order[position]
        return self.x[index], self.y[index]


# ---------------------------------------------------------------------------
# preprocessing: input preparation fitted on V_ctrl
# ---------------------------------------------------------------------------

def _is_missing(value, zero_missing):
    return math.isnan(value) or (zero_missing and value == 0.0)


def _median(values, name):
    """Median of the observed values; for an even count, the mean of the two middle values computed as a/2 + b/2."""
    if not values:
        raise ReferenceLayerError(f"V_ctrl feature {name!r} is entirely missing")
    ordered = sorted(values)
    middle = len(ordered) // 2
    result = ordered[middle] if len(ordered) % 2 else ordered[middle - 1] / 2.0 + ordered[middle] / 2.0
    if not math.isfinite(result):
        raise ReferenceLayerError(f"V_ctrl median for {name!r} is non-finite")
    return result


def fit_lr_preprocessing(feature_names, features, v_ctrl_ids, zero_missing=()):
    """Preprocessing parameters of logistic regression, fitted on V_ctrl: per feature the median of the observed
    values, then the mean and population standard deviation after median imputation; a scale of 0 becomes 1.
    features[row_id] is the raw row (NaN for missing); zero_missing names the Pima columns whose zeros mean a missing
    value (PIMA_ZERO_AS_MISSING)."""
    zero_missing = set(zero_missing)
    parameters = []
    for column_index, name in enumerate(feature_names):
        observed, missing_count = [], 0
        zm = name in zero_missing
        for row_id in v_ctrl_ids:
            value = float(features[row_id][column_index])
            if _is_missing(value, zm):
                missing_count += 1
            else:
                observed.append(value)
        median = _median(observed, name)
        imputed = [median if _is_missing(float(features[r][column_index]), zm) else float(features[r][column_index])
                   for r in v_ctrl_ids]
        mean = math.fsum(imputed) / len(imputed)
        variance = math.fsum((value - mean) ** 2 for value in imputed) / len(imputed)
        if not math.isfinite(mean) or not math.isfinite(variance) or variance < 0.0:
            raise ReferenceLayerError(f"V_ctrl standardization statistics for {name!r} are invalid")
        raw_scale = math.sqrt(variance)
        replaced = raw_scale == 0.0
        parameters.append({
            "feature_name": name, "column_index": column_index, "zero_as_missing": zm,
            "v_ctrl_row_count": len(v_ctrl_ids), "v_ctrl_observed_count": len(observed),
            "v_ctrl_missing_count": missing_count, "median": median, "post_imputation_mean": mean,
            "population_scale_before_zero_replacement": raw_scale,
            "standardization_scale": 1.0 if replaced else raw_scale, "zero_scale_replaced_with_one": replaced,
        })
    return parameters


def transform_lr(features, row_ids, parameters, bias=True):
    """Apply the fitted preprocessing to the given rows (median imputation, then standardization) and append the
    intercept column of ones."""
    matrix = []
    for row_id in row_ids:
        out = []
        for p in parameters:
            value = float(features[row_id][int(p["column_index"])])
            missing = math.isnan(value) or (bool(p["zero_as_missing"]) and value == 0.0)
            imputed = float(p["median"]) if missing else value
            standardized = (imputed - float(p["post_imputation_mean"])) / float(p["standardization_scale"])
            if not math.isfinite(standardized):
                raise ReferenceLayerError(f"transformed row {row_id} is non-finite")
            out.append(standardized)
        matrix.append(tuple(out))
    m = np.asarray(matrix, dtype=np.float64).reshape(len(matrix), len(parameters))
    return np.column_stack((m, np.ones(len(m)))) if bias else m


def fit_mlp_preprocessing(raw_ctrl, y_ctrl, numeric_count):
    """Preprocessing parameters of the neural network: Uniform Sift's preparation formula evaluated exactly on
    V_ctrl, mean = clip(sum x / n, 0, 1), second = clip(sum x^2 / n, 0, 1), sd = sqrt(max(second - mean^2, 0.1^2))
    per numeric column, and prior = clip(mean label, 0.005, 0.995). The encoding, the clip at +-5 and the row norm
    sqrt(24) are Uniform Sift's transform_features."""
    x = np.asarray(raw_ctrl)[:, :numeric_count].astype(np.float64)
    y = np.asarray(y_ctrl, dtype=np.float64)
    if len(x) == 0 or len(x) != len(y):
        raise ReferenceLayerError("V_ctrl needs records with labels")
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ReferenceLayerError("numeric coordinates must use their public [0, 1] bounds")
    n = len(x)
    mean = np.clip(x.sum(axis=0) / n, 0, 1)
    second = np.clip((x * x).sum(axis=0) / n, 0, 1)
    sd = np.sqrt(np.maximum(second - mean * mean, 0.1 ** 2))
    prior = float(np.clip(y.sum() / n, 0.005, 0.995))
    return {"numeric_count": int(numeric_count), "mean": mean.tolist(), "sd": sd.tolist(), "prior": prior,
            "regime": "v_ctrl_exact", "role_capacity": n}


def transform_mlp(raw, preparation, bound=5.0):
    """Uniform Sift's transform_features with the V_ctrl preparation; every prepared row has norm at most 5."""
    x = transform_features(np.asarray(raw), preparation["numeric_count"], np.asarray(preparation["mean"]),
                           np.asarray(preparation["sd"]))
    if len(x) and float(np.max(np.linalg.norm(x, axis=1))) > bound + 1e-12:
        raise ReferenceLayerError("a prepared MLP input exceeds the fixed bound 5")
    return x


@dataclass(frozen=True)
class ReferenceArrays:
    """Prepared V_ctrl and V_sel of one fit (features include the intercept coordinate)."""

    model: str
    x_ctrl: np.ndarray
    y_ctrl: np.ndarray
    x_sel: np.ndarray
    y_sel: np.ndarray
    ctrl_rows: np.ndarray
    sel_rows: np.ndarray
    preparation: object = None

    @property
    def reference_prevalence(self):
        y = np.r_[self.y_ctrl, self.y_sel]
        return float(np.mean(y))


def prepare_reference(config, intake, store, *, numeric_count=None, feature_names=None, raw_features_by_row=None):
    """Preprocessing fitted on V_ctrl and the prepared public arrays of one fit (consent on).

    Neural network: store holds Uniform Sift's raw encoded features; numeric_count comes from the dataset schema.
    Logistic regression: raw_features_by_row maps row id -> raw row (NaN for missing); feature_names are the
    predictors."""
    if not config["consent"]["on"]:
        raise ReferenceLayerError("the public-record computations need consent on")
    if config["preprocessing"]["fit_on"] != "V_ctrl":
        raise ReferenceLayerError("preprocessing is fitted on V_ctrl")
    model = config["model"]["kind"]
    if model == "mlp":
        raw_ctrl, y_ctrl = store.take(intake.v_ctrl)
        raw_sel, y_sel = store.take(intake.v_sel)
        preparation = fit_mlp_preprocessing(raw_ctrl, y_ctrl, numeric_count)
        x_ctrl, x_sel = transform_mlp(raw_ctrl, preparation), transform_mlp(raw_sel, preparation)
    else:
        zero = _pima_zero_columns(feature_names) if config["preprocessing"]["zeros_as_missing"] else ()
        preparation = fit_lr_preprocessing(feature_names, raw_features_by_row, intake.v_ctrl.tolist(), zero)
        x_ctrl = transform_lr(raw_features_by_row, intake.v_ctrl.tolist(), preparation)
        x_sel = transform_lr(raw_features_by_row, intake.v_sel.tolist(), preparation)
        _, y_ctrl = store.take(intake.v_ctrl)
        _, y_sel = store.take(intake.v_sel)
    return ReferenceArrays(model, x_ctrl, np.asarray(y_ctrl, dtype=np.int64), x_sel, np.asarray(y_sel, dtype=np.int64),
                           intake.v_ctrl, intake.v_sel, preparation)


PIMA_ZERO_AS_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")  # zero means not measured


def _pima_zero_columns(feature_names):
    return tuple(name for name in feature_names if name in PIMA_ZERO_AS_MISSING)


# ---------------------------------------------------------------------------
# Initialization: public initialization and the start used when it is off
# ---------------------------------------------------------------------------

def off_init_lr(dimension, prevalence):
    """The logistic-regression start when public_initialization is off: zero weights and the logit of the V_ref
    prevalence as the intercept."""
    if not 0 < prevalence < 1:
        raise ReferenceLayerError("the V_ref prevalence must lie in (0, 1)")
    w = np.zeros(dimension)
    w[-1] = math.log(prevalence / (1 - prevalence))
    return w


# The common random initial parameters of Pima and Debrecen, one vector per (dataset, outer repetition, outer fold),
# shipped as data (resources/schedules/initial_parameters_pima_debrecen.json); the comparators start from them
# (public_initialization off, off_init "lr_common_random").
COMMON_INIT_SCHEMA = "fedsift-common-initial-parameters"
COMMON_INIT_FILE = resource("schedules", "initial_parameters_pima_debrecen.json")
_COMMON_INIT = {}


def load_common_initial(path=None):
    """The common initial vectors, checked against their own payload SHA-256."""
    path = Path(path or COMMON_INIT_FILE)
    key = str(path)
    if key not in _COMMON_INIT:
        from .config import canonical_json
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != COMMON_INIT_SCHEMA:
            raise ReferenceLayerError("common initial file has another schema")
        if hashlib.sha256(canonical_json(record["vectors"]).encode("utf-8")).hexdigest() != record["vectors_sha256"]:
            raise ReferenceLayerError("common initial payload differs from its SHA-256")
        _COMMON_INIT[key] = record
    return _COMMON_INIT[key]


def common_initial_lr(dataset, rep, fold, dimension):
    """The common random initial parameters of one Pima/Debrecen outer split (weights, then the bias last), shared by
    every comparator, inner fold and block of the split."""
    vectors = load_common_initial()["vectors"]
    name = f"rep{rep}_fold{fold}"
    if dataset not in vectors or name not in vectors[dataset]:
        raise ReferenceLayerError(f"no common initial vector for {dataset} {name}")
    w = np.asarray(vectors[dataset][name], dtype=np.float64)
    if w.shape != (int(dimension),):
        raise ReferenceLayerError("the common initial vector does not match the model dimension")
    return w.copy()


def off_init_mlp(feature_count, prior, seed, style):
    """The network start when public_initialization is off: Uniform Sift's seeded initialization with the V_ctrl
    prior from preprocessing; style mlp_paired_nonzero or mlp_zero_output."""
    styles = {"mlp_paired_nonzero": "paired_nonzero", "mlp_zero_output": "zero_output"}
    if style not in styles:
        raise ReferenceLayerError(f"unknown MLP off-init {style}")
    return uniformsift_models.initialize_parameters(feature_count, MLP_MODEL, prior, seed, styles[style])


def _lbfgs_options(config):
    init_cfg = config["public_initialization"] if config is not None else {}
    return dict(maxiter=int(init_cfg.get("lbfgs_maxiter", 1000)), gtol=float(init_cfg.get("lbfgs_gtol", 1e-8)),
                ftol=float(init_cfg.get("lbfgs_ftol", 1e-12)), maxls=int(init_cfg.get("lbfgs_maxls", 40)))


def public_init_lr(x_ctrl, y_ctrl, strength, fallback, options=None):
    """Public initialization of logistic regression (Eq. (3)): L-BFGS-B from zeros on the mean logistic loss plus
    strength * |R w|^2 / 2, where R w is w with the intercept zeroed; if the fit fails, the fixed start `fallback`."""
    x, y = np.asarray(x_ctrl, dtype=np.float64), np.asarray(y_ctrl)
    started = time.perf_counter()

    def objective(w):
        z = x @ w
        r = w.copy()
        r[-1] = 0
        return float(np.mean(np.logaddexp(0, z) - y * z) + strength * np.dot(r, r) / 2), x.T @ (expit(z) - y) / len(y) + strength * r

    opts = options or dict(maxiter=1000, gtol=1e-8, ftol=1e-12, maxls=40)
    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=opts)
    ok = bool(fit.success and np.isfinite(fit.x).all())
    return (fit.x if ok else np.asarray(fallback)), dict(
        status="complete" if ok else "fallback", message=str(fit.message), iterations=int(fit.nit),
        objective=float(fit.fun), strength=strength, elapsed_seconds=time.perf_counter() - started,
        label_count=len(y))


def mlp_logits_and_jacobian_parts(w, x):
    """Hidden activations, the backprop factor v_j (1 - h_j^2) and the logits of the tanh MLP."""
    hidden, output, intercept = uniformsift_models.unpack_parameters(w, MLP_MODEL, x.shape[1])
    h = np.tanh(x @ hidden.T)
    back = (1 - h * h) * output
    return h, back, h @ output + intercept


def mlp_objective(w, x, y, strength):
    """Mean log loss of the tanh network plus strength * |R w|^2 / 2, where R w is w with the output intercept o_0
    zeroed (Eq. (3)), and its gradient."""
    h, back, z = mlp_logits_and_jacobian_parts(w, x)
    e = uniformsift_models.sigmoid(z) - y
    n = len(y)
    grad = np.r_[((e[:, None] * back).T @ x).ravel(), h.T @ e, e.sum()] / n
    r = w.copy()
    r[-1] = 0.0
    return float(np.mean(np.logaddexp(0.0, z) - y * z) + strength * np.dot(r, r) / 2), grad + strength * r


def public_init_mlp(x_ctrl, y_ctrl, strength, start, options=None):
    """Public initialization of the network (Eq. (3)): L-BFGS-B on mlp_objective over V_ctrl from the seeded random
    `start`. The fit is kept when its parameters are finite, L-BFGS-B stopped by convergence or by its iteration
    limit, and its objective does not exceed that of the start; otherwise the start is kept (Section 4.1)."""
    x, y = np.asarray(x_ctrl, dtype=np.float64), np.asarray(y_ctrl, dtype=np.float64)
    start = np.asarray(start, dtype=np.float64)
    started = time.perf_counter()
    initial_objective, _ = mlp_objective(start, x, y, strength)
    opts = options or dict(maxiter=1000, gtol=1e-8, ftol=1e-12, maxls=40)
    fit = minimize(lambda w: mlp_objective(w, x, y, strength), start.copy(), jac=True, method="L-BFGS-B", options=opts)
    ok = bool(np.isfinite(fit.x).all() and fit.status in (0, 1) and math.isfinite(fit.fun)
              and fit.fun <= initial_objective)
    return (fit.x.copy() if ok else start.copy()), dict(
        status="complete" if ok else "fallback", lbfgs_status=int(fit.status), message=str(fit.message),
        iterations=int(fit.nit), objective=float(fit.fun), start_objective=initial_objective, strength=strength,
        elapsed_seconds=time.perf_counter() - started, label_count=len(y))


def initial_parameters(config, arrays, seed=None, split=None):
    """The initial model w^1 of one evaluation or search fit (Init in Algorithm 1): public initialization when
    public_initialization is on, otherwise the start of the configuration. Returns (w1, info). seed is the fit's
    initialization seed (the network's random start). split: (dataset, rep, fold) of the fit, read only by the common
    random start that the comparison methods share on Pima and Debrecen."""
    model = config["model"]["kind"]
    init_cfg = config["public_initialization"]
    if model == "lr" and not init_cfg["on"] and init_cfg["off_init"] == "lr_common_random":   # the comparators' shared start
        if split is None or split[1] is None:
            raise ReferenceLayerError("the common random start needs the fit's dataset, repetition and fold")
        dataset, rep, fold = split
        return (common_initial_lr(dataset, rep, fold, config["model"]["d"]),
                {"status": "off", "init": "lr_common_random", "split": f"{dataset}/rep{rep}/fold{fold}"})
    if model == "lr":
        fallback = off_init_lr(config["model"]["d"], arrays.reference_prevalence)
        if not init_cfg["on"]:
            return fallback, {"status": "off", "init": "lr_zeros_logit_prevalence"}
        return public_init_lr(arrays.x_ctrl, arrays.y_ctrl, float(init_cfg["public_l2"]), fallback, _lbfgs_options(config))
    if seed is None:
        raise ReferenceLayerError("the MLP initialization needs its seed")
    start = off_init_mlp(config["model"]["inputs"], arrays.preparation["prior"], seed, init_cfg["off_init"])
    if not init_cfg["on"]:
        return start, {"status": "off", "init": init_cfg["off_init"]}
    return public_init_mlp(arrays.x_ctrl, arrays.y_ctrl, float(init_cfg["public_l2"]), start, _lbfgs_options(config))


# ---------------------------------------------------------------------------
# Curvature transformation (Eqs. (12)-(13); the Gauss-Newton matrix on the network)
# ---------------------------------------------------------------------------

CURVATURE_KIND_NAMES = {"eigen": "full", "diag": "diagonal"}


def lr_curvature(x, w, spec):
    """Curvature matrix of logistic regression (Eq. (12)): the public logistic Hessian H on V_ctrl, its
    eigendecomposition (or its diagonal), c_j = 1 / (mu_j / mean mu + zeta), each c_j raised to at least
    max c / condition_bound, then divided by the mean of c, and M = Q diag(c) Q^T."""
    p = expit(x @ w)
    h = x.T @ ((p * (1 - p))[:, None] * x) / len(x)
    dim = len(w)
    kind = spec.get("kind", "identity")
    if kind == "identity" or np.trace(h) <= 0:
        return np.eye(dim), dict(spectrum=[1.] * dim, condition=1., adjusted=0., zero_curvature=bool(np.trace(h) <= 0))
    if kind == "diagonal":
        eigen = np.maximum(np.diag(h), 0)
        vectors = np.eye(dim)
    else:
        eigen, vectors = np.linalg.eigh(h)
        eigen = np.maximum(eigen, 0)
    a = 1 / (eigen / max(float(np.trace(h) / dim), 1e-12) + spec.get("zeta", 1.))
    cutoff = a.max() / spec.get("condition_bound", 10.)
    adjusted = float(np.mean(a < cutoff))
    a = np.maximum(a, cutoff)
    a /= a.mean()
    m = (vectors * a) @ vectors.T
    return m, dict(spectrum=eigen.tolist(), transform_spectrum=a.tolist(), condition=float(a.max() / a.min()),
                   adjusted=adjusted, zero_curvature=False)


def mlp_gauss_newton(x, w, mode, batch_size=512):
    """Gauss-Newton matrix of the network: sum_i p_i (1 - p_i) psi_i psi_i^T / n over V_ctrl, with psi_i the logit
    gradient of Eq. (5), in the parameter order of uniformsift.models.unpack_parameters (hidden block row-major, then
    the output weights, then the output intercept). mode 'eigen' returns the d x d matrix, 'diag' only its
    diagonal."""
    x = np.asarray(x, dtype=np.float64)
    n, f = x.shape
    d = HIDDEN * f + HIDDEN + 1
    if len(w) != d:
        raise ReferenceLayerError("the parameter vector does not match the MLP")
    if mode == "diag":
        out = np.zeros(d)
    elif mode == "eigen":
        out = np.zeros((d, d))
    else:
        raise ReferenceLayerError(f"unknown curvature mode {mode}")
    for start in range(0, n, batch_size):
        xb = x[start:start + batch_size]
        h, back, z = mlp_logits_and_jacobian_parts(w, xb)
        p = uniformsift_models.sigmoid(z)
        s = p * (1 - p)
        if mode == "diag":
            out[:HIDDEN * f] += ((back * back * s[:, None]).T @ (xb * xb)).ravel()
            out[HIDDEN * f:HIDDEN * f + HIDDEN] += (h * h * s[:, None]).sum(axis=0)
            out[-1] += s.sum()
        else:
            jac = np.concatenate([(back[:, :, None] * xb[:, None, :]).reshape(len(xb), HIDDEN * f), h,
                                  np.ones((len(xb), 1))], axis=1)
            out += (jac * s[:, None]).T @ jac
    return out / n


def metric_from_matrix(h, zeta, condition_bound, mode):
    """The curvature matrix M of Eq. (12) built from a network Gauss-Newton matrix (a matrix, or its diagonal as a
    vector). Returns (metric, info): a d x d matrix for 'eigen', the diagonal of M as a vector for 'diag'; zero
    curvature gives the identity (as a vector of ones)."""
    diagonal = h if np.ndim(h) == 1 else np.diag(h)
    dim = len(diagonal)
    trace = float(np.sum(diagonal))
    if trace <= 0:
        return np.ones(dim), dict(condition=1., adjusted=0., zero_curvature=True, mode=mode)
    if mode == "diag":
        eigen = np.maximum(np.asarray(diagonal, dtype=np.float64), 0)
        vectors = None
    else:
        eigen, vectors = np.linalg.eigh(h)
        eigen = np.maximum(eigen, 0)
    a = 1 / (eigen / max(trace / dim, 1e-12) + zeta)
    cutoff = a.max() / condition_bound
    adjusted = float(np.mean(a < cutoff))
    a = np.maximum(a, cutoff)
    a /= a.mean()
    info = dict(condition=float(a.max() / a.min()), adjusted=adjusted, zero_curvature=False, mode=mode,
                eigen_min=float(eigen.min()), eigen_max=float(eigen.max()), trace=trace)
    if vectors is None:
        return a, info
    return (vectors * a) @ vectors.T, info


class CurvatureHook:
    """curvature_hook(raw) -> (metric, info) for kernel.run_rounds, reading V_pub = V_ctrl (curvature_transformation).

    The round loop calls it at t = 0 and, when refresh > 0, at every round with t mod refresh = 0."""

    def __init__(self, model, x_ctrl, *, mode, zeta, condition_bound, batch_size=512):
        if mode not in CURVATURE_KIND_NAMES:
            raise ReferenceLayerError(f"unknown curvature mode {mode}")
        if zeta is None or not zeta > 0:
            raise ReferenceLayerError("the curvature transformation needs a positive zeta from the search")
        self.model, self.mode, self.zeta, self.condition_bound = model, mode, float(zeta), float(condition_bound)
        self.x = np.asarray(x_ctrl, dtype=np.float64)
        self.batch_size = batch_size
        self.calls = 0
        self.seconds = 0.0

    def __call__(self, raw):
        started = time.perf_counter()
        if self.model == "lr":
            metric, info = lr_curvature(self.x, raw, {"kind": CURVATURE_KIND_NAMES[self.mode], "zeta": self.zeta,
                                                      "condition_bound": self.condition_bound})
        else:
            h = mlp_gauss_newton(self.x, raw, self.mode, self.batch_size)
            metric, info = metric_from_matrix(h, self.zeta, self.condition_bound, self.mode)
        elapsed = time.perf_counter() - started
        self.calls += 1
        self.seconds += elapsed
        if self.model == "mlp":
            info = dict(info, seconds=elapsed)
        return metric, info


def curvature_hook_from_config(config, arrays):
    curvature_cfg = config["curvature_transformation"]
    return CurvatureHook(config["model"]["kind"], arrays.x_ctrl, mode=curvature_cfg["mode"], zeta=curvature_cfg["zeta"],
                         condition_bound=curvature_cfg["condition_bound"])


def reference_hooks(config, arrays, keep_differences=True):
    """The round-loop hooks of one fit: curvature_hook when curvature_transformation is on, screen_hook when
    loss_difference_screening is on."""
    hooks = {}
    if config["curvature_transformation"]["on"]:
        hooks["curvature_hook"] = curvature_hook_from_config(config, arrays)
    if config["loss_difference_screening"]["on"]:
        hooks["screen_hook"] = screen_hook_from_config(config, arrays.x_ctrl, arrays.y_ctrl,
                                                       row_ids=arrays.ctrl_rows, keep_differences=keep_differences)
    return hooks


# ---------------------------------------------------------------------------
# Calibration: the server learning rate from noise-simulated runs on V_ctrl
# ---------------------------------------------------------------------------

class CalibrationSource:
    """A delta source for kernel.run_rounds that simulates the private combined increment on V_ctrl (Section 4.5).

    Noise-free part: the client update evaluated on the pooled V_ctrl records, -eta_l times the mean of the clipped
    per-record gradients (on the network, record clipping or output-weight gradient scaling; on logistic regression,
    record clipping and the client_weight_decay term). Noise: Gaussian with the per-coordinate standard deviation of
    the private released increment at the declared private counts n_k (clients_mlp.released_noise_sd,
    clients_lr.released_noise_variance; Eq. (14)). The network increment is cast to float32, as in training."""

    def __init__(self, config, x_ctrl, y_ctrl, declared_counts, noise_key):
        self.model = config["model"]["kind"]
        self.x = np.asarray(x_ctrl, dtype=np.float64)
        self.y = np.asarray(y_ctrl, dtype=np.float64)
        self.counts = np.asarray(declared_counts, dtype=np.int64)
        if np.any(self.counts <= 0):
            raise ReferenceLayerError("every declared private count must be positive")
        from .noise import KeyedGaussianNoise
        # CALIBRATION_NOISE_DOMAIN is a fixed label of a random stream (constants.py); changing it changes the draws
        self.noise = KeyedGaussianNoise([CALIBRATION_NOISE_DOMAIN, noise_key])
        if self.model == "mlp":
            from .clients_mlp import mlp_settings
            self.settings = mlp_settings(config)
        else:
            from .clients_lr import lr_settings
            self.settings = lr_settings(config)
        self.private = bool(self.settings["private"])

    def _clean(self, raw):
        s = self.settings
        n = len(self.y)
        if self.model == "mlp":
            from .clients_mlp import isotropic_geometry, normalized_gradient_sum, restore_gradient
            if s["mechanism"] == "structural_isotropic":
                shape = isotropic_geometry(raw, self.x.shape[1])
                gradient = restore_gradient(normalized_gradient_sum(raw, self.x, self.y, shape), shape)
            else:
                shape = None
                clip = s["clip_norm"] if self.private else np.inf
                gradient = uniformsift_models.clipped_gradient_sum(raw, self.x, self.y, MLP_MODEL, clip)
            return -s["local_learning_rate"] * gradient / n, shape
        grad = (expit(self.x @ raw) - self.y)[:, None] * self.x
        if self.private:
            norms = np.linalg.norm(grad, axis=1)
            grad = grad / np.maximum(1, norms / s["clip_norm"])[:, None]
        delta = -s["local_learning_rate"] * grad.sum(axis=0) / n
        if s["lam"]:
            from .clients_lr import weight_decay
            weight_decay(delta, raw, s["local_learning_rate"], s["lam"])
        return delta, None

    def noise_sd(self, raw, sigma, shape):
        s = self.settings
        if not self.private:
            return 0.0
        if self.model == "mlp":
            from .clients_mlp import released_noise_sd
            return released_noise_sd(s["mechanism"], s["local_learning_rate"], s["clip_norm"], sigma, shape,
                                     len(raw), len(self.counts), int(self.counts.sum()))
        from .clients_lr import released_noise_variance
        weights = self.counts / self.counts.sum()
        return math.sqrt(released_noise_variance(self.counts, weights, s, sigma))

    def delta(self, t, raw, sigma):
        clean, shape = self._clean(raw)
        sd = self.noise_sd(raw, sigma, shape)
        draw = self.noise.normal(len(raw))
        delta = clean + np.asarray(sd) * draw
        return np.asarray(delta, dtype=np.float32) if self.model == "mlp" else delta


def calibration_config(config, server_learning_rate):
    """The configuration of a calibration run: the method's own components with the step rules
    (loss_difference_screening, uniformsift_step_rule) off, at the given server learning rate. The result is used for
    the calibration runs only and is not checked as a method configuration."""
    out = copy.deepcopy(config)
    out["stage"] = CALIBRATION_STAGE
    for module in ("loss_difference_screening", "uniformsift_step_rule"):
        out[module]["on"] = False
    out["server_moments"]["server_learning_rate"] = server_learning_rate
    return out


def _score(model, w, x, y, score):
    """The configuration_search score on V_sel: the Brier score (Clinical) or the mean log loss (Survey)."""
    if model == "lr":
        p = expit(x @ w)
        losses = np.logaddexp(0, x @ w) - y * (x @ w)
    else:
        p = uniformsift_models.predict_probability(w, x, MLP_MODEL)
        losses = uniformsift_models.record_losses(w, x, y, MLP_MODEL)
    if score == "brier":
        return float(np.mean((p - y) ** 2))
    if score == "log_loss":
        return float(np.mean(losses))
    raise ReferenceLayerError(f"unknown calibration score {score}")


def calibration_resolved_fields(config):
    """The (module, field) pairs of config that a calibration run fills (CalibrationResult.resolve): the server learning
    rate when its source is the calibration."""
    fields = []
    if config["server_moments"]["server_learning_rate_source"] == "calibration":
        fields.append(("server_moments", "server_learning_rate"))
    return tuple(fields)


def without_calibration_fields(config):
    """A copy of config with every field the calibration fills (calibration_resolved_fields) set to None: the part
    of a candidate's configuration that does not depend on the records its calibration read."""
    out = copy.deepcopy(config)
    for module, name in calibration_resolved_fields(out):
        out[module][name] = None
    return out


@dataclass
class CalibrationResult:
    """The server learning rate a calibration chose, the mean score of every rate, the runs and the time taken."""

    server_learning_rate: float
    eta_scores: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
    seconds: float = 0.0

    def resolve(self, config):
        """A copy of config with the server learning rate filled in when the calibration chooses it."""
        out = copy.deepcopy(config)
        for module, name in calibration_resolved_fields(out):
            out[module][name] = self.server_learning_rate
        return out


def run_calibration(config, arrays, initial, sigmas, declared_counts, noise_key, *, curvature_hook=None,
              server_learning_rate=None):
    """The calibration of one search candidate.

    For each server rate of server_moments.server_learning_rate_grid (when server_moments.server_learning_rate_source
    is 'calibration', Clinical/Survey) or for the given or configured rate (otherwise), calibration.runs
    noise-simulated runs of len(sigmas) rounds on V_ctrl from `initial`. The rate with the lowest mean search score of
    the delivered model at round T on V_sel is chosen (ties to the smaller rate). Runs at different rates share their
    noise draws (same key per run)."""
    from . import kernel as K
    started = time.perf_counter()
    model = config["model"]["kind"]
    runs = int(config["calibration"]["runs"])
    moments_cfg = config["server_moments"]
    if moments_cfg["server_learning_rate_source"] == "calibration":
        grid = [float(v) for v in moments_cfg["server_learning_rate_grid"]]
    else:
        rate = server_learning_rate if server_learning_rate is not None else moments_cfg["server_learning_rate"]
        if rate is None:
            raise ReferenceLayerError("the calibration needs a server learning rate or a grid")
        grid = [float(rate)]
    if config["curvature_transformation"]["on"] and curvature_hook is None:
        curvature_hook = curvature_hook_from_config(config, arrays)
    per_rate = {}
    for eta in grid:
        cfg = calibration_config(config, eta)
        cfg["rounds"] = len(sigmas)
        settings = S.ServerSettings.from_config(cfg)
        records = []
        for run in range(runs):
            source = CalibrationSource(cfg, arrays.x_ctrl, arrays.y_ctrl, declared_counts, [noise_key, run])
            hooks = {"curvature_hook": curvature_hook} if settings.curvature else {}
            trace = K.run_rounds(cfg, initial, sigmas, source, settings=settings, **hooks)
            score = None
            if moments_cfg["server_learning_rate_source"] == "calibration":
                score = _score(model, trace.delivered, arrays.x_sel, arrays.y_sel,
                               config["configuration_search"]["score"])
            records.append({"run": run, "score": score, "final_raw_sha256": trace.raw_hashes[-1]})
        per_rate[eta] = records
    if moments_cfg["server_learning_rate_source"] == "calibration":
        means = {eta: math.fsum(r["score"] for r in rec) / len(rec) for eta, rec in per_rate.items()}
        chosen = min(grid, key=lambda eta: (means[eta], eta))
    else:
        means = {}
        chosen = grid[0]
    return CalibrationResult(chosen, {str(k): v for k, v in means.items()},
                       [dict(eta=eta, **r) for eta, rec in per_rate.items() for r in rec],
                       time.perf_counter() - started)
