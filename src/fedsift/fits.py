"""Fit and calibration entries: fit(task, config, seeds) and calibration(task, config, seeds).

The task runner calls these entries for every planned task: calibration tasks choose the server learning rate on
Clinical and Survey (execution.run_calibration_node), Clinical/Survey search fits and formal fits run through
runner.execute_task, and the Pima/Debrecen inner fits of an inner search through runner.run_inner_fit.

Data of one task. The package's loaders read the dataset (data.clinical, survey, pima, debrecen; each input file is
checked against its SHA-256 and read from data.common.data_dir). The consent table is built from the consent draw and
checked against constants.CONSENT_TABLE_SHA256. The partitions come from data.partitions.evaluation_partitions: five
class-stratified, group-intact outer folds with hashed clients on Clinical/Survey, and on Pima/Debrecen three
repetitions of five outer folds with the label-skewed clients of paper Section 5.1 and three inner folds. The consent
roles come from public_reference.consent_intake on the training part, which is the outer development part or, for
inner fold i, the development records outside inner fold i; the consented records of each training part thus form
V_ref = V_ctrl + V_sel. The roles are cross-checked record for record against data.assemble.record_status.
public_reference.prepare_reference prepares V_ctrl and V_sel (preprocessing fitted on V_ctrl). Each client's private
records T_k come from public_reference.private_client_arrays, which refuses any consented row, and reach that client's
object alone (MLPClient.from_arrays or LRClient). The server sees V_ctrl and V_sel. A formal fit scores the delivered
model on its outer test fold, and an inner fit on its inner-validation records (every development record of inner
fold i, private or consented, as a test fold holds every record of the fold).

Seeds and noise keys. A formal fit initializes with its task's initialization seed; search fits, inner fits and
calibration runs use the task's search seed, because the calibration belongs to the fold's search. The logistic model's
initialization uses no seed. Neural-network client noise is noise.client_noises(task, config), keyed by the task
without its arm, the arm's noise owner and the client index. Logistic client noise is clients_lr.LRNoise of the
configuration's noise source with the scope study = the seed root tag R (the run_tag of the task's seed view),
dataset, repeat = rep, fold, inner = the inner fold (or FORMAL_INNER_FOLD for a fit on the whole development part) and
seed = block. The calibration noise key is [the task without its arm, the arm's noise owner];
public_reference.run_calibration adds the run index under its own namespace.

Fits. The sigmas come from the accountants: zCDP on Clinical/Survey (accounting.zcdp.fit_plan), the packaged PRV
tables on Pima/Debrecen, and zeros for the non-private FedAvg, whose clients add no noise. The neural-network clients
get the query caps of the fit's zCDP plan and the logistic clients a training cap of the fit's rounds. The hooks are
comparators.fit_hooks, and kernel.run_rounds runs the rounds. What a fit returns per stage, and on which records each
score is computed:

  search fit (Clinical/Survey)   score = the dataset's search score (configuration_search.score: Brier on Clinical,
                                 log loss on Survey; public_reference._score, which the calibration also uses) of the
                                 delivered model on V_ref = V_ctrl rows then V_sel rows, read without noise (paper
                                 Section 4.5); AP, AUROC and Brier on V_ref (evaluation.binary_metrics); communication
                                 None (equal for every candidate of an arm; missing tie fields count as equal in
                                 search.selection_key). No test record is read.
  inner fit (Pima/Debrecen)      score = log loss (clip 1e-7) on the inner-validation records, with AP, AUROC and
                                 Brier there and communication None; the arrays runner.VALIDATION_ARRAYS (row ids,
                                 labels, probabilities) for the pooled out-of-fold objective
                                 (search.pooled_oof_metrics), plus the receipts.
  formal fit                     the delivered model's test-fold metrics at the threshold chosen on V_sel
                                 (threshold_selection, primary candidate set) and at the dataset's sensitivity set
                                 (grid101 on the neural network, grid17 on the logistic model); log loss as each model
                                 class defines it (neural network: UniformSift's mean record loss, logits clipped at
                                 log((1 - 1e-7)/1e-7); logistic model: probability clip 1e-7), the other form beside
                                 it, and Brier; the test and V_sel row ids, labels and probabilities as arrays.

Output selection (paper Section 4.4). When output_selection.output is "ctrl_min", a formal fit delivers whichever of
the running average e^T and the final iterate w^T has the lower noise-free mean log loss on V_ctrl
(screen.control_losses with loss_difference_screening's probability clip, summed with math.fsum); a tie goes to the
running average. Every test and V_sel metric, the array 'final' and the drift read the delivered output, and the
metadata 'output_selection' records the choice and both V_ctrl losses. The server holds V_ctrl as public reference
data, so this read spends no privacy budget. Calibration runs and search fits deliver the running average whatever the
field says.

Every stage returns trace.arrays() (initial, final = delivered, raw_final, ema_final, the released noisy deltas per
round, alphas), the trace summary, the receipts and curvature receipts as plain JSON values (runner.plain_value), the
data identity (counts and row-id SHA-256s, no feature value) and the accounting identity. No per-round parameter
history is returned.

The calibration entry runs public_reference.run_calibration with the declared private count of each client of the
training part and returns server_learning_rate and run_count (the keys execution.run_calibration_node keeps and
execution._calibration_resolver reads), with eta_scores, the per-run summaries and the identities.

Evaluation partitions. A task reads the partitions of the evaluation seed root that its run tag carries
(data.partitions.evaluation_partitions through dataset_state); its split identity records partition "evaluation", the
partition name and the seed root. Its neural-network noise owner is the owner of its arm (noise.task_stream_owner), in
client keys, calibration keys and the formal record's noise.owner. A comparator with its own random start on a
Pima/Debrecen split starts from the packaged common initial vector of the same (repetition, fold) indices, and its
formal record's init carries the field 'mapping'.

Test hooks. FEDSIFT_ENTRIES_TEST_SOURCE may name a 'module:function' that returns SplitData; it is accepted from a
module file in the repository's tests folder alone, and every result names its data source.
FEDSIFT_ENTRIES_TEST_RECORDS may likewise name a tests-folder 'module:function' that returns synthetic DatasetRecords of
a dataset; the splits then run the real partition, consent and preparation code on them, with the consent table
rebuilt from their own draw, and name the source 'test:records:<module:function>'. The evaluation commands refuse both
hooks (seeds.refuse_test_hooks).
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import config as C
from .constants import CALIBRATION_STAGE, FORMAL_INNER_FOLD
from . import runner as RU

ENTRY_SCHEMA = "fedsift-fit"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
TEST_SOURCE_ENV = "FEDSIFT_ENTRIES_TEST_SOURCE"   # tests-folder 'module:function' returning SplitData
# tests-folder 'module:function' returning synthetic DatasetRecords of a dataset, so tests run the evaluation partitions
# and the consent intake on synthetic records; the evaluation commands refuse it (seeds.refuse_test_hooks)
TEST_RECORDS_ENV = "FEDSIFT_ENTRIES_TEST_RECORDS"
TEST_RECORDS_SOURCE = "test:records:"            # data source prefix of every split built from the records hook
REAL_SOURCE = "package_loaders"
# record text of the comparators' common random start: split (r, f) of Pima/Debrecen starts from the packaged common
# initial vector (r, f)
NATIVE_START_MAPPING = "split (r, f) -> common initial vector (r, f)"
ROLES = ("none", "outer_test", "inner_validation")
LR_FORMAL_INNER = FORMAL_INNER_FOLD   # the inner-fold value of a fit on the whole development part


class EntryError(ValueError):
    """A task, configuration or data split that the entries refuse; nothing is fitted."""


# ---------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------

def rows_sha256(a):
    """SHA-256 of the dtype, the shape and the bytes of an array."""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def _sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# One task's data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SplitData:
    """The arrays of one task's training part and its evaluation records.

    reference   public_reference.ReferenceArrays: prepared V_ctrl and V_sel (the server side)
    clients     per client (x, y, row ids) of its private records T_k: the raw bounded encoding on the neural
                network (the client prepares it, as the UniformSift client does), the prepared features with the
                bias column on the logistic model
    evaluation  (prepared x, y, row ids) of the outer test fold or the inner-validation records, or None
    identity    counts and row-id SHA-256s (no feature or outcome value)"""

    dataset: str
    model: str
    reference: object
    clients: tuple
    evaluation: tuple | None
    role: str
    identity: dict = field(default_factory=dict)
    source: str = REAL_SOURCE

    @property
    def declared_counts(self):
        """n_k of every client (aggregation_weights: the client weights p_k): its private record count in the
        training part."""
        return [int(len(c[1])) for c in self.clients]


def role_of(task):
    """Which evaluation records a task reads: an inner fold's validation records, the outer test fold
    (formal fits) or none (search fits read V_ref, calibration runs V_ctrl and V_sel)."""
    t = RU.normalize_task(task)
    if "inner" in t:
        return "inner_validation" if t["stage"] == "search" else "none"
    return "outer_test" if t["stage"] == "formal" else "none"


def dataset_state(dataset, seed_root):
    """Records, consent draw, partitions and the consent table (built from the draw, SHA-256 checked) of one dataset,
    loaded once per process. seed_root: the evaluation seed root, which seeds the partitions
    (partitions.evaluation_partitions).
    With FEDSIFT_ENTRIES_TEST_RECORDS set (tests only), the records come from that hook and their consent table is
    built from their own draw without a hash check."""
    return _dataset_state(dataset, seed_root, os.environ.get(TEST_RECORDS_ENV) or None)


@functools.lru_cache(maxsize=None)
def _dataset_state(dataset, seed_root, records_hook):
    from .data import assemble, clinical, consent as CO, debrecen, partitions as PA, pima, survey  # noqa: F401
    from .data.common import DatasetRecords, data_dir
    from .constants import CONSENT_TABLE_SHA256
    from . import public_reference as R
    if dataset not in ("clinical", "survey", "pima", "debrecen"):
        raise EntryError(f"unknown dataset {dataset}")
    PA.check_seed_root_sha256(seed_root)
    source = REAL_SOURCE
    if records_hook:
        records = _test_function(records_hook, TEST_RECORDS_ENV)(dataset)
        if not isinstance(records, DatasetRecords) or records.dataset != dataset:
            raise EntryError(f"{TEST_RECORDS_ENV} must return DatasetRecords of {dataset}")
        source = TEST_RECORDS_SOURCE + records_hook
    else:
        records = {"clinical": clinical, "survey": survey, "pima": pima, "debrecen": debrecen}[dataset].load(data_dir())
    parts = PA.evaluation_partitions(records, seed_root)
    if not np.all(np.diff(records.row_ids) > 0):
        raise EntryError("the records are not in ascending row-id order")
    draw = CO.draw(records)
    table = R.consent_table_from_draw(records, draw)
    if records_hook:
        checked = 0
    else:
        if table.sha256 != CONSENT_TABLE_SHA256[dataset]:
            raise EntryError(f"{dataset}: the consent table's SHA-256 {table.sha256} differs from the recorded "
                             f"{CONSENT_TABLE_SHA256[dataset]}")
        checked = int(records.n)
    store = R.RowStore(records.row_ids, records.x, records.y)
    return dict(records=records, draw=draw, partitions=parts, table=table, store=store, consent_rows_checked=checked,
                seed_root=seed_root, source=source)


def _partition(state, task):
    t = RU.normalize_task(task)
    rep = t.get("rep")
    found = [p for p in state["partitions"] if p.fold == t["fold"] and p.rep == rep]
    if len(found) != 1:
        raise EntryError(f"no single partition for rep {rep} fold {t['fold']}")
    return found[0]


def split_seed_root(task):
    """The evaluation seed root whose partitions a task reads, taken from the run tag of its seed view."""
    from .seeds import seed_root_of
    seed_root = seed_root_of(RU.seed_view(task)["run_tag"])
    if seed_root is None:
        raise EntryError("the task's run tag carries no evaluation seed root")
    return seed_root


def load_split(task, config):
    """SplitData of one task: the package's loaders, or the test source named by FEDSIFT_ENTRIES_TEST_SOURCE."""
    t = RU.normalize_task(task)
    role = role_of(t)
    name = os.environ.get(TEST_SOURCE_ENV)
    if name:
        function = _test_source(name)
        split = function(t, config, role)
        if not isinstance(split, SplitData) or split.source == REAL_SOURCE:
            raise EntryError("a test source returns SplitData that names its own source")
        return split
    zeros = bool(config["preprocessing"]["zeros_as_missing"])
    seed_root = split_seed_root(t)
    return _real_split(t["dataset"], t["scenario"], t.get("rep"), t["fold"], t.get("inner"), role, zeros, seed_root)


def _test_function(name, env):
    module, _, function = name.partition(":")
    mod = importlib.import_module(module)
    where = Path(mod.__file__).resolve().parent
    if where != (PACKAGE_ROOT / "tests").resolve():
        raise EntryError(f"{env} names a module outside the package's tests folder")
    return getattr(mod, function)


def _test_source(name):
    return _test_function(name, TEST_SOURCE_ENV)


def _real_split(dataset, scenario, rep, fold, inner, role, zeros_as_missing, seed_root):
    """SplitData of one outer split of the seed root's partitions, cached per process."""
    return _split_cached(dataset, scenario, rep, fold, inner, role, zeros_as_missing, seed_root,
                         os.environ.get(TEST_RECORDS_ENV) or None)


@functools.lru_cache(maxsize=6)
def _split_cached(dataset, scenario, rep, fold, inner, role, zeros_as_missing, seed_root, records_hook):
    from . import public_reference as R
    from .data import assemble
    # through the public dataset_state, so a test that replaces it also intercepts every split;
    # records_hook is part of the cache key only, dataset_state reads the same environment value
    state = dataset_state(dataset, seed_root)
    records, store = state["records"], state["store"]
    task = dict(run_tag="split", dataset=dataset, arm="split", stage="search", scenario=scenario, fold=fold, block=0,
                candidate=0, epsilon=None)
    if rep is not None:
        task["rep"] = rep
    partition = _partition(state, task)
    development = ~partition.test
    train = development & (partition.inner != inner) if inner is not None else development
    if inner is not None and not np.any(development & (partition.inner == inner)):
        raise EntryError(f"inner fold {inner} holds no record")
    b3 = partition.b3_client if scenario == "B3" else None
    intake = R.consent_intake(state["table"], scenario, records.row_ids[train], partition.client[train],
                              b3_client=b3)
    # cross-check with data.assemble.record_status: the same roles, record for record
    status = assemble.record_status(records, partition, state["draw"], scenario)
    if not (np.array_equal(intake.v_ctrl, records.row_ids[train & (status == "ctrl")])
            and np.array_equal(intake.v_sel, records.row_ids[train & (status == "sel")])
            and all(np.array_equal(intake.private_by_client[k],
                                   records.row_ids[train & (status == "private") & (partition.client == k)])
                    for k in range(len(intake.private_by_client)))):
        raise EntryError("consent intake and record status disagree")
    model = C.DATASETS[dataset]["model"]
    config = {"consent": {"on": True}, "preprocessing": {"fit_on": "V_ctrl", "zeros_as_missing": zeros_as_missing},
              "model": {"kind": model}}
    if model == "mlp":
        reference = R.prepare_reference(config, intake, store, numeric_count=int(records.schema["numeric_count"]))
        raw_by_row = None
    else:
        raw_by_row = {int(r): records.x[i] for i, r in enumerate(records.row_ids)}
        reference = R.prepare_reference(config, intake, store, feature_names=list(records.schema["predictors"]),
                                        raw_features_by_row=raw_by_row)
    clients = []
    for k in range(len(intake.private_by_client)):
        x, y, rows = R.private_client_arrays(intake, store, k)
        if model == "lr":
            x = R.transform_lr(raw_by_row, rows.tolist(), reference.preparation)
        clients.append((x, np.asarray(y, dtype=np.int64), np.asarray(rows, dtype=np.int64)))
    evaluation = None
    if role != "none":
        mask = partition.test if role == "outer_test" else development & (partition.inner == inner)
        rows = records.row_ids[mask]
        raw, y = store.take(rows)
        x = R.transform_mlp(raw, reference.preparation) if model == "mlp" else \
            R.transform_lr(raw_by_row, rows.tolist(), reference.preparation)
        evaluation = (x, np.asarray(y, dtype=np.int64), rows)
    identity = dict(dataset=dataset, scenario=scenario, rep=rep, fold=fold, inner=inner, role=role,
                    records=int(records.n), consent_rows_checked=int(state["consent_rows_checked"]),
                    v_ctrl=int(len(reference.ctrl_rows)), v_sel=int(len(reference.sel_rows)),
                    v_ctrl_rows_sha256=rows_sha256(reference.ctrl_rows), v_sel_rows_sha256=rows_sha256(reference.sel_rows),
                    declared_private_per_client=[int(len(c[1])) for c in clients],
                    private_rows_sha256=_sha_json([rows_sha256(c[2]) for c in clients]),
                    evaluation_records=None if evaluation is None else int(len(evaluation[2])),
                    evaluation_rows_sha256=None if evaluation is None else rows_sha256(evaluation[2]),
                    test_records=int(partition.test.sum()), consent_sha256=state["table"].sha256,
                    inputs_sha256=dict(records.inputs_sha256), prepared_inputs=int(reference.x_ctrl.shape[1]),
                    b3_client=b3, partition=partition.name,
                    client_partition_split_sha256=partition.meta.get("client_partition_split_sha256"))
    identity.update(partition="evaluation", partition_name=partition.name, seed_root=seed_root)
    return SplitData(dataset, model, reference, tuple(clients), evaluation, role, identity, state["source"])


# ---------------------------------------------------------------------------
# Accounting, clients and keys
# ---------------------------------------------------------------------------

def fit_sigmas(config):
    """Per-round sigmas of a fit (formal or search view) and its accounting identity: zcdp.fit_plan on
    Clinical/Survey, the PRV table row on Pima/Debrecen, zeros for a non-private fit."""
    from .accounting import zcdp
    rounds = int(config["rounds"])
    if not config["record_clipping"]["private"]:
        return [0.0] * rounds, dict(private=False, accountant=config["accounting"]["accountant"],
                                    query_limits=zcdp.query_limits(rounds))
    accountant = config["accounting"]["accountant"]
    if accountant == "zcdp":
        plan = zcdp.fit_plan(config)
        sigmas = [float(s) for s in plan["sigmas"]]
        info = dict(private=True, accountant="zcdp", stage=plan["stage"],
                    spend=zcdp.fraction_text(Fraction(plan["spend"])), query_limits=dict(plan["query_limits"]))
    elif accountant == "prv":
        from .accounting import prv_tables
        sigmas, row = prv_tables.sigmas_for_config(config)
        sigmas = [float(s) for s in sigmas]
        info = dict(private=True, accountant="prv", row_id=row["row_id"], query_limits={"training": rounds})
    else:
        raise EntryError(f"no sigmas for accountant {accountant}")
    if len(sigmas) != rounds:
        raise EntryError(f"{len(sigmas)} sigmas for {rounds} rounds")
    info["sigmas_sha256"] = hashlib.sha256(json.dumps(sigmas).encode()).hexdigest()
    return sigmas, info


def lr_noise_scope(task):
    """The scoped noise key of one logistic-model fit, from the task's seed view: study = the seed root tag R
    (the run_tag of the task's seed view), seed = block."""
    t = RU.seed_view(task)
    return {"study": t["run_tag"], "dataset": t["dataset"], "repeat": t.get("rep", 0), "fold": t["fold"],
            "inner": t.get("inner", LR_FORMAL_INNER), "seed": t["block"]}


def calibration_noise_key(task, config):
    """[the task's seed view without its arm, the arm's noise owner]; run_calibration adds the run index under its
    own namespace."""
    from .noise import task_stream_owner
    t = RU.seed_view(task)
    return [{k: v for k, v in t.items() if k != "arm"}, task_stream_owner(task, config)]


def client_source(task, config, split, query_limits):
    """The delta source of one fit: the clients, each built from its own private arrays of the split."""
    from . import kernel as K
    model = config["model"]["kind"]
    if len(split.clients) != int(config["clients"]):
        raise EntryError(f"{len(split.clients)} clients for a configuration of {config['clients']}")
    if model == "mlp":
        from uniformsift.secure_aggregation import SecureSumServer, bind_client_keys
        from .clients_mlp import MLPClient, mlp_settings
        from .noise import client_noises
        noises = client_noises(task, config, clients=len(split.clients))
        session = RU.task_id(task)
        clients = [MLPClient.from_arrays(k, session, x, y, np.ones(len(y), dtype=np.int8), noise=noises[k],
                                         query_limits=query_limits) for k, (x, y, _) in enumerate(split.clients)]
        for c in clients:
            c.configure(split.reference.preparation)
        bind_client_keys([c.mask_key for c in clients])
        capacity = sum(c.role_capacity(1) for c in clients)
        if capacity != sum(split.declared_counts):
            raise EntryError("the clients' capacity differs from the declared counts")
        return K.MLPClientsSource(clients, SecureSumServer(range(len(clients))), mlp_settings(config), capacity, session)
    from .clients_lr import LRClient, LRNoise, lr_settings
    rounds = int(config["rounds"])
    clients = [LRClient(k, x, y, len(y), query_limits={"training": rounds}) for k, (x, y, _) in enumerate(split.clients)]
    noise = LRNoise(config["record_clipping"]["noise_source"], dimension=config["model"]["d"], rounds=rounds, clients=len(clients),
                    scope=lr_noise_scope(task))
    return K.LRClientsSource(clients, lr_settings(config), noise)


def _seed(task, seeds):
    """The initialization seed for a formal fit; the search seed for search fits, inner fits and calibration runs."""
    return int(seeds["init"] if RU.normalize_task(task)["stage"] == "formal" else seeds["search"])


def _check(task, config):
    t = RU.normalize_task(task)
    for key in ("dataset", "arm"):
        if config[key] != t[key]:
            raise EntryError(f"task {key} {t[key]} differs from the configuration's {config[key]}")
    return t


def _probabilities(w, x, model):
    from .screen import probabilities
    return np.asarray(probabilities(w, np.asarray(x, dtype=np.float64), model), dtype=np.float64)


def _plain(value):
    out = RU.plain_value(value)
    json.dumps(out, allow_nan=False)   # every field must be a finite JSON value
    return out


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def search_scores(config, w, reference):
    """Clinical/Survey search score on V_ref (V_ctrl rows then V_sel rows), noise-free, with the tie fields of
    Algorithm 5: the dataset's search score (public_reference._score), AP, AUROC and Brier; communication None."""
    from . import evaluation as EV
    from . import public_reference as R
    model = config["model"]["kind"]
    x = np.r_[reference.x_ctrl, reference.x_sel]
    y = np.r_[reference.y_ctrl, reference.y_sel].astype(np.int64)
    score = R._score(model, w, x, y, config["configuration_search"]["score"])
    m = EV.binary_metrics(y, _probabilities(w, x, model))
    return dict(score=score, ap=m["average_precision"], auroc=m["auroc"], brier=m["brier"], communication=None,
                score_name=config["configuration_search"]["score"], score_records="V_ref", score_record_count=int(len(y)))


def inner_scores(config, w, evaluation):
    """Pima/Debrecen inner fit: log loss (clip 1e-7) and tie fields on its inner-validation records, and the
    arrays runner.VALIDATION_ARRAYS for the pooled out-of-fold objective (search.pooled_oof_metrics)."""
    from . import evaluation as EV
    x, y, rows = evaluation
    p = _probabilities(w, x, config["model"]["kind"])
    m = EV.binary_metrics(y, p)
    scores = dict(score=m["log_loss"], ap=m["average_precision"], auroc=m["auroc"], brier=m["brier"],
                  communication=None, score_name="inner_validation_log_loss", score_records="inner_validation",
                  score_record_count=int(len(y)))
    arrays = dict(validation_row_ids=np.asarray(rows, dtype=np.int64), validation_labels=np.asarray(y, dtype=np.int64),
                  validation_probabilities=p)
    return scores, arrays


def _threshold_metrics(y, p, threshold):
    from . import evaluation as EV
    m = EV.binary_metrics(y, p, threshold)
    return {k: m[k] for k in ("recall", "fnr", "specificity", "precision", "f1", "accuracy", "tp", "fn", "tn", "fp")}


def formal_metrics(config, w, reference, evaluation):
    """Formal fit: the threshold chosen on V_sel (threshold_selection, primary candidate set; paper Algorithm 5) and
    at the dataset's sensitivity set, and the delivered model's metrics on the outer test fold at both thresholds."""
    from uniformsift import models as uniformsift_models
    from . import evaluation as EV
    from . import threshold as TH
    model = config["model"]["kind"]
    p_sel = _probabilities(w, reference.x_sel, model)
    primary = TH.threshold_from_config(config, reference.y_sel, p_sel)
    sensitivity_set = C.DATASETS[config["dataset"]]["threshold_sensitivity_grid"]
    sensitivity = TH.select_threshold(reference.y_sel, p_sel, sensitivity_set)
    x, y, rows = evaluation
    p = _probabilities(w, x, model)
    m = EV.binary_metrics(y, p)
    test = dict(records=int(len(y)), positives=int(np.sum(y)), log_loss_probability_clip=m["log_loss"],
                brier=m["brier"], auroc=m["auroc"], average_precision=m["average_precision"])
    if model == "mlp":
        test["log_loss_uniformsift"] = float(np.mean(uniformsift_models.record_losses(w, np.asarray(x, dtype=np.float64),
                                                                            y.astype(np.float64), "mlp16_tanh")))
        test["log_loss"] = test["log_loss_uniformsift"]
        test["log_loss_definition"] = "mean record loss of the Uniform Sift MLP (uniformsift_models.record_losses, logits clipped)"
    else:
        logits = np.asarray(x, dtype=np.float64) @ np.asarray(w, dtype=np.float64)
        test["log_loss_stable"] = float(np.mean(EV.stable_losses(y, logits)))
        test["log_loss"] = test["log_loss_probability_clip"]
        test["log_loss_definition"] = "probability-clipped log loss, clip 1e-7 (evaluation.binary_metrics)"
    test["at_primary_threshold"] = dict(threshold=primary["threshold"], candidate_set=primary["candidate_set"],
                                        **_threshold_metrics(y, p, primary["threshold"]))
    test["at_sensitivity_threshold"] = dict(threshold=sensitivity["threshold"],
                                            candidate_set=sensitivity["candidate_set"],
                                            **_threshold_metrics(y, p, sensitivity["threshold"]))
    thresholds = dict(primary={k: v for k, v in primary.items() if k != "candidates"},
                      sensitivity={k: v for k, v in sensitivity.items() if k not in ("candidates", "histogram")})
    arrays = dict(test_row_ids=np.asarray(rows, dtype=np.int64), test_labels=np.asarray(y, dtype=np.int64),
                  test_probabilities=p, vsel_row_ids=np.asarray(reference.sel_rows, dtype=np.int64),
                  vsel_labels=np.asarray(reference.y_sel, dtype=np.int64), vsel_probabilities=p_sel)
    return test, thresholds, arrays


def output_selection(config, ema, raw, x_ctrl, y_ctrl):
    """Output selection (paper Section 4.4): (delivered parameters, record) of a formal fit whose
    output_selection.output is "ctrl_min". The running average e^T and the final iterate w^T are scored on V_ctrl
    without noise by their mean log loss with loss_difference_screening's probability clip; the final iterate is
    delivered when its loss is strictly lower, and a tie goes to the running average."""
    from . import screen as SC
    if C.output_rule(config) != "ctrl_min":
        raise EntryError("output selection runs only for output_selection.output ctrl_min")
    if not config["output_selection"]["on"]:
        raise EntryError("output selection needs the EMA (output_selection on)")
    model, clip = config["model"]["kind"], float(config["loss_difference_screening"]["probability_clip"])
    x = np.asarray(x_ctrl, dtype=np.float64)
    y = np.asarray(y_ctrl, dtype=np.int64)
    if len(y) == 0:
        raise EntryError("output selection needs V_ctrl records")
    losses = {}
    for name, w in (("ema", ema), ("raw", raw)):
        values = SC.control_losses(np.asarray(w, dtype=np.float64), x, y, model, clip)
        losses[name] = math.fsum(values.tolist()) / len(y)
        if not math.isfinite(losses[name]):
            raise FloatingPointError(f"the V_ctrl loss of the {name} output is not finite")
    chosen = "raw" if losses["raw"] < losses["ema"] else "ema"
    record = dict(rule="ctrl_min", delivered=chosen, v_ctrl_mean_log_loss=losses, probability_clip=clip,
                  v_ctrl_records=int(len(y)), tie_rule="ema")
    return np.asarray(raw if chosen == "raw" else ema), record


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------

def fit(task, config, seeds):
    """Runner fit entry: (arrays, metadata) of one search, inner or formal fit on the task's real data."""
    return fit_on(task, config, seeds, load_split(task, config))


def calibration(task, config, seeds):
    """Calibration entry of execution.run_calibration_node: chooses the server learning rate from its grid on the
    task's V_ctrl and V_sel (paper Section 4.5)."""
    return calibration_on(task, config, seeds, load_split(task, config))


def fit_on(task, config, seeds, split):
    """One fit on given SplitData (fit() loads it). Stage search with an inner fold: an inner fit; search
    without one: a Clinical/Survey search fit; formal: a formal fit."""
    from . import comparators as CM
    from . import kernel as K
    from . import public_reference as R
    from .noise import task_stream_owner
    t = _check(task, config)
    stage = t["stage"]
    if stage == CALIBRATION_STAGE or config["stage"] != stage:
        raise EntryError("a fit entry takes a search or formal task with a configuration of its stage")
    if stage == "search" and "inner" not in t and C.DATASETS[t["dataset"]]["search_kind"] != "in_budget_reference":
        raise EntryError("a Pima/Debrecen search fit runs on an inner fold")
    if split.role != role_of(t) or split.dataset != t["dataset"]:
        raise EntryError("the data split does not belong to this task")
    started = time.perf_counter()
    seed = _seed(t, seeds)
    w0, init_info = R.initial_parameters(config, split.reference, seed=seed,
                                         split=(t["dataset"], t.get("rep"), t["fold"]))
    sigmas, accounting = fit_sigmas(config)
    source = client_source(t, config, split, accounting["query_limits"])
    trace = K.run_rounds(config, w0, sigmas, source, **CM.fit_hooks(config, split.reference))
    arrays = trace.arrays()
    selection = None
    if stage == "formal" and C.output_rule(config) == "ctrl_min":   # search fits deliver the running average
        final, selection = output_selection(config, trace.state.ema, trace.state.raw, split.reference.x_ctrl,
                                            split.reference.y_ctrl)
        arrays["final"] = final
    delivered = np.asarray(arrays["final"], dtype=np.float64)
    if not np.all(np.isfinite(delivered)):
        raise FloatingPointError("the delivered model is not finite")
    metadata = dict(entry_schema=ENTRY_SCHEMA, entry="fedsift.fits:fit", stage=stage, data=split.identity,
                    data_source=split.source, init=dict(init_info, seed_kind="init" if stage == "formal" else "search",
                                                        w0_sha256=rows_sha256(np.asarray(w0, dtype=np.float64))),
                    accounting=accounting, summary=trace.summary(), receipts=trace.receipts,
                    # Euclidean distance of the delivered and the raw final model from w0
                    drift=dict(delivered_minus_initial_l2=float(np.linalg.norm(delivered - np.asarray(w0, dtype=np.float64))),
                               raw_minus_initial_l2=float(np.linalg.norm(np.asarray(trace.state.raw, dtype=np.float64)
                                                                         - np.asarray(w0, dtype=np.float64)))),
                    curvature_receipts=trace.curvature_receipts,
                    noise=(dict(kind="keyed_clients", owner=task_stream_owner(t, config))
                           if config["model"]["kind"] == "mlp"
                           else dict(kind=config["record_clipping"]["noise_source"], scope=lr_noise_scope(t))))
    if init_info.get("init") == "lr_common_random":   # comparators with the common random start (Pima/Debrecen)
        metadata["init"]["mapping"] = NATIVE_START_MAPPING
    if selection is not None:
        metadata["output_selection"] = selection
    if stage == "search" and "inner" in t:
        scores, extra = inner_scores(config, delivered, split.evaluation)
        metadata.update(scores)
        arrays.update(extra)
    elif stage == "search":
        metadata.update(search_scores(config, delivered, split.reference))
    else:
        test, thresholds, extra = formal_metrics(config, delivered, split.reference, split.evaluation)
        metadata.update(test=test, thresholds=thresholds)
        arrays.update(extra)
    metadata["fit_seconds"] = time.perf_counter() - started
    return arrays, _plain(metadata)


def calibration_on(task, config, seeds, split):
    """The server-learning-rate calibration on given SplitData (calibration() loads it):
    public_reference.run_calibration from the search-seed initialization, with the formal rounds and the formal sigma
    schedule of the configuration and the declared private counts of the training part. Every calibration runs on the
    formal configuration. Returns the keys that execution.run_calibration_node and execution._calibration_resolver
    use."""
    from . import public_reference as R
    t = _check(task, config)
    if t["stage"] != CALIBRATION_STAGE:
        raise EntryError("the calibration entry takes a calibration task")
    if config["stage"] != "formal":
        raise EntryError("the calibration entry takes a formal configuration")
    C.validate(config)
    if split.role != "none" or split.dataset != t["dataset"]:
        raise EntryError("the data split does not belong to this calibration task")
    started = time.perf_counter()
    w0, init_info = R.initial_parameters(config, split.reference, seed=_seed(t, seeds))
    sigmas, accounting = fit_sigmas(config)
    key = calibration_noise_key(t, config)
    result = R.run_calibration(config, split.reference, w0, sigmas, split.declared_counts, key)
    if result.server_learning_rate is not None and not math.isfinite(result.server_learning_rate):
        raise FloatingPointError("a calibration result is not finite")
    moments_cfg = config["server_moments"]
    out = dict(server_learning_rate=result.server_learning_rate, run_count=len(result.runs),
               eta_scores=result.eta_scores,
               runs=result.runs, calibration_seconds=result.seconds, entry_schema=ENTRY_SCHEMA,
               entry="fedsift.fits:calibration", data=split.identity, data_source=split.source,
               init=dict(init_info, seed_kind="search", w0_sha256=rows_sha256(np.asarray(w0, dtype=np.float64))),
               sigma_stage=config["stage"], accounting={k: v for k, v in accounting.items() if k != "query_limits"},
               noise_key=key, grid=list(moments_cfg["server_learning_rate_grid"] or [])
               if moments_cfg["server_learning_rate_source"] == "calibration" else [moments_cfg["server_learning_rate"]],
               runs_per_rate=int(config["calibration"]["runs"]), entry_seconds=time.perf_counter() - started)
    return _plain(out)
