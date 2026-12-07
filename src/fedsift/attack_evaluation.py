"""Attack evaluation of the trained models (paper Sections 5.3, 6.3 and 6.4): attacked fits, attack reads on
saved target models, and the analysis of their results.

The target models are the final models of non-private FedAvg, DP-FedAvg, FedSift and the full-step control at
each budget (FedAvg once per block, since it has no privacy noise). Three attacks run on them:

  malicious clients     ten units per target model: label flipping and the sign attack at client positions 0-4
                        (task field attack = "<kind>/<position>", protocol.attack_units()). Each unit is a new
                        private training run: the target's fit with one client replaced (attacked_fit_on), on
                        the clean fit's selected configuration, seeds and noise streams, so its loss increase
                        over the clean model is paired record by record (attacks.paired_loss_increase;
                        loss_increase).
  membership inference  the loss-threshold and logistic-regression attacks on the delivered model
                        (membership_read). Members are the clients' private records, non-members the outer test
                        fold. The sample depends on (dataset, repetition, fold) alone, so every method and block
                        of a split is attacked on the same records.
  attribute             attacks.reconstruction on the logistic-regression models of Pima and Debrecen, inside
  reconstruction        the box of the public feature ranges of V_ctrl (reconstruction_read).

The attacked fit. attacked_fit_on runs fits.fit_on itself, with fits.client_source replaced for that one call by a
builder that returns the clean client source with one client attacked: for logistic regression the same
LRClientsSource with its attack field set (the client step of clients_lr applies the attack); for the network the
same clients with an attacks.AttackedMLPClient at the attacked position. Everything else (initialization, noise
multipliers, server mechanisms, output selection, threshold selection on the attacked fit's own V_sel, metrics and
record fields) is fits.fit_on's code, so the attacked fit follows the clean fit path exactly. The replacement is a
module attribute set and restored inside one call; fits run one per worker process (runner.run_pool), so no other
fit can see it, and the call refuses to finish unless the replacement was used exactly once. The fit path receives
the task without its 'attack' field, so seeds, keyed noise and the logistic-regression noise scope equal the clean
target's. The network's secure-aggregation session is the task id under the attack campaign's own run tag and so
differs from the target's session; the pairwise masks cancel exactly in the sum, and the fit equals the target's
bit for bit (tests/test_attack_evaluation.py). With attack None the result equals fits.fit_on bit for bit.

Analysis functions (used by scripts/analyze_attacks.py): holm, paired_t_two_sided, block_increases, attribution
(Holm over the 15 (position, epsilon) comparisons of one dataset and attack; a position counts when the adjusted
two-sided test rejects and |d| is at least the minimum lead, ATTACK_SIZE_SHARE x delta_m), setting_summary_cells (the summary
over dataset, attack and budget), GroupBootstrap (record-group bootstrap with the same draws for every method,
budget and attack read of a dataset), PooledROC (weighted ROC that equals attacks.roc_curve for unit weights) and
PooledReconstruction.
"""

from __future__ import annotations

import math

import numpy as np

from . import attacks as A
from . import fits as E
from . import runner as RU
from . import protocol as P
from .clients_lr import SIGN_FLIP_FACTOR, digest

ATTACK_ENTRY = "fedsift.attack_evaluation:fit"
READ_SCHEMA = "fedsift-attack-read"
INCREASE_SCHEMA = "fedsift-loss-increase"
EVALUATION_ROLE = "outer_test"
CLIENT_ROLES = tuple(f"client_{k}" for k in range(5))
# The clean plan items that can hold a target model (protocol.ITEMS)
CLEAN_TARGET_ITEMS = ("b0", "controls", "reference")
# The fields that identify a target model; an attacked unit carries the same values plus 'attack'
TARGET_KEY_FIELDS = ("dataset", "arm", "stage", "scenario", "epsilon", "rep", "fold", "block", "candidate", "draw")


def _target_items():
    """{attacked arm: the clean item that holds its target models}, read from the protocol table: each arm of
    protocol.attacked_arms_all() must be planned by exactly one of CLEAN_TARGET_ITEMS."""
    out = {}
    for arm in P.attacked_arms_all():
        found = {item for item in CLEAN_TARGET_ITEMS for d in P.DATASETS for eps in P.item_budgets(item)
                 if arm in P.item_arms(item, d, eps)}
        if len(found) != 1:
            raise A.AttackError(f"attacked arm {arm} is held by {sorted(found)}, not by exactly one clean item")
        out[arm] = found.pop()
    return out


# Which clean campaign holds each attacked arm's target model (derived from the protocol table)
TARGET_ITEM = _target_items()


# ---------------------------------------------------------------------------
# Attack units and the attack plan
# ---------------------------------------------------------------------------

def parse_attack(value):
    """The task field 'attack' ('<kind>/<position>', one of protocol.attack_units()) as
    {unit, kind, position, client}; None stays None. Position p is client p (client_0 .. client_4)."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in P.attack_units():
        raise A.AttackError(f"an attack unit is one of {P.attack_units()}, not {value!r}")
    kind, position = value.split("/")
    return dict(unit=value, kind=kind, position=int(position), client=int(position))


def clean_task(task):
    """The task without its 'attack' field: the clean fit's task under the attacked node's run tag."""
    return {k: v for k, v in task.items() if k != "attack"}


def target_key(task):
    """(seed root, the TARGET_KEY_FIELDS values) of a target model or of an attacked unit (attack field ignored).
    Campaign run tags differ between the clean target and its units; the seed view's run tag (derived from the
    evaluation seed root) and every other field must agree."""
    t = RU.seed_view(clean_task(task))
    return (t["run_tag"],) + tuple(t.get(k) for k in TARGET_KEY_FIELDS)


def attack_plan(dataset, design_file=None, reduction=None, b0_cap=None):
    """Every malicious unit of one dataset as rows: item ('attack' per budget, 'attack_reference' for FedAvg), the
    target's item, arm, epsilon, the epsilon the unit is charged at (its target's; None for FedAvg), rep, fold,
    block and unit. Blocks are 0 .. N_a - 1 with N_a = protocol.item_blocks(item, ...), never more than the
    target item's blocks. The experiment planner and the analysis check their node sets against this."""
    reps = P.LR_REPS if dataset in P.LR_DATASETS else (None,)
    rows = []
    for item in ("attack", "attack_reference"):
        blocks = P.item_blocks(item, dataset, design_file, reduction, b0_cap)
        for eps in P.item_budgets(item):
            for arm in P.item_arms(item, dataset, eps):
                target_item = TARGET_ITEM[arm]
                if arm not in P.item_arms(target_item, dataset, eps):
                    raise A.AttackError(f"{arm} is not a model of the {target_item} item at epsilon {eps}")
                target_blocks = P.item_blocks(target_item, dataset, design_file, reduction, b0_cap)
                if blocks > target_blocks:
                    raise A.AttackError(f"{blocks} attack blocks exceed the {target_blocks} target blocks of {arm}")
                for rep in reps:
                    for fold in P.OUTER_FOLDS:
                        for block in range(blocks):
                            for unit in P.attack_units():
                                rows.append(dict(item=item, target_item=target_item, dataset=dataset, arm=arm,
                                                 epsilon=eps, charge_epsilon=eps, rep=rep, fold=fold, block=block,
                                                 unit=unit))
    return rows


# ---------------------------------------------------------------------------
# The attacked fit (runner entry fedsift.attack_evaluation:fit)
# ---------------------------------------------------------------------------

def _mlp_attacked_source(task, config, split, query_limits, unit):
    """fits.client_source's network branch with an AttackedMLPClient at the attacked position (unit None: every
    client an MLPClient, as fits.client_source builds them)."""
    from uniformsift.secure_aggregation import SecureSumServer, bind_client_keys
    from . import kernel as K
    from .clients_mlp import MLPClient, mlp_settings
    from .noise import client_noises
    noises = client_noises(task, config, clients=len(split.clients))
    session = RU.task_id(task)
    clients = []
    for k, (x, y, _) in enumerate(split.clients):
        roles = np.ones(len(y), dtype=np.int8)
        if unit is not None and k == unit["client"]:
            clients.append(A.AttackedMLPClient.from_arrays(k, session, x, y, roles, attack_kind=unit["kind"],
                                                           noise=noises[k], query_limits=query_limits))
        else:
            clients.append(MLPClient.from_arrays(k, session, x, y, roles, noise=noises[k], query_limits=query_limits))
    for c in clients:
        c.configure(split.reference.preparation)
    bind_client_keys([c.mask_key for c in clients])
    capacity = sum(c.role_capacity(1) for c in clients)
    if capacity != sum(split.declared_counts):
        raise E.EntryError("the clients' capacity differs from the declared counts")
    return K.MLPClientsSource(clients, SecureSumServer(range(len(clients))), mlp_settings(config), capacity, session)


def attacked_client_source(previous, task, config, split, query_limits, unit):
    """The client source of an attacked unit: for logistic regression the clean source built by `previous`
    (fits.client_source) with the attack set on the LRClientsSource; for the network the clients with one
    AttackedMLPClient."""
    if config["model"]["kind"] == "mlp":
        if len(split.clients) != int(config["clients"]):
            raise E.EntryError(f"{len(split.clients)} clients for a configuration of {config['clients']}")
        return _mlp_attacked_source(task, config, split, query_limits, unit)
    source = previous(task, config, split, query_limits)
    if unit is not None:
        source.attack = A.check_attack({"kind": unit["kind"], "client": unit["client"]}, len(source.clients))
    return source


def attacked_fit_on(task, config, seeds, split, attack):
    """fits.fit_on's formal path with one client replaced: (arrays, metadata) as a formal fit, plus
    metadata['attack'] = {unit, kind, position, client, entry, ...}. attack is the task's '<kind>/<position>' value
    or None; with None the result equals fits.fit_on bit for bit (timing fields aside). The fit runs on the task
    without its attack field, so seeds, keyed noise and the logistic-regression noise scope are the clean fit's;
    seeds must equal runner.task_seeds of that clean task."""
    unit = parse_attack(attack)
    clean = clean_task(task)
    t = RU.normalize_task(clean)
    if t["stage"] != "formal":
        raise A.AttackError("an attacked unit is a formal fit")
    expected = RU.task_seeds(clean)
    if int(seeds["init"]) != expected["init"] or int(seeds["search"]) != expected["search"]:
        raise A.AttackError("an attacked unit draws the clean fit's seeds")
    if unit is not None and not 0 <= unit["client"] < len(split.clients):
        raise A.AttackError(f"client {unit['client']} is not one of the split's {len(split.clients)} clients")
    previous = E.client_source
    if getattr(previous, "_attack_builder", False):
        raise A.AttackError("attacked fits do not nest")
    calls = []

    def builder(task_, config_, split_, query_limits):
        calls.append(RU.task_id(task_))
        return attacked_client_source(previous, task_, config_, split_, query_limits, unit)

    builder._attack_builder = True
    E.client_source = builder
    try:
        arrays, metadata = E.fit_on(clean, config, seeds, split)
    finally:
        E.client_source = previous
    if len(calls) != 1:
        raise A.AttackError(f"fits.fit_on built its clients {len(calls)} times through fits.client_source; "
                            "the attacked client cannot be placed")
    if unit is not None:
        record = dict(unit=unit["unit"], kind=unit["kind"], position=unit["position"], client=unit["client"],
                      entry=ATTACK_ENTRY, rule="the clean fit's seeds, noise and configuration")
        if unit["kind"] == "sign_flip":
            record["sign_flip_factor"] = SIGN_FLIP_FACTOR
        metadata = dict(metadata, attack=record)
    return arrays, metadata


def fit(task, config, seeds):
    """Runner entry of an attack_fit node: loads the split as fits.load_split does (for the clean task) and runs
    attacked_fit_on with task['attack']. The configuration is the clean fit's selected candidate, handed over by the
    planner; the attacked unit runs no search of its own."""
    unit = parse_attack(task.get("attack"))
    if unit is None:
        raise A.AttackError("an attack_fit node names its attack unit")
    clean = clean_task(task)
    return attacked_fit_on(task, config, seeds, E.load_split(clean, config), task["attack"])


# ---------------------------------------------------------------------------
# Attack data and the reads on saved target models
# ---------------------------------------------------------------------------

def _lr_without_bias(x, where):
    """Logistic-regression features without their final bias column of ones."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2 or not np.all(x[:, -1] == 1.0):
        raise A.AttackError(f"{where}: LR features end with the bias column of ones")
    return x[:, :-1]


def attack_data(split, groups, partition_meta):
    """The attack data of one outer split: roles client_0..client_4 (each client's private records T_k: the
    members), 'outer_test' (the outer test fold: the non-members, the evaluation role) and public_pool (V_ctrl, the
    consented public records). Each role holds features, labels, row_ids and group_ids.

    Features are in the form the attacks expect (tests/test_attack_harness.py): for logistic regression the
    prepared features without the bias column (attacks.target_probabilities and attacks.reconstruction add it); for
    the network the prepared inputs (UniformSift's transform_features with the fit's V_ctrl preparation, the inputs
    an MLPClient trains on). groups maps a row id to its record-group id; partition_meta holds dataset, rep (None on
    Clinical and Survey, written as outer_repeat 0) and fold."""
    if split.role != EVALUATION_ROLE or split.evaluation is None:
        raise A.AttackError("attack data needs the outer test fold (a formal task's split)")
    if partition_meta["dataset"] != split.dataset:
        raise A.AttackError("the partition does not belong to this split")
    lr = split.model == "lr"
    if not lr and split.model != "mlp":
        raise A.AttackError(f"unknown model {split.model}")

    def group_ids(rows):
        try:
            return [str(groups[int(r)]) for r in rows]
        except KeyError as error:
            raise A.AttackError(f"row {error} has no record group") from None

    def role(features, labels, rows):
        return dict(features=features, labels=[int(v) for v in labels], row_ids=[int(r) for r in rows],
                    group_ids=group_ids(rows))

    roles = {}
    for k, (x, y, rows) in enumerate(split.clients):
        features = _lr_without_bias(x, f"client {k}") if lr else _prepared_mlp(x, split)
        roles[f"client_{k}"] = role(features, y, rows)
    x, y, rows = split.evaluation
    roles[EVALUATION_ROLE] = role(_lr_without_bias(x, "outer test fold") if lr else np.asarray(x, dtype=np.float64),
                                  y, rows)
    ref = split.reference
    pool = role(_lr_without_bias(ref.x_ctrl, "V_ctrl") if lr else np.asarray(ref.x_ctrl, dtype=np.float64),
                ref.y_ctrl, ref.ctrl_rows)
    data = dict(dataset=split.dataset, outer_repeat=0 if partition_meta.get("rep") is None else int(partition_meta["rep"]),
                outer_fold=int(partition_meta["fold"]), roles=roles, evaluation_role=EVALUATION_ROLE,
                public_pool=pool, model="lr" if lr else A.MLP_MODEL,
                feature_form="lr_prepared_without_bias" if lr else "mlp_prepared_inputs")
    check_attack_data(data)
    return data


def _prepared_mlp(x, split):
    """The network's prepared inputs of raw client features, with the split's V_ctrl preparation."""
    from . import public_reference as R
    return np.asarray(R.transform_mlp(np.asarray(x), split.reference.preparation), dtype=np.float64)


def check_attack_data(data):
    """Checks the membership design of attack data: members are private client records, non-members are test-fold
    records, no record or record group lies on both sides, the public pool lies outside the private records, every
    feature row has one label, row id and group id, and every role has the same feature width."""
    member_rows, member_groups, widths = set(), set(), set()
    for name in CLIENT_ROLES + (EVALUATION_ROLE,):
        r = data["roles"][name]
        n = len(r["row_ids"])
        if not (len(r["labels"]) == len(r["group_ids"]) == n == len(r["features"])):
            raise A.AttackError(f"role {name}: one feature row, label, row id and group id per record")
        if n:
            widths.add(np.asarray(r["features"]).shape[1])
        if name != EVALUATION_ROLE:
            member_rows.update(r["row_ids"])
            member_groups.update(r["group_ids"])
    evaluation = data["roles"][EVALUATION_ROLE]
    if member_rows & set(evaluation["row_ids"]):
        raise A.AttackError("a test-fold record is also a private client record")
    if member_groups & set(evaluation["group_ids"]):
        raise A.AttackError("a record group lies on both sides of the membership split")
    pool = data["public_pool"]
    if member_rows & set(pool["row_ids"]):
        raise A.AttackError("a public-pool record is a private client record")
    widths.add(np.asarray(pool["features"]).shape[1])
    if len(widths) != 1:
        raise A.AttackError(f"feature widths differ across roles: {sorted(widths)}")
    if data["model"] == A.MLP_MODEL:
        for name in CLIENT_ROLES + (EVALUATION_ROLE,):
            x = np.asarray(data["roles"][name]["features"])
            if len(x) and float(np.max(np.linalg.norm(x, axis=1))) > 5.0 + 1e-12:
                raise A.AttackError(f"role {name}: MLP inputs are the prepared inputs (norm <= 5)")


def _completed(view, what):
    """The fit view, refused unless its fit completed."""
    if view.get("status", "completed") != "completed":
        raise A.AttackError(f"{what} reads a completed fit")
    return view


def target_identity(view):
    """The identifying fields of one fit view (task_id, run_tag, seed_tag and the TARGET_KEY_FIELDS values)."""
    t = view["task"]
    out = dict(task_id=view.get("task_id"), run_tag=t.get("run_tag"), seed_tag=t.get("seed_tag"))
    out.update({k: t.get(k) for k in TARGET_KEY_FIELDS})
    if "attack" in t:
        out["attack"] = t["attack"]
    return out


def _model_of(view):
    """The attacks' model name of a fit view: 'lr' or the network model."""
    return "lr" if view["config"]["model"]["kind"] == "lr" else A.MLP_MODEL


def _check_split_of(data, view):
    """Refuses attack data of another outer split or feature form than the target model."""
    t = view["task"]
    rep = 0 if t.get("rep") is None else t["rep"]
    if (data["dataset"], data["outer_repeat"], data["outer_fold"]) != (t["dataset"], rep, t["fold"]):
        raise A.AttackError("the attack data belong to another outer split than the target model")
    if data["model"] != _model_of(view):
        raise A.AttackError("the attack data have another feature form than the target model")


def membership_read(target_record, data, study):
    """Both membership attacks on one saved target model (a fit view: task, config, arrays with 'final'). study is
    seeds.attack_study(seed root). Returns the shared sample (row, group, label, member and split per record), its
    SHA-256, and per attack the metrics, cutoff, fitted attack classifier and every sample record's score."""
    view = _completed(target_record, "membership inference")
    _check_split_of(data, view)
    w = np.asarray(view["arrays"]["final"], dtype=np.float64)
    sample, variants = None, {}
    for variant in A.MEMBERSHIP_VARIANTS:
        r = A.membership(data, w, variant, study=study, model=data["model"])
        if sample is None:
            sample = r["sample"]
        elif r["sample"] != sample:
            raise A.AttackError("the two membership variants drew different samples")
        variants[variant] = dict(metrics=r["metrics"], cutoff=r["cutoff"], fitted_attack=r["fitted_attack"],
                                 scores=np.asarray(r["scores"], dtype=np.float64))
    return dict(schema=READ_SCHEMA, kind="membership", target=target_identity(view), study=study, model=data["model"],
                sample=sample, sample_sha256=digest(sample), variants=variants,
                test_records_read=len(data["roles"][EVALUATION_ROLE]["row_ids"]))


def reconstruction_read(target_record, data, study):
    """Attribute reconstruction on one saved logistic-regression target model of Pima or Debrecen, with per-record
    values for the pooled analysis: normalized MAE, probability error and matching failure (probability error above
    0.001), accuracy over the discrete features, and the public-mean comparator (every feature estimated by its
    V_ctrl mean; a discrete feature by the public value nearest to that mean)."""
    view = _completed(target_record, "attribute reconstruction")
    if view["config"]["model"]["kind"] != "lr" or view["task"]["dataset"] not in P.RECONSTRUCTION_DATASETS:
        raise A.AttackError("attribute reconstruction runs on the logistic-regression models of Pima and Debrecen")
    _check_split_of(data, view)
    w = np.asarray(view["arrays"]["final"], dtype=np.float64)
    r = A.reconstruction(data, w, study=study)
    pool = np.asarray(data["public_pool"]["features"], dtype=np.float64)
    low, high = np.asarray(r["low"]), np.asarray(r["high"])
    span = np.maximum(high - low, 1e-8)
    truth, best = np.asarray(r["truth"]), np.asarray(r["reconstructed"])
    guess = low + span * np.asarray(r["center"])
    public_mae = np.mean(np.abs(guess[None, :] - truth) / span, axis=1)
    categorical = public_categorical = None
    if r["discrete_features"]:
        hits, public_hits = [], []
        for j in r["discrete_features"]:
            support = np.unique(pool[:, j])
            hits.append(np.isclose(support[np.argmin(np.abs(best[:, j, None] - support), axis=1)], truth[:, j],
                                   atol=1e-8))
            public = support[int(np.argmin(np.abs(guess[j] - support)))]
            public_hits.append(np.isclose(np.full(len(truth), public), truth[:, j], atol=1e-8))
        categorical = np.mean(np.vstack(hits), axis=0).tolist()
        public_categorical = np.mean(np.vstack(public_hits), axis=0).tolist()
    evaluation = data["roles"][data["evaluation_role"]]
    label_of = dict(zip(evaluation["row_ids"], evaluation["labels"]))
    per_record = dict(record_ids=list(r["record_ids"]), group_ids=[str(g) for g in r["group_ids"]],
                      labels=[int(label_of[i]) for i in r["record_ids"]], mae=list(r["per_record_mae"]),
                      probability_error=list(r["probability_errors"]),
                      failure=[bool(e > .001) for e in r["probability_errors"]], categorical=categorical,
                      public_mean_mae=public_mae.tolist(), public_mean_categorical=public_categorical)
    public = dict(normalized_mae=float(np.mean(public_mae)),
                  categorical_accuracy=None if public_categorical is None else float(np.mean(public_categorical)))
    return dict(schema=READ_SCHEMA, kind="reconstruction", target=target_identity(view), study=study,
                metrics=r["metrics"], public_mean=public, per_record=per_record,
                truth_normalized=((truth - low) / span).tolist(), reconstructed_normalized=((best - low) / span).tolist(),
                discrete_features=r["discrete_features"], restarts=r["restarts"], steps=r["steps"],
                test_records_read=len(evaluation["row_ids"]))


# ---------------------------------------------------------------------------
# Loss increase of one malicious unit over its clean target
# ---------------------------------------------------------------------------

def _test_arrays(view):
    """(row ids, labels, probabilities) of a fit view's outer test fold."""
    a = view["arrays"]
    return (np.asarray(a["test_row_ids"], dtype=np.int64), np.asarray(a["test_labels"], dtype=np.int64),
            np.asarray(a["test_probabilities"], dtype=np.float64))


def loss_increase(attacked_record, clean_record, groups):
    """attacks.paired_loss_increase of one malicious unit on the outer test fold: per-record loss of the attacked fit
    minus that of the clean fit (probability clip 1e-7), averaged within record groups, then over groups. Both are
    fit views (task, status, config, arrays). The unit must pair with its clean target (same seed root and
    TARGET_KEY_FIELDS, same configuration SHA-256 when both carry one). A failed fit is scored at the clipped
    maximum loss protocol.FAILED_FIT_LOG_LOSS on every record (Section 5.2); when both failed the increase is 0."""
    ta, tc = attacked_record["task"], clean_record["task"]
    unit = parse_attack(ta.get("attack"))
    if unit is None or "attack" in tc:
        raise A.AttackError("loss_increase takes an attacked unit and its clean target")
    if target_key(ta) != target_key(tc):
        raise A.AttackError("an attacked unit pairs with the clean fit of the same seed view")
    ca, cc = attacked_record.get("config_sha256"), clean_record.get("config_sha256")
    if ca is not None and cc is not None and ca != cc:
        raise A.AttackError("an attacked unit runs the clean fit's selected configuration")
    sa, sc = attacked_record.get("status", "completed"), clean_record.get("status", "completed")
    for s in (sa, sc):
        if s not in ("completed", "failed"):
            raise A.AttackError(f"a fit of status {s} has no loss")
    out = dict(schema=INCREASE_SCHEMA, target=target_identity(clean_record), unit=unit["unit"], attack=unit["kind"],
               position=unit["position"], attacked_status=sa, clean_status=sc,
               attacked_task_id=attacked_record.get("task_id"))
    if sa == sc == "failed":
        return dict(out, mean=0.0, group_count=0, records=0, scored="both_failed_zero")

    def gids(rows):
        try:
            return [str(groups[int(r)]) for r in rows]
        except KeyError as error:
            raise A.AttackError(f"row {error} has no record group") from None

    if sa == sc == "completed":
        rows, labels, pa = _test_arrays(attacked_record)
        rows_c, labels_c, pc = _test_arrays(clean_record)
        if not (np.array_equal(rows, rows_c) and np.array_equal(labels, labels_c)):
            raise A.AttackError("the attacked and clean fits scored different test records")
        r = A.paired_loss_increase(labels, pa, pc, gids(rows))
        return dict(out, mean=r["mean"], group_count=r["group_count"], records=int(len(rows)), scored="paired")
    done = attacked_record if sa == "completed" else clean_record
    rows, labels, p = _test_arrays(done)
    loss = A.record_log_losses(labels, p)
    cap = np.full(len(rows), P.FAILED_FIT_LOG_LOSS)
    attacked_loss, clean_loss = (loss, cap) if sa == "completed" else (cap, loss)
    by_group = {}
    for g, value in zip(gids(rows), attacked_loss - clean_loss):
        by_group.setdefault(g, []).append(float(value))
    means = [float(np.mean(v)) for v in by_group.values()]
    return dict(out, mean=float(np.mean(means)), group_count=len(means), records=int(len(rows)),
                scored="attacked_failed_at_cap" if sa == "failed" else "clean_failed_at_cap")


# ---------------------------------------------------------------------------
# Malicious-client analysis: block increases, per-position comparisons, summary over settings
# ---------------------------------------------------------------------------

def holm(pvalues, alpha=P.ALPHA):
    """Holm's step-down adjustment of {member: p} (ties keep the members' order): {member: {p, adjusted, reject}}."""
    items = list(pvalues.items())
    m = len(items)
    order = sorted(range(m), key=lambda i: (items[i][1], i))
    adjusted, running = [None] * m, 0.0
    for rank, i in enumerate(order):
        p = float(items[i][1])
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value {p} outside [0, 1]")
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return {member: dict(p=float(p), adjusted=adjusted[i], reject=bool(adjusted[i] <= alpha))
            for i, (member, p) in enumerate(items)}


def paired_t_two_sided(differences):
    """Two-sided paired t-test of block differences against 0 with the 95% t interval. A zero SD gives p 0 for a
    nonzero mean and p 1 for a zero mean."""
    from scipy import stats
    d = np.asarray(differences, dtype=np.float64)
    n = len(d)
    if n < 2:
        raise ValueError("a paired t-test needs at least 2 blocks")
    mean, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    if se == 0.0:
        t, p, half = (math.copysign(math.inf, mean) if mean else 0.0), (0.0 if mean else 1.0), 0.0
    else:
        t = mean / se
        p = float(min(1.0, 2.0 * stats.t.sf(abs(t), n - 1)))
        half = float(stats.t.ppf(0.975, n - 1) * se)
    return dict(n=n, mean=mean, sd=sd, se=se, t=t, df=n - 1, p=p, ci95=[mean - half, mean + half])


def unit_design(dataset, blocks, reps=None, folds=None):
    """The (rep, fold) cells every block of a target must hold (default: the protocol's repetitions and folds)."""
    reps = (P.LR_REPS if dataset in P.LR_DATASETS else (None,)) if reps is None else tuple(reps)
    folds = P.OUTER_FOLDS if folds is None else tuple(folds)
    return dict(blocks=tuple(range(blocks)), cells=tuple((r, f) for r in reps for f in folds))


def block_increases(unit_rows, design):
    """{(dataset, arm, epsilon, attack, position): {block: mean increase over the block's (rep, fold) cells}} from
    loss_increase rows. design: {dataset: unit_design(...)}. Every (arm, epsilon, unit) must hold every block and
    cell of the design exactly once (a missing or repeated unit is refused: the analysis needs the full design)."""
    cells = {}
    for row in unit_rows:
        t = row["target"]
        key = (t["dataset"], t["arm"], t["epsilon"], row["attack"], row["position"])
        cell = (t["block"], (t.get("rep"), t["fold"]))
        bucket = cells.setdefault(key, {})
        if cell in bucket:
            raise A.AttackError(f"unit {key} block {cell[0]} cell {cell[1]} appears twice")
        bucket[cell] = float(row["mean"])
    out = {}
    for key, bucket in sorted(cells.items(), key=lambda kv: repr(kv[0])):
        d = design[key[0]]
        want = {(b, c) for b in d["blocks"] for c in d["cells"]}
        if set(bucket) != want:
            missing, extra = len(want - set(bucket)), len(set(bucket) - want)
            raise A.AttackError(f"unit {key}: {missing} design cells missing, {extra} outside the design")
        out[key] = {b: float(np.mean([bucket[(b, c)] for c in d["cells"]])) for b in d["blocks"]}
    return out


def attribution(increases, dataset, attack, delta_m, comparator=P.NATIVE_DP_FEDAVG, alpha=P.ALPHA):
    """Per-position comparison of one attack on one dataset (Section 5.3): for each of the 15 (position, epsilon)
    members of protocol.family('attack_<attack>_<dataset>'), the block differences d_b = increase(FedSift) -
    increase(comparator), a two-sided paired t-test, and Holm's correction over all 15; a position counts when the
    adjusted test rejects and |mean d| is at least the minimum lead, ATTACK_SIZE_SHARE x delta_m. comparator:
    DP-FedAvg (the family's comparison) or the full-step control (reported in the supplement, outside the
    family)."""
    fam = P.family(f"attack_{attack}_{dataset}")
    claimant = fam["contrast"][1]
    if comparator not in (fam["contrast"][2], fam["control_contrast"][2]):
        raise A.AttackError(f"{comparator} is neither the attribution nor the control comparator")
    size = P.ATTACK_SIZE_SHARE * float(delta_m)
    tests = {}
    for position, eps in fam["members"]:
        a = increases.get((dataset, claimant, eps, attack, position))
        b = increases.get((dataset, comparator, eps, attack, position))
        if a is None or b is None:
            raise A.AttackError(f"{dataset} {attack} position {position} epsilon {eps:g}: an arm's units are "
                                "missing; every one of the 15 comparisons is required")
        if set(a) != set(b):
            raise A.AttackError("the contrast pairs the same blocks of both arms")
        tests[(position, eps)] = paired_t_two_sided([a[k] - b[k] for k in sorted(a)])
    adjusted = holm({m: tests[m]["p"] for m in fam["members"]}, alpha)
    members = []
    for position, eps in fam["members"]:
        r, h = tests[(position, eps)], adjusted[(position, eps)]
        if not h["reject"]:
            outcome = "not significant"
        elif abs(r["mean"]) < size:
            outcome = "significant, below Delta_m/2"
        else:
            outcome = "FedSift larger" if r["mean"] > 0 else "FedSift smaller"
        members.append(dict(position=position, epsilon=eps, **r, adjusted_p=h["adjusted"], reject=h["reject"],
                            counts=outcome in ("FedSift larger", "FedSift smaller"), outcome=outcome))
    role = "attribution" if comparator == fam["contrast"][2] else "control (supplement)"
    return dict(family=fam["name"], role=role, dataset=dataset, attack=attack, claimant=claimant,
                comparator=comparator, k=len(fam["members"]), alpha=alpha, delta_m=float(delta_m), size=size,
                members=members,
                counted_larger=[[m["position"], m["epsilon"]] for m in members if m["outcome"] == "FedSift larger"],
                counted_smaller=[[m["position"], m["epsilon"]] for m in members if m["outcome"] == "FedSift smaller"])


def setting_summary_cells(increases, comparator=P.NATIVE_DP_FEDAVG, datasets=P.DATASETS):
    """Summary over (dataset, attack, epsilon) settings (Section 6.4): a setting's d is the mean over the five
    positions and the blocks of increase(FedSift) - increase(comparator); 'smaller' when d < 0, 'larger' when
    d > 0. Returns every setting, the counts and the sentence that names every setting where FedSift's increase is
    larger."""
    cells = []
    for d in datasets:
        for attack in P.MALICIOUS_ATTACKS:
            for eps in P.BUDGETS:
                diffs = []
                for position in P.MALICIOUS_POSITIONS:
                    a = increases.get((d, P.CLAIMANT, eps, attack, position))
                    b = increases.get((d, comparator, eps, attack, position))
                    if a is None or b is None:
                        diffs = None
                        break
                    diffs += [a[k] - b[k] for k in sorted(a)]
                if diffs is None:
                    continue
                mean = float(np.mean(diffs))
                cells.append(dict(dataset=d, attack=attack, epsilon=eps, mean_difference=mean,
                                  direction="larger" if mean > 0 else "smaller" if mean < 0 else "equal"))
    smaller = [c for c in cells if c["direction"] == "smaller"]
    larger = [c for c in cells if c["direction"] == "larger"]
    name = {P.NATIVE_DP_FEDAVG: "DP-FedAvg", P.FULL_STEP_CONTROL: "the full-step control"}.get(comparator, comparator)
    named = "; ".join(f"{c['dataset']} {c['attack']} epsilon {c['epsilon']:g} (d = {c['mean_difference']:.6g})"
                      for c in larger)
    sentence = (f"FedSift's increase was smaller than {name} in {len(smaller)} of {len(cells)} dataset x attack x "
                f"budget settings and larger in {len(larger)}" + (f": {named}" if larger else ""))
    return dict(comparator=comparator, cells=cells, smaller=len(smaller), larger=len(larger), total=len(cells),
                sentence=sentence)


# ---------------------------------------------------------------------------
# Record-group bootstrap and pooled attack metrics
# ---------------------------------------------------------------------------

class GroupBootstrap:
    """Record-group bootstrap of one dataset (Section 5.3): each resample draws, within each stratum, as many
    groups as the stratum holds, with replacement; the draw is a multiplicity per group, the same for every method,
    budget and read of the dataset. strata: {group id: stratum label}; seed: the dataset's attack bootstrap seed
    (seeds.bootstrap_seed(seed root, dataset, 'attack'))."""

    def __init__(self, strata, seed, resamples=P.BOOTSTRAP_RESAMPLES):
        self.groups = sorted(strata)
        self.index = {g: i for i, g in enumerate(self.groups)}
        keys = sorted(set(strata.values()))
        self.members = [np.asarray([self.index[g] for g in self.groups if strata[g] == k], dtype=np.int64)
                        for k in keys]
        self.strata = keys
        self.seed, self.resamples = int(seed), int(resamples)

    def group_index(self, group_ids):
        """Bootstrap index of each group id."""
        try:
            return np.asarray([self.index[str(g)] for g in group_ids], dtype=np.int64)
        except KeyError as error:
            raise A.AttackError(f"group {error} is outside the bootstrap's group set") from None

    def draws(self):
        """Yield the group multiplicities of each resample."""
        rng = np.random.default_rng(self.seed)
        size = len(self.groups)
        for _ in range(self.resamples):
            counts = np.zeros(size, dtype=np.int64)
            for idx in self.members:
                counts += np.bincount(idx[rng.integers(0, len(idx), len(idx))], minlength=size)
            yield counts


class PooledROC:
    """Pooled membership scores of one (dataset, arm, epsilon, variant): the evaluation-half records of every target
    model. metrics(weights) is the weighted ROC of attacks.roc_curve (scikit-learn's _binary_clf_curve with
    drop_intermediate, zero-weight records dropped as scikit-learn drops them), so unit weights reproduce
    attacks.roc_auc_score and the TPR at an FPR level of attacks.attack_metrics exactly."""

    def __init__(self, members, scores, group_index, row_ids):
        y = np.asarray(members).astype(bool)
        s = np.asarray(scores, dtype=np.float64)
        if not np.all(np.isfinite(s)):
            raise A.AttackError("membership scores must be finite")
        order = np.argsort(s, kind="mergesort")[::-1]
        self.y, self.s, self.g = y[order], s[order], np.asarray(group_index, dtype=np.int64)[order]
        self.n = len(s)
        self.thr = np.r_[np.where(np.diff(self.s))[0], self.n - 1]   # last record of each distinct score
        self.distinct_nonmembers = len(set(np.asarray(row_ids)[~y].tolist()))
        self.pooled_nonmembers = int(np.sum(~y))
        self.pooled_members = int(np.sum(y))
        self.lowest_fpr = 1.0 / self.distinct_nonmembers if self.distinct_nonmembers else None

    def metrics(self, weights=None):
        """weights: one non-negative weight per record in this object's sorted order (None: unit weights). A
        distinct score whose records all have weight 0 only repeats the previous ROC point; such points are
        removed before drop_intermediate, which is what dropping the zero-weight records first gives."""
        nan = dict(auroc=math.nan, tpr_at_fpr_001=math.nan, tpr_at_fpr_005=math.nan, tpr_at_fpr_0001=math.nan,
                   tpr_at_lowest_fpr=math.nan, maximum_advantage=math.nan)
        if self.n < 2:
            return nan
        w = np.ones(self.n) if weights is None else np.asarray(weights, dtype=np.float64)
        tps = np.cumsum(w * self.y)[self.thr]
        fps = np.cumsum(w)[self.thr] - tps
        if weights is not None:
            moved = (np.diff(np.r_[0.0, tps]) != 0) | (np.diff(np.r_[0.0, fps]) != 0)
            tps, fps = tps[moved], fps[moved]
        if len(fps) > 2:
            keep = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
            fps, tps = fps[keep], tps[keep]
        tps, fps = np.r_[0, tps], np.r_[0, fps]
        if fps[-1] <= 0 or tps[-1] <= 0:
            return nan
        fpr, tpr = fps / fps[-1], tps / tps[-1]
        out = dict(auroc=A.auc(fpr, tpr), tpr_at_fpr_001=float(np.max(tpr[fpr <= .01])),
                   tpr_at_fpr_005=float(np.max(tpr[fpr <= .05])),
                   tpr_at_fpr_0001=float(np.max(tpr[fpr <= .001])) if self.distinct_nonmembers >= 1000 else None,
                   tpr_at_lowest_fpr=float(np.max(tpr[fpr <= self.lowest_fpr * (1 + 1e-12)]))
                   if self.lowest_fpr else None,
                   maximum_advantage=float(np.max(tpr - fpr)))   # descriptive: maximum TPR - FPR over the curve
        return out

    def replicate(self, counts):
        """The metrics under one resample's group multiplicities."""
        return self.metrics(counts[self.g].astype(np.float64))


MEMBERSHIP_METRICS = ("auroc", "tpr_at_fpr_001", "tpr_at_fpr_005", "tpr_at_fpr_0001", "tpr_at_lowest_fpr",
                      "maximum_advantage")


def percentile_interval(values):
    """The 2.5% and 97.5% quantiles of bootstrap replicates (NaN replicates left out and counted)."""
    v = np.asarray([math.nan if x is None else x for x in values], dtype=np.float64)
    ok = v[np.isfinite(v)]
    if not len(ok):
        return dict(ci95=None, resamples_used=0)
    return dict(ci95=[float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975))], resamples_used=int(len(ok)))


class PooledReconstruction:
    """Pooled per-record reconstruction values of one (dataset, arm, epsilon): normalized MAE, matching failure,
    categorical accuracy, the public-mean comparator's MAE and categorical accuracy, and the mean over features of
    the Pearson correlation between true and reconstructed normalized features. metrics(weights) weights records
    (a bootstrap multiplicity); unit weights give the pooled point estimates."""

    COLUMNS = ("normalized_mae", "mean_feature_correlation", "categorical_accuracy", "matching_failure_rate",
               "public_mean_normalized_mae", "public_mean_categorical_accuracy")

    def __init__(self, reads, bootstrap):
        cols = {k: [] for k in ("mae", "failure", "categorical", "public_mae", "public_categorical", "groups")}
        truth, recon = [], []
        for r in reads:
            pr = r["per_record"]
            n = len(pr["record_ids"])
            cols["mae"] += pr["mae"]
            cols["failure"] += [float(x) for x in pr["failure"]]
            cols["categorical"] += pr["categorical"] if pr["categorical"] is not None else [math.nan] * n
            cols["public_mae"] += pr["public_mean_mae"]
            cols["public_categorical"] += pr["public_mean_categorical"] if pr["public_mean_categorical"] is not None \
                else [math.nan] * n
            cols["groups"] += pr["group_ids"]
            truth += r["truth_normalized"]
            recon += r["reconstructed_normalized"]
        self.cols = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items() if k != "groups"}
        self.g = bootstrap.group_index(cols["groups"]) if bootstrap is not None else None
        self.truth, self.recon = np.asarray(truth, dtype=np.float64), np.asarray(recon, dtype=np.float64)
        self.n = len(cols["mae"])

    @staticmethod
    def _mean(x, w):
        ok = np.isfinite(x) & (w > 0)
        return float(np.sum(w[ok] * x[ok]) / np.sum(w[ok])) if np.any(ok) else None

    def _correlation(self, w):
        values = []
        total = np.sum(w)
        if total <= 0 or self.truth.ndim != 2:
            return None
        for j in range(self.truth.shape[1]):
            a, b = self.truth[:, j], self.recon[:, j]
            ma, mb = np.sum(w * a) / total, np.sum(w * b) / total
            va, vb = np.sum(w * (a - ma) ** 2), np.sum(w * (b - mb) ** 2)
            if va > 0 and vb > 0:
                values.append(float(np.sum(w * (a - ma) * (b - mb)) / math.sqrt(va * vb)))
        return float(np.mean(values)) if values else None

    def metrics(self, weights=None):
        w = np.ones(self.n) if weights is None else np.asarray(weights, dtype=np.float64)
        c = self.cols
        return dict(normalized_mae=self._mean(c["mae"], w), mean_feature_correlation=self._correlation(w),
                    categorical_accuracy=self._mean(c["categorical"], w),
                    matching_failure_rate=self._mean(c["failure"], w),
                    public_mean_normalized_mae=self._mean(c["public_mae"], w),
                    public_mean_categorical_accuracy=self._mean(c["public_categorical"], w))

    def replicate(self, counts):
        """The metrics under one resample's group multiplicities."""
        return self.metrics(counts[self.g].astype(np.float64))


def bootstrap_replicates(bootstrap, stats):
    """{name: [replicate metrics dict per resample]} for every stat (an object with replicate(counts)), all from the
    same draws."""
    out = {name: [] for name in stats}
    for counts in bootstrap.draws():
        for name, stat in stats.items():
            out[name].append(stat.replicate(counts))
    return out
