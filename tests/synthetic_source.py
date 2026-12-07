"""Synthetic SplitData for the fit entries (fedsift.fits): reads no record.

split(task, config, role) builds, for the task's dataset, outer split and inner fold, a synthetic training
part with the real dimensions (Clinical 274 raw MLP inputs, Survey 21, Pima 8 and Debrecen 19 LR predictors)
and small record counts, a consent status (ctrl, sel, private), a client and an inner fold per record, and a
test fold. The training part, its V_ctrl and V_sel, the private arrays per client and the evaluation records
follow the rule of fits._real_split: an inner fold i trains on the non-test records whose inner fold is
not i and validates on every non-test record of inner fold i. The MLP inputs go through UniformSift's
bounded preparation fitted on V_ctrl (public_reference.fit_mlp_preprocessing); the LR inputs are standardized
synthetic predictors with the bias column. The fit entries accept this module through FEDSIFT_ENTRIES_TEST_SOURCE
only because it lies in the package's tests folder, and every result names the source
'test:synthetic_source'.
"""


from functools import lru_cache


import numpy as np
from scipy.special import expit

from fedsift import fits as E
from fedsift import public_reference as R
from fedsift import runner as RU

SOURCE = "test:synthetic_source"
SHAPES = {
    "clinical": dict(model="mlp", raw=274, numeric=9, private=[40] * 5, ctrl=50, sel=50, test=80, prevalence=0.25),
    "survey": dict(model="mlp", raw=21, numeric=7, private=[60] * 5, ctrl=60, sel=60, test=90, prevalence=0.25),
    "pima": dict(model="lr", features=8, private=[49, 74, 98, 123, 148], ctrl=61, sel=61, test=150, prevalence=0.349),
    "debrecen": dict(model="lr", features=19, private=[74, 111, 147, 184, 221], ctrl=92, sel=92, test=230,
                     prevalence=0.531),
}
DATASETS = tuple(SHAPES)


def _mlp_raw(rng, n, shape):
    raw = np.zeros((n, shape["raw"]))
    k = shape["numeric"]
    raw[:, :k] = rng.uniform(0, 1, (n, k))
    if shape["raw"] == 274:   # Clinical layout: 9 numeric, 9 missing flags, 256 signed hash bins
        raw[:, k:2 * k] = rng.random((n, k)) < 0.05
        bins = rng.integers(0, 256, (n, 12))
        np.add.at(raw, (np.repeat(np.arange(n), 12), 2 * k + bins.ravel()), np.where(rng.random(n * 12) < 0.5, -1.0, 1.0))
    else:
        raw[:, k:] = rng.random((n, shape["raw"] - k)) < 0.3
    logit = 2.0 * (raw[:, 0] - 0.5) + 1.2 * raw[:, k] - 0.8 * np.sin(4 * raw[:, 1])
    y = (rng.random(n) < expit(logit + np.log(shape["prevalence"] / (1 - shape["prevalence"])))).astype(np.int64)
    return raw.astype(np.float32), y


@lru_cache(maxsize=None)
def development(dataset, rep, fold):
    """One synthetic outer split: per record x, y, row id, status, client, inner fold; and its test fold."""
    shape = SHAPES[dataset]
    rng = np.random.default_rng([20261111, DATASETS.index(dataset), fold, 9 if rep is None else rep])
    private = sum(shape["private"])
    n = private + shape["ctrl"] + shape["sel"]
    status = np.array(["private"] * private + ["ctrl"] * shape["ctrl"] + ["sel"] * shape["sel"])
    client = np.r_[np.repeat(np.arange(5), shape["private"]), rng.integers(0, 5, shape["ctrl"] + shape["sel"])]
    inner = rng.permutation(np.arange(n) % 3)
    if shape["model"] == "mlp":
        x, y = _mlp_raw(rng, n, shape)
        xt, yt = _mlp_raw(rng, shape["test"], shape)
    else:
        beta = rng.normal(0, 0.8, shape["features"])
        bias = np.log(shape["prevalence"] / (1 - shape["prevalence"]))
        x = np.c_[rng.normal(0, 1, (n, shape["features"])), np.ones(n)]
        y = (rng.random(n) < expit(x[:, :-1] @ beta + bias)).astype(np.int64)
        xt = np.c_[rng.normal(0, 1, (shape["test"], shape["features"])), np.ones(shape["test"])]
        yt = (rng.random(shape["test"]) < expit(xt[:, :-1] @ beta + bias)).astype(np.int64)
    for mask in [status == s for s in ("ctrl", "sel")] + [inner == i for i in range(3)] + \
            [(status == "private") & (client == k) & (inner == i) for k in range(5) for i in range(3)]:
        idx = np.flatnonzero(mask)
        y[idx[:2]] = (0, 1)   # both classes in every role, inner fold and client part
    yt[:2] = (0, 1)
    base = 100000 * fold + 10000 * (0 if rep is None else rep)
    return dict(x=x, y=y, rows=base + np.arange(n, dtype=np.int64), status=status, client=client, inner=inner,
                xt=xt, yt=yt, test_rows=base + n + np.arange(shape["test"], dtype=np.int64))


def split(task, config, role):
    t = RU.normalize_task(task)
    shape = SHAPES[t["dataset"]]
    d = development(t["dataset"], t.get("rep"), t["fold"])
    inner = t.get("inner")
    train = np.ones(len(d["y"]), dtype=bool) if inner is None else d["inner"] != inner
    ctrl, sel = train & (d["status"] == "ctrl"), train & (d["status"] == "sel")
    if shape["model"] == "mlp":
        prep = R.fit_mlp_preprocessing(d["x"][ctrl], d["y"][ctrl], shape["numeric"])

        def prepared(x):
            return R.transform_mlp(x, prep)
    else:
        prep = None

        def prepared(x):
            return np.asarray(x, dtype=np.float64)
    reference = R.ReferenceArrays(shape["model"], prepared(d["x"][ctrl]), d["y"][ctrl], prepared(d["x"][sel]),
                                  d["y"][sel], d["rows"][ctrl], d["rows"][sel], prep)
    clients = []
    for k in range(5):
        m = train & (d["status"] == "private") & (d["client"] == k)
        clients.append((d["x"][m] if shape["model"] == "mlp" else prepared(d["x"][m]), d["y"][m], d["rows"][m]))
    evaluation = None
    if role == "outer_test":
        evaluation = (prepared(d["xt"]), d["yt"], d["test_rows"])
    elif role == "inner_validation":
        m = d["inner"] == inner
        evaluation = (prepared(d["x"][m]), d["y"][m], d["rows"][m])
    identity = dict(dataset=t["dataset"], scenario=t["scenario"], rep=t.get("rep"), fold=t["fold"], inner=inner,
                    role=role, v_ctrl=int(ctrl.sum()), v_sel=int(sel.sum()),
                    v_ctrl_rows_sha256=E.rows_sha256(d["rows"][ctrl]), v_sel_rows_sha256=E.rows_sha256(d["rows"][sel]),
                    declared_private_per_client=[int(len(c[1])) for c in clients],
                    evaluation_records=None if evaluation is None else int(len(evaluation[2])), synthetic=True)
    return E.SplitData(t["dataset"], shape["model"], reference, tuple(clients), evaluation, role, identity, SOURCE)
