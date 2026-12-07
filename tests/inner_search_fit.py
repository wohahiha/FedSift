"""inner_search_fit: a real FedSift logistic-regression inner fit on synthetic arrays of the Pima and Debrecen
shapes, used by test_inner_search. It reads no record.

Shapes: Pima 492 private records x 8 features
(+ bias) over five clients of 49/74/98/123/148 records, V_ctrl and V_sel 61 each, prevalence 0.349;
Debrecen 737 x 19 (+ bias) over 74/111/147/184/221, V_ctrl and V_sel 92, prevalence 0.531. Each client's
records carry one of 3 inner folds; inner fit i trains on the other two folds and is scored on fold i
(inner-validation log loss with the AP, AUROC and Brier tie fields).
"""

import copy
from functools import lru_cache


import numpy as np
from scipy.special import expit

from fedsift import clients_lr as LR
from fedsift import comparators as CM
from fedsift import config as C
from fedsift import evaluation as EV
from fedsift import kernel as K
from fedsift import public_reference as R
from fedsift import runner as RU
from fedsift import search as SE

SHAPES = {
    "pima": dict(features=8, private=[49, 74, 98, 123, 148], ctrl=61, sel=61, prevalence=0.349),
    "debrecen": dict(features=19, private=[74, 111, 147, 184, 221], ctrl=92, sel=92, prevalence=0.531),
}
INNER_FOLDS = (0, 1, 2)


def _rows(rng, n, beta, prevalence):
    x = np.c_[rng.normal(0, 1, (n, len(beta))), np.ones(n)]
    y = (rng.random(n) < expit(x[:, :-1] @ beta + np.log(prevalence / (1 - prevalence)))).astype(np.int64)
    y[:2] = (0, 1)
    return x, y


@lru_cache(maxsize=None)
def synthetic(dataset):
    """Reference arrays and the private clients' (x, y, inner fold) arrays of one synthetic split."""
    shape = SHAPES[dataset]
    rng = np.random.default_rng([20261111, 7, len(shape["private"]), shape["features"]])
    beta = rng.normal(0, 0.8, shape["features"])
    xc, yc = _rows(rng, shape["ctrl"], beta, shape["prevalence"])
    xs, ys = _rows(rng, shape["sel"], beta, shape["prevalence"])
    arrays = R.ReferenceArrays("lr", xc, yc, xs, ys, np.arange(shape["ctrl"]),
                               np.arange(shape["ctrl"], shape["ctrl"] + shape["sel"]))
    private = []
    for n in shape["private"]:
        x, y = _rows(rng, n, beta, shape["prevalence"])
        private.append((x, y, rng.permutation(np.arange(n) % 3)))
    return arrays, tuple(private)


def sigmas_for(config):
    from fedsift.accounting import prv_tables
    out = prv_tables.sigmas_for_config(config)
    if isinstance(out, dict):
        out = out["sigmas"]
    elif isinstance(out, tuple) and not np.isscalar(out[0]):
        out = out[0]
    return [float(s) for s in out]


def search_configs(dataset, arm, count):
    """The search views of the first `count` roster candidates."""
    out = []
    for row in SE.candidate_configs(dataset, arm, stage="formal")[:count]:
        formal = copy.deepcopy(row["config"])
        C.validate(formal, resolved=True)
        view = SE.search_view(formal)
        C.validate(view, resolved=True)
        out.append(view)
    return out


def search_jobs(dataset, arm, count, run_tag="test-inner-search", block=0):
    return [(dict(run_tag=run_tag, dataset=dataset, arm=arm, stage="search", scenario="B0", fold=0, rep=0,
                  block=block, candidate=c, inner=i, epsilon=8.0 if config["record_clipping"]["private"] else None), config)
            for c, config in enumerate(search_configs(dataset, arm, count)) for i in INNER_FOLDS]


def inner_fit(task, config, seeds):
    """One inner fit on the FedSift kernel: (arrays, metadata) as runner.execute_task expects."""
    arrays, private = synthetic(task["dataset"])
    inner = task["inner"]
    train = [(x[f != inner], y[f != inner]) for x, y, f in private]
    x_val = np.concatenate([x[f == inner] for x, _, f in private])
    y_val = np.concatenate([y[f == inner] for _, y, f in private])
    w0, _ = R.initial_parameters(config, arrays, seed=seeds["init"] % (2 ** 32),
                                  split=(task["dataset"], task["rep"], task["fold"]))
    clients = [LR.LRClient(k, x, y, len(y)) for k, (x, y) in enumerate(train)]
    noise = LR.LRNoise(config["record_clipping"]["noise_source"], dimension=config["model"]["d"], rounds=config["rounds"],
                       clients=len(clients), scope={"study": task["run_tag"], "dataset": task["dataset"],
                                                    "repeat": task["rep"], "fold": task["fold"], "inner": inner,
                                                    "seed": task["block"]})
    source = K.LRClientsSource(clients, LR.lr_settings(config), noise)
    trace = K.run_rounds(config, w0, sigmas_for(config), source, **CM.fit_hooks(config, arrays))
    probabilities = EV.lr_probabilities(x_val, trace.delivered)
    m = EV.binary_metrics(y_val, probabilities)
    metadata = dict(score=m["log_loss"], ap=m["average_precision"], auroc=m["auroc"], brier=m["brier"],
                    communication=None, receipts=RU.plain_value(trace.receipts), summary=trace.summary())
    out = trace.arrays()
    out.update(validation_row_ids=validation_rows(task["dataset"], inner), validation_labels=y_val,
               validation_probabilities=probabilities)   # runner.VALIDATION_ARRAYS
    return out, metadata


@lru_cache(maxsize=None)
def _row_ids(dataset):
    _, private = synthetic(dataset)
    out, start = [], 0
    for x, _, f in private:
        out.append((np.arange(start, start + len(f)), f))
        start += len(f)
    return out


def validation_rows(dataset, inner):
    """Synthetic record ids of the inner-validation rows of one inner fold, in the order inner_fit scores them."""
    return np.concatenate([ids[f == inner] for ids, f in _row_ids(dataset)]).astype(np.int64)


def failing_inner_fit(task, config, seeds):
    if task["candidate"] == 1 and task["inner"] == 2:
        raise FloatingPointError("probe failure")
    return inner_fit(task, config, seeds)


def nonfinite_inner_fit(task, config, seeds):
    """A fit that reports a non-finite inner score counts as a failed fit."""
    arrays, metadata = inner_fit(task, config, seeds)
    if task["candidate"] == 2 and task["inner"] == 0:
        metadata = dict(metadata, score=float("nan"))
    return arrays, metadata


combine = SE.pooled_oof_metrics   # pools the out-of-fold predictions of the inner folds
