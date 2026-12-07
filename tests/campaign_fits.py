"""Stub calibration and fit functions for test_experiment_plan. They read no record and are importable by worker
processes.

probe_calibration returns a calibration result that picks the last server learning rate of the candidate grid.
probe_fit returns a delivered parameter vector drawn from the task's initialization seed, the score fields that
candidate selection reads (log loss, AP, AUROC, Brier, communication), per-round receipts and, for inner fits, the
inner-validation predictions that the search combines across folds.
"""

MAGIC = 0.123456789012345            # an outcome-like metadata field of every fit
MAGIC_LOSS = 0.987654321012345       # the test log loss of a formal fit


def probe_calibration(task, config, seeds):
    moments_cfg = config["server_moments"]
    rate = moments_cfg["server_learning_rate_grid"][-1] if moments_cfg["server_learning_rate_source"] == "calibration" else moments_cfg["server_learning_rate"]
    return dict(server_learning_rate=float(rate), run_count=3,
                eta_scores={"0.1": MAGIC}, runs=[dict(run=0, score=MAGIC)])


def probe_fit(task, config, seeds):
    import hashlib
    import numpy as np
    rng = np.random.default_rng([seeds["init"] % 2 ** 63, task["candidate"], task.get("inner", 9)])
    delivered = rng.normal(size=config["model"]["d"])
    score = 0.25 + 0.01 * ((task["candidate"] * 7) % 5)
    meta = dict(score=score, ap=0.5, auroc=0.6, brier=0.2, communication=0, receipts=[{"round": 1}],
                rounds_completed=int(config["rounds"]), test_log_loss=MAGIC if task["stage"] == "search" else MAGIC_LOSS,
                delivered_sha256=hashlib.sha256(delivered.tobytes()).hexdigest())
    arrays = {"delivered": delivered}
    if "inner" in task:
        n = 40
        labels = (np.arange(n) % 3 == 0).astype(np.int64)
        strength = 0.2 + 0.05 * ((task["candidate"] * 7) % 11)
        arrays.update(validation_row_ids=np.arange(n, dtype=np.int64) + 1000 * task["inner"],
                      validation_labels=labels,
                      validation_probabilities=1.0 / (1.0 + np.exp(-(rng.normal(size=n) + strength * (2 * labels - 1)))))
    return arrays, meta
