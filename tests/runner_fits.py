"""Fit functions for test_runner: synthetic, read no data, importable by worker processes."""

def ok_fit(task, config, seeds):
    import numpy as np
    rng = np.random.default_rng(seeds["init"])
    return {"final": rng.normal(size=config["model"]["d"])}, {"probe": "ok", "block": task["block"]}


def failing_fit(task, config, seeds):
    raise FloatingPointError("Non-finite model/moment (probe)")
