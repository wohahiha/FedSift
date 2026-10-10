"""A deterministic synthetic example executed by the study training kernel."""
import json
import numpy as np
from .experiments.mechanism_study.kernel import train, validate_data
from .paths import RESOURCE_ROOT

def run(rounds=3, seed=17):
    protocol = json.loads((RESOURCE_ROOT / "configs/training.json").read_text())
    protocol.update(rounds=rounds, noise_mode="scoped_v1")
    config = dict(local_optimizer=dict(name="sgd", learning_rate=.03),
                  backend=dict(name="fedadam_paper_aligned", beta1=.9, beta2=.99, server_learning_rate=.05, tau=.01),
                  research=dict(clip_norm=.5, clip_only=True, l2=.001, gamma=0.))
    rng = np.random.default_rng(seed)
    roles = {}
    for name in [*[f"client_{i}" for i in range(5)], "v_ctrl", "v_sel", "inner_validation"]:
        features = rng.normal(size=(12, 3))
        labels = np.arange(12) % 2
        features[:, 0] += labels * 2 - 1
        ids = [f"{name}_{i}" for i in range(12)]
        roles[name] = dict(features=features.tolist(), labels=labels.tolist(), row_ids=ids, group_ids=ids)
        if name.startswith("client_"):
            roles[name]["reference_count"] = 12
    data = dict(dataset="synthetic", study="example", outer_repeat=0, outer_fold=0, inner_fold=0,
                evaluation_role="inner_validation", roles=roles, initial_parameters=[0., 0., 0., 0.], preprocessing={})
    account = dict(private=False, sigmas=[0.] * rounds, schedule=None, full_epsilon=None, target_epsilon=None)
    validate_data(data)
    result = train(data, config, seed, protocol, account, trace=True)
    result.pop("elapsed_seconds", None)
    return {"example": "synthetic_training", "rounds": rounds, "seed": seed, "result": result}
