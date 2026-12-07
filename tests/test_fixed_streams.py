"""test_fixed_streams: the fixed labels of the random streams reproduce the published draws.

Pass conditions:
  * the six known-answer seeds: the 64-bit seed of each seed string (initialization, search on Clinical and on Pima,
    record-group bootstrap on Pima and on BRFSS 2025, attack bootstrap on Clinical) equals its published value;
  * one keyed neural-network noise block (Clinical, fold 2, block 3, candidate 1, client 2, FedSift) has the published
    key, first four values and SHA-256 of its 4417 float64 values;
  * one logistic-regression noise draw (Pima, repetition 1, fold 4, block 5, client 3, round 7) has the published key
    and values;
  * every released arm's base configuration equals the published one field by field, and the SHA-256 of the canonical
    JSON of each formal and search candidate equals the published one, in candidate order
    (tests/data/released_configurations.json.gz).
"""

import gzip
import hashlib
import json
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]

import numpy as np

from fedsift import clients_lr as L, config as C, constants as K, fits as F, noise as N, runner as RU
from fedsift import search as SE, seeds as SS

ROOT = K.SEED_ROOT
DATA = PKG / "tests" / "data" / "released_configurations.json.gz"

KNOWN_SEEDS = (
    (K.INIT_SEED_FORMAT.format(root=ROOT, dataset="clinical", fold=0, block=0), 15552262752320495218),
    (K.SEARCH_SEED_FORMAT.format(root=ROOT, dataset="clinical", fold=0), 9674775803992622142),
    (K.SEARCH_SEED_FORMAT_REPEATED.format(root=ROOT, dataset="pima", rep=0, fold=0, block=0), 5074290172754514840),
    (K.BOOTSTRAP_SEED_FORMAT.format(root=ROOT, dataset="pima", purpose=K.BOOTSTRAP_PURPOSE_RECORD_GROUP),
     16180665988329633791),
    (K.BOOTSTRAP_SEED_FORMAT.format(root=ROOT, dataset=K.EXTERNAL_DATASET, purpose=K.BOOTSTRAP_PURPOSE_RECORD_GROUP),
     14496723616020070615),
    (K.BOOTSTRAP_SEED_FORMAT.format(root=ROOT, dataset="clinical", purpose=K.BOOTSTRAP_PURPOSE_ATTACK),
     7998916917949021511),
)

MLP_TASK = {"arm": "fedsift", "block": 3, "candidate": 1, "dataset": "clinical", "epsilon": 8.0, "fold": 2,
            "run_tag": ROOT + "-clinical-b0-eps8", "scenario": "B0", "seed_tag": ROOT, "stage": "formal"}
MLP_KEY = [{"run_tag": ROOT, "dataset": "clinical", "stage": "formal", "scenario": "B0", "fold": 2, "block": 3,
            "candidate": 1, "epsilon": 8.0}, K.NOISE_OWNER["fedsift"], 2]
MLP_HEAD = [0.2830843248074083, -0.547864943626347, -0.16307504540659545, 1.185597629090722]
MLP_SHA256 = "4ee8fa022ee7cc5047f5474992981191f321d23e74674c84000587b78d15843d"

LR_TASK = {"arm": "fedsift", "block": 5, "candidate": 0, "dataset": "pima", "epsilon": 8.0, "fold": 4, "rep": 1,
           "run_tag": ROOT + "-pima-b0-eps8", "scenario": "B0", "seed_tag": ROOT, "stage": "formal"}
LR_KEY = [ROOT, "pima", 1, 4, -1, 5, 3, 7, K.LR_NOISE_TAG]
LR_VALUES = [-1.7082841663107435, -0.9142816955673009, -0.3505313963952328, -0.28639126811278287,
             -1.8083164354076315, 1.3180171385141597, -0.389514708410458, -1.5262010165199562, 0.5374828487718277]


def _diff(published, released, path="", out=None):
    out = [] if out is None else out
    if isinstance(published, dict) and isinstance(released, dict):
        for k in sorted(set(published) | set(released)):
            if k not in published or k not in released:
                out.append(f"{path}/{k}: only in the {'release' if k not in published else 'published configuration'}")
            else:
                _diff(published[k], released[k], f"{path}/{k}", out)
    elif type(published) is not type(released) or published != released:
        out.append(f"{path}: published {published!r}, released {released!r}")
    return out


class FixedStreams(unittest.TestCase):
    def test_known_answer_seeds(self):
        for text, seed in KNOWN_SEEDS:
            self.assertEqual(RU.seed_from_string(text), seed, text)
        self.assertEqual(SS.bootstrap_seed(K.EVALUATION_SEED_ROOT, "pima", "record_group"), 16180665988329633791)
        self.assertEqual(SS.bootstrap_seed(K.EVALUATION_SEED_ROOT, "brfss2025", "record_group"), 14496723616020070615)
        self.assertEqual(SS.bootstrap_seed(K.EVALUATION_SEED_ROOT, "clinical", "attack"), 7998916917949021511)
        seeds = RU.task_seeds({**MLP_TASK, "fold": 0, "block": 0, "candidate": 0})
        self.assertEqual((seeds["init"], seeds["search"]), (15552262752320495218, 9674775803992622142))
        seeds = RU.task_seeds({**LR_TASK, "rep": 0, "fold": 0, "block": 0})
        self.assertEqual(seeds["search"], 5074290172754514840)

    def test_mlp_noise_block(self):
        config = SE.arm_base_config("clinical", "fedsift")
        self.assertEqual(N.noise_key(MLP_TASK, config, 2), MLP_KEY)
        draw = N.client_noises(MLP_TASK, config)[2].normal(config["model"]["d"])
        self.assertEqual(config["model"]["d"], 4417)
        self.assertEqual([float(v) for v in draw[:4]], MLP_HEAD)
        self.assertEqual(hashlib.sha256(np.asarray(draw, "<f8").tobytes()).hexdigest(), MLP_SHA256)

    def test_lr_noise_draw(self):
        key = L.noise_key("scoped", F.lr_noise_scope(LR_TASK), 3, 7)
        self.assertEqual(key, LR_KEY)
        self.assertEqual([float(v) for v in L.standard_normal(key, 9)], LR_VALUES)

    def test_released_configurations(self):
        with gzip.open(DATA, "rt", encoding="utf-8") as f:
            published = json.load(f)["arms"]
        expected = {f"{d}|{a}" for a in C.ARMS for d in C.arm_datasets(a)}
        self.assertEqual(set(published), expected)
        for key, entry in sorted(published.items()):
            dataset, arm = key.split("|")
            epsilon = None if arm == "fedavg" else 8.0
            with self.subTest(arm=key):
                base = SE.arm_base_config(dataset, arm, epsilon=epsilon)
                self.assertEqual(_diff(entry["base"], base), [])
                for stage in ("formal", "search"):
                    rows = SE.candidate_configs(dataset, arm, epsilon=epsilon, stage=stage)
                    hashes = [hashlib.sha256(C.canonical_json(r["config"]).encode("utf-8")).hexdigest() for r in rows]
                    self.assertEqual(hashes, entry[stage], f"{key} {stage}")

