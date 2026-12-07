"""test_comparators: the comparators, their candidate lists and the Uniform Sift step rule.

Every input is synthetic (seeded arrays of the real shapes). The references are UniformSift's own functions from the
uniformsift package (client screening message and model calls) and UniformSift's optimizer cards and Pima training
outputs recorded in tests/data/uniformsift_reference_outputs.json.gz. The rosters are checked in test_rosters.py.

Pass conditions:
  card       Clinical/Survey: four rows per arm, identical across arms except output-weight scaling and the
             curvature zeta (FedSift only) and the public start (fixed comparators keep their own); the DP-FedAdam
             rows equal UniformSift's four optimizer cards (learning rate and clip C; on Clinical also the
             initialization).
  configs    Every arm x dataset x candidate validates in the formal view and in the search view (constant sigma,
             full steps, search rounds), and with resolved=True once the server learning rate is set. The search
             sigma is the same for every arm of a dataset.
  select     select_candidate selects by the paper's order (log loss, then AP, AUROC, Brier, communication, index)
             and never selects a failed fit.
  step rule  (MLP) exact_uniformsift_screen_sum equals the decoded fixed-point screening message of
             uniformsift.clients.FederatedClient (all V_ctrl records in role 2, zero noise) bit for bit; a Uniform
             Sift fit through comparators.fit equals a loop of UniformSift's own calls (fedadam_direction,
             contrast_radii, screening_message, select_private_step with sigma 0) in every alpha and in the final
             parameters bitwise, on Clinical (tight radii) and Survey; at least one alpha < 1 occurs.
  step rule  (LR) a Uniform Sift fit on Pima- and Debrecen-shaped data through comparators.fit (the candidate's
             kappa, z, h, Omega from UniformSift's own space, uniformsift_pima noise) equals UniformSift's recorded
             Pima training with the same candidate in every alpha and the final parameters bitwise; at least one
             alpha < 1 occurs.
  fairness   Every arm fits its preprocessing on V_ctrl, selects its threshold on V_sel with observed scores, runs
             the consent intake, and runs public initialization unless it is a fixed comparator; no comparator has
             output-weight scaling, the short-memory direction, the curvature transformation (except the full step
             with curvature) or output selection on.
"""

import copy
import gzip
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from uniformsift import models
from uniformsift.clients import FederatedClient
from uniformsift.preprocessing import transform_features
from uniformsift.privacy import FIXED_POINT_SCALE, fixed_point_sensitivity
from uniformsift.selection import STEP_GRID, contrast_radii, select_private_step

from fedsift import clients_lr as LR
from fedsift import comparators as CM
from fedsift import config as C
from fedsift import kernel as K
from fedsift import search as SE
from fedsift.public_reference import ReferenceArrays
import server_configs as SC

MODEL = "mlp16_tanh"
SHAPES = {"clinical": dict(raw=274, numeric=9, categories=37), "survey": dict(raw=21, numeric=7, categories=0)}
ARMS = ("fedsift",) + tuple(a for a in C.COMPARATOR_ARMS if a != "uniformsift_descriptive")


def write_arrays(path, arrays):
    """Write a client array file as np.savez_compressed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def uniformsift_outputs():
    """UniformSift's own optimizer cards and Pima training outputs, recorded once from its reference implementation."""
    data = Path(__file__).resolve().parent / "data" / "uniformsift_reference_outputs.json.gz"
    return json.loads(gzip.decompress(data.read_bytes()))


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class ZeroNoise:
    def normal(self, dimensions):
        return np.zeros(dimensions)


class SeededNoise:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def normal(self, dimensions):
        return self.rng.standard_normal(dimensions)


class IdentitySeal:
    def __init__(self, client_id):
        self.client_id = client_id

    def seal(self, integer_value, query, purpose):
        return np.asarray(integer_value, dtype=np.int64).copy()


def raw_mlp(dataset, n, seed):
    shape = SHAPES[dataset]
    rng = np.random.default_rng(seed)
    x = np.zeros((n, shape["raw"]), dtype=np.float32)
    k = shape["numeric"]
    if dataset == "clinical":
        values = rng.uniform(0, 1, (n, k))
        missing = rng.uniform(size=(n, k)) < 0.03
        x[:, :k] = np.where(missing, 0, values)
        x[:, k:2 * k] = missing
        for _ in range(shape["categories"]):
            np.add.at(x, (np.arange(n), 2 * k + rng.integers(0, 256, n)), rng.choice([-1.0, 1.0], n))
    else:
        x[:, :k] = rng.integers(0, 13, (n, k)) / 12
        x[:, k:] = rng.uniform(size=(n, shape["raw"] - k)) < 0.3
    y = (rng.uniform(size=n) < (0.12 + 0.3 * x[:, 0])).astype(np.int8)
    return x, y


def preparation(dataset, seed):
    rng = np.random.default_rng([seed, 5])
    k = SHAPES[dataset]["numeric"]
    return {"numeric_count": k, "mean": rng.uniform(0.2, 0.6, k).tolist(), "sd": rng.uniform(0.1, 0.3, k).tolist(),
            "prior": 0.15}


class CardAndConfigs(unittest.TestCase):
    def test_card_lists(self):
        cards = uniformsift_outputs()["optimizer_cards"]
        for ds in ("clinical", "survey"):
            lists = {arm: [SE.card_overrides(ds, arm, r) for r in SE.card_candidates(ds, arm)] for arm in ARMS
                     if ds in C.arm_datasets(arm)}
            for arm, rows in lists.items():
                self.assertEqual(len(rows), 4)
                for a, b in zip(rows, lists["full-step-control"]):
                    native = arm in C.NATIVE_ARMS   # a fixed comparator keeps its own start and no public fit
                    strip = lambda o: {k: v for k, v in o.items() if k not in ("output_weight_scaling.on", "curvature_transformation.zeta")  # noqa: E731
                                       and not (native and k.startswith("public_initialization."))}
                    self.assertEqual(strip(a), strip(b))
                    self.assertEqual("curvature_transformation.zeta" in a, SE.is_fedsift_arm(arm))
                    if not SE.is_fedsift_arm(arm):
                        self.assertFalse(a["output_weight_scaling.on"])
            got = sorted([o["record_clipping.local_learning_rate"], o["record_clipping.clip_norm"]] for o in lists["dp-fedadam"])
            self.assertEqual(got, cards[ds]["learning_rate_clip"], ds)
            if ds == "clinical":
                self.assertEqual(sorted([o["public_initialization.off_init"][4:], o["record_clipping.local_learning_rate"]] for o in lists["dp-fedadam"]),
                                 cards[ds]["initialization_learning_rate"])
            else:
                self.assertEqual([o["output_weight_scaling.on"] for o in lists["fedsift"]], [True, False, True, False])

    def test_every_candidate_config_validates(self):
        counted = 0
        for ds in C.DATASETS:
            sigmas = set()
            for arm in (a for a in ARMS if ds in C.arm_datasets(a)):
                for stage in ("formal", "search"):
                    for row in SE.candidate_configs(ds, arm, stage=stage):
                        c = copy.deepcopy(row["config"])
                        if stage == "search":
                            self.assertEqual(c["rounds"], C.DATASETS[ds]["search_rounds"])
                            self.assertFalse(c["noise_schedule"]["on"] or c["loss_difference_screening"]["on"])
                            if C.DATASETS[ds]["accountant"] == "zcdp" and c["record_clipping"]["private"]:
                                from fedsift.accounting import zcdp
                                sigmas.add(zcdp.search_plan(c)["sigmas"][0])
                        else:
                            if c["server_moments"]["server_learning_rate"] is None:
                                c["server_moments"]["server_learning_rate"] = 0.2
                            C.validate(c, resolved=True)
                        counted += 1
            if C.DATASETS[ds]["accountant"] == "zcdp":
                self.assertEqual(len(sigmas), 1, ds)
        rows = {"clinical": 4, "survey": 4, "pima": 48, "debrecen": 48}
        self.assertEqual(counted, sum(2 * rows[d] for a in ARMS for d in C.arm_datasets(a)))

    def test_fairness(self):
        for ds in C.DATASETS:
            for arm in (a for a in ARMS if ds in C.arm_datasets(a)):
                c = SE.arm_base_config(ds, arm)
                self.assertEqual(c["preprocessing"]["fit_on"], "V_ctrl")
                self.assertEqual((c["threshold_selection"]["records"], c["threshold_selection"]["candidate_set"]), ("V_sel", "observed_scores"))
                self.assertTrue(c["consent"]["on"])
                self.assertEqual(c["public_initialization"]["on"], arm not in C.NATIVE_ARMS)
                if arm in C.COMPARATOR_ARMS:
                    for m in ("output_weight_scaling", "short_memory_direction", "curvature_transformation", "output_selection"):
                        if arm == "full-step-curvature" and m == "curvature_transformation":
                            continue
                        self.assertFalse(c[m]["on"], f"{ds} {arm} {m}")


class Driver(unittest.TestCase):
    def test_select_candidate(self):
        rows = [dict(index=i, score=0.3, ap=0.5, auroc=0.7, brier=0.2, communication=10) for i in range(3)]
        rows[2]["communication"] = 9
        self.assertEqual(SE.select_candidate(rows), 2)
        rows[1]["brier"] = 0.1
        self.assertEqual(SE.select_candidate(rows), 1)
        rows[0]["auroc"] = 0.8
        self.assertEqual(SE.select_candidate(rows), 0)
        with self.assertRaises(SE.SearchError):
            SE.select_candidate([dict(index=0, score=None)])


class UniformSiftStepRuleMLP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fedsift_uniformsift_")

    def tearDown(self):
        self.tmp.cleanup()

    def uniformsift_client(self, dataset, raw, y, prep):
        n = len(y)
        arrays = {"x": raw, "y": y, "roles": np.full(n, 2, dtype=np.int8), "inner": np.zeros(n, dtype=np.int8),
                  "row_ids": np.arange(n, dtype=np.int64), "present": np.ones(n, dtype=bool)}
        path = Path(self.tmp.name) / f"{dataset}_ctrl.npz"
        write_arrays(path, arrays)
        client = FederatedClient(path, 0, "s", prep, noise=ZeroNoise())
        client.mask_key = IdentitySeal(0)
        return client

    def test_exact_screen_and_fit(self):
        below = 0
        for ds in ("clinical", "survey"):
            with self.subTest(dataset=ds):
                prep = preparation(ds, 11)
                raw, y = raw_mlp(ds, 600, 2026111006)
                x = transform_features(raw, prep["numeric_count"], np.array(prep["mean"]), np.array(prep["sd"]))
                features = x.shape[1]
                self.assertEqual(features, C.DATASETS[ds]["inputs"])
                client = self.uniformsift_client(ds, raw, y, prep)
                d = C.model_dimension("mlp", features, 16)
                rng = np.random.default_rng([3, len(ds)])
                deltas = (rng.normal(0, 0.03, (50, d)) + 0.01).astype(np.float32)
                initial = models.initialize_parameters(features, MODEL, 0.15, 77, "paired_nonzero")
                tight = ds == "clinical"
                # reference: UniformSift's own fit_model steps with sigma 0 and V_ctrl in role 2
                backend = {"server_learning_rate": 0.05, "beta1": 0.9, "beta2": 0.99, "tau": 0.001}
                p, first, second = initial.copy(), np.zeros(d), np.full(d, 0.001 ** 2)
                sens = fixed_point_sensitivity(math.sqrt(8), 8)
                alphas = []
                for t in range(50):
                    first, second, direction = models.fedadam_direction(p, first, second, deltas[t].astype(np.float64), backend)
                    radii = contrast_radii(p, direction, MODEL, features, tight=tight)
                    if np.min(radii) <= 1e-14:
                        alpha = 1.0
                    else:
                        # sigma 1 with a zero-noise object: UniformSift's receipt divides by sigma, the draw is 0
                        message = client.screening_message(p, direction, MODEL, radii, 1.0, f"q{t}")
                        protected = message.astype(np.float64) / FIXED_POINT_SCALE
                        mine = CM.exact_uniformsift_screen_sum(p, direction, x, y, radii, features)
                        self.assertEqual(sha(protected), sha(mine), f"round {t + 1}")
                        winner, _ = select_private_step(protected, len(y), radii, 0.0, sens, "paired_se")
                        alpha = float(STEP_GRID[winner])
                    alphas.append(alpha)
                    p = p + alpha * direction
                config = C.arm_config(ds, "uniform-sift", {
                    "server_moments.server_learning_rate": 0.05, "server_moments.server_learning_rate_source": "declared",
                    "server_moments.server_learning_rate_grid": None, "record_clipping.noise_source": "injected"})
                arrays = ReferenceArrays("mlp", x, y.astype(np.int64), x[:5], y[:5].astype(np.int64),
                                         np.arange(len(y)), np.arange(5))
                trace = CM.fit(config, arrays, initial, [1.0] * 50, SC.StoredDeltas(deltas))
                self.assertEqual(trace.alphas, alphas)
                self.assertEqual(sha(trace.state.raw), sha(p))
                below += sum(a < 1 for a in alphas)
        self.assertGreater(below, 0)


LR_SHAPES = {"pima": dict(features=8, clients=(110, 102, 98, 94, 88), ctrl=61, sel=61),
             "debrecen": dict(features=19, clients=(166, 157, 147, 138, 129), ctrl=92, sel=92)}
POSITIVE_SHARES = (0.10, 0.15, 0.20, 0.25, 0.30)


def lr_role(rng, n, d, share, start):
    x = rng.normal(0, 1, (n, d))
    y = (rng.uniform(size=n) < share).astype(int)
    y[0], y[1] = 0, 1
    x[y == 1] += 0.6
    return {"features": x.tolist(), "labels": y.tolist(), "row_ids": list(range(start, start + n)),
            "group_ids": [f"g{i}" for i in range(start, start + n)]}


class UniformSiftStepRuleLR(unittest.TestCase):
    def test_against_uniformsift_pima_train(self):
        recorded = uniformsift_outputs()["lr_step_rule_fits"]
        below = 0
        for ds, shape in LR_SHAPES.items():
            rng = np.random.default_rng([2026111007, len(ds)])
            d = shape["features"]
            roles, start = {}, 0
            for k, n in enumerate(shape["clients"]):
                roles[f"client_{k}"] = dict(lr_role(rng, n, d, POSITIVE_SHARES[k], start), reference_count=n)
                start += n
            for name in ("v_ctrl", "v_sel"):
                roles[name] = lr_role(rng, shape[name[2:]], d, 0.35, start)
                start += len(roles[name]["labels"])
            initial = [0.0] * d + [-0.6]
            entries = SE.roster(ds, "uniform-sift")
            for index in (10, 23, 40):
                with self.subTest(dataset=ds, candidate=index):
                    entry = entries[index]
                    sigmas = [3.1] * 50
                    seed = 31337
                    uniformsift_alphas = recorded[f"{ds}/{index}"]["alphas"]

                    config = SE.arm_base_config(ds, "uniform-sift", validate_result=False)
                    for path, value in SE.roster_overrides(ds, "uniform-sift", entry).items():
                        C.set_value(config, path, value)
                    C.set_value(config, "record_clipping.noise_source", "uniformsift_pima")
                    C.validate(config)
                    clients = [LR.LRClient(k, LR.features_with_bias(roles[f"client_{k}"]["features"]),
                                           roles[f"client_{k}"]["labels"], roles[f"client_{k}"]["reference_count"])
                               for k in range(5)]
                    noise = LR.LRNoise("uniformsift_pima", dimension=d + 1, rounds=50, clients=5,
                                       scope={"dataset": ds, "fold": 2, "inner": 1, "seed": seed})
                    x_ctrl = LR.features_with_bias(roles["v_ctrl"]["features"])
                    x_sel = LR.features_with_bias(roles["v_sel"]["features"])
                    arrays = ReferenceArrays("lr", x_ctrl, np.asarray(roles["v_ctrl"]["labels"]), x_sel,
                                             np.asarray(roles["v_sel"]["labels"]), np.asarray(roles["v_ctrl"]["row_ids"]),
                                             np.asarray(roles["v_sel"]["row_ids"]))
                    source = K.LRClientsSource(clients, LR.lr_settings(config), noise)
                    trace = CM.fit(config, arrays, np.asarray(initial), sigmas, source)
                    self.assertEqual(trace.alphas, uniformsift_alphas)
                    self.assertEqual(sha(trace.state.raw), recorded[f"{ds}/{index}"]["parameters_sha256"])
                    below += sum(a < 1 for a in uniformsift_alphas)
        self.assertGreater(below, 0)

