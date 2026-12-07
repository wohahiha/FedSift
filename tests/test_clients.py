"""test_clients: the neural-network (MLP) and logistic-regression (LR) clients.

Every input is synthetic: arrays of the real shapes, seeded generators and seeded noise; no record is read. The
reference is UniformSift: its client class FederatedClient from the uniformsift package and its recorded Pima training
outputs (tests/data/uniformsift_reference_outputs.json.gz).

Pass conditions:
  messages   On Clinical (11,200 records x 274 raw columns per client) and Survey (40,600 x 21), the FedSift MLP
             client, built from an array file and from arrays, and uniformsift.clients.FederatedClient give
             byte-identical fixed-point training and screening messages per client, byte-identical secure-sum
             aggregates and released float32 deltas, and equal receipts and query counts, when each receives the same
             seeded noise object through ``noise``.
  scaling    The output-weight-scaled training round releases a float32 delta of the model's length, and its noise
             SD per coordinate equals the closed form for the hidden and output blocks.
  bound      Prepared inputs have norm <= 5 + 1e-12 under extreme preparations; the output-weight-scaled message
             refuses a crafted input with norm above 5 and a non-finite input.
  limits     Default caps are UniformSift's (50 training, 50 screening, 1 otherwise); a custom cap is enforced
             exactly.
  LR         Against UniformSift's Pima training (private and non-private) in the uniformsift_pima noise source,
             every round's aggregate delta equals the recorded hash, and the noise draws equal the recorded noise
             hashes; the UniformSift noise key equals the unscoped key and differs from the scoped key.
  LR caps    An uncapped LR client answers 60 rounds; with zcdp.query_limits(3) the first 3 aggregate deltas equal the
             uncapped ones byte for byte and round 4 raises QueryLimitError with the count left at 3; malformed caps
             are refused; a 50-round DP-FedAdam fit through kernel.run_rounds with cap 50 equals the uncapped fit byte
             for byte, and cap 49 raises QueryLimitError.
"""

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from uniformsift import models
from uniformsift.clients import FederatedClient
from uniformsift.privacy import FIXED_POINT_SCALE
from uniformsift.secure_aggregation import SecureSumServer, bind_client_keys
from uniformsift.selection import contrast_radii

from fedsift import clients_lr as LR
from fedsift import clients_mlp as MLP
from fedsift import config as C

MODEL = "mlp16_tanh"
SHAPES = {"clinical": dict(raw=274, numeric=9, per_client=11200, categories=37),
          "survey": dict(raw=21, numeric=7, per_client=40600, categories=0)}


def write_arrays(path, arrays):
    """Write a client array file as np.savez_compressed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def uniformsift_outputs():
    """UniformSift's own Pima training outputs, recorded once from its reference implementation."""
    data = Path(__file__).resolve().parent / "data" / "uniformsift_reference_outputs.json.gz"
    return json.loads(gzip.decompress(data.read_bytes()))


def sha(array):
    return __import__("hashlib").sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class SeededNoise:
    """A seeded noise object with UniformSift's interface normal(dimensions)."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def normal(self, dimensions):
        return self.rng.standard_normal(dimensions)


class IdentitySeal:
    """Stand-in mask key that returns the unmasked fixed-point integers."""

    def __init__(self, client_id):
        self.client_id = client_id

    def seal(self, integer_value, query, purpose):
        return np.asarray(integer_value, dtype=np.int64).copy()


def synthetic_client_arrays(dataset, client, seed):
    shape = SHAPES[dataset]
    rng = np.random.default_rng([seed, client])
    n = shape["per_client"]
    x = np.zeros((n, shape["raw"]), dtype=np.float32)
    numeric = shape["numeric"]
    if dataset == "clinical":
        values = rng.uniform(0, 1, (n, numeric))
        missing = rng.uniform(size=(n, numeric)) < 0.03
        x[:, :numeric] = np.where(missing, 0, values)
        x[:, numeric:2 * numeric] = missing
        for _ in range(shape["categories"]):
            buckets = rng.integers(0, 256, n)
            signs = rng.choice([-1.0, 1.0], n)
            np.add.at(x, (np.arange(n), 2 * numeric + buckets), signs)
    else:
        levels = rng.integers(0, 13, (n, numeric)) / 12
        x[:, :numeric] = levels
        x[:, numeric:] = rng.uniform(size=(n, shape["raw"] - numeric)) < 0.3
    prevalence = 0.11 if dataset == "clinical" else 0.14
    y = (rng.uniform(size=n) < prevalence + 0.02 * client).astype(np.int8)
    roles = rng.choice(np.arange(5, dtype=np.int8), n, p=[0.1, 0.6, 0.1, 0.1, 0.1])
    inner = rng.integers(0, 3, n).astype(np.int8)
    present = rng.uniform(size=n) > 0.002
    row_ids = np.arange(n, dtype=np.int64) + client * n
    return {"x": x, "y": y, "roles": roles, "inner": inner, "row_ids": row_ids, "present": present}


def synthetic_preparation(dataset, seed, extreme=False):
    rng = np.random.default_rng([seed, 99])
    numeric = SHAPES[dataset]["numeric"]
    if extreme:
        mean = rng.uniform(-50, 50, numeric)
        sd = rng.uniform(1e-6, 1e-3, numeric)
    else:
        mean = rng.uniform(0.2, 0.6, numeric)
        sd = rng.uniform(0.1, 0.3, numeric)
    return {"numeric_count": numeric, "mean": mean.tolist(), "sd": sd.tolist()}


def mlp_parameters(feature_count, seed, style):
    p = models.initialize_parameters(feature_count, MODEL, 0.12, seed, "paired_nonzero" if style != "zero_output" else "zero_output")
    if style == "trained":
        p = p + np.random.default_rng(seed + 1).normal(0, 0.05, len(p))
    return p


class MLPClients(unittest.TestCase):
    """Client messages, output-weight scaling, the input bound and query limits on the real Clinical and Survey
    shapes."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="fedsift_clients_")
        cls.archives, cls.arrays = {}, {}
        for dataset in SHAPES:
            for k in range(5):
                arrays = synthetic_client_arrays(dataset, k, 2026111003)
                path = Path(cls.tmp.name) / dataset / f"client_{k}.npz"
                write_arrays(path, arrays)
                cls.archives[dataset, k] = path
                cls.arrays[dataset, k] = arrays

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def client_sets(self, dataset, preparation, seeds, limits=None):
        sets = {}
        sets["uniformsift"] = [FederatedClient(self.archives[dataset, k], k, "s", preparation, noise=SeededNoise(seeds[k]))
                               for k in range(5)]
        sets["release_path"] = [MLP.MLPClient(self.archives[dataset, k], k, "s", preparation, noise=SeededNoise(seeds[k]),
                                             query_limits=limits) for k in range(5)]
        sets["release_arrays"] = []
        for k in range(5):
            a = self.arrays[dataset, k]
            sets["release_arrays"].append(MLP.MLPClient.from_arrays(
                k, "s", a["x"], a["y"], a["roles"], inner=a["inner"], present=a["present"], preparation=preparation,
                noise=SeededNoise(seeds[k]), query_limits=limits))
        return sets

    def test_client_messages_equal_uniformsift(self):
        for dataset in SHAPES:
            feature_count = SHAPES[dataset]["raw"] + 1
            preparation = synthetic_preparation(dataset, 7)
            seeds = [1000 + k for k in range(5)]
            parameters = mlp_parameters(feature_count, 11, "trained")
            direction = np.random.default_rng(12).normal(0, 0.01, len(parameters))
            radii = contrast_radii(parameters, direction, MODEL, feature_count, tight=dataset == "clinical")
            with self.subTest(dataset=dataset, check="per-client integers"):
                sets = self.client_sets(dataset, preparation, seeds)
                integers = {}
                for name, clients in sets.items():
                    for client in clients:
                        client.mask_key = IdentitySeal(client.mask_key.client_id)
                    rows = []
                    for q in range(3):
                        rows += [c.training_message(parameters, MODEL, 1.5, 2.3, f"t{q}") for c in clients]
                    rows += [c.screening_message(parameters, direction, MODEL, radii, 3.1, "s0") for c in clients]
                    integers[name] = [sha(r) for r in rows]
                    self.assertEqual([c.role_capacity(1) for c in clients], [c.role_capacity(1) for c in sets["uniformsift"]])
                    self.assertEqual([c.mechanism_receipts() for c in clients], [c.mechanism_receipts() for c in sets["uniformsift"]])
                self.assertEqual(integers["release_path"], integers["uniformsift"])
                self.assertEqual(integers["release_arrays"], integers["uniformsift"])
                self.assertEqual(len(set(integers["uniformsift"])), 20)  # messages differ from each other
            with self.subTest(dataset=dataset, check="secure sum and released delta"):
                sets = self.client_sets(dataset, preparation, seeds)
                aggregates, deltas = {}, {}
                for name, clients in sets.items():
                    bind_client_keys([c.mask_key for c in clients])
                    server = SecureSumServer(range(5))
                    capacity = sum(c.role_capacity(1) for c in clients)
                    delta, gradient, shape = MLP.training_round(clients, server, parameters, "clip", 1.5, 2.3, "t0",
                                                                0.3, capacity, feature_count)
                    self.assertIsNone(shape)
                    screen = server.aggregate([c.screening_message(parameters, direction, MODEL, radii, 3.1, "s0")
                                               for c in clients], "s0", "screening")
                    aggregates[name] = (sha(gradient), sha(screen))
                    deltas[name] = sha(delta)
                    self.assertEqual(delta.dtype, np.float32)
                    # the released delta: -eta * aggregate / capacity in float32
                    self.assertEqual(sha(delta), sha(np.asarray(-0.3 * gradient / capacity, dtype=np.float32)))
                    self.assertEqual([c._query_counts for c in clients], [{"training": 1, "screening": 1}] * 5)
                self.assertEqual(aggregates["release_path"], aggregates["uniformsift"])
                self.assertEqual(aggregates["release_arrays"], aggregates["uniformsift"])
                self.assertEqual(deltas["release_arrays"], deltas["uniformsift"])

    def test_structural_round_and_noise_sd(self):
        dataset = "survey"
        feature_count = SHAPES[dataset]["raw"] + 1
        preparation = synthetic_preparation(dataset, 9)
        parameters = mlp_parameters(feature_count, 31, "trained")
        clients = []
        for k in range(5):
            a = self.arrays[dataset, k]
            clients.append(MLP.MLPClient.from_arrays(k, "s", a["x"], a["y"], a["roles"], inner=a["inner"],
                                                     present=a["present"], preparation=preparation, noise=SeededNoise(k)))
        bind_client_keys([c.mask_key for c in clients])
        capacity = sum(c.role_capacity(1) for c in clients)
        delta, gradient, shape = MLP.training_round(clients, SecureSumServer(range(5)), parameters, "structural_isotropic",
                                                    None, 1.2, "t0", 0.03, capacity, feature_count)
        self.assertEqual(delta.dtype, np.float32)
        self.assertEqual(len(delta), len(parameters))
        self.assertEqual(shape["active_dimension"], len(parameters))
        sd = MLP.released_noise_sd("structural_isotropic", 0.03, None, 1.2, shape, len(parameters), 5, capacity)
        base = 0.03 * math.sqrt(5) * 1.2 * (1.0 + math.sqrt(len(parameters)) / FIXED_POINT_SCALE) / capacity
        self.assertEqual(sha(sd), sha(np.r_[np.full(16 * feature_count, base * shape["hidden_scale"]),
                                            np.full(17, base * shape["head_scale"])]))
        clip_sd = MLP.released_noise_sd("clip", 0.3, 1.5, 2.0, None, len(parameters), 5, capacity)
        self.assertEqual(clip_sd, 0.3 * math.sqrt(5) * 2.0 * (1.5 + math.sqrt(len(parameters)) / FIXED_POINT_SCALE) / capacity)

    def test_input_bound(self):
        for dataset in SHAPES:
            for extreme in (False, True):
                preparation = synthetic_preparation(dataset, 13, extreme=extreme)
                a = self.arrays[dataset, 0]
                client = MLP.MLPClient.from_arrays(0, "s", a["x"], a["y"], a["roles"], inner=a["inner"],
                                                   present=a["present"], preparation=preparation, noise=SeededNoise(0))
                norms = client.input_norms(1)
                self.assertLessEqual(float(norms.max()), MLP.INPUT_BOUND + MLP.INPUT_BOUND_TOLERANCE, (dataset, extreme))
                client.check_input_bound(1)
        a = self.arrays["survey", 1]
        feature_count = SHAPES["survey"]["raw"] + 1
        parameters = mlp_parameters(feature_count, 41, "trained")
        shape = MLP.isotropic_geometry(parameters, feature_count)
        client = MLP.MLPClient.from_arrays(1, "s", a["x"], a["y"], a["roles"], preparation=synthetic_preparation("survey", 1),
                                           noise=SeededNoise(1))
        client.mask_key = IdentitySeal(1)
        features, labels = client._role_data[1]
        crafted = features.copy()
        crafted[5] *= 5.05 / np.linalg.norm(crafted[5])  # norm 5.05
        client._role_data[1] = crafted, labels
        with self.assertRaisesRegex(ValueError, "bounded prepared inputs"):
            client.structural_training_message(parameters, shape, 1.0, "q1")
        crafted = features.copy()
        crafted[7, 0] = np.nan
        client._role_data[1] = crafted, labels
        with self.assertRaisesRegex(ValueError, "bounded prepared inputs"):
            client.structural_training_message(parameters, shape, 1.0, "q2")
        self.assertEqual(client.query_counts(), {})  # refused before any query is counted or noise drawn

    def test_query_limits(self):
        a = self.arrays["survey", 2]
        feature_count = SHAPES["survey"]["raw"] + 1
        parameters = mlp_parameters(feature_count, 51, "trained")
        prep = synthetic_preparation("survey", 2)
        default = MLP.MLPClient.from_arrays(2, "s", a["x"][:200], a["y"][:200], a["roles"][:200], preparation=prep,
                                            noise=SeededNoise(2))
        default.mask_key = IdentitySeal(2)
        for q in range(50):
            default.training_message(parameters, MODEL, 1.0, 1.0, f"q{q}")
        with self.assertRaisesRegex(ValueError, "query limit"):
            default.training_message(parameters, MODEL, 1.0, 1.0, "q50")
        default._protected_message(np.zeros(3), 1.0, 1.0, "c0", "calibration")
        with self.assertRaisesRegex(ValueError, "query limit"):
            default._protected_message(np.zeros(3), 1.0, 1.0, "c1", "calibration")
        custom = MLP.MLPClient.from_arrays(2, "s", a["x"][:200], a["y"][:200], a["roles"][:200], preparation=prep,
                                           noise=SeededNoise(2), query_limits={"training": 80})
        custom.mask_key = IdentitySeal(2)
        for q in range(80):
            custom.training_message(parameters, MODEL, 1.0, 1.0, f"q{q}")
        with self.assertRaisesRegex(ValueError, "query limit"):
            custom.training_message(parameters, MODEL, 1.0, 1.0, "q80")
        with self.assertRaises(ValueError):
            MLP.MLPClient.from_arrays(2, "s", a["x"][:10], a["y"][:10], a["roles"][:10], query_limits={"training": -1})

    def test_mlp_settings(self):
        resolved = {"record_clipping.clip_norm": 5.0, "record_clipping.local_learning_rate": 0.3}
        clinical = C.arm_config("clinical", "fedsift", resolved)
        s = MLP.mlp_settings(clinical)
        self.assertEqual((s["mechanism"], s["clip_norm"], s["local_learning_rate"], s["feature_count"], s["dimension"]),
                         ("clip", 5.0, 0.3, 275, 4417))
        survey = C.arm_config("survey", "fedsift", {"record_clipping.local_learning_rate": 0.03, "output_weight_scaling.on": True})
        s = MLP.mlp_settings(survey)
        self.assertEqual((s["mechanism"], s["clip_norm"], s["noise_source"]), ("structural_isotropic", None, "keyed"))
        with self.assertRaises(ValueError):
            MLP.mlp_settings(C.arm_config("survey", "fedsift", {"record_clipping.local_learning_rate": 0.03}))  # clip without C
        with self.assertRaises(ValueError):
            MLP.mlp_settings(C.arm_config("pima", "fedsift", {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.1}))


# ---------------------------------------------------------------------------
# LR clients against UniformSift's Pima training
# ---------------------------------------------------------------------------

LR_SHAPES = {"pima": dict(features=8, clients=(110, 104, 98, 92, 88), ctrl=61, sel=61, test=154),
             "debrecen": dict(features=19, clients=(166, 157, 147, 138, 129), ctrl=92, sel=92, test=230)}
POSITIVE_SHARES = (0.10, 0.15, 0.20, 0.25, 0.30)  # label-skewed client positive shares


def lr_role(rng, n, d, positive_share, start):
    x = rng.normal(0, 1, (n, d))
    y = (rng.uniform(size=n) < positive_share).astype(int)
    y[0], y[1] = 0, 1
    x[y == 1] += 0.6
    return {"features": x.tolist(), "labels": y.tolist(), "row_ids": list(range(start, start + n)),
            "group_ids": [f"g{i}" for i in range(start, start + n)]}


def lr_data(dataset, seed):
    shape = LR_SHAPES[dataset]
    rng = np.random.default_rng([seed, len(dataset)])
    d = shape["features"]
    roles, start = {}, 0
    for k, n in enumerate(shape["clients"]):
        roles[f"client_{k}"] = lr_role(rng, n, d, POSITIVE_SHARES[k], start)
        roles[f"client_{k}"]["reference_count"] = n
        start += n
    for name in ("v_ctrl", "v_sel", "test"):
        roles[name] = lr_role(rng, shape[name.split("_")[-1]] if name != "test" else shape["test"], d, 0.3, start)
        start += len(roles[name]["labels"])
    data = {"dataset": dataset, "outer_repeat": 1, "outer_fold": 2, "inner_fold": -1, "study": "synthetic",
            "evaluation_role": "test", "roles": roles, "initial_parameters": [0.0] * d + [-0.8]}
    return data


def lr_clients(data):
    return [LR.LRClient(k, LR.features_with_bias(data["roles"][f"client_{k}"]["features"]),
                        data["roles"][f"client_{k}"]["labels"], data["roles"][f"client_{k}"]["reference_count"])
            for k in range(5)]


def two_phase_sigmas(base, rounds=50, fraction=0.4, factors=(1.35, 0.85)):
    boundary = math.ceil(rounds * fraction)
    return [base * factors[int(t >= boundary)] for t in range(rounds)]


class LRAgainstUniformSiftPima(unittest.TestCase):
    def test_every_round_matches_uniformsift_pima_train(self):
        recorded = uniformsift_outputs()["lr_training_rounds"]
        compared = 0
        for dataset in LR_SHAPES:
            for private in (True, False):
                with self.subTest(dataset=dataset, private=private):
                    data = lr_data(dataset, 77)
                    run = recorded[f"{dataset}/{'private' if private else 'nonprivate'}"]
                    sigmas = two_phase_sigmas(4.4) if private else [0.0] * 50
                    seed = 424242

                    combined = C.arm_config(dataset, "uniform-sift" if private else "fedavg", {
                        "record_clipping.noise_source": "uniformsift_pima", "record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.7})
                    settings = LR.lr_settings(combined)
                    self.assertEqual(settings["arithmetic"], "uniformsift_pima")
                    self.assertEqual(settings["private"], private)
                    d = len(data["initial_parameters"])
                    scope = {"dataset": dataset, "fold": 3, "inner": 1, "seed": seed}
                    noise = LR.LRNoise("uniformsift_pima", dimension=d, rounds=50, clients=5, scope=scope)
                    if private:
                        for t in (1, 21, 50):
                            for k in (0, 4):
                                self.assertEqual(run["noise_sha256"][f"{t},{k}"],
                                                 sha(noise.standard(t, k) * sigmas[t - 1] * 1.0))
                    clients = lr_clients(data)
                    self.assertEqual(len(run["parameters_before"]), 50)
                    for t, (before, want) in enumerate(zip(run["parameters_before"], run["aggregate_delta_sha256"]), 1):
                        w = np.asarray(before)
                        delta, _ = LR.aggregate_round(clients, w, settings, sigmas[t - 1], t, noise)
                        self.assertEqual(sha(delta), want, f"round {t}")
                        compared += 1
        self.assertEqual(compared, 2 * 2 * 50)

    def test_uniformsift_key_equals_unscoped_key(self):
        scope = {"dataset": "pima", "fold": 1, "inner": 0, "seed": 9, "study": "x", "repeat": 0}
        a = LR.LRNoise("uniformsift_pima", dimension=9, rounds=3, clients=5, scope=scope)
        b = LR.LRNoise("unscoped", dimension=9, rounds=3, clients=5, scope=scope)
        c = LR.LRNoise("scoped", dimension=9, rounds=3, clients=5, scope=scope)
        self.assertEqual(sha(a.table()), sha(b.table()))
        self.assertNotEqual(sha(a.table()), sha(c.table()))
        injected = LR.LRNoise("injected", dimension=9, rounds=3, clients=5, injected=c.table())
        self.assertEqual(sha(injected.standard(2, 3)), sha(c.standard(2, 3)))
        with self.assertRaises(ValueError):
            LR.LRNoise("scoped", dimension=9, rounds=3, clients=5, scope={"dataset": "pima"})
        with self.assertRaises(ValueError):
            LR.LRNoise("keyed", dimension=9, rounds=3, clients=5, scope=scope)

    def test_settings_from_config(self):
        p = C.arm_config("pima", "fedsift", {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.2, "client_weight_decay.on": True, "client_weight_decay.lam": 0.01})
        s = LR.lr_settings(p)
        self.assertEqual((s["clip_norm"], s["local_learning_rate"], s["lam"], s["noise_source"], s["arithmetic"]),
                         (1.0, 0.2, 0.01, "scoped", "proposal"))
        off = C.arm_config("debrecen", "fedsift", {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.2})
        self.assertEqual(LR.lr_settings(off)["lam"], 0.0)
        with self.assertRaises(ValueError):
            LR.lr_settings(C.arm_config("pima", "fedsift", {"record_clipping.local_learning_rate": 0.2}))
        with self.assertRaises(ValueError):
            LR.lr_settings(C.arm_config("clinical", "fedsift", {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.2}))
        bad = dict(s, lam=0.01, arithmetic="uniformsift_pima")
        data = lr_data("pima", 1)
        noise = LR.LRNoise("uniformsift_pima", dimension=9, rounds=1, clients=5,
                           scope={"dataset": "pima", "fold": 0, "inner": 0, "seed": 1})
        with self.assertRaisesRegex(ValueError, "no weight decay"):
            LR.aggregate_round(lr_clients(data), np.zeros(9), bad, 1.0, 1, noise)
        with self.assertRaises(ValueError):
            LR.LRClient(0, np.zeros((3, 9)), [0, 1, 1], 2)  # declared count below the record count


def lr_clients_capped(data, limits):
    return [LR.LRClient(k, LR.features_with_bias(data["roles"][f"client_{k}"]["features"]),
                        data["roles"][f"client_{k}"]["labels"], data["roles"][f"client_{k}"]["reference_count"],
                        query_limits=limits)
            for k in range(5)]


class LRQueryCaps(unittest.TestCase):
    """Pass condition 'LR caps'."""

    def setUp(self):
        from fedsift.accounting import zcdp
        self.zcdp = zcdp
        self.data = lr_data("pima", 5)
        self.config = C.arm_config("pima", "dp-fedadam", {
            "record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.4, "server_moments.server_learning_rate": 0.05,
            "server_moments.server_learning_rate_source": "declared", "server_moments.server_learning_rate_grid": None, "accounting.epsilon": 8.0})
        self.settings = LR.lr_settings(self.config)
        self.scope = {"study": "f3", "dataset": "pima", "repeat": 0, "fold": 1, "inner": -1, "seed": 11}

    def noise(self, rounds):
        return LR.LRNoise("scoped", dimension=9, rounds=rounds, clients=5, scope=self.scope)

    def test_cap_in_aggregate_round(self):
        noise = self.noise(60)
        free = lr_clients(self.data)
        w = np.asarray(self.data["initial_parameters"], dtype=np.float64)
        reference = []
        for t in range(1, 61):
            delta, _ = LR.aggregate_round(free, w, self.settings, 2.0, t, noise)
            reference.append(sha(delta))
        self.assertEqual([c.query_counts() for c in free], [{"training": 60}] * 5)
        capped = lr_clients_capped(self.data, self.zcdp.query_limits(3))
        for t in range(1, 4):
            delta, _ = LR.aggregate_round(capped, w, self.settings, 2.0, t, noise)
            self.assertEqual(sha(delta), reference[t - 1])
        with self.assertRaises(LR.QueryLimitError):
            LR.aggregate_round(capped, w, self.settings, 2.0, 4, noise)
        self.assertEqual(capped[0].query_counts(), {"training": 3})
        for bad in ({"training": -1}, {"training": 1.0}, {"training": True}, {"training": 2, "screening": 1}, {}):
            with self.assertRaises(ValueError):
                lr_clients_capped(self.data, bad)

    def test_cap_through_the_kernel(self):
        from fedsift import kernel as K
        initial = np.asarray(self.data["initial_parameters"], dtype=np.float64)
        sigmas = [3.0] * 50
        free = K.run_rounds(self.config, initial, sigmas,
                            K.LRClientsSource(lr_clients(self.data), self.settings, self.noise(50)))
        capped = K.run_rounds(self.config, initial, sigmas,
                              K.LRClientsSource(lr_clients_capped(self.data, {"training": 50}), self.settings,
                                                self.noise(50)))
        self.assertEqual(sha(capped.state.raw), sha(free.state.raw))
        with self.assertRaises(LR.QueryLimitError):
            K.run_rounds(self.config, initial, sigmas,
                         K.LRClientsSource(lr_clients_capped(self.data, {"training": 49}), self.settings,
                                           self.noise(50)))

