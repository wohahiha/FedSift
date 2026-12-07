"""test_attack_harness: the membership-inference, reconstruction and malicious-client attacks.

Inputs are synthetic (three Pima- and Debrecen-shaped LR cases with record groups and discrete columns,
plus a Survey-shaped MLP case built here); no record of any dataset is read. The reference outputs of the
LR attacks are stored in tests/data/attack_reference_outputs.json.gz.

Pass conditions:

  LR attacks against the stored reference outputs: membership (both attacks, 4 target models x 3 cases)
    and reconstruction (4 x 3 units): every integer, string, boolean and list structure equal; every
    float within 1e-9 * max(1, |reference value|).
  MLP variants (they need UniformSift's secure sum and the cryptography package): membership (both attacks) on the
    final model of a live Survey-shaped fit; clean, label-flip and sign-flip fits over the secure
    sum with keyed noise under both client mechanisms (clip and structural) run 50 rounds with
    finite results; the sign-flip message equals -3 times the honest message in fixed point; the
    label flip changes the private training labels of that client only; an attacked fit repeats
    bit for bit; the paired loss increase is finite.
"""

import gzip
import json
import math
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]

import numpy as np
from scipy.special import expit

from fedsift import attacks as A
import server_configs as SC

FIXTURE = PKG / "tests" / "data" / "attack_reference_outputs.json.gz"
REFERENCE_STUDY = "fedsift_final_model_validation_20261009"   # the study name the reference outputs were seeded with
FLOAT_RTOL = 1e-9
STATS = {}


def _normalize(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=True))


def load_fixture():
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as stream:
        return json.load(stream)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare(got, want, path, tolerance, problems, stat):
    """Recursive comparison; tolerance(path, want) gives 0.0 (bitwise) or a float bound."""
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            problems.append(f"{path}: keys {sorted(got) if isinstance(got, dict) else type(got)} != {sorted(want)}")
            return
        for key in want:
            compare(got[key], want[key], f"{path}.{key}", tolerance, problems, stat)
    elif isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            problems.append(f"{path}: list length {len(got) if isinstance(got, list) else type(got)} != {len(want)}")
            return
        for i, (g, w) in enumerate(zip(got, want)):
            compare(g, w, f"{path}[{i}]", tolerance, problems, stat)
    elif isinstance(want, float):
        if not isinstance(got, float):
            problems.append(f"{path}: type {type(got).__name__} != float")
            return
        if math.isnan(want) or math.isnan(got):
            if not (math.isnan(want) and math.isnan(got)):
                problems.append(f"{path}: {got!r} != {want!r}")
            return
        bound = tolerance(path, want)
        error = abs(got - want)
        if bound == 0.0:
            stat["bitwise_max_abs"] = max(stat.get("bitwise_max_abs", 0.0), error)
        else:
            stat["bounded_max_abs"] = max(stat.get("bounded_max_abs", 0.0), error)
            stat["bounded_max_share_of_bound"] = max(stat.get("bounded_max_share_of_bound", 0.0), error / bound)
        if bound == 0.0:
            if got != want or math.copysign(1.0, got) != math.copysign(1.0, want):
                problems.append(f"{path}: {got!r} != {want!r}")
        elif not error <= bound:
            problems.append(f"{path}: |{got!r} - {want!r}| = {error:.3g} > {bound:.3g}")
    else:
        if type(got) is not type(want) or got != want:
            problems.append(f"{path}: {got!r} != {want!r}")


def float_tolerance(path, want):
    return FLOAT_RTOL * max(1.0, abs(want))


# ---------------------------------------------------------------------------
# The attack code on the stored reference inputs
# ---------------------------------------------------------------------------

def combined_outputs(inputs, reference):
    """Membership and reconstruction on every reference unit; they attack the reference's own target
    models, so they test the attack code alone."""
    out = {"cases": []}
    for case, reference_case in zip(inputs["cases"], reference["cases"]):
        data = case["data"]
        membership = []
        for unit in reference_case["membership"]:
            parameters = target_parameters(case, reference_case, unit["target"])
            membership.append({"target": unit["target"], "variant": unit["variant"],
                               "result": A.membership(data, parameters, unit["variant"], study=REFERENCE_STUDY)})
        reconstruction = [{"target": unit["target"],
                           "result": A.reconstruction(data, target_parameters(case, reference_case, unit["target"]),
                                                      study=REFERENCE_STUDY)}
                          for unit in reference_case["reconstruction"]]
        out["cases"].append({"name": case["name"], "membership": membership,
                             "reconstruction": reconstruction})
    return _normalize(out)


def membership_targets(case, fits):
    """The four target models of one case's membership and reconstruction units."""
    def params(config, attack):
        return next(f["result"]["parameters"] for f in fits if f["config"] == config and f["attack"] == attack)
    return [("fedavg_nonprivate_clean", params("fedavg_nonprivate", None)),
            ("fedsift_like_clean", params("fedsift_like", None)),
            ("dp_fedavg_sign_flip_0", params("dp_fedavg", {"kind": "sign_flip", "client": 0})),
            ("random", case["random_parameters"])]


def target_parameters(case, reference_case, target):
    return dict(membership_targets(case, reference_case["fits"]))[target]


# ---------------------------------------------------------------------------
# LR attacks against the stored reference outputs
# ---------------------------------------------------------------------------

@unittest.skipUnless(FIXTURE.is_file(), "reference outputs absent")
class LRReferenceEquality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture()
        cls.inputs = cls.fixture["inputs"]
        cls.reference = cls.fixture["expected"]
        cls.tolerance = staticmethod(float_tolerance)
        cls.combined = combined_outputs(cls.inputs, cls.reference)

    def check(self, got, want, label, group):
        problems, stat = [], STATS.setdefault(group, {})
        compare(got, want, label, self.tolerance, problems, stat)
        self.assertEqual(problems[:5], [], f"{len(problems)} differences in {label}")

    def test_membership(self):
        count = 0
        for got_case, want_case in zip(self.combined["cases"], self.reference["cases"]):
            for got, want in zip(got_case["membership"], want_case["membership"]):
                self.assertEqual((got["target"], got["variant"]), (want["target"], want["variant"]))
                label = f"{want_case['name']}.{want['target']}.{want['variant']}"
                self.check(got["result"], want["result"], label, "membership")
                if want["variant"] == "logistic_confidence_entropy_loss":
                    self.assertEqual(got["result"]["fitted_attack"]["iterations"],
                                     want["result"]["fitted_attack"]["iterations"])
                count += 1
        self.assertEqual(count, 24)

    def test_reconstruction(self):
        count = 0
        for got_case, want_case in zip(self.combined["cases"], self.reference["cases"]):
            for got, want in zip(got_case["reconstruction"], want_case["reconstruction"]):
                self.check(got["result"], want["result"], f"{want_case['name']}.{want['target']}.reconstruction",
                           "reconstruction")
                count += 1
        self.assertEqual(count, 12)

class RocAndClassifier(unittest.TestCase):
    def test_roc_ties_and_single_class(self):
        y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
        s = np.array([0.1, 0.4, 0.4, 0.8, 0.4, 0.9, 0.2, 0.05])
        fpr, tpr, thr = A.roc_curve(y, s)
        self.assertTrue(math.isinf(thr[0]))
        self.assertEqual((fpr[-1], tpr[-1]), (1.0, 1.0))
        self.assertTrue(np.all(np.diff(fpr) >= 0))
        # AUROC equals the Mann-Whitney statistic with ties counted one half.
        pos, neg = s[y == 1], s[y == 0]
        mw = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
        self.assertAlmostEqual(A.roc_auc_score(y, s), mw, places=15)
        self.assertTrue(math.isnan(A.roc_auc_score(np.zeros(4, dtype=int), s[:4])))
        with self.assertRaises(A.AttackError):
            A.roc_curve(np.array([0, 2]), np.array([0.1, 0.2]))

    def test_liblinear_stopping_rule(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(120, 3))
        y = (rng.random(120) < expit(x @ np.array([1.0, -0.5, 0.25]))).astype(int)
        model = A.LiblinearLogisticRegression().fit(x, y)
        w = np.r_[model.coef_.ravel(), model.intercept_]
        rows = np.column_stack((x, np.ones(len(x))))
        signs = np.where(y == 1, 1.0, -1.0)
        gradient = w - rows.T @ (signs * expit(-signs * (rows @ w)))
        gradient0 = -rows.T @ (signs * 0.5)
        tol = 1e-4 * max(min(int(y.sum()), len(y) - int(y.sum())), 1) / len(y)
        self.assertLessEqual(np.linalg.norm(gradient), tol * np.linalg.norm(gradient0) * (1 + 1e-9))
        self.assertGreaterEqual(int(model.n_iter_[0]), 1)
        p = model.predict_positive(x)
        self.assertTrue(np.all((p > 0) & (p < 1)))


# ---------------------------------------------------------------------------
# MLP variants (Clinical and Survey shape), end to end
# ---------------------------------------------------------------------------

def _mlp_available():
    try:
        import cryptography  # noqa: F401
    except ImportError:
        return False
    return True


class _Capture:
    """Stand-in for a client's mask key that returns the integer message unmasked."""

    def __init__(self, client_id):
        self.client_id = client_id

    def seal(self, integer_value, query, purpose):
        return np.asarray(integer_value).copy()


@unittest.skipUnless(_mlp_available(), "the MLP clients need cryptography (UniformSift's secure sum)")
class MLPVariants(unittest.TestCase):
    FEATURES = 21
    TASK = dict(run_tag="t8-unit", dataset="survey", arm="fedsift", stage="formal", scenario="B0", fold=0,
                block=0, candidate=0, epsilon=8.0)
    PREP = {"numeric_count": 21, "mean": [0.5] * 21, "sd": [0.3] * 21}

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(88)
        beta = rng.normal(0, 1.2, cls.FEATURES)
        cls.arrays = []
        for k in range(5):
            n = 60 + 10 * k
            x = rng.uniform(0, 1, (n, cls.FEATURES))
            y = (rng.random(n) < expit((x - 0.5) @ beta - 0.8)).astype(np.float64)
            cls.arrays.append((x, y, np.ones(n, dtype=np.int64)))
        x_eval = rng.uniform(0, 1, (150, cls.FEATURES))
        cls.eval_raw = x_eval
        cls.eval_labels = (rng.random(150) < expit((x_eval - 0.5) @ beta - 0.8)).astype(int)

    def config(self, structural):
        config = SC.server_test_config("survey")
        config["record_clipping"].update(noise_source="keyed", clip_norm=8.0, local_learning_rate=0.03)
        config["output_weight_scaling"]["on"] = structural
        config["arm"] = "fedsift"
        return config

    def clients(self, config, attack=None, session="t8-session"):
        from fedsift import noise as N
        from fedsift.clients_mlp import MLPClient
        noises = N.client_noises(self.TASK, config)
        out = []
        for k, (x, y, roles) in enumerate(self.arrays):
            if attack is not None and attack["client"] == k:
                out.append(A.AttackedMLPClient.from_arrays(k, session, x, y, roles, attack_kind=attack["kind"],
                                                           preparation=self.PREP, noise=noises[k]))
            else:
                out.append(MLPClient.from_arrays(k, session, x, y, roles, preparation=self.PREP, noise=noises[k]))
        return out

    def fit(self, structural, attack=None):
        from fedsift import kernel as K
        from fedsift.clients_mlp import mlp_settings
        from uniformsift.secure_aggregation import SecureSumServer, bind_client_keys
        config = self.config(structural)
        clients = self.clients(config, attack)
        bind_client_keys([c.mask_key for c in clients])
        server = SecureSumServer(range(5))
        capacity = sum(c.role_capacity(1) for c in clients)
        source = K.MLPClientsSource(clients, server, mlp_settings(config), capacity, "t8-unit")
        rng = np.random.default_rng(7)
        initial = np.r_[rng.normal(0, 0.05, (16, 22)).ravel(), rng.normal(0, 0.25, 16), -1.0]
        return K.run_rounds(config, initial, [2.0] * 50, source), clients

    def evaluation_features(self):
        from uniformsift.preprocessing import transform_features
        return transform_features(self.eval_raw, 21, np.array(self.PREP["mean"]), np.array(self.PREP["sd"]))

    def membership_data(self, clients):
        roles, start = {}, 0
        for k, client in enumerate(clients):
            features, labels = client._role_data[1]
            n = len(labels)
            roles[f"client_{k}"] = {"features": features.tolist(), "labels": labels.astype(int).tolist(),
                                    "row_ids": list(range(start, start + n)), "group_ids": list(range(start, start + n))}
            start += n
        x = self.evaluation_features()
        roles["outer_test"] = {"features": x.tolist(), "labels": self.eval_labels.tolist(),
                               "row_ids": list(range(start, start + len(x))), "group_ids": list(range(start, start + len(x)))}
        return {"dataset": "survey", "outer_repeat": 0, "outer_fold": 0, "roles": roles, "evaluation_role": "outer_test"}

    def test_fits_membership_and_paired_loss(self):
        from uniformsift.models import predict_probability
        x_eval = self.evaluation_features()
        for structural in (False, True):
            clean, clients = self.fit(structural)
            final = clean.delivered
            self.assertEqual(len(clean.alphas), 50)
            self.assertTrue(np.all(np.isfinite(final)))
            clean_p = predict_probability(final, x_eval, A.MLP_MODEL)
            data = self.membership_data(clients)
            for variant in A.MEMBERSHIP_VARIANTS:
                result = A.membership(data, final, variant, study="t8_mlp_synthetic", model=A.MLP_MODEL)
                metrics = result["metrics"]
                self.assertTrue(all(0.0 <= metrics[k] <= 1.0 for k in ("auroc", "tpr_at_fpr_001", "balanced_accuracy")))
                self.assertFalse(set(result["calibration_groups"]) & set(result["evaluation_groups"]))
                self.assertEqual(sum(result["members"]), len(result["members"]) // 2)
                if variant == "logistic_confidence_entropy_loss":
                    self.assertGreaterEqual(result["fitted_attack"]["iterations"][0], 1)
            for attack in ({"kind": "label_flip", "client": 1}, {"kind": "sign_flip", "client": 3}):
                attacked, _ = self.fit(structural, attack)
                w = attacked.delivered
                self.assertTrue(np.all(np.isfinite(w)))
                self.assertFalse(np.array_equal(w, final), f"{attack} must change the model")
                paired = A.paired_loss_increase(self.eval_labels, predict_probability(w, x_eval, A.MLP_MODEL),
                                                clean_p, list(range(len(x_eval))))
                self.assertTrue(math.isfinite(paired["mean"]))
                again, _ = self.fit(structural, attack)
                self.assertEqual(again.raw_hashes, attacked.raw_hashes, "keyed noise makes an attacked fit repeatable")

    def test_sign_flip_message_and_label_flip_scope(self):
        from fedsift import noise as N
        from fedsift.clients_mlp import MLPClient, isotropic_geometry
        rng = np.random.default_rng(3)
        parameters = np.r_[rng.normal(0, 0.05, 16 * 22), rng.normal(0, 0.25, 16), -1.0]
        x, y, roles = self.arrays[3]
        for structural in (False, True):
            config = self.config(structural)
            honest = MLPClient.from_arrays(3, "s", x, y, roles, preparation=self.PREP, noise=N.client_noises(self.TASK, config)[3])
            flipped = A.AttackedMLPClient.from_arrays(3, "s", x, y, roles, attack_kind="sign_flip",
                                                      preparation=self.PREP, noise=N.client_noises(self.TASK, config)[3])
            honest.mask_key, flipped.mask_key = _Capture(3), _Capture(3)
            for t in range(3):
                if structural:
                    shape = isotropic_geometry(parameters, 22)
                    a = honest.structural_training_message(parameters, shape, 2.0, f"q{t}")
                    b = flipped.structural_training_message(parameters, shape, 2.0, f"q{t}")
                else:
                    a = honest.training_message(parameters, A.MLP_MODEL, 8.0, 2.0, f"q{t}")
                    b = flipped.training_message(parameters, A.MLP_MODEL, 8.0, 2.0, f"q{t}")
                self.assertEqual(a.dtype, np.int64)
                np.testing.assert_array_equal(b, -3 * a)
                self.assertTrue(np.any(a != 0))
            self.assertEqual(flipped.query_counts(), honest.query_counts())
        labels = A.AttackedMLPClient.from_arrays(3, "s", x, y, roles, attack_kind="label_flip", preparation=self.PREP)
        plain = MLPClient.from_arrays(3, "s", x, y, roles, preparation=self.PREP)
        np.testing.assert_array_equal(labels._role_data[1][0], plain._role_data[1][0])
        np.testing.assert_array_equal(labels._role_data[1][1], 1.0 - plain._role_data[1][1])
        for role in (2, 3, 4):
            np.testing.assert_array_equal(labels._role_data[role][1], plain._role_data[role][1])
        with self.assertRaises(A.AttackError):
            A.AttackedMLPClient.from_arrays(3, "s", x, y, roles, attack_kind="scale")

    def test_sigma_zero_message_is_nonprivate(self):
        """At sigma 0 (the non-private FedAvg reference) the attacked client sends MLPClient's non-private
        message (nonprivate_sum, no division by zero), sign-flipped for sign_flip and unchanged for label_flip."""
        from fedsift.clients_mlp import MLPClient
        rng = np.random.default_rng(4)
        parameters = np.r_[rng.normal(0, 0.05, 16 * 22), rng.normal(0, 0.25, 16), -1.0]
        x, y, roles = self.arrays[3]
        honest = MLPClient.from_arrays(3, "s", x, y, roles, preparation=self.PREP)
        flipped = A.AttackedMLPClient.from_arrays(3, "s", x, y, roles, attack_kind="sign_flip", preparation=self.PREP)
        labels = A.AttackedMLPClient.from_arrays(3, "s", x, y, roles, attack_kind="label_flip", preparation=self.PREP)
        honest.mask_key, flipped.mask_key, labels.mask_key = _Capture(3), _Capture(3), _Capture(3)
        a = honest.training_message(parameters, A.MLP_MODEL, 8.0, 0.0, "q0")
        b = flipped.training_message(parameters, A.MLP_MODEL, 8.0, 0.0, "q0")
        c = labels.training_message(parameters, A.MLP_MODEL, 8.0, 0.0, "q0")
        np.testing.assert_array_equal(b, -3 * a)
        self.assertTrue(np.any(a != 0))
        self.assertFalse(np.array_equal(c, a))   # the flipped labels change the gradient
        for client in (flipped, labels):
            receipt = client._receipts[-1]
            self.assertEqual((receipt["gaussian_sd"], receipt["rho_per_query"]), (0.0, None))


class AttackChecks(unittest.TestCase):
    def test_attack_checks(self):
        for bad in ({"kind": "scale", "client": 0}, {"kind": "sign_flip", "client": 5},
                    {"kind": "sign_flip", "client": True}, {"kind": "sign_flip"}):
            with self.assertRaises(A.AttackError):
                A.check_attack(bad, 5)
        self.assertIsNone(A.check_attack(None, 5))

