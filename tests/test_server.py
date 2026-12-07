"""The server step and the server round loop.

Every input here is synthetic; no record is read. The UniformSift reference is the package's `uniformsift`
`models`/`selection` modules (fit_model order).

What the tests check:
  * UniformSift order: the comparator path with stored deltas and stored screen sums equals a loop
    built from UniformSift's own fit_model calls in every state hash (raw, m, v) and every alpha;
  * screened candidates: with a screen every round, every candidate the screen sees is w + alpha * d with the
    same d for every alpha, the chosen candidate is exactly the next raw iterate, and, with the released deltas
    fixed, the moments do not depend on the alphas chosen;
  * switches: the all-off configuration equals an independent DP-FedAdam loop; the moving average changes only
    the delivered model; a screen that always picks alpha = 1 leaves the trajectory unchanged; the short-memory
    direction keeps the FedAdam step norm;
  * injection: a replay from the stored deltas of a live fit reproduces every raw hash, for LR
    clients and for live MLP clients on the UniformSift secure sum with keyed noise, and two
    live MLP fits with the same keys are identical.
"""

import math
import unittest

import numpy as np
from scipy.special import expit

from fedsift import config as C, kernel as K, noise as N
from uniformsift import models as uniformsift_models, selection as uniformsift_selection
from uniformsift.artifacts import array_sha256
import server_configs as SC


def with_rounds(config, rounds):
    """A copy of a configuration with a shorter fit (the kernel checks len(sigmas) == rounds)."""
    out = dict(config)
    out["rounds"] = rounds
    return out


def mlp_initial(inputs, seed, zero_output=True):
    rng = np.random.default_rng(seed)
    hidden = rng.normal(0, 0.05, (16, inputs)).ravel()
    output = np.zeros(16) if zero_output else rng.normal(0, 0.25, 16)
    return np.r_[hidden, output, -1.5]


def synthetic_deltas(rounds, dim, seed, scale=0.05):
    rng = np.random.default_rng(seed)
    drift = rng.normal(0, 1, dim)
    return np.asarray([scale * (0.6 * drift + rng.normal(0, 1, dim)) for _ in range(rounds)], dtype=np.float32)


# ---------------------------------------------------------------------------
# UniformSift order
# ---------------------------------------------------------------------------

class UniformSiftOrder(unittest.TestCase):
    def reference(self, initial, deltas, sums, backend, capacity, sigma, method, feature_count, tight):
        """us training.fit_model lines 63-99 with stored deltas and screen sums."""
        parameters = initial.copy()
        first = np.zeros_like(parameters)
        second = np.full_like(parameters, backend["tau"] ** 2)
        from uniformsift.privacy import fixed_point_sensitivity
        hashes, alphas = [], []
        for t, delta in enumerate(deltas):
            first, second, direction = uniformsift_models.fedadam_direction(parameters, first, second, delta.astype(np.float64), backend)
            radii = uniformsift_selection.contrast_radii(parameters, direction, "mlp16_tanh", feature_count, tight=tight)
            if np.min(radii) <= 1e-14:
                alpha = 1.0
            else:
                winner, _ = uniformsift_selection.select_private_step(sums[t], capacity, radii, sigma,
                                                             fixed_point_sensitivity(math.sqrt(8), 8), method)
                alpha = float(uniformsift_selection.STEP_GRID[winner])
            parameters = parameters + alpha * direction
            alphas.append(alpha)
            hashes.append([array_sha256(parameters), array_sha256(first), array_sha256(second)])
        return hashes, alphas

    def run_case(self, dataset, rounds, seed, method):
        inputs = C.DATASETS[dataset]["inputs"]
        dim = C.model_dimension("mlp", inputs, 16)
        rate = 0.4
        config = C.arm_config(dataset, "uniform-sift", {"server_moments.server_learning_rate": rate})
        initial = mlp_initial(inputs, seed, zero_output=False)
        deltas = synthetic_deltas(rounds, dim, seed + 1)
        rng = np.random.default_rng(seed + 2)
        capacity = 900
        sums = np.c_[rng.normal(30, 60, (rounds, 4)), rng.uniform(50, 200, (rounds, 4))]
        tight = dataset == "clinical"
        hook = K.UniformSiftScreen(sums, capacity, 3.0, method, inputs, tight=tight)
        trace = K.run_rounds(with_rounds(config, rounds), initial, [1.0] * rounds, SC.StoredDeltas(deltas), uniformsift_hook=hook)
        backend = {"beta1": 0.9, "beta2": 0.99, "tau": 0.001, "server_learning_rate": rate}
        hashes, alphas = self.reference(initial, deltas, sums, backend, capacity, 3.0, method, inputs, tight)
        self.assertEqual(trace.state_hashes, hashes)
        self.assertEqual(trace.alphas, alphas)
        self.assertTrue(any(a < 1 for a in alphas), "the stored screen must choose a partial step somewhere")

    def test_survey_paired_se(self):
        self.run_case("survey", 50, 31, "paired_se")

    def test_clinical_private_argmin(self):
        self.run_case("clinical", 20, 32, "private_argmin")

    def test_full_step_never_screens(self):
        config = C.arm_config("survey", "uniform-sift", {"server_moments.server_learning_rate": 0.4})
        dim = C.model_dimension("mlp", 22, 16)
        hook = K.UniformSiftScreen(np.ones((10, 8)), 900, 3.0, "full_step", 22)
        trace = K.run_rounds(config, mlp_initial(22, 3, False), [1.0] * 50, SC.StoredDeltas(synthetic_deltas(50, dim, 4)),
                             uniformsift_hook=hook)
        self.assertEqual(set(trace.alphas), {1.0})


# ---------------------------------------------------------------------------
# Synthetic LR data for the replay test
# ---------------------------------------------------------------------------

def lr_role(rng, n, beta, client_shift=0.0):
    x = rng.normal(client_shift, 1.0, (n, len(beta) - 1))
    p = expit(x @ beta[:-1] + beta[-1])
    y = (rng.random(n) < p).astype(int)
    y[0], y[1] = 0, 1
    return {"features": x.tolist(), "labels": y.tolist(), "row_ids": [], "group_ids": []}


def lr_data(seed, features=8):
    rng = np.random.default_rng(seed)
    beta = np.r_[rng.normal(0, 0.8, features), -0.6]
    roles = {}
    counter = 0
    for name, n, shift in [(f"client_{k}", 40 + 13 * k, 0.15 * k) for k in range(5)] + [("v_ctrl", 61, 0.0), ("v_sel", 61, 0.0), ("test", 80, 0.0)]:
        role = lr_role(rng, n, beta, shift)
        role["row_ids"] = list(range(counter, counter + n))
        role["group_ids"] = list(range(counter, counter + n))
        counter += n
        if name.startswith("client_"):
            role["reference_count"] = n
        roles[name] = role
    prevalence = np.mean(roles["v_ctrl"]["labels"])
    data = {"dataset": "pima", "outer_repeat": 0, "outer_fold": 1, "inner_fold": 2, "study": "t2_synthetic",
            "roles": roles, "initial_parameters": [0.0] * features + [math.log(prevalence / (1 - prevalence))],
            "evaluation_role": "test", "public_pool": roles["v_ctrl"]}
    return data


ADAM = {"name": "fedadam", "beta1": 0.9, "beta2": 0.99, "tau": 0.001, "server_learning_rate": 0.05,
        "second_moment_initialization": "tau_squared"}
TWO_PHASE = {"kind": "two_phase_time", "saving_round_fraction": 0.4, "saving_sigma_factor": 1.35, "spending_sigma_factor": 0.85}
RECORD_CASES = {
    "fedsift_like": {
        "backend": ADAM, "local_optimizer": {"name": "sgd", "learning_rate": 0.8}, "privacy_schedule": TWO_PHASE,
        "record_dp": {"accounting": "prv", "mechanism": "gaussian"}, "research": {"clip_norm": 1.0, "l2": 0.01},
        "psg": {"public": {"initialization": "warm", "public_l2": 0.01},
                "geometry": {"kind": "full", "zeta": 0.1, "condition_bound": 10.0, "refresh": 1, "length": "preserve"}},
        "control_rule": {"name": "loss_difference_screening", "query_every_rounds": 2,
                         "step_candidates": [0.0, 0.25, 0.5, 0.75, 1.0], "labels_visible": True, "records": "v_ctrl"},
        "sift": {"fallback_step": 1.0, "minimum_control_improvement": 0.0, "safety_margin_z": 1.6448536269514722}},
    "yogi_diag_argmin": {
        "backend": dict(ADAM, name="fedyogi", server_learning_rate=0.1, beta2=0.95, tau=0.01),
        "local_optimizer": {"name": "sgd", "learning_rate": 0.5}, "privacy_schedule": {"kind": "uniform"},
        "record_dp": {"accounting": "prv", "mechanism": "gaussian"}, "research": {"clip_norm": 2.0},
        "psg": {"geometry": {"kind": "diagonal", "zeta": 1.0, "condition_bound": 10.0, "refresh": 5, "length": "preserve"}},
        "control_rule": {"name": "min_public_loss", "query_every_rounds": 5,
                         "step_candidates": [0.0, 0.25, 0.5, 0.75, 1.0], "labels_visible": True, "records": "v_ctrl"}},
    "weighted_average": {
        "backend": {"name": "weighted_average", "server_learning_rate": 1.0},
        "local_optimizer": {"name": "sgd", "learning_rate": 0.3}, "privacy_schedule": {"kind": "uniform"},
        "record_dp": {"accounting": "prv", "mechanism": "gaussian"}, "research": {"clip_norm": 1.0}},
    "dp_fedadam": {
        "backend": ADAM, "local_optimizer": {"name": "sgd", "learning_rate": 1.0}, "privacy_schedule": TWO_PHASE,
        "record_dp": {"accounting": "prv", "mechanism": "gaussian"}, "research": {"clip_norm": 1.0, "l2": 0.001}},
}


# ---------------------------------------------------------------------------
# Screened candidates and screen order
# ---------------------------------------------------------------------------

class ScreenedCandidates(unittest.TestCase):
    def config(self):
        c = SC.server_test_config("survey")
        C.switch(c, "loss_difference_screening", True)
        c["loss_difference_screening"]["query_every_rounds"] = 1
        return SC.replay_validate(c)

    def run_with(self, chooser, config=None, rounds=40, zero_output=True):
        config = config or self.config()
        dim = C.model_dimension("mlp", 22, 16)
        deltas = synthetic_deltas(rounds, dim, 41, scale=0.08)
        seen = []

        def hook(t, raw, candidates):
            seen.append((raw.copy(), [dict(c) for c in candidates]))
            return chooser(t, candidates), {"pick": "test"}
        states = []
        trace = K.run_rounds(with_rounds(config, rounds), mlp_initial(22, 40, zero_output), [1.0] * rounds, SC.StoredDeltas(deltas), screen_hook=hook,
                             observer=lambda t, s, r: states.append((s.raw.copy(), s.ema.copy(), s.m.copy(), s.v.copy())))
        return trace, seen, states

    def test_chosen_candidate(self):
        rng = np.random.default_rng(5)
        picks = {}

        def chooser(t, candidates):
            picks[t] = int(rng.integers(len(candidates)))
            return picks[t]
        trace, seen, states = self.run_with(chooser)
        prev_raw = trace.initial
        for t, ((raw, candidates), (new_raw, _, _, _)) in enumerate(zip(seen, states)):
            np.testing.assert_array_equal(raw, prev_raw)
            full = candidates[-1]["step"]
            for c in candidates:
                np.testing.assert_array_equal(c["step"], c["alpha"] * full)
                np.testing.assert_array_equal(c["point"], raw + c["step"])
            chosen = candidates[picks[t]]
            self.assertEqual(array_sha256(new_raw), array_sha256(chosen["point"]), "the update is the screened candidate")
            self.assertEqual(trace.alphas[t], chosen["alpha"])
            prev_raw = new_raw
        self.assertEqual(len(seen), 40)
        self.assertEqual([len(c) for _, c in seen], [5] * 40)

    def test_moments_independent_of_alpha(self):
        a, _, sa = self.run_with(lambda t, c: 0, zero_output=False)
        b, _, sb = self.run_with(lambda t, c: len(c) - 1, zero_output=False)
        for (_, _, ma, va), (_, _, mb, vb) in zip(sa, sb):
            np.testing.assert_array_equal(ma, mb)
            np.testing.assert_array_equal(va, vb)
        self.assertEqual(set(a.alphas), {0.0})
        np.testing.assert_array_equal(a.state.raw, a.initial)

    def test_screen_every_h(self):
        config = self.config()
        config["loss_difference_screening"]["query_every_rounds"] = 5
        trace, seen, _ = self.run_with(lambda t, c: 2, config)
        self.assertEqual(len(seen), 8)
        self.assertEqual([r["queried"] for r in trace.receipts], [(t + 1) % 5 == 0 for t in range(40)])
        self.assertEqual(trace.alphas, [0.5 if (t + 1) % 5 == 0 else 1.0 for t in range(40)])

    def test_bad_hook_index(self):
        with self.assertRaises(K.KernelError):
            self.run_with(lambda t, c: 7)


# ---------------------------------------------------------------------------
# Switch isolation (server modules) and the curvature transform
# ---------------------------------------------------------------------------

class Switches(unittest.TestCase):
    rounds = 30

    def base(self):
        c = SC.server_test_config("survey")
        for module in ("short_memory_direction", "output_selection"):
            C.switch(c, module, False)
        return SC.replay_validate(c)

    def fit(self, config, initial=None, **hooks):
        dim = C.model_dimension("mlp", 22, 16)
        initial = mlp_initial(22, 50, zero_output=False) if initial is None else initial
        return K.run_rounds(with_rounds(config, self.rounds), initial, [1.0] * self.rounds, SC.StoredDeltas(synthetic_deltas(self.rounds, dim, 51)), **hooks)

    def test_all_off_is_dp_fedadam(self):
        trace = self.fit(self.base())
        dim = C.model_dimension("mlp", 22, 16)
        deltas = synthetic_deltas(self.rounds, dim, 51)
        w = mlp_initial(22, 50, zero_output=False)
        m, v = np.zeros(dim), np.full(dim, 0.001 ** 2)
        for d in deltas:
            d = d.astype(np.float64)
            m = 0.9 * m + (1 - 0.9) * d
            v = 0.99 * v + (1 - 0.99) * (d * d)
            w = w + 1.0 * (1.6 * (m / (np.sqrt(v) + 0.001)))
        np.testing.assert_array_equal(trace.state.raw, w)
        np.testing.assert_array_equal(trace.delivered, w)

    def test_ema_only_changes_delivery(self):
        off = self.fit(self.base())
        c = self.base()
        C.switch(c, "output_selection", True)
        on = self.fit(c)
        self.assertEqual(off.raw_hashes, on.raw_hashes)
        self.assertFalse(np.array_equal(on.delivered, on.state.raw))
        np.testing.assert_array_equal(off.delivered, off.state.raw)

    def test_screen_full_step_is_neutral(self):
        off = self.fit(self.base())
        c = self.base()
        C.switch(c, "loss_difference_screening", True)
        c["loss_difference_screening"]["query_every_rounds"] = 1
        on = self.fit(SC.replay_validate(c), screen_hook=lambda t, raw, cands: (len(cands) - 1, {}))
        self.assertEqual(off.raw_hashes, on.raw_hashes)

    def test_short_memory_norm_matched(self):
        c = self.base()
        C.switch(c, "short_memory_direction", True)
        trace = self.fit(SC.replay_validate(c))
        off = self.fit(self.base())
        for a, b in zip(trace.receipts, off.receipts):
            self.assertAlmostEqual(a["requested_norm"] / b["requested_norm"], 1.0, delta=1e-12)
        self.assertNotEqual(trace.raw_hashes[-1], off.raw_hashes[-1])

    def test_curvature_identity_metric(self):
        off = self.fit(self.base())
        c = self.base()
        C.switch(c, "curvature_transformation", True)
        c["curvature_transformation"]["zeta"] = 1.0
        dim = C.model_dimension("mlp", 22, 16)
        calls = []
        on = self.fit(SC.replay_validate(c), curvature_hook=lambda raw: (calls.append(1) or np.ones(dim), {"kind": "identity"}))
        np.testing.assert_allclose(on.state.raw, off.state.raw, rtol=1e-12, atol=1e-14)
        self.assertEqual(len(calls), 6)  # refresh 5 over 30 rounds

# ---------------------------------------------------------------------------
# Injection: replay from stored deltas
# ---------------------------------------------------------------------------

class Injection(unittest.TestCase):
    def test_lr_replay(self):
        data = lr_data(9)
        cfg = RECORD_CASES["dp_fedadam"]
        config = SC.config_from_record(cfg, "pima", protocol_clip_norm=1.0)
        x_clients = [np.column_stack((np.asarray(data["roles"][f"client_{k}"]["features"]), np.ones(40 + 13 * k))) for k in range(5)]
        y_clients = [np.asarray(data["roles"][f"client_{k}"]["labels"]) for k in range(5)]
        rng = np.random.default_rng(3)

        def messages(t, w, sigma):
            return [-0.5 * ((expit(x @ w) - y) @ x + rng.normal(size=len(w)) * sigma) / len(y) for x, y in zip(x_clients, y_clients)]
        weights = SC.declared_weights([len(y) for y in y_clients])
        live = K.run_rounds(config, np.zeros(9), [1.3] * 50, SC.LRMessageSource(messages, weights))
        replay = K.run_rounds(config, np.zeros(9), [1.3] * 50, SC.StoredDeltas(live.arrays()["noisy_deltas"]))
        self.assertEqual(live.raw_hashes, replay.raw_hashes)
        self.assertEqual(live.arrays()["noisy_deltas"].dtype, np.float64)

    def test_mlp_secure_sum_keyed_noise_replay(self):
        from fedsift.clients_mlp import MLPClient, mlp_settings
        from uniformsift.secure_aggregation import SecureSumServer, bind_client_keys
        rng = np.random.default_rng(77)
        arrays = []
        for k in range(5):
            n = 60 + 10 * k
            arrays.append((rng.uniform(0, 1, (n, 21)), (rng.random(n) < 0.3).astype(np.float64), np.ones(n, dtype=np.int64)))
        prep = {"numeric_count": 21, "mean": [0.5] * 21, "sd": [0.3] * 21}
        task = dict(run_tag="server-unit", dataset="survey", arm="fedsift", stage="formal", scenario="B0", fold=0,
                    block=0, candidate=0, epsilon=8.0)
        config = SC.server_test_config("survey")
        config["record_clipping"].update(noise_source="keyed", clip_norm=8.0, local_learning_rate=0.03)
        config["arm"] = "fedsift"

        def live_run():
            noises = N.client_noises(task, config)
            clients = [MLPClient.from_arrays(k, "server-session", x, y, roles, preparation=prep, noise=noises[k])
                       for k, (x, y, roles) in enumerate(arrays)]
            bind_client_keys([c.mask_key for c in clients])
            server = SecureSumServer(range(5))
            capacity = sum(c.role_capacity(1) for c in clients)
            source = K.MLPClientsSource(clients, server, mlp_settings(config), capacity, "server-unit")
            return K.run_rounds(config, mlp_initial(22, 7), [2.0] * 50, source)
        first = live_run()
        second = live_run()
        self.assertEqual(first.raw_hashes, second.raw_hashes, "keyed noise makes a live fit repeatable")
        self.assertEqual(first.arrays()["noisy_deltas"].dtype, np.float32)
        replay = K.run_rounds(config, mlp_initial(22, 7), [2.0] * 50, SC.StoredDeltas(first.arrays()["noisy_deltas"]))
        self.assertEqual(first.raw_hashes, replay.raw_hashes)


def lr_defaults():
    """FedSift's configuration on Pima with declared values."""
    c = C.dataset_config("pima")
    C.apply_values(c, {"record_clipping.clip_norm": 1.0, "record_clipping.local_learning_rate": 0.1,
                       "public_initialization.public_l2": 0.01, "server_moments.server_learning_rate": 0.1,
                       "curvature_transformation.zeta": 0.1})
    return C.validate(c, resolved=True)


class Preconditions(unittest.TestCase):
    def test_missing_hooks_refused(self):
        c = lr_defaults()
        src = SC.StoredDeltas(np.zeros((50, 9)))
        with self.assertRaises(K.KernelError):
            K.run_rounds(c, np.zeros(9), [1.0] * 50, src)
        with self.assertRaises(K.KernelError):
            K.run_rounds(c, np.zeros(9), [1.0] * 49, src, curvature_hook=lambda w: (np.eye(9), {}),
                         screen_hook=lambda t, w, c: (0, {}))

    def test_u_config_lr_runs(self):
        c = lr_defaults()
        rng = np.random.default_rng(2)
        trace = K.run_rounds(c, np.zeros(9), [1.0] * 50, SC.StoredDeltas(rng.normal(0, 0.1, (50, 9))),
                             curvature_hook=lambda w: (np.eye(9), {}), screen_hook=lambda t, w, cands: (1, {}))
        self.assertEqual(sum(r["queried"] for r in trace.receipts), 25)
        self.assertFalse(np.array_equal(trace.delivered, trace.state.raw))

