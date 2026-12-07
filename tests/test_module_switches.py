"""test_module_switches: every FedSift module switched on and off alone.

Synthetic inputs only: Survey-shaped MLP (22 inputs, d = 369) and Pima-shaped LR (d = 9) with stored released deltas
(server_configs.StoredDeltas), a synthetic V_ctrl for the curvature and screening hooks (public_reference.CurvatureHook,
screen.ScreenHook) and synthetic LR clients for the client weight decay. Stored deltas make the moments a function of
the deltas alone, so each module's own quantity can be separated from the rest.

Base configuration "all-off": the comparators' starting values with every FedSift server module off (short-memory
direction, curvature transformation, loss-difference screening, output selection) and a declared server rate, checked
field by field and by the server's rules. Each case switches one module on. "Same" means byte-identical float64
buffers.

Pass conditions:
  short-memory direction   m, v and shadow are the same as all-off in every round; the requested step norm equals
                           all-off's within rtol 1e-12 in every round (norm matching); the raw trajectory differs.
  curvature transformation m, v, shadow the same; the curvature transform's parent norm equals all-off's requested
                           norm (rtol 1e-12) and the applied step keeps it (rtol 1e-9, length 'preserve'); some round
                           has cosine < 1 - 1e-9; the metric is rebuilt at rounds 1, 6, ..., 46 (refresh 5).
  screening                m, v, shadow the same; alpha = 1 on every non-query round; queries at rounds 5, 10, ...,
                           50; some alpha < 1.
  output selection         the raw iterate is the same as all-off in every round; the delivered model is the EMA and
                           differs from the raw iterate.
  noise schedule           the server settings are equal with the schedule on and off; with the same sigmas and
                           deltas the traces are the same; the zCDP formal schedules differ (two-phase vs constant)
                           and each spends at most the formal budget (Survey, epsilon 8).
  public initialization    the server settings are equal; public initialization changes the initial point; from the
                           same initial point the traces are the same.
  output-weight scaling    (MLP) the server settings are equal; only the client mechanism (mlp_settings) changes.
  client weight decay      (LR) the server settings are equal; the round-1 released delta changes by exactly the
                           weight-decay term -eta_l * lambda * r (bias excluded).
  server rule              FedYogi instead of FedAdam: m the same in every round, v differs.
  all-off = full-step control: arm_config(dataset, 'full-step-control') equals the all-off configuration in every
                           field except the arm name, the server settings are equal and the traces are the same (MLP,
                           LR).
"""

import copy
import hashlib
import unittest

import numpy as np
from uniformsift import models
from uniformsift.preprocessing import transform_features

from fedsift import clients_lr as LR
from fedsift import clients_mlp as MLP
from fedsift import config as C
from fedsift import kernel as K
from fedsift import public_reference as R
from fedsift import server as S
from fedsift.accounting import zcdp
import server_configs as SC

MODEL = "mlp16_tanh"
SERVER_MODULES = ("short_memory_direction", "curvature_transformation", "loss_difference_screening", "output_selection")
ROUNDS = 50


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


replay_validate = SC.replay_validate   # these configurations switch single sections, so no arm rule applies


def all_off(dataset):
    c = C.dataset_config(dataset)
    del c["output_selection"]["output"]
    C.apply_values(c, C.COMPARATOR_START_VALUES)
    for module in SERVER_MODULES:
        C.switch(c, module, False)
    c["server_moments"].update(server_learning_rate=0.4 if dataset == "survey" else 0.1, server_learning_rate_source="declared",
                   server_learning_rate_grid=None)
    c["record_clipping"].update(noise_source="injected", clip_norm=1.0, local_learning_rate=0.5)
    c["public_initialization"]["public_l2"] = 0.01
    c["curvature_transformation"].update(zeta=1.0, mode="eigen", refresh=5)
    return replay_validate(c)


def with_module(dataset, module, **fields):
    c = copy.deepcopy(all_off(dataset))
    C.switch(c, module, True)
    c[module].update(fields)
    return replay_validate(c)


class Fixture:
    def __init__(self, kind):
        rng = np.random.default_rng([2026111009, len(kind)])
        if kind == "mlp":
            self.dataset = "survey"
            raw = np.zeros((400, 21), dtype=np.float32)
            raw[:, :7] = rng.integers(0, 13, (400, 7)) / 12
            raw[:, 7:] = rng.uniform(size=(400, 14)) < 0.3
            mean, sd = rng.uniform(0.2, 0.6, 7), rng.uniform(0.1, 0.3, 7)
            self.x = transform_features(raw, 7, mean, sd)
            self.y = (rng.uniform(size=400) < 0.15 + 0.4 * raw[:, 0]).astype(np.int64)
            self.d = C.model_dimension("mlp", 22, 16)
            self.deltas = (rng.normal(0, 0.03, (ROUNDS, self.d)) + 0.004).astype(np.float32)
            self.initial = models.initialize_parameters(22, MODEL, 0.15, 77, "paired_nonzero")
            self.zero_output = models.initialize_parameters(22, MODEL, 0.15, 77, "zero_output")
        else:
            self.dataset = "pima"
            self.x = np.column_stack([rng.normal(0, 1, (61, 8)), np.ones(61)])
            self.y = (rng.uniform(size=61) < 0.35).astype(np.int64)
            self.y[:2] = (0, 1)
            self.x[self.y == 1, :8] += 0.6
            self.d = 9
            self.deltas = rng.normal(0, 0.05, (ROUNDS, self.d))
            self.initial = np.r_[np.zeros(8), -0.6]
        self.kind = kind
        self.arrays = R.ReferenceArrays(kind, self.x, self.y, self.x[:10], self.y[:10], np.arange(len(self.y)), np.arange(10))

    def run(self, config, initial=None, sigmas=None):
        hooks = R.reference_hooks(config, self.arrays)
        states = []
        trace = K.run_rounds(config, self.initial if initial is None else initial, sigmas or [1.0] * ROUNDS,
                             SC.StoredDeltas(self.deltas), observer=lambda t, s, r: states.append(
                                 dict(raw=sha(s.raw), ema=sha(s.ema), m=sha(s.m), v=sha(s.v), shadow=sha(s.shadow),
                                      m_array=s.m.copy())), **hooks)
        trace.states = states
        return trace


FIXTURES = {}


def fixture(kind):
    if kind not in FIXTURES:
        FIXTURES[kind] = Fixture(kind)
    return FIXTURES[kind]


class SwitchMatrix(unittest.TestCase):
    def same(self, a, b, keys=("m", "v", "shadow")):
        for t, (x, y) in enumerate(zip(a.states, b.states)):
            for key in keys:
                self.assertEqual(x[key], y[key], f"{key} differs in round {t + 1}")

    def test_short_memory(self):
        for kind in ("mlp", "lr"):
            f = fixture(kind)
            off, on = f.run(all_off(f.dataset)), f.run(with_module(f.dataset, "short_memory_direction", coefficient=0.5))
            self.same(on, off)
            for x, y in zip(on.receipts, off.receipts):
                self.assertTrue(np.isclose(x["requested_norm"], y["requested_norm"], rtol=1e-12, atol=0))
            self.assertNotEqual(on.states[-1]["raw"], off.states[-1]["raw"])

    def test_curvature(self):
        for kind in ("mlp", "lr"):
            f = fixture(kind)
            off, on = f.run(all_off(f.dataset)), f.run(with_module(f.dataset, "curvature_transformation"))
            self.same(on, off)
            cosines = []
            for t, (x, y) in enumerate(zip(on.receipts, off.receipts)):
                info = x["curvature"]
                self.assertTrue(np.isclose(info["parent_norm"], y["requested_norm"], rtol=1e-12, atol=0), f"round {t + 1}")
                self.assertTrue(np.isclose(x["step_norm"], info["parent_norm"], rtol=1e-9, atol=0), f"round {t + 1}")
                cosines.append(info["cosine"])
            self.assertLess(min(cosines), 1 - 1e-9)
            self.assertEqual([r["round"] for r in on.curvature_receipts], list(range(1, ROUNDS + 1, 5)))

    def test_screen(self):
        for kind in ("mlp", "lr"):
            f = fixture(kind)
            off, on = f.run(all_off(f.dataset)), f.run(with_module(f.dataset, "loss_difference_screening", query_every_rounds=5))
            self.same(on, off)
            queried = [r["round"] for r in on.receipts if r["queried"]]
            self.assertEqual(queried, list(range(5, ROUNDS + 1, 5)))
            for r in on.receipts:
                if not r["queried"]:
                    self.assertEqual(r["alpha"], 1.0)
            self.assertLess(min(on.alphas), 1.0, kind)
            self.assertEqual(set(off.alphas), {1.0})

    def test_ema(self):
        for kind in ("mlp", "lr"):
            f = fixture(kind)
            off, on = f.run(all_off(f.dataset)), f.run(with_module(f.dataset, "output_selection", coefficient=0.9))
            self.same(on, off, keys=("raw", "m", "v", "shadow"))
            self.assertEqual(sha(on.delivered), sha(on.state.ema))
            self.assertNotEqual(sha(on.delivered), sha(on.state.raw))
            self.assertEqual(sha(off.delivered), sha(off.state.raw))

    def test_schedule_and_initialization(self):
        for kind in ("mlp", "lr"):
            f = fixture(kind)
            base = all_off(f.dataset)
            c_noise = copy.deepcopy(base)
            C.switch(c_noise, "noise_schedule", False)
            replay_validate(c_noise)
            c_init = copy.deepcopy(base)
            C.switch(c_init, "public_initialization", False)
            replay_validate(c_init)
            for other in (c_noise, c_init):
                self.assertEqual(S.ServerSettings.from_config(other), S.ServerSettings.from_config(base))
                self.same(f.run(other), f.run(base), keys=("raw", "ema", "m", "v", "shadow"))
            seed = 77 if kind == "mlp" else None
            arrays = f.arrays
            if kind == "mlp":
                arrays = R.ReferenceArrays("mlp", f.x, f.y, f.x[:10], f.y[:10], np.arange(len(f.y)), np.arange(10),
                                           R.fit_mlp_preprocessing(np.zeros((4, 21), dtype=np.float32) + 0.5,
                                                                   np.array([0, 1, 0, 1]), 7))
            w_on, info = R.initial_parameters(base, arrays, seed)
            w_off, _ = R.initial_parameters(c_init, arrays, seed)
            self.assertNotEqual(sha(w_on), sha(w_off))
            self.assertIn(info["status"], ("complete", "fallback"))
        survey = all_off("survey")
        constant = copy.deepcopy(survey)
        C.switch(constant, "noise_schedule", False)
        two = zcdp.fit_plan(survey)
        one = zcdp.fit_plan(constant)
        self.assertNotEqual(two["sigmas"], one["sigmas"])
        self.assertEqual(len(set(two["sigmas"])), 2)
        self.assertLessEqual(two["spend"], two["budget"]["formal_budget"])
        self.assertLessEqual(one["spend"], one["budget"]["formal_budget"])

    def test_client_mechanisms(self):
        base = all_off("survey")
        structural = copy.deepcopy(base)
        C.switch(structural, "output_weight_scaling", True)
        replay_validate(structural)
        self.assertEqual(S.ServerSettings.from_config(structural), S.ServerSettings.from_config(base))
        self.assertNotEqual(MLP.mlp_settings(structural)["mechanism"], MLP.mlp_settings(base)["mechanism"])
        pima = all_off("pima")
        decay = copy.deepcopy(pima)
        decay["client_weight_decay"].update(on=True, lam=0.03)
        replay_validate(decay)
        self.assertEqual(S.ServerSettings.from_config(decay), S.ServerSettings.from_config(pima))
        rng = np.random.default_rng(5)
        clients = [LR.LRClient(k, np.column_stack([rng.normal(0, 1, (40, 8)), np.ones(40)]),
                               (rng.uniform(size=40) < 0.3).astype(int), 40) for k in range(5)]
        pima["record_clipping"]["noise_source"] = decay["record_clipping"]["noise_source"] = "unscoped"
        noise = LR.LRNoise("unscoped", dimension=9, rounds=1, clients=5,
                           scope={"dataset": "pima", "fold": 0, "inner": 0, "seed": 1})
        w = rng.normal(0, 0.3, 9)
        d_off, _ = LR.aggregate_round(clients, w, LR.lr_settings(pima), 2.0, 1, noise)
        d_on, _ = LR.aggregate_round(clients, w, LR.lr_settings(decay), 2.0, 1, noise)
        expected = LR.weight_decay(d_off.copy(), w, 0.5, 0.03)
        self.assertEqual(sha(d_on), sha(expected))
        self.assertNotEqual(sha(d_on), sha(d_off))

    def test_server_rule(self):
        for kind in ("mlp", "lr"):
            f = fixture(kind)
            adam = f.run(all_off(f.dataset))
            yogi_config = copy.deepcopy(all_off(f.dataset))
            yogi_config["server_moments"]["rule"] = "fedyogi"
            yogi = f.run(replay_validate(yogi_config))
            self.same(yogi, adam, keys=("m",))
            self.assertNotEqual(yogi.states[-1]["v"], adam.states[-1]["v"])

    def test_all_off_equals_full_step_control(self):
        for kind in ("mlp", "lr"):
            f = fixture(kind)
            off = all_off(f.dataset)
            dp = C.arm_config(f.dataset, "full-step-control", {
                "server_moments.server_learning_rate": off["server_moments"]["server_learning_rate"], "server_moments.server_learning_rate_source": "declared",
                "server_moments.server_learning_rate_grid": None, "record_clipping.noise_source": "injected", "record_clipping.clip_norm": 1.0,
                "record_clipping.local_learning_rate": 0.5, "public_initialization.public_l2": 0.01, "curvature_transformation.zeta": 1.0})
            self.assertEqual(dp["arm"], "full-step-control")
            self.assertEqual(dict(off, arm=None), dict(dp, arm=None))
            self.assertEqual(S.ServerSettings.from_config(dp), S.ServerSettings.from_config(off))
            a, b = f.run(off), f.run(dp)
            self.same(a, b, keys=("raw", "ema", "m", "v", "shadow"))
            self.assertEqual(a.alphas, b.alphas)
            self.assertEqual(sha(a.delivered), sha(b.delivered))

