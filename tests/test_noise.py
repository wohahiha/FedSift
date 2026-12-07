"""test_noise: keyed neural-network noise, the secure sum and the noise schedules.

Pass conditions:
  * keyed noise: the same key gives the same draws; successive draws of one stream differ; keys that differ in arm,
    client, block, stage, candidate or epsilon give different draws; each arm keys its streams with its own noise
    owner (constants.NOISE_OWNER) and an unknown arm has none; the first 11 normals of stream ['unit'] equal
    UniformSift's Gaussian transform of the same uniform bits (recorded in
    tests/data/uniformsift_reference_outputs.json.gz); over 2,000,000 draws the mean lies within 0.005 and the variance
    within 0.005 of 0 and 1; a keyed privatize_sum is repeatable;
  * secure sum: the pairwise masks cancel, so the aggregate equals the plain integer sum;
  * schedules: the boundary is 20 of 50 under both boundary rules at r = 0.4 and the rules differ where they should
    (r = 0.25: round 12, ceil 13); scaled_sigmas equals base * factor[t >= boundary]; the constant schedule equals
    UniformSift's noise_multiplier.
"""

import gzip
import json
import math
import unittest
from pathlib import Path

import numpy as np

from fedsift import config as C, noise as N, schedule as SCH
from fedsift.constants import NOISE_OWNER
from uniformsift.privacy import noise_multiplier, rho_for_epsilon
from uniformsift.secure_aggregation import privatize_sum

TASK = dict(run_tag="noise-test", dataset="clinical", arm="fedsift", stage="formal", scenario="B0", fold=0,
            block=3, candidate=1, epsilon=8.0)


def cfg(arm="fedsift", stream="independent"):
    c = C.arm_config("clinical", "fedsift", validate_result=False)
    c["arm"] = arm
    c["record_clipping"]["noise_stream"] = stream
    return c


class KeyedNoise(unittest.TestCase):
    def draws(self, task=TASK, config=None, client=0, n=3, dim=4417):
        stream = N.KeyedGaussianNoise(N.noise_key(task, config or cfg(), client))
        return [stream.normal(dim) for _ in range(n)]

    def test_repeatable_and_distinct(self):
        a, b = self.draws(), self.draws()
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(a[0], a[1]))
        base = self.draws(n=1)[0]
        variants = [dict(TASK, block=4), dict(TASK, candidate=2), dict(TASK, epsilon=4.0), dict(TASK, fold=1)]
        for task in variants:
            self.assertFalse(np.array_equal(base, self.draws(task=task, n=1)[0]), task)
        self.assertFalse(np.array_equal(base, self.draws(client=1, n=1)[0]))
        other = dict(TASK, arm="dp-fedadam")
        self.assertFalse(np.array_equal(base, self.draws(task=other, config=cfg("dp-fedadam"), n=1)[0]))

    def test_owner_per_arm(self):
        base = self.draws(n=1)[0]
        for arm in ("fedsift-no-screening", "dp-fedadam", "full-step-control"):
            other = self.draws(task=dict(TASK, arm=arm), config=cfg(arm), n=1)[0]
            self.assertFalse(np.array_equal(base, other), arm)
        self.assertEqual(N.noise_key(TASK, cfg(), 0)[1], NOISE_OWNER["fedsift"])
        with self.assertRaises(ValueError):
            N.noise_key(dict(TASK, arm="no-such-arm"), cfg("no-such-arm"), 0)

    def test_task_must_match_config(self):
        with self.assertRaises(ValueError):
            N.noise_key(dict(TASK, dataset="survey"), cfg(), 0)
        c = cfg()
        c["record_clipping"]["noise_source"] = "os_entropy"
        with self.assertRaises(ValueError):
            N.noise_key(TASK, c, 0)

    def test_uniformsift_transform(self):
        recorded = json.loads(gzip.decompress((Path(__file__).resolve().parent / "data" / "uniformsift_reference_outputs.json.gz").read_bytes()))
        want = np.asarray(recorded["gaussian_transform_unit_11"], dtype=np.float64)
        np.testing.assert_array_equal(N.KeyedGaussianNoise(["unit"]).normal(11), want)

    def test_moments(self):
        stream = N.KeyedGaussianNoise(["moments"])
        x = np.concatenate([stream.normal(100000) for _ in range(20)])
        self.assertLess(abs(float(x.mean())), 0.005)
        self.assertLess(abs(float(x.var()) - 1), 0.005)

    def test_privatize_sum_repeatable(self):
        value = np.linspace(-1, 1, 50)
        a = privatize_sum(value, 1.0, 2.0, N.KeyedGaussianNoise(["ps"]))[0]
        b = privatize_sum(value, 1.0, 2.0, N.KeyedGaussianNoise(["ps"]))[0]
        np.testing.assert_array_equal(a, b)


class TwoPhase(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(SCH.boundary(50, 0.4, "round"), 20)
        self.assertEqual(SCH.boundary(50, 0.4, "ceil"), 20)
        self.assertEqual(SCH.boundary(50, 0.25, "round"), 12)
        self.assertEqual(SCH.boundary(50, 0.25, "ceil"), 13)
        with self.assertRaises(ValueError):
            SCH.boundary(50, 0.999, "ceil")

    def test_scaled_matches_reference_form(self):
        base = 3.217
        got = SCH.scaled_sigmas(base, 50, 0.4, 1.4177, 0.7048)
        boundary = math.ceil(50 * 0.4)
        want = [base * (1.4177, 0.7048)[int(t >= boundary)] for t in range(50)]
        self.assertEqual(got, want)

    def test_constant(self):
        rho = 0.5 * rho_for_epsilon(4.0)
        self.assertEqual(SCH.zcdp_constant_sigmas(20, 80, rho), [noise_multiplier(80, rho)] * 20)
        c = C.for_stage(C.arm_config("clinical", "fedsift"), "search")
        self.assertEqual(SCH.zcdp_sigmas_for_config(c, rho, queries=80), [noise_multiplier(80, rho)] * 20)


class SecureSum(unittest.TestCase):
    def test_masks_cancel(self):
        """The pairwise masks cancel: the masked aggregate equals the plain integer sum, decoded at 2**-24."""
        from uniformsift.privacy import FIXED_POINT_SCALE
        from uniformsift.secure_aggregation import ClientMaskKey, SecureSumServer, bind_client_keys
        rng = np.random.default_rng(20261206)
        values = [rng.integers(-2 ** 40, 2 ** 40, size=13, dtype=np.int64) for _ in range(5)]
        keys = [ClientMaskKey(k, "session") for k in range(5)]
        bind_client_keys(keys)
        messages = [key.seal(v, "q0", "training") for key, v in zip(keys, values)]
        self.assertTrue(all(not np.array_equal(m.payload.view(np.int64), v) for m, v in zip(messages, values)))
        total = SecureSumServer(range(5)).aggregate(messages, "q0", "training")
        np.testing.assert_array_equal(total, np.sum(values, axis=0).astype(np.float64) / FIXED_POINT_SCALE)

