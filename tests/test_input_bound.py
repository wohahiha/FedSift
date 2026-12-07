"""test_input_bound: the prepared neural-network inputs stay inside the norm bound on the real Clinical and Survey
data.

Reads the Clinical and Survey model inputs (marked real_data) and builds, for each evaluation fold 0-4 under B0, the
five private client arrays and V_ctrl; no model is fitted and no message is released. The preparation is fitted on
V_ctrl (``public_reference.fit_mlp_preprocessing``).

Pass conditions:
  bound    for every fold and client, every prepared private MLP input has norm <= 5 + 1e-12
           (``MLPClient.check_input_bound`` passes); the same holds under two adversarial preparations (sd 1e-6
           with mean 0, and sd 1e-6 with mean 1)
  refuse   the client refuses a crafted input of norm 5.05 and a non-finite input before any query is counted
"""

import unittest

import numpy as np
import pytest

from fedsift import clients_mlp as MLP
from fedsift import public_reference as reference
from fedsift.constants import EVALUATION_SEED_ROOT
from fedsift.data import assemble, clinical, common, consent, partitions, survey

LIMIT = MLP.INPUT_BOUND + MLP.INPUT_BOUND_TOLERANCE


class Seal:
    def __init__(self, client_id):
        self.client_id = client_id

    def seal(self, integer, query, purpose):
        return integer


class Noise:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def normal(self, dimensions):
        return self.rng.standard_normal(dimensions)


@pytest.mark.real_data
class InputBound(unittest.TestCase):
    def test_folds(self):
        report = {}
        for module in (clinical, survey):
            rec = module.load()
            draw = consent.draw(rec)
            numeric = int(rec.schema["numeric_count"])
            for p in partitions.evaluation_partitions(rec, EVALUATION_SEED_ROOT):
                data = assemble.assemble(rec, p, draw, "B0")
                prep = reference.fit_mlp_preprocessing(data.v_ctrl.x, data.v_ctrl.y, numeric)
                extremes = [prep,
                            dict(prep, mean=[0.0] * numeric, sd=[1e-6] * numeric),
                            dict(prep, mean=[1.0] * numeric, sd=[1e-6] * numeric)]
                worst = 0.0
                for k, c in enumerate(data.clients):
                    roles = np.ones(len(c), dtype=np.int8)
                    for preparation in extremes:
                        client = MLP.MLPClient.from_arrays(k, "t5", c.x, c.y, roles, preparation=preparation,
                                                           noise=Noise(k))
                        client.check_input_bound(1)
                        norms = client.input_norms(1)
                        self.assertLessEqual(float(norms.max()), LIMIT, (rec.dataset, p.name, k))
                        worst = max(worst, float(norms.max()))
                report[(rec.dataset, p.name)] = worst
        self.assertEqual(len(report), 10)

    def test_refusal(self):
        rec = survey.load()
        draw = consent.draw(rec)
        p = partitions.evaluation_partitions(rec, EVALUATION_SEED_ROOT)[0]
        data = assemble.assemble(rec, p, draw, "B0")
        c = data.clients[0]
        prep = reference.fit_mlp_preprocessing(data.v_ctrl.x, data.v_ctrl.y, int(rec.schema["numeric_count"]))
        client = MLP.MLPClient.from_arrays(0, "t5", c.x[:500], c.y[:500], np.ones(500, dtype=np.int8),
                                           preparation=prep, noise=Noise(0))
        client.mask_key = Seal(0)
        feature_count = c.x.shape[1] + 1
        parameters = np.random.default_rng(3).normal(0, 0.1, 16 * feature_count + 17)
        shape = MLP.isotropic_geometry(parameters, feature_count)
        features, labels = client._role_data[1]
        crafted = features.copy()
        crafted[5] *= 5.05 / np.linalg.norm(crafted[5])
        client._role_data[1] = crafted, labels
        with self.assertRaisesRegex(ValueError, "bounded prepared inputs"):
            client.structural_training_message(parameters, shape, 1.0, "q1")
        crafted = features.copy()
        crafted[7, 0] = np.nan
        client._role_data[1] = crafted, labels
        with self.assertRaisesRegex(ValueError, "bounded prepared inputs"):
            client.structural_training_message(parameters, shape, 1.0, "q2")
        self.assertEqual(client.query_counts(), {})

