"""test_consent_sets: the consent sampler on the four datasets (consent scenarios B0, B1+, B1-, B2, B3).

Reads record ids, labels, groups, the declared B2 covariate and the model inputs of the four datasets (no model is
fitted, nothing is released); the tests that read them are marked real_data. Partitions are built in memory from a dummy
seed-root hash.

Pass conditions:
  share     B0 consents round(20%) of the groups of each class stratum, so it is within one group of 20%;
            B1+, B1- and B2 consent K = round(20% of all groups)
  intact    every group has one status per scenario, in the whole dataset and in every partition
            (B2 and B3 included)
  key       the consent key takes no fold argument, and every non-test record of every partition has its group's
            B0 status (same u_g in every fold)
  disjoint  in every partition and scenario B0-B3, V_ctrl, V_sel, the five private client sets and the test fold are
            pairwise disjoint and cover the dataset
  clients   no consented row is in any client array
  union     the exact union over B0-B3 holds Clinical 16,220, Survey 64,697, Pima 221 and Debrecen 307 records, and
            the consent table's CSV has the SHA-256 recorded in constants.CONSENT_TABLE_SHA256
  B3        B3 is a subset of B0 and the B3 client holds no consented record
  intake    the adapter's V_ctrl, V_sel and private client sets equal the reference layer's consent_intake for every
            partition and scenario
"""

import hashlib
import inspect
import unittest

import numpy as np
import pytest

from fedsift import public_reference as reference
from fedsift.constants import CONSENT_NAMESPACE, CONSENT_SPLIT_NAMESPACE, CONSENT_TABLE_SHA256
from fedsift.data import assemble, clinical, common, consent, debrecen, partitions, pima, survey

UNION_RECORDS = {"clinical": 16220, "survey": 64697, "pima": 221, "debrecen": 307}
DUMMY = hashlib.sha256(b"dummy seed root for test_consent_sets").hexdigest()
LOADERS = {"clinical": clinical, "survey": survey, "pima": pima, "debrecen": debrecen}
STATE = {}


def state(ds):
    if ds not in STATE:
        rec = LOADERS[ds].load()
        STATE[ds] = (rec, consent.draw(rec), partitions.evaluation_partitions(rec, DUMMY))
    return STATE[ds]


class ConsentSampler(unittest.TestCase):
    def test_key_has_no_fold(self):
        self.assertEqual(list(inspect.signature(consent.build_groups).parameters), ["dataset", "records"])
        self.assertEqual(consent.CONSENT_NS, CONSENT_NAMESPACE)
        self.assertEqual(consent.SPLIT_NS, CONSENT_SPLIT_NAMESPACE)

    @pytest.mark.real_data
    def test_datasets(self):
        for ds in common.DATASETS:
            with self.subTest(dataset=ds):
                rec, draw, parts = state(ds)
                self.assertEqual(hashlib.sha256(consent.table_csv(rec, draw)).hexdigest(), CONSENT_TABLE_SHA256[ds])
                # share
                n_g = draw.info["groups_by_stratum"]
                for s in (0, 1):
                    k = sum(1 for g in draw.members["B0"] if draw.groups[g]["stratum"] == s)
                    self.assertEqual(k, common.round_half_up_share(n_g[s]))
                    self.assertLessEqual(abs(k - 0.2 * n_g[s]), 0.5)
                K = common.round_half_up_share(n_g[0] + n_g[1])
                for name in ("B1+", "B1-", "B2"):
                    self.assertEqual(len(draw.members[name]), K, name)
                # union
                union_records = sum(draw.groups[g]["n"] for g in draw.union)
                self.assertEqual(union_records, UNION_RECORDS[ds])
                # intact in the whole dataset
                for name in consent.DRAWN:
                    status = draw.record_status(rec, name)
                    per_group = {}
                    for g, st in zip(rec.groups, status):
                        per_group.setdefault(g, set()).add(st)
                    self.assertTrue(all(len(v) == 1 for v in per_group.values()), name)
                    self.assertEqual(set(draw.roles[name]), draw.members[name])
                self._partitions(rec, draw, parts, ds)

    def _partitions(self, rec, draw, parts, ds):
        table = reference.consent_table_from_draw(rec, draw)
        b0 = draw.record_status(rec, "B0")
        for p in parts:
            development = ~p.test
            np.testing.assert_array_equal(assemble.record_status(rec, p, draw, "B0")[development], b0[development])
            for scenario in consent.SCENARIOS:
                data = assemble.assemble(rec, p, draw, scenario)
                sets = [set(data.v_ctrl.row_ids.tolist()), set(data.v_sel.row_ids.tolist()),
                        set(data.test.row_ids.tolist())] + [set(c.row_ids.tolist()) for c in data.clients]
                self.assertEqual(sum(len(s) for s in sets), rec.n, (ds, p.name, scenario))
                self.assertEqual(len(set().union(*sets)), rec.n, (ds, p.name, scenario))
                consented = sets[0] | sets[1]
                for c in data.clients:
                    self.assertFalse(consented & set(c.row_ids.tolist()))
                per_group = {}
                for g, st in zip(rec.groups, data.status):
                    per_group.setdefault(g, set()).add(st)
                self.assertTrue(all(len(v) == 1 for v in per_group.values()), (ds, p.name, scenario))
                if scenario == "B3":
                    self.assertEqual(data.counts()["consented_per_client"][p.b3_client], 0)
                    self.assertTrue(consented <= {int(r) for r in rec.row_ids[(b0 != "private") & development]})
                # cross-check with the reference layer's consent intake
                rows = rec.row_ids[development]
                intake = reference.consent_intake(table, scenario, rows, p.client[development],
                                                  b3_client=p.b3_client if scenario == "B3" else None)
                np.testing.assert_array_equal(intake.v_ctrl, np.sort(data.v_ctrl.row_ids))
                np.testing.assert_array_equal(intake.v_sel, np.sort(data.v_sel.row_ids))
                for k in range(5):
                    np.testing.assert_array_equal(intake.private_by_client[k], np.sort(data.clients[k].row_ids))

    @pytest.mark.real_data
    def test_evaluation_key_independence(self):
        for ds in ("pima", "clinical"):
            rec, draw, _ = state(ds)
            b0 = draw.record_status(rec, "B0")
            part = partitions.evaluation_partitions(rec, DUMMY)[0]
            development = ~part.test
            np.testing.assert_array_equal(assemble.record_status(rec, part, draw, "B0")[development], b0[development])
            data = assemble.assemble(rec, part, draw, "B0")
            consented = set(data.v_ctrl.row_ids.tolist()) | set(data.v_sel.row_ids.tolist())
            for c in data.clients:
                self.assertFalse(consented & set(c.row_ids.tolist()))

