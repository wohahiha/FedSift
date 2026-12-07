"""test_client_partitions: the stratified group folds and the evaluation partitions.

No model is fitted. The evaluation-partition tests read the record ids, labels, groups and predictors of the four
packaged datasets (marked real_data); the partitions are generated in memory from dummy seed roots, and nothing is
written.

Pass conditions:
  stratified   stratified_group_folds keeps groups whole, is deterministic, changes with the seed, and per stratum the
               part sizes (positive records in the positive-containing stratum, records in the negative-only one)
               differ by at most the largest group's count.
  evaluation   for a dummy seed root, evaluation_partitions on all four datasets: each repetition's outer test folds
               partition the records; groups stay whole across test, clients and inner folds; every non-test record
               has a client and an inner fold, every test record none; per stratum fold sizes differ by at most the
               largest group; on Pima/Debrecen every client meets the minimum record, positive and negative counts
               and the B3 client has the 30% positive target share; two calls give identical fingerprints; a second
               dummy root gives different partitions; a malformed root is refused.
"""

import hashlib
import unittest

import numpy as np
import pytest

from fedsift.data import clinical, common, debrecen, partitions, pima, survey

DUMMY_A = hashlib.sha256(b"dummy seed root A (test only)").hexdigest()
DUMMY_B = hashlib.sha256(b"dummy seed root B (test only)").hexdigest()
CACHE = {}


def records(name):
    if name not in CACHE:
        CACHE[name] = {"clinical": clinical, "survey": survey, "pima": pima, "debrecen": debrecen}[name].load()
    return CACHE[name]


def strata_balance(groups, assignment, parts):
    """Max - min part size per stratum (positives in stratum 1, records in stratum 0) and the bound."""
    out = {}
    for stratum in (0, 1):
        sizes = [0] * parts
        biggest = 0
        for g, (n, pos, s) in groups.items():
            if s != stratum:
                continue
            value = pos if stratum == 1 else n
            sizes[assignment[g]] += value
            biggest = max(biggest, value)
        out[stratum] = (max(sizes) - min(sizes), biggest)
    return out


class Stratified(unittest.TestCase):
    def test_properties(self):
        rng = np.random.default_rng(7)
        groups = {}
        for i in range(3000):
            n = int(rng.integers(1, 6))
            pos = int(rng.binomial(n, 0.2))
            groups[f"g{i}"] = (n, pos, 1 if pos else 0)
        a = partitions.stratified_group_folds(groups, 5, "seed-one")
        b = partitions.stratified_group_folds(groups, 5, "seed-one")
        c = partitions.stratified_group_folds(groups, 5, "seed-two")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(set(a), set(groups))
        for stratum, (spread, biggest) in strata_balance(groups, a, 5).items():
            self.assertLessEqual(spread, biggest, stratum)


@pytest.mark.real_data
class EvaluationGenerator(unittest.TestCase):
    def test_malformed_hash(self):
        with self.assertRaises(ValueError):
            partitions.evaluation_partitions(records("pima"), "ABC")
        with self.assertRaises(ValueError):
            partitions.evaluation_partitions(records("pima"), DUMMY_A.upper())

    def test_all_datasets(self):
        for ds in common.DATASETS:
            rec = records(ds)
            parts = partitions.evaluation_partitions(rec, DUMMY_A)
            reps = sorted({p.rep for p in parts}, key=lambda r: -1 if r is None else r)
            self.assertEqual(len(parts), 5 if ds in ("clinical", "survey") else 15, ds)
            table = partitions.group_strata(rec)
            info = {g: (v[1], v[2], v[3]) for g, v in table.items()}
            for rep in reps:
                folds = [p for p in parts if p.rep == rep]
                stacked = np.vstack([p.test for p in folds])
                self.assertTrue(np.all(stacked.sum(axis=0) == 1), f"{ds} rep {rep}")
                assignment = {g: next(p.fold for p in folds if p.test[idx[0]]) for g, (idx, *_r) in table.items()}
                for stratum, (spread, biggest) in strata_balance(info, assignment, 5).items():
                    self.assertLessEqual(spread, biggest, f"{ds} rep {rep} stratum {stratum}")
            for p in parts:
                development = ~p.test
                self.assertTrue(np.all(p.client[development] >= 0) and np.all(p.client[development] < 5), f"{ds} {p.name}")
                self.assertTrue(np.all(p.inner[development] >= 0) and np.all(p.inner[development] < 3), f"{ds} {p.name}")
                self.assertTrue(np.all(p.client[p.test] == -1) and np.all(p.inner[p.test] == -1))
                for idx, *_r in table.values():
                    self.assertEqual(len(set(p.test[idx].tolist())), 1)
                    self.assertEqual(len(set(p.client[idx].tolist())), 1)
                    self.assertEqual(len(set(p.inner[idx].tolist())), 1)
                if ds in ("pima", "debrecen"):
                    for k in range(5):
                        members = development & (p.client == k)
                        self.assertGreaterEqual(int(members.sum()), partitions.MIN_ROWS_PER_CLIENT)
                        self.assertGreaterEqual(int(rec.y[members].sum()), partitions.MIN_POSITIVE_PER_CLIENT)
                        self.assertGreaterEqual(int((1 - rec.y[members]).sum()), partitions.MIN_NEGATIVE_PER_CLIENT)
                    self.assertEqual(p.meta["clients"][f"client_{p.b3_client}"]["target_positive_share"], 0.3)
            again = partitions.evaluation_partitions(rec, DUMMY_A)
            other = partitions.evaluation_partitions(rec, DUMMY_B)
            fa = [partitions.partition_fingerprint(p, rec) for p in parts]
            self.assertEqual(fa, [partitions.partition_fingerprint(p, rec) for p in again], ds)
            self.assertNotEqual(fa, [partitions.partition_fingerprint(p, rec) for p in other], ds)

