"""test_inner_combine: the Pima/Debrecen inner-fold combine of the configuration search.

Pass conditions:
  * recorded values: on the synthetic inner-fold prediction arrays of tests/data/inner_cv_reference.json.gz (two
    cases of the Pima and Debrecen inner-validation sizes, 8 candidates x 3 inner folds x 1 seed, one exact tie,
    clipped probabilities 0 and 1, tied scores), search.pooled_oof_metrics gives log loss, AP, AUROC, Brier and
    communication bitwise equal (float.hex) to the recorded aggregate metrics, search.select_candidate picks the
    recorded first candidate, and ordering every candidate by search.selection_key gives the recorded order;
  * pooling: the combine of three folds differs from the mean of per-fold rank metrics on these arrays (so the test
    can tell the two rules apart) and its log loss equals the log loss of the concatenated rows;
  * failures: an inner fit with a non-finite reported score or probability, or a candidate whose pooled rows fail
    the checks (one class only, overlapping row ids), leaves the search without a selection (InnerSearchFailure
    carrying the rows), while every fit still runs;
  * the evaluation campaigns name this combine (execution.INNER_COMBINE) and run_campaign has no combine default.
"""

import gzip
import inspect
import json
import math
import unittest
from pathlib import Path

from fedsift import search as SE

REFERENCE = Path(__file__).resolve().parent / "data" / "inner_cv_reference.json.gz"
FIELDS = (("score", "log_loss"), ("ap", "average_precision"), ("auroc", "auroc"), ("brier", "brier_score"),
          ("communication", "communication_bytes"))


def load_reference():
    return json.loads(gzip.decompress(REFERENCE.read_bytes()).decode("utf-8"))


def rows_of(candidate):
    return [dict(validation=(f["row_ids"], f["labels"], [float.fromhex(h) for h in f["probability_hex"]]),
                 communication=f["communication_bytes"], failure=None) for f in candidate["folds"]]


def check_against(test, cases, expected_cases):
    for case, expected in zip(cases, expected_cases):
        rows = []
        for index, cand in enumerate(case["candidates"]):
            got = SE.pooled_oof_metrics(rows_of(cand))
            want = expected["aggregate_metric_hex"][cand["candidate_id"]]
            for ours, theirs in FIELDS:
                test.assertEqual(float(got[ours]).hex(), want[theirs], (case["name"], cand["candidate_id"], ours))
            rows.append(dict(index=index, **got))
        ids = [c["candidate_id"] for c in case["candidates"]]
        test.assertEqual(ids[SE.select_candidate(rows)], expected["order"][0])
        test.assertEqual([ids[r["index"]] for r in sorted(rows, key=SE.selection_key)], expected["order"])


class RecordedValues(unittest.TestCase):
    def test_recorded_values(self):
        data = load_reference()
        check_against(self, data["cases"], data["expected"])

    def test_pooling_is_not_a_fold_mean(self):
        # log loss and Brier are record means, so with equal fold sizes their pooled value can equal the fold
        # mean; AP and AUROC are rank metrics and tell the two rules apart
        cand = load_reference()["cases"][0]["candidates"][0]
        rows = rows_of(cand)
        metrics = SE.pooled_oof_metrics(rows)
        for name in ("ap", "auroc"):
            per_fold = [SE.pooled_oof_metrics([r])[name] for r in rows]
            self.assertNotEqual(metrics[name].hex(), (math.fsum(per_fold) / 3).hex(), name)
        pooled = metrics["score"]
        ids, ys, ps = [], [], []
        for r in rows:
            ids += r["validation"][0]
            ys += r["validation"][1]
            ps += r["validation"][2]
        self.assertEqual(pooled.hex(), SE._log_loss(ys, ps).hex())


class Failures(unittest.TestCase):
    def search(self, change):
        cases = load_reference()["cases"][0]["candidates"][:3]
        calls = []

        def run_inner(index, inner):
            calls.append((index, inner))
            row = rows_of(cases[index])[inner]
            return change(index, inner, row) or row

        with self.assertRaises(SE.InnerSearchFailure) as caught:
            SE.run_inner_cv_search(3, (0, 1, 2), run_inner, SE.pooled_oof_metrics)
        self.assertEqual(len(calls), 9)
        self.assertEqual(len(caught.exception.rows), 3)
        return caught.exception

    def test_nonfinite_reported_score(self):
        e = self.search(lambda i, f, r: dict(r, score=float("nan")) if (i, f) == (1, 0) else None)
        self.assertIsNone(e.rows[1]["score"])
        self.assertTrue([r for r in e.inner_rows if r["failed"]])

    def test_failed_fit(self):
        self.search(lambda i, f, r: dict(r, failure={"error": "x"}, validation=None) if (i, f) == (2, 2) else None)

    def test_pooled_rows_fail_checks(self):
        def one_class(i, f, r):
            if i == 0:
                ids, ys, ps = r["validation"]
                return dict(r, validation=(ids, [0] * len(ys), ps))
        e = self.search(one_class)
        self.assertIsNone(e.rows[0]["score"])
        self.search(lambda i, f, r: dict(r, validation=([0] * len(r["validation"][0]),) + r["validation"][1:])
                    if i == 2 else None)

    def test_nonfinite_probability_rejected(self):
        with self.assertRaises(SE.SearchError):
            SE.pooled_oof_metrics([dict(validation=([0, 1], [0, 1], [0.2, float("nan")]), communication=None)])


class CampaignNamesTheCombine(unittest.TestCase):
    def test_definition(self):
        from fedsift import execution as CA
        self.assertEqual(CA.INNER_COMBINE, "fedsift.search:pooled_oof_metrics")
        self.assertNotIn("combine_entry", inspect.signature(CA.run_campaign).parameters)
        self.assertFalse(hasattr(CA, "mean_inner_fields"))

