"""test_rosters: the Pima/Debrecen candidate rosters (resources/schedules/rosters_pima_debrecen.json).

The rosters are design inputs only: 48 candidates per arm and dataset, generated once on Linux (glibc), because the
design maps the log-scale local learning rate with math.log and math.exp, whose last bit depends on the C library.
UniformSift's own roster parameters, the reference for the Uniform Sift rows, are read from
tests/data/uniformsift_reference_outputs.json.gz.

Pass conditions:
  file       the file's payload matches its SHA-256; every arm on both datasets holds 48 distinct candidates, rows
             0-47 in order; the comparators' rosters give 48 distinct effective configurations (native_roster).
  uniform    the Uniform Sift roster lists UniformSift's own full_grid_search_48 protocol values and its rows keep the
             protocol C 1.0, no weight decay and no schedule; its parameters equal UniformSift's own
             build_rosters['uniform_sift'] except the log-scale learning rate, by at most one unit in the last place.
  entry      The FedSift roster varies only eta_l and eta_s; every candidate holds FedSift's beta1 0.9, beta2 0.99,
             tau 0.001, two-phase (0.4, 1.35, 0.85), kappa 0, z 1.645, h 5.
  local      Row r of every arm carries the same clip, lambda and public_l2 (Uniform Sift keeps its
             protocol C 1.0 and no weight decay); zeta only on FedSift arms; values in the paper's sets.
"""

import gzip
import hashlib
import json
import math
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]

from fedsift import config as C
from fedsift import search as SE

LOG_PATH = ("local_optimizer", "learning_rate")
LOCAL_CLIPS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
LOCAL_L2 = (0.0, 0.0001, 0.001, 0.01, 0.03, 0.1)
LOCAL_PUBLIC_L2 = (0.0001, 0.001, 0.01, 0.1)
LOCAL_ZETA = (0.1, 1.0, 10.0)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


# one arm per roster row set: FedSift (and its ablations), the controls, FedAvg and the four comparators
ROSTER_ARMS = ("fedsift", "full-step-control", "min-public-loss-control", "fedavg", "dp-fedavg", "dp-fedadam",
               "dp-fedyogi", "uniform-sift")


def roster_arms(dataset):
    assert {SE.ROSTER_KEY[a] for a in ROSTER_ARMS} <= set(SE.load_rosters()["rosters"][dataset])
    return sorted(ROSTER_ARMS)


def leaf_differences(a, b, path=()):
    if isinstance(a, dict):
        if set(a) != set(b):
            return [(path, a, b)]
        return [d for k in a for d in leaf_differences(a[k], b[k], path + (k,))]
    if isinstance(a, list):
        if len(a) != len(b):
            return [(path, a, b)]
        return [d for x, y in zip(a, b) for d in leaf_differences(x, y, path)]
    return [] if a == b else [(path, a, b)]


class Rosters(unittest.TestCase):
    def test_roster_file(self):
        record = SE.load_rosters()
        self.assertEqual(record["count"], 48)
        self.assertEqual(sorted(record["rosters"]["pima"]), sorted(set(SE.ROSTER_KEY.values())))
        for ds in ("pima", "debrecen"):
            for arm in C.NATIVE_ARMS:
                self.assertEqual(len(SE.native_roster(ds, arm)), 48)
                self.assertEqual(SE.native_roster_rows_read(ds, arm), 48)
            for arm in roster_arms(ds):
                entries = SE.roster(ds, arm)
                self.assertEqual([e["row"] for e in entries], list(range(48)))
                self.assertEqual(len({digest(e["parameters"]) for e in entries}), 48)

    def test_uniformsift_space(self):
        recorded = json.loads(gzip.decompress((PKG / "tests/data/uniformsift_reference_outputs.json.gz").read_bytes()))
        protocol = recorded["pima_protocol"]
        for key in ("candidate_count", "step_candidates", "clip_norm"):
            self.assertEqual(SE.UNIFORMSIFT_PIMA_PROTOCOL[key], protocol[key], key)
        own = recorded["roster_parameters"]
        self.assertEqual(len(own), 48)
        for ds in ("pima", "debrecen"):
            for path, a, b in leaf_differences([e["parameters"] for e in SE.roster(ds, "uniform-sift")], own):
                self.assertEqual(path, LOG_PATH, f"{ds}: {path}")
                self.assertLessEqual(abs(a - b), math.ulp(max(abs(a), abs(b))), f"{ds}: {a} {b}")
            for e in SE.roster(ds, "uniform-sift"):
                o = SE.roster_overrides(ds, "uniform-sift", e)
                self.assertEqual((o["record_clipping.clip_norm"], o["client_weight_decay.on"], o["noise_schedule.on"]), (1.0, False, False))

    def test_fedsift_entry(self):
        for ds in ("pima", "debrecen"):
            entries = SE.roster(ds, "fedsift")
            self.assertEqual(entries, SE.roster(ds, "fedsift-no-init-no-curvature"))
            for e in entries:
                p = e["parameters"]
                self.assertEqual((p["backend"]["beta1"], p["backend"]["beta2"], p["backend"]["tau"]), (0.9, 0.99, 0.001))
                self.assertEqual(p["privacy_schedule"], {"kind": "two_phase_time", "saving_round_fraction": 0.4,
                                                         "saving_sigma_factor": 1.35, "spending_sigma_factor": 0.85})
                self.assertEqual(p["control_rule"]["query_every_rounds"], 5)
                self.assertEqual((p["sift"]["minimum_control_improvement"], p["sift"]["safety_margin_z"]),
                                 (0.0, C.DEFAULT_SCREEN_Z))
                o = SE.roster_overrides(ds, "fedsift", e)
                self.assertEqual((o["loss_difference_screening.kappa"], o["loss_difference_screening.z"], o["loss_difference_screening.query_every_rounds"]), (0.0, C.DEFAULT_SCREEN_Z, 5))

    def test_local_rows_shared(self):
        for ds in ("pima", "debrecen"):
            rows = {arm: [SE.roster_overrides(ds, arm, e) for e in SE.roster(ds, arm)]
                    for arm in roster_arms(ds)}
            for r in range(48):
                ref = rows["dp-fedadam"][r]
                for arm in rows:
                    o = rows[arm][r]
                    self.assertEqual(o["public_initialization.public_l2"], ref["public_initialization.public_l2"])
                    if arm != "uniform-sift":
                        self.assertEqual((o["record_clipping.clip_norm"], o["client_weight_decay.lam"]), (ref["record_clipping.clip_norm"], ref["client_weight_decay.lam"]))
                    self.assertEqual("curvature_transformation.zeta" in o, SE.is_fedsift_arm(arm))
                    self.assertIn(o["record_clipping.clip_norm"], LOCAL_CLIPS)
                    self.assertIn(o["client_weight_decay.lam"], LOCAL_L2)
                    self.assertIn(o["public_initialization.public_l2"], LOCAL_PUBLIC_L2)
                    if "curvature_transformation.zeta" in o:
                        self.assertIn(o["curvature_transformation.zeta"], LOCAL_ZETA)

