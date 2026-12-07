"""test_accounting_prv: the Pima/Debrecen PRV noise tables (resources/schedules/prv_<dataset>.json).

Pass conditions, for every row of every table:
  * RDP cross-check: the RDP epsilon recomputed with numpy from the sigmas (Opacus's conversion and order grid) equals
    the stored Opacus RDP value within relative 1e-12, and the exact Gaussian-DP epsilon lies below both the RDP and
    the PRV bounds;
  * PRV against analytic GDP within 0.02: |epsilon_PRV - epsilon_GDP| <= 0.02, with epsilon_GDP recomputed here from
    mu = sqrt(sum 1/sigma^2) and equal to the stored value within 1e-12;
  * phase boundary at ceil(50 x r): every two-phase row switches at ceil(T r) (sigmas equal base * factor[t >= boundary]
    bit for bit), and the default schedule (0.4, 1.35, 0.85) switches at round 20;
  * common-scale normalisation of every two-phase row: calibrated factors (a / s, 0.85) with s = b / 0.85 for the
    requested factors (a, b).
Supporting checks: table schema, content hash and row identities; the default two-phase and the uniform schedule at
epsilon 4, 8 and 12 open each table; the rows are exactly the (epsilon, schedule) pairs of the private candidates of
every Pima/Debrecen arm at epsilon 4, 8 and 12, and each candidate finds its row through sigmas_for_config; both
datasets' tables hold identical numbers; no torch or opacus module is loaded by the reader; an altered table is
refused.
"""

import json
import math
import sys
import unittest


from fedsift.accounting import prv_tables as PT

U_SCHEDULE = {"kind": "two_phase_time", "saving_round_fraction": 0.4, "saving_sigma_factor": 1.35, "spending_sigma_factor": 0.85}
EPSILONS = (4.0, 8.0, 12.0)


def tables():
    return {ds: PT.load_table(ds) for ds in PT.DATASETS}


def schedule_key(epsilon, schedule):
    return float(epsilon), PT.canonical(PT.normal_schedule(schedule))


class TestPRVTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = tables()

    def rows(self):
        for ds, table in self.tables.items():
            for row in table["rows"]:
                yield ds, table, row

    def test_reader_loads_no_torch(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("opacus", sys.modules)

    def test_protocol(self):
        expected = dict(rounds=50, sample_rate=1.0, delta=1e-05, epsilon_error=0.01, delta_error=1e-08)
        for table in self.tables.values():
            self.assertEqual(table["protocol"], expected)

    def test_required_rows_and_config_lookup(self):
        from fedsift import config as C
        for ds in PT.DATASETS:
            for epsilon in (4.0, 8.0, 12.0):
                for cfg, schedule in ((C.arm_config(ds, "full-step-control"), U_SCHEDULE), (C.arm_config(ds, "fedsift"), {"kind": "uniform"})):
                    cfg["accounting"]["epsilon"] = epsilon
                    sigmas, row = PT.sigmas_for_config(cfg, self.tables[ds])
                    self.assertEqual(row["schedule"], PT.normal_schedule(schedule))
                    self.assertEqual(len(sigmas), 50)
        # the same (epsilon, schedule) has the same numbers in both tables (the protocols are equal)
        pima = {schedule_key(r["target_epsilon"], r["schedule"]): (r["sigmas"], r["epsilon_prv_upper"])
                for r in self.tables["pima"]["rows"]}
        debrecen = {schedule_key(r["target_epsilon"], r["schedule"]): (r["sigmas"], r["epsilon_prv_upper"])
                    for r in self.tables["debrecen"]["rows"]}
        shared = set(pima) & set(debrecen)
        self.assertGreaterEqual(len(shared), 6)
        self.assertEqual({k: pima[k] for k in shared}, {k: debrecen[k] for k in shared})

    def test_phase_boundary(self):
        for ds, table, row in self.rows():
            rounds = table["protocol"]["rounds"]
            with self.subTest(ds=ds, epsilon=row["target_epsilon"], schedule=row["name"]):
                self.assertEqual(row["boundary"], PT.expected_boundary(row["schedule"], rounds))
                self.assertEqual(row["sigmas"], PT.expected_sigmas(row, rounds))
                if row["schedule"] == U_SCHEDULE:
                    self.assertEqual(row["boundary"], math.ceil(50 * 0.4))
                    self.assertEqual(row["boundary"], 20)
                    self.assertEqual(sum(1 for s in row["sigmas"] if s == row["sigmas"][0]), 20)
                    self.assertGreater(row["sigmas"][0], row["sigmas"][-1])
                if row["schedule"]["kind"] == "uniform":
                    self.assertEqual(len(set(row["sigmas"])), 1)

    def test_gdp_within_002(self):
        for ds, table, row in self.rows():
            delta = table["protocol"]["delta"]
            gdp = PT.analytic_gdp_epsilon(row["sigmas"], delta)
            with self.subTest(ds=ds, epsilon=row["target_epsilon"], schedule=row["name"]):
                self.assertAlmostEqual(gdp, row["analytic_gdp_epsilon"], delta=1e-12)
                self.assertLessEqual(abs(row["epsilon_prv_upper"] - gdp), PT.GDP_TOLERANCE)
                self.assertLessEqual(gdp, row["epsilon_prv_upper"])
                self.assertLessEqual(row["epsilon_prv_upper"], row["target_epsilon"])

    def test_rdp_cross_check(self):
        for ds, table, row in self.rows():
            delta = table["protocol"]["delta"]
            eps_rdp, order = PT.rdp_epsilon(row["sigmas"], delta)
            gdp = PT.analytic_gdp_epsilon(row["sigmas"], delta)
            with self.subTest(ds=ds, epsilon=row["target_epsilon"], schedule=row["name"]):
                self.assertLessEqual(abs(eps_rdp - row["epsilon_rdp"]), 1e-12 * row["epsilon_rdp"])
                self.assertEqual(order, row["rdp_order"])
                self.assertLess(gdp, eps_rdp)
                self.assertLessEqual(row["epsilon_prv_upper"], eps_rdp)

    def test_default_rows_first(self):
        for ds, table in self.tables.items():
            with self.subTest(ds=ds):
                head = table["rows"][:6]
                self.assertEqual([r["name"] for r in head], ["default_two_phase"] * 3 + ["uniform"] * 3)
                self.assertEqual([r["target_epsilon"] for r in head], list(EPSILONS) * 2)
                self.assertEqual([r["schedule"] for r in head], [U_SCHEDULE] * 3 + [{"kind": "uniform"}] * 3)

    def test_rows_match_candidates(self):
        from fedsift import config as C, search as SE
        for ds in PT.DATASETS:
            wanted = set()
            for arm in C.ARMS:
                if ds not in C.ARMS[arm]["datasets"]:
                    continue
                for epsilon in EPSILONS:
                    for stage in ("formal", "search"):
                        for cand in SE.candidate_configs(ds, arm, epsilon=epsilon, stage=stage):
                            cfg = cand["config"]
                            if not cfg["record_clipping"]["private"]:
                                continue
                            wanted.add(schedule_key(epsilon, PT.schedule_of_config(cfg)))
                            if stage == "formal" and cfg["noise_schedule"]["on"]:
                                sigmas, row = PT.sigmas_for_config(cfg, self.tables[ds])
                                self.assertEqual(row["schedule"], PT.normal_schedule(PT.schedule_of_config(cfg)))
                                self.assertEqual(row["target_epsilon"], epsilon)
                                self.assertEqual(row["boundary"],
                                                 math.ceil(50 * cfg["noise_schedule"]["saving_round_fraction"]))
                                self.assertEqual(len(sigmas), 50)
            have = [schedule_key(r["target_epsilon"], r["schedule"]) for r in self.tables[ds]["rows"]]
            self.assertEqual(len(have), len(set(have)))
            self.assertEqual(set(have), wanted, ds)
            self.assertEqual(len(have), 240)

    def test_common_scale_normalisation(self):
        for ds, table, row in self.rows():
            s = row["schedule"]
            with self.subTest(ds=ds, epsilon=row["target_epsilon"], schedule=row["name"]):
                if s["kind"] == "uniform":
                    self.assertEqual(row["calibrated_factors"], [1.0, 1.0])
                    self.assertIsNone(row["common_scale"])
                    continue
                scale = s["spending_sigma_factor"] / 0.85
                self.assertEqual(row["common_scale"], scale)
                self.assertEqual(row["calibrated_factors"], [s["saving_sigma_factor"] / scale, 0.85])

    def test_altered_table_refused(self):
        path = PT.table_path("pima")
        table = json.loads(path.read_text(encoding="utf-8"))
        table["rows"][0]["sigmas"][0] = math.nextafter(table["rows"][0]["sigmas"][0], 0.0)
        with self.assertRaises(PT.PRVTableError):
            PT.check_table(table, "pima")
        table = json.loads(path.read_text(encoding="utf-8"))
        table["rows"][0]["target_epsilon"] = 9.0
        table["content_sha256"] = PT.content_hash(table)
        with self.assertRaises(PT.PRVTableError):
            PT.check_table(table, "pima")
