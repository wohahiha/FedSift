"""test_xport: the SAS XPORT v5 reader and writer.

Synthetic files only, written into a temporary folder by ``data.xport.write_xport``; no BRFSS download is read.

Pass conditions:
  values   the reader returns every written value exactly (bitwise float64, the sign of zero included):
           0, -0.0, negative values, the smallest IBM magnitude 16**-65, the largest float64 below 16**63,
           very small (1e-70) and very large (1e75) values, integers up to 2**53 - 1 and 2,000 random
           float64 values spread over the IBM range; SAS missing codes '.', 'A', 'Z' and '_' come back as
           NaN with their codes; character values come back unchanged
  short    numeric variables of length 3 and 4 hold exactly representable values and read back exactly
  layout   member name, label, variable names, labels, types, lengths and positions read back; the
           IBM bytes of 1.0 and -118.625 are 41100000 00000000 and C276A000 00000000 (published example)
  padding  files whose observation length is below 80 bytes (blank padding after the last observation)
           read back with the exact observation count, for 1 to 12 observations
  members  a file with two members reads each member by name
  refuse   values outside the IBM range, an existing output file and an all-blank final observation
           shorter than 80 bytes are refused
"""

import math
import struct
import tempfile
import unittest
from pathlib import Path


import numpy as np

from fedsift.data import xport as X

EDGE = [0.0, -0.0, 1.0, -1.0, -118.625, 0.1, 1 / 3, math.pi, -math.e, 16.0 ** -65, -(16.0 ** -65),
        2.0 ** 252 - 2.0 ** 199, -(2.0 ** 252 - 2.0 ** 199), 1e-70, -1e-70, 1e75, -1e75, 2.0 ** 53 - 1,
        123456789.0, 3.0 * 16.0 ** -65, 7.0, 88.0, 2500.0]


def bits(values):
    return np.asarray(values, dtype=np.float64).view(np.uint64)


class XportRoundTrip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_known_bytes(self):
        self.assertEqual(X.ieee_to_ibm(1.0).hex(), "4110000000000000")
        self.assertEqual(X.ieee_to_ibm(-118.625).hex(), "c276a00000000000")
        value, codes = X.ibm_to_ieee(np.frombuffer(bytes.fromhex("c276a00000000000"), np.uint8).reshape(1, 8))
        self.assertEqual(value[0], -118.625)

    def test_values_codes_and_characters(self):
        rng = np.random.default_rng(20261110)
        random = (rng.choice([-1.0, 1.0], 2000) * np.ldexp(rng.random(2000) + 0.5, rng.integers(-255, 250, 2000)))
        numbers = EDGE + random.tolist()
        n = len(numbers)
        codes = [""] * n
        values = list(numbers)
        for i, code in zip(range(3, n, 97), [".", "A", "Z", "_"] * 100):
            values[i], codes[i] = math.nan, code
        values[1000] = math.nan   # NaN without a code is written as '.'
        texts = [f"r{i}" + ("x" * (i % 7)) if i % 5 else "" for i in range(n)]
        small = [float(i % 200 - 100) for i in range(n)]
        path = self.dir / "values.xpt"
        X.write_xport(path, [X.Column("NUM", values, missing=codes, label="numeric test"),
                             X.Column("TXT", texts, kind="char", length=12, label="text"),
                             X.Column("SHORT3", small, length=3), X.Column("SHORT4", [v / 4 for v in small], length=4)],
                      member="TESTMEM", label="synthetic member")
        data = X.read_xport(path)
        expected_codes = list(codes)
        expected_codes[1000] = "."
        got = data.numeric["NUM"]
        present = np.array([c == "" for c in expected_codes])
        np.testing.assert_array_equal(bits(got[present]), bits(np.array(values)[present]))
        self.assertTrue(np.all(np.isnan(got[~present])))
        self.assertEqual(data.missing["NUM"].tolist(), expected_codes)
        self.assertEqual(data.character["TXT"], texts)
        np.testing.assert_array_equal(bits(data.numeric["SHORT3"]), bits(small))
        np.testing.assert_array_equal(bits(data.numeric["SHORT4"]), bits([v / 4 for v in small]))
        m = data.member
        self.assertEqual((m.name, m.label, m.observations), ("TESTMEM", "synthetic member", n))
        self.assertEqual([(v.name, v.kind, v.length, v.position, v.label) for v in m.variables],
                         [("NUM", "num", 8, 0, "numeric test"), ("TXT", "char", 12, 8, "text"),
                          ("SHORT3", "num", 3, 20, ""), ("SHORT4", "num", 4, 23, "")])
        self.assertEqual(X.read_members(path)[0].observations, n)
        subset = X.read_xport(path, columns=["SHORT3"])
        self.assertEqual(list(subset.numeric), ["SHORT3"])

    def test_padding(self):
        for n in range(1, 13):
            path = self.dir / f"pad{n}.xpt"
            values = [float(i + 1) for i in range(n)]
            X.write_xport(path, [X.Column("A", values)])
            self.assertEqual(path.stat().st_size % 80, 0)
            data = X.read_xport(path)
            self.assertEqual(data.member.observations, n)
            np.testing.assert_array_equal(data.numeric["A"], values)
            path2 = self.dir / f"padc{n}.xpt"
            X.write_xport(path2, [X.Column("C", [f"v{i}" for i in range(n)], kind="char", length=3)])
            self.assertEqual(X.read_xport(path2).character["C"], [f"v{i}" for i in range(n)])

    def test_two_members(self):
        a, b = self.dir / "a.xpt", self.dir / "b.xpt"
        X.write_xport(a, [X.Column("X", [1.0, 2.0, 3.0])], member="FIRST")
        X.write_xport(b, [X.Column("Y", [4.5, -0.0]), X.Column("Z", ["q", "rs"], kind="char", length=2)], member="SECOND")
        both = self.dir / "both.xpt"
        both.write_bytes(a.read_bytes() + b.read_bytes()[3 * 80:])
        self.assertEqual([m.name for m in X.read_members(both)], ["FIRST", "SECOND"])
        np.testing.assert_array_equal(X.read_xport(both, member="FIRST").numeric["X"], [1.0, 2.0, 3.0])
        second = X.read_xport(both, member="SECOND")
        np.testing.assert_array_equal(bits(second.numeric["Y"]), bits([4.5, -0.0]))
        self.assertEqual(second.character["Z"], ["q", "rs"])

    def test_refusals(self):
        for bad in (1e-300, 2.0 ** 252, math.inf):
            with self.assertRaises(X.XportError):
                X.ieee_to_ibm(bad)
        path = self.dir / "exists.xpt"
        X.write_xport(path, [X.Column("A", [1.0])])
        with self.assertRaises(FileExistsError):
            X.write_xport(path, [X.Column("A", [1.0])])
        with self.assertRaises(X.XportError):
            X.write_xport(self.dir / "blank.xpt", [X.Column("C", ["a", ""], kind="char", length=4)])
        with self.assertRaises(X.XportError):
            X.write_xport(self.dir / "short.xpt", [X.Column("S", [0.1], length=3)])
        # namestr layout: 140 bytes, big-endian
        self.assertEqual(X.NAMESTR_STRUCT.size, 140)
        self.assertEqual(struct.calcsize(">hhhh8s40s8shhh2s8shhl52s"), 140)

