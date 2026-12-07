"""test_environment: the tested interpreter and dependency versions.

Pass conditions:
  * the interpreter is CPython 3.13;
  * numpy 2.2.6 and scipy 1.15.2 are the imported versions;
  * a numpy linear solve and a scipy L-BFGS-B minimisation give the known answers, and the
    cryptography/cffi backend loads.
"""

import sys
import unittest

PINNED = {"numpy": "2.2.6", "scipy": "1.15.2"}


class Environment(unittest.TestCase):
    def test_interpreter(self):
        self.assertEqual(sys.implementation.name, "cpython")
        self.assertEqual(sys.version_info[:2], (3, 13))

    def test_pinned_versions(self):
        import numpy
        import scipy
        for mod in (numpy, scipy):
            self.assertEqual(mod.__version__, PINNED[mod.__name__])

    def test_numeric_smoke(self):
        import numpy as np
        from scipy.optimize import minimize, rosen, rosen_der
        a = np.array([[4.0, 1.0], [1.0, 3.0]])
        x = np.linalg.solve(a, np.array([1.0, 2.0]))
        np.testing.assert_allclose(x, [1.0 / 11.0, 7.0 / 11.0], rtol=0, atol=1e-15)
        res = minimize(rosen, np.array([-1.2, 1.0]), jac=rosen_der, method="L-BFGS-B")
        self.assertTrue(res.success)
        np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-4)

    def test_cryptography_backend(self):
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
        key, nonce = bytes(32), bytes(16)
        out = Cipher(algorithms.ChaCha20(key, nonce), mode=None).encryptor().update(bytes(16))
        # RFC 8439 section 2.4.2 test vector prefix for an all-zero key and nonce, counter 0
        self.assertEqual(out.hex(), "76b8e0ada0f13d90405d6ae55386bd28")

