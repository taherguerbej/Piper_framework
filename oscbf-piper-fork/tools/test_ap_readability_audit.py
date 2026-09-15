import unittest
import numpy as np
from ap_readability_audit import first_prefix, fit_angles


class AuditTests(unittest.TestCase):
    def test_reentry_never_restores_eligibility(self):
        amp = np.array([[1, 1], [1, 1], [0, 1], [1, 1], [1, 1]])
        result = first_prefix(amp, np.array([5, 3]))
        np.testing.assert_array_equal(result[:, 0], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(result[:, 1], [1, 1, 1, 0, 0])

    def test_three_samples_can_identify_planar_gradient(self):
        X = np.array([[[.001, 0], [0, .001], [.001, .001]]])
        y = np.einsum('nwi,i->nw', X, [2., 3.])
        angle, keep, ok, eigen = fit_angles(X, y, y)
        self.assertTrue(keep[0] and ok[0])
        self.assertLess(angle[0], 1e-5)
        self.assertGreater(eigen[0, 0], 0)
        X[:, :, 1] = 0
        self.assertEqual(fit_angles(X, y, y)[3][0, 0], 0)


if __name__ == '__main__':
    unittest.main()
