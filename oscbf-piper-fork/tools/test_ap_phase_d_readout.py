import unittest
import numpy as np
from ap_phase_d_readout import paired, decide, localisation


class ReadoutTests(unittest.TestCase):
    def test_identical_is_not_superiority_and_repeats_refused(self):
        a = np.array([True, False] * 192)
        keys = [str(i) for i in range(384)]
        r = paired(a, a, keys, keys)
        self.assertLess(r['tango95'][0], 0)
        self.assertGreater(r['tango95'][1], 0)
        with self.assertRaises(ValueError):
            paired(a, a, ['repeat']*384, ['repeat']*384)
        with self.assertRaises(ValueError):
            paired(a, a, keys, keys[::-1])

    def test_conjunction_requires_all_six_comparisons(self):
        good = {'n': 384, 'tango95': [.01, .1]}
        rows = {str(s): {name: {'n': 384, 'tango95': [.01, .1]} for name in ('circle', 'random')} for s in range(3)}
        self.assertEqual(decide(rows), 'PASS')
        rows['1']['random']['tango95'][0] = 0
        self.assertEqual(decide(rows), 'FAIL')
        del rows['2']
        with self.assertRaises(ValueError):
            decide(rows)

    def test_missing_localisation_not_dropped_from_success_denominator(self):
        r = localisation([10, 25, np.nan])
        self.assertEqual(r['finite_n'], 2)
        self.assertAlmostEqual(r['P_le_20mm'], 1/3)
        self.assertAlmostEqual(r['P_le_30mm'], 2/3)


if __name__ == '__main__':
    unittest.main()
