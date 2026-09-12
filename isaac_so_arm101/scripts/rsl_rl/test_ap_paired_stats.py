"""Validation of ap_paired_stats against PUBLISHED numbers, plus behavioural tests.

    cd /mnt/data/isaac_so_arm101
    env -u PYTHONPATH .venv/bin/python -m unittest discover -s scripts/rsl_rl -p test_ap_paired_stats.py -v

Every numeric target in TestPublished comes from a source named in the test.  Nothing is
validated against this module's own output.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ap_paired_stats import (  # noqa: E402
    PairingError, agresti_min_ci, legacy_conditional_ci, mcnemar_asymptotic,
    mcnemar_exact_p, mcnemar_mid_p, nam_tango_ni_test, newcombe10_ci, paired_table,
    replicate_pooling_check, tango_score_ci, tango_score_statistic, wald_paired_ci,
    zero_event_upper_bound,
)

# a=59 b=6 c=16 d=80: Cavo et al. 2012, the worked example in Fagerland/Lydersen/Laake
# ch.8; the numbers below are hard-coded assertions in the R package contingencytables'
# own test suite (tests/testthat/test-ch8.R).
CAVO = dict(a=59, b=6, c=16, d=80)
# Agresti, Intro to Categorical Data Analysis 2e, Table 8.1 (GSS taxes vs living standards)
AGRESTI_TABLE = dict(a=227, b=132, c=107, d=678)
# Bentur et al. 2009, Fagerland/Lydersen/Laake Stat Med 2014 Table V; also the standing
# example of ratesci::pairbinci(x = c(1, 1, 7, 12)).
BENTUR = dict(a=1, b=1, c=7, d=12)


class TestPublished(unittest.TestCase):
    """Published targets.  Tolerances are the publications' own printed precision."""

    def test_tango_cavo(self):
        lo, hi = tango_score_ci(CAVO["b"], CAVO["c"], sum(CAVO.values()))
        self.assertAlmostEqual(lo, -0.1240, places=4)
        self.assertAlmostEqual(hi, -0.0054, places=4)

    def test_newcombe10_cavo(self):
        lo, hi = newcombe10_ci(**CAVO)
        self.assertAlmostEqual(lo, -0.1186, places=4)
        self.assertAlmostEqual(hi, -0.0046, places=4)

    def test_agresti_min_cavo(self):
        lo, hi = agresti_min_ci(**CAVO)
        self.assertAlmostEqual(lo, -0.1182, places=4)
        self.assertAlmostEqual(hi, -0.0045, places=4)

    def test_wald_cavo(self):
        lo, hi = wald_paired_ci(CAVO["b"], CAVO["c"], sum(CAVO.values()))
        self.assertAlmostEqual(lo, -0.1184, places=4)
        self.assertAlmostEqual(hi, -0.0058, places=4)

    def test_mcnemar_variants_cavo(self):
        z, p = mcnemar_asymptotic(CAVO["b"], CAVO["c"])
        self.assertAlmostEqual(z, -2.132, places=3)
        self.assertAlmostEqual(p, 0.033006, places=6)
        self.assertAlmostEqual(mcnemar_exact_p(CAVO["b"], CAVO["c"]), 0.052479, places=6)
        self.assertAlmostEqual(mcnemar_mid_p(CAVO["b"], CAVO["c"]), 0.034690, places=6)

    def test_agresti_textbook_wald_and_mcnemar(self):
        n = sum(AGRESTI_TABLE.values())
        self.assertEqual(n, 1144)
        lo, hi = wald_paired_ci(AGRESTI_TABLE["b"], AGRESTI_TABLE["c"], n)
        # textbook prints 0.022 +/- 1.96(0.0135) = (-0.004, 0.048)
        self.assertAlmostEqual(lo, -0.004603, places=5)
        self.assertAlmostEqual(hi, +0.048309, places=5)
        z, p = mcnemar_asymptotic(AGRESTI_TABLE["b"], AGRESTI_TABLE["c"])
        self.assertAlmostEqual(z, 1.6171, places=3)      # textbook: 25/sqrt(239) = 1.62
        self.assertAlmostEqual(p, 0.105853, places=5)    # textbook: 0.106

    def test_bentur_fagerland_table_v(self):
        """Stat Med 2014 Table V.  Reached us via an aggregator copy: 3 dp only."""
        n = sum(BENTUR.values())
        lo, hi = tango_score_ci(BENTUR["b"], BENTUR["c"], n)
        self.assertAlmostEqual(lo, -0.517, places=3)
        self.assertAlmostEqual(hi, -0.026, places=3)
        lo, hi = newcombe10_ci(**BENTUR)
        self.assertAlmostEqual(lo, -0.507, places=3)
        self.assertAlmostEqual(hi, -0.026, places=3)
        lo, hi = wald_paired_ci(BENTUR["b"], BENTUR["c"], n)
        self.assertAlmostEqual(lo, -0.520, places=3)
        self.assertAlmostEqual(hi, -0.052, places=3)

    def test_newcombe_table_iii_zero_discordance_family(self):
        """Newcombe 1998 Table III: f = g = 0, n = 54, six (e, h) splits.

        This is the published zero-discordance validation case.  Method 10 stays wide as
        the split changes; Tango is invariant at +/- z^2/(n + z^2) = +/- 0.066414.
        """
        expected10 = {(54, 0): 0.0664, (53, 1): 0.0729, (30, 24): 0.0358,
                      (29, 25): 0.0354, (28, 26): 0.0352, (27, 27): 0.0351}
        for (e, h), half in expected10.items():
            with self.subTest(e=e, h=h):
                lo, hi = newcombe10_ci(a=e, b=0, c=0, d=h)
                self.assertAlmostEqual(lo, -half, places=4)
                self.assertAlmostEqual(hi, +half, places=4)
                tlo, thi = tango_score_ci(0, 0, 54)
                self.assertAlmostEqual(thi, 0.066414, places=6)
                self.assertAlmostEqual(tlo, -0.066414, places=6)

    def test_newcombe_zero_discordance_n2(self):
        """contingencytables test-ch8.R: matrix(c(1,0,0,1)) -> NOT [0, 0]."""
        lo, hi = newcombe10_ci(a=1, b=0, c=0, d=1)
        self.assertAlmostEqual(lo, -0.5734, places=4)
        self.assertAlmostEqual(hi, +0.5734, places=4)

    def test_tango_parameter_boundary(self):
        """contingencytables test-ch8.R degenerate tables: delta_hat = +/-1 pins a limit."""
        lo, hi = tango_score_ci(3, 0, 3)
        self.assertAlmostEqual(lo, -0.1230, places=4)
        self.assertAlmostEqual(hi, 1.0, places=6)
        lo, hi = tango_score_ci(0, 3, 3)
        self.assertAlmostEqual(lo, -1.0, places=6)
        self.assertAlmostEqual(hi, 0.1230, places=4)


class TestLegacyIsReproduced(unittest.TestCase):
    """The legacy procedure must still reproduce the numbers already published."""

    def test_step65_oracle_vs_memory_row(self):
        lo, hi = legacy_conditional_ci(22, 15)
        self.assertAlmostEqual(lo * 1.0, -5.85, places=2)   # published: [-5.8, +18.7] envs
        self.assertAlmostEqual(hi * 1.0, +18.68, places=2)

    def test_step65_memory_vs_circle_row(self):
        lo, hi = legacy_conditional_ci(53, 11)
        self.assertAlmostEqual(lo, +27.30, places=2)        # published: [+27.3, +52.6] envs
        self.assertAlmostEqual(hi, +52.60, places=2)

    def test_step65_aa_row_is_degenerate(self):
        self.assertEqual(legacy_conditional_ci(0, 0), (0.0, 0.0))

    def test_legacy_is_narrower_than_tango_at_the_positive_control(self):
        llo, lhi = legacy_conditional_ci(53, 11)
        tlo, thi = tango_score_ci(53, 11, 384)
        self.assertLess(lhi, thi * 384)       # legacy upper limit understated
        self.assertGreater(thi * 384 - lhi, 5.0)


class TestTangoProperties(unittest.TestCase):

    def test_zero_discordance_closed_form(self):
        z = norm.ppf(0.975)
        for n in (10, 50, 54, 128, 384, 1000):
            with self.subTest(n=n):
                lo, hi = tango_score_ci(0, 0, n)
                self.assertAlmostEqual(hi, z * z / (n + z * z), places=13)
                self.assertAlmostEqual(lo, -z * z / (n + z * z), places=13)
                self.assertGreater(hi, 0.0)

    def test_statistic_at_zero_is_mcnemar_z(self):
        for b, c, n in [(22, 15, 384), (53, 11, 384), (6, 16, 161), (45, 16, 384)]:
            with self.subTest(b=b, c=c):
                self.assertAlmostEqual(tango_score_statistic(0.0, b, c, n),
                                       mcnemar_asymptotic(b, c)[0], places=10)

    def test_statistic_is_strictly_decreasing(self):
        grid = np.linspace(-0.98, 0.98, 4001)
        for b, c, n in [(0, 0, 128), (22, 15, 384), (53, 11, 384), (1, 7, 21), (3, 0, 3)]:
            with self.subTest(b=b, c=c):
                v = np.array([tango_score_statistic(d, b, c, n) for d in grid])
                ok = np.isfinite(v)
                self.assertTrue(np.all(np.diff(v[ok]) < 1e-9))

    def test_interval_contains_the_estimate(self):
        rng = np.random.default_rng(11)
        for _ in range(300):
            n = int(rng.integers(5, 500))
            b = int(rng.integers(0, n + 1))
            c = int(rng.integers(0, n - b + 1))
            lo, hi = tango_score_ci(b, c, n)
            self.assertLessEqual(lo - 1e-12, (b - c) / n)
            self.assertLessEqual((b - c) / n, hi + 1e-12)
            self.assertGreaterEqual(lo, -1.0000001)
            self.assertLessEqual(hi, 1.0000001)

    def test_interval_excludes_zero_exactly_when_mcnemar_z_rejects(self):
        rng = np.random.default_rng(5)
        for _ in range(400):
            n = int(rng.integers(20, 400))
            b = int(rng.integers(0, 40))
            c = int(rng.integers(0, 40))
            if b + c > n or b + c == 0:
                continue
            lo, hi = tango_score_ci(b, c, n)
            excludes = lo > 0.0 or hi < 0.0
            rejects = abs(mcnemar_asymptotic(b, c)[0]) > norm.ppf(0.975)
            self.assertEqual(excludes, rejects, msg=f"b={b} c={c} n={n}")


class TestNonInferiority(unittest.TestCase):

    def test_test_and_interval_never_disagree(self):
        rng = np.random.default_rng(3)
        checked = 0
        for _ in range(600):
            n = int(rng.integers(30, 400))
            b = int(rng.integers(0, 50))
            c = int(rng.integers(0, 50))
            if b + c > n:
                continue
            for margin in (0.01, 0.02, 0.05, 0.10, 0.25):
                r = nam_tango_ni_test(b, c, n, margin)
                self.assertTrue(r["interval_agrees"], msg=f"b={b} c={c} n={n} M={margin}")
                checked += 1
        self.assertGreater(checked, 1000)

    def test_oracle_vs_d4_is_not_non_inferior_at_5pp(self):
        """first_stop_v1 correct-stop@300, k1_mixed: oracle vs D4 = 143/27/35/179."""
        r = nam_tango_ni_test(27, 35, 384, margin=0.05)
        self.assertFalse(r["non_inferior"])
        self.assertLess(r["tango_lower"], -0.05)

    def test_zero_discordance_does_not_prove_non_inferiority_at_any_margin(self):
        """The point of the repair: b = c = 0 must not pass an arbitrarily small margin."""
        r = nam_tango_ni_test(0, 0, 128, margin=0.001)
        self.assertFalse(r["non_inferior"])
        lo, _ = tango_score_ci(0, 0, 128)
        self.assertLess(lo, -0.001)


class TestPairingGuards(unittest.TestCase):

    def test_length_mismatch_rejected(self):
        with self.assertRaises(PairingError):
            paired_table([True, False], [True])

    def test_scene_key_mismatch_rejected(self):
        with self.assertRaises(PairingError):
            paired_table([True, False], [False, True], scene_keys_a=[1, 2], scene_keys_b=[1, 3])

    def test_scene_keys_matching_accepted(self):
        t = paired_table([True, False, True], [True, True, False],
                         scene_keys_a=[7, 8, 9], scene_keys_b=[7, 8, 9])
        self.assertEqual((t.a, t.b, t.c, t.d), (1, 1, 1, 0))
        self.assertEqual(t.n, 3)

    def test_one_sided_keys_rejected(self):
        with self.assertRaises(PairingError):
            paired_table([True], [False], scene_keys_a=[1])


class TestZeroEventsAndDependence(unittest.TestCase):

    def test_zero_event_bound_is_not_zero(self):
        r = zero_event_upper_bound(128)
        self.assertAlmostEqual(r["rule_of_three"], 3.0 / 128, places=12)
        self.assertAlmostEqual(r["exact_one_sided_upper"], 1 - 0.05 ** (1 / 128), places=12)
        self.assertGreater(r["exact_one_sided_upper"], 0.02)

    def test_three_run_pooling_drops_the_middle_run(self):
        r = replicate_pooling_check(n_runs=3, n_scenes=128)
        self.assertEqual(r["rows_reported_as_envs"], 384)
        self.assertEqual(r["distinct_scenes"], 128)
        self.assertEqual(r["inflation_factor"], 3.0)
        self.assertEqual(r["net_contrast_weights"], [2, 0, -2])
        self.assertEqual(r["runs_with_zero_weight"], [2])
        self.assertEqual(r["max_achievable_discordance"], 256)
        self.assertFalse(r["valid_for_binomial_inference"])

    def test_pooled_net_identity_holds_on_random_tables(self):
        """net over all pairs == 2*(first - last) for three runs; and discordance is even."""
        from itertools import combinations
        rng = np.random.default_rng(19)
        for _ in range(2000):
            x = rng.random((3, 64)) < 0.6
            net = sum(int((x[i] & ~x[j]).sum()) - int((~x[i] & x[j]).sum())
                      for i, j in combinations(range(3), 2))
            self.assertEqual(net, 2 * (int(x[0].sum()) - int(x[2].sum())))
            disc = sum(int((x[i] ^ x[j]).sum()) for i, j in combinations(range(3), 2))
            self.assertEqual(disc % 2, 0)


if __name__ == "__main__":
    unittest.main()
