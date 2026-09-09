"""Run with python3 -m unittest discover -s scripts/rsl_rl -p test_ap_episode_first_stop_v1.py -v."""
import csv
import io
import json
from pathlib import Path
import unittest

import numpy as np

from ap_episode_first_stop_v1 import (
    IntegrityError, legacy_episode, load_contract, paired_counts, score_episode, trace_events,
)
from rescore_ap_first_stop_v1 import episode_row

CONTRACT = load_contract(Path(__file__).resolve().parents[2] / "AP_EPISODE_CONTRACT_first_stop_v1.json")


class EpisodeTests(unittest.TestCase):
    def fixture(self, stop=None, truth=.95):
        vf = np.full(360, .4)
        exited = np.zeros(360, dtype=bool)
        if stop is not None:
            exited[stop:] = True
            if stop > 0:
                vf[stop - 1] = truth
        return vf, exited

    def score(self, vf, exited, start=.4):
        return score_episode(start, vf, exited, CONTRACT).to_dict()

    def test_first_false_stop_cannot_be_rescued(self):
        vf, ex = self.fixture(20, .85)
        ex[30:40] = False
        vf[35:] = .99
        r = self.score(vf, ex)
        self.assertEqual(r["termination_reason"], "FALSE_STOP")
        self.assertEqual(r["first_stop_step"], 20)
        self.assertIsNone(r["first_correct_stop_step"])
        self.assertIsNone(r["first_true_clear_step"])

    def test_clear_then_false_stop(self):
        vf, ex = self.fixture(20, .85)
        vf[4] = .97
        r = self.score(vf, ex)
        self.assertEqual(r["first_true_clear_step"], 5)
        self.assertEqual(r["termination_reason"], "FALSE_STOP")
        self.assertFalse(r["correct_stop_at_300"])

    def test_timeout_with_and_without_clear(self):
        for clear in (False, True):
            with self.subTest(clear=clear):
                vf, ex = self.fixture()
                vf[90] = .95 if clear else .4
                r = self.score(vf, ex)
                self.assertEqual(r["termination_reason"], "TIMEOUT")
                self.assertEqual(r["termination_step"], 300)
                self.assertEqual(r["true_clear_at_300"], clear)
                self.assertFalse(r["correct_stop_at_300"])

    def test_exact_threshold_and_adjacent_row_alignment(self):
        for truth, correct in ((.90, True), (np.nextafter(.90, 0), False)):
            with self.subTest(truth=truth):
                vf, ex = self.fixture(42, truth)
                vf[42] = .1 if correct else .99
                r = self.score(vf, ex)
                self.assertEqual(r["correct_stop_at_300"], correct)
                self.assertEqual(r["first_stop_true_vf"], truth)

    def test_start_truth_including_zero_step_stop(self):
        vf, ex = self.fixture(0)
        r = self.score(vf, ex, start=.95)
        self.assertEqual(r["first_true_clear_step"], 0)
        self.assertEqual(r["first_correct_stop_step"], 0)
        self.assertEqual(r["first_stop_true_vf"], .95)
        r = self.score(vf, ex, start=.4)
        self.assertEqual(r["termination_reason"], "FALSE_STOP")

    def test_inclusive_horizon_boundaries(self):
        for step in (149, 150, 151, 299, 300, 301):
            with self.subTest(step=step):
                vf, ex = self.fixture(step)
                r = self.score(vf, ex)
                self.assertEqual(r["correct_stop_at_150"], step <= 150)
                self.assertEqual(r["true_clear_at_150"], step <= 150)
                self.assertEqual(r["correct_stop_at_300"], step <= 300)
                self.assertEqual(r["true_clear_at_300"], step <= 300)
                self.assertEqual(r["termination_step"], min(step, 300))
                self.assertEqual(r["first_stop_step"], step if step <= 300 else None)

    def test_clear_on_budget_boundary_without_stop(self):
        vf, ex = self.fixture()
        vf[299] = .95
        r = self.score(vf, ex)
        self.assertEqual(r["first_true_clear_step"], 300)
        self.assertTrue(r["true_clear_at_300"])
        self.assertEqual(r["termination_reason"], "TIMEOUT")

    def test_postterminal_mutation_and_extension_invariance(self):
        for step, truth in ((30, .85), (30, .95), (300, .95)):
            with self.subTest(step=step, truth=truth):
                vf, ex = self.fixture(step, truth)
                before = self.score(vf, ex)
                vf[step:] = np.nan
                ex[step + 1:] = False
                vf = np.r_[vf, [.99, np.nan]]
                ex = np.r_[ex, [True, False]]
                self.assertEqual(self.score(vf, ex), before)

    def test_short_terminated_prefix_is_sufficient(self):
        vf, ex = self.fixture(20)
        self.assertEqual(self.score(vf[:20], ex[:21]), self.score(vf, ex))

    def test_missing_budget_decision_fails(self):
        vf, ex = self.fixture()
        with self.assertRaisesRegex(IntegrityError, "Missing stop-decision"):
            self.score(vf[:300], ex[:300])

    def test_bad_shapes_and_lengths_fail(self):
        vf, ex = self.fixture()
        for bad_vf, bad_ex in ((vf[:-2], ex), (vf[:, None], ex), (vf, ex.astype(float))):
            with self.subTest(shape=np.shape(bad_vf)):
                with self.assertRaises(IntegrityError):
                    self.score(bad_vf, bad_ex)

    def test_nonfinite_required_truth_fails(self):
        vf, ex = self.fixture(20)
        for position in (0, 19):
            changed = vf.copy()
            changed[position] = np.nan
            with self.assertRaisesRegex(IntegrityError, "Non-finite"):
                self.score(changed, ex)
        with self.assertRaises(IntegrityError):
            self.score(vf, ex, start=np.inf)

    def test_overwritten_last_stop_changes_only_legacy(self):
        vf, ex = self.fixture(20, .85)
        ex[30:40] = False
        vf[39] = .95
        before = self.score(vf, ex)
        arrays = (np.full(360, .014), np.full(360, .014), np.full(360, .3))
        first = legacy_episode(vf, 20, 40, *arrays, 300)
        last = legacy_episode(vf, 40, 40, *arrays, 300)
        self.assertEqual(first["legacy_bucket"], "B")
        self.assertEqual(last["legacy_bucket"], "A")
        self.assertEqual(before, self.score(vf, ex))

    def test_partition_and_correct_implies_clear(self):
        reasons = []
        for stop, truth in ((20, .95), (20, .85), (None, .4)):
            r = self.score(*self.fixture(stop, truth))
            reasons.append(r["termination_reason"])
            for h in (150, 300):
                self.assertFalse(r[f"correct_stop_at_{h}"] and not r[f"true_clear_at_{h}"])
        self.assertCountEqual(reasons, ["CORRECT_STOP", "FALSE_STOP", "TIMEOUT"])

    def test_absent_event_serialization(self):
        r = self.score(*self.fixture())
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=list(r))
        writer.writeheader()
        writer.writerow(r)
        f.seek(0)
        parsed = next(csv.DictReader(f))
        for field in ("first_stop_step", "first_true_clear_step", "first_correct_stop_step", "first_stop_true_vf"):
            self.assertEqual(parsed[field], "")
            self.assertIsNone(None if parsed[field] == "" else float(parsed[field]))

    def test_pairing_counts_duplicates_and_missing(self):
        def rows(values):
            return [dict(scene_seed=1, env_id=i, status="ok", correct_stop_at_300=v) for i, v in enumerate(values)]
        a, b = rows([True, True, False, False]), rows([True, False, True, False])
        result = paired_counts(a, b)
        self.assertEqual([result[k] for k in ("both", "a_only", "b_only", "neither")], [1, 1, 1, 1])
        for bad in (a + a[:1], a[:-1]):
            with self.assertRaises(IntegrityError):
                paired_counts(bad, b)
        a[0]["status"] = "unresolved"
        with self.assertRaises(IntegrityError):
            paired_counts(a, b)

    # STEP69 additions. Each was written against a surviving mutant: before these, the four
    # defects named in the comments left the suite green.

    def test_true_clear_before_or_at_termination_tracks_clear(self):
        """Kills: `true_clear_before_or_at_termination` replaced by a constant."""
        cases = (
            ((20, .95), .4, True, "CORRECT_STOP"),        # CLEAR at the stop itself
            ((20, .85), .4, False, "FALSE_STOP"),         # never CLEAR
            ((None, .4), .95, True, "TIMEOUT"),           # CLEAR at the accepted start
        )
        for (stop, truth), start, expected, reason in cases:
            with self.subTest(reason=reason, expected=expected):
                r = self.score(*self.fixture(stop, truth), start=start)
                self.assertEqual(r["termination_reason"], reason)
                self.assertEqual(r["true_clear_before_or_at_termination"], expected)
                self.assertEqual(r["true_clear_before_or_at_termination"],
                                 r["first_true_clear_step"] is not None)
        vf, ex = self.fixture(20, .85)                    # CLEAR strictly before a false stop
        vf[4] = .97
        r = self.score(vf, ex)
        self.assertTrue(r["true_clear_before_or_at_termination"])
        self.assertEqual(r["termination_reason"], "FALSE_STOP")
        vf, ex = self.fixture(20, .85)                    # CLEAR only AFTER termination: still False
        vf[100:] = .99
        self.assertFalse(self.score(vf, ex)["true_clear_before_or_at_termination"])

    def test_trace_events_returns_stops_then_reentries(self):
        """Kills: the two returned arrays swapped, or either edge detector inverted."""
        ex = np.zeros(40, dtype=bool)
        ex[5:10] = True                                   # stop at 5, re-entry at 10
        ex[15:] = True                                    # second stop at 15, never re-enters
        stops, reentries = trace_events(ex)
        np.testing.assert_array_equal(stops, [5, 15])
        np.testing.assert_array_equal(reentries, [10])
        first = np.ones(4, dtype=bool)                    # a stop on the very first decision, held
        np.testing.assert_array_equal(trace_events(first)[0], [0])
        self.assertEqual(trace_events(first)[1].size, 0)
        blip = np.array([True, False, False, False])      # that same stop, then released at 1
        np.testing.assert_array_equal(trace_events(blip)[0], [0])
        np.testing.assert_array_equal(trace_events(blip)[1], [1])
        quiet = trace_events(np.zeros(4, dtype=bool))
        self.assertEqual((quiet[0].size, quiet[1].size), (0, 0))

    def test_legacy_stall_bucket_run_length_boundary(self):
        """Kills: STALL run-length off by one, missing counter reset, or a dropped conjunct.

        The existing legacy fixture never reaches this branch: it passes exit_step >= 0, so
        `stopped` is True and the D/C sub-expression is not evaluated at all.
        """
        def bucket(spans, cmd=.05, exe=.001, amplitude=.3):
            v_cmd, v_exec, amp = (np.zeros(360) for _ in range(3))
            for lo, hi in spans:
                v_cmd[lo:hi], v_exec[lo:hi], amp[lo:hi] = cmd, exe, amplitude
            return legacy_episode(np.full(360, .4), -1, -1, v_cmd, v_exec, amp, 300)["legacy_bucket"]

        self.assertEqual(bucket([(0, 19)]), "C")                    # one short of the run length
        self.assertEqual(bucket([(0, 20)]), "D")                    # exactly the run length
        self.assertEqual(bucket([(0, 15), (16, 31)]), "C")          # interrupted: the counter resets
        self.assertEqual(bucket([(0, 25)], cmd=.010), "C")          # commanded speed under the bar
        self.assertEqual(bucket([(0, 25)], exe=.5), "C")            # executed speed over the bar
        self.assertEqual(bucket([(0, 25)], amplitude=0.), "C")      # not driving
        self.assertEqual(bucket([(290, 320)]), "C")                 # the run lies outside the budget
        # A recorded stop still wins over STALL, so D is only ever a no-stop outcome.
        stalled = (np.full(360, .05), np.full(360, .001), np.full(360, .3))
        self.assertEqual(legacy_episode(np.full(360, .4), 20, -1, *stalled, 300)["legacy_bucket"], "B")

    def test_legacy_stop_bucket_threshold_is_inclusive(self):
        """Kills: the legacy A/B split flipped to a strict `> .90`.

        No episode in the nine scored cells sits exactly on 0.90 at its stop row (0 of 679), so
        this changes no delivered number; it pins the boundary because the module is reusable
        and must keep matching aggregate_stage0_k1.buckets, which is `>= .90`.
        """
        quiet = (np.zeros(360), np.zeros(360), np.zeros(360))
        for truth, expected in ((.90, "A"), (np.nextafter(.90, 0), "B"), (np.nextafter(.90, 1), "A")):
            with self.subTest(truth=truth):
                vf = np.full(360, .4)
                vf[19] = truth                                   # the stop at 20 reads row 19
                row = legacy_episode(vf, 20, -1, *quiet, 300)
                self.assertEqual(row["legacy_bucket"], expected)
                self.assertEqual(row["legacy_final_stop_true_vf"], truth)

    def test_post_terminal_nonfinite_truth_does_not_change_the_episode(self):
        """Kills: validating truth over the whole recorded column instead of the states read.

        s_360 is beyond every episode's budget and no metric consumes it, so a non-finite value
        there must not turn a reconstructable episode into `unresolved`.
        """
        stop, n = 20, 0
        ex = np.zeros((360, 1), dtype=bool)
        ex[stop:, n] = True
        vf = np.full((360, 1), .4)
        vf[stop - 1, n] = .95
        amp = np.where((~ex) & (np.arange(360)[:, None] < 300), .3, 0.)
        z = dict(exited=ex, vf=vf, amp=amp, exit_step=np.array([stop]),
                 true_exit_step=np.array([stop]), v_cmd=np.full((360, 1), .014),
                 v_exec=np.full((360, 1), .014), dt=np.array(1 / 30))
        start = dict(accepted=np.array([True]), obs_finite=np.array([True]),
                     in_fov=np.array([True]), vf=np.array([.4]))
        clean = episode_row(z, start, "synthetic", 1, n, CONTRACT)
        self.assertEqual(clean["status"], "ok")
        self.assertEqual(clean["termination_reason"], "CORRECT_STOP")
        for post in (np.nan, np.inf):
            with self.subTest(post_terminal=post):
                z["vf"][359, n] = post
                self.assertEqual(episode_row(z, start, "synthetic", 1, n, CONTRACT), clean)
        z["vf"][359, n] = .4
        z["vf"][stop - 1, n] = np.nan          # a state the episode DOES read stays an integrity failure
        with self.assertRaises(IntegrityError):
            episode_row(z, start, "synthetic", 1, n, CONTRACT)


if __name__ == "__main__":
    unittest.main()
