"""Unit tests for the one-policy-per-session Phase D launcher (no Isaac, no git, no subprocess: stages are faked)."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ap_phase_d_grid as grid

FROZEN_ORDER = ['wd1_wt0', 'wd0_wt0', 'wd5_wt0', 'wd1_wt1', 'wd0_wt1', 'wd5_wt1']


def fake_run(job, log_path, env):
    """Stand-in for run_command: writes every expected output with enough JSON for the launcher to read it back."""
    Path(log_path).write_text('fake\n')
    for o in job['outputs']:
        p = Path(o)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(correct=50, rows=[], penetration_rows=1, creep_envs=0)))


class Prepared(unittest.TestCase):
    """A prepared root with no git / pins / Isaac involved."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'grid'
        self.root.mkdir()
        self.plan = grid.make_plan(self.root, commit='deadbeef' * 5, pins={})
        grid.write(self.root / 'plan.json', self.plan)
        (self.root / 'plan.sha256').write_text(grid.digest(self.root / 'plan.json') + '\n')
        self.patches = [patch.object(grid, 'run_command', side_effect=fake_run), patch.object(grid, 'live_processes', return_value=[])]
        self.run_mock = self.patches[0].start()
        self.patches[1].start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def complete(self, names):
        for _ in names:
            grid.next_policy(self.root)


class GridTests(Prepared):
    def test_registered_grid_frozen_order_no_benchmark(self):
        plan = self.plan
        self.assertEqual(len(plan['policies']), 18)
        self.assertEqual(plan['order'][:3], ['wd1_wt0_seed0', 'wd1_wt0_seed1', 'wd1_wt0_seed2'])
        self.assertEqual([n.rsplit('_seed', 1)[0] for n in plan['order'][::3]], FROZEN_ORDER)
        self.assertEqual(sorted({p['dense'] for p in plan['policies'].values()}), [0, 1, 5])
        self.assertEqual({j['command'][j['command'].index('--w-dense') + 1] for n, j in plan['jobs'].items() if n.endswith('_train')}, {'0', '1', '5'})
        evals = [j for n, j in plan['jobs'].items() if any('ap1_osc.py' in a for a in j['command'])]
        self.assertEqual(len(evals), 54)
        self.assertEqual({j['command'][j['command'].index('--seed') + 1] for j in evals}, {'22345', '22346', '22347'})
        self.assertTrue(all('--overwrite' not in j['command'] for j in plan['jobs'].values()))
        self.assertTrue(all('12345' not in ' '.join(j['command']) for j in plan['jobs'].values()))
        self.assertEqual(plan['version'], 2)
        self.assertEqual(plan['commit'], 'deadbeef' * 5)

    def test_next_runs_exactly_one_policy_then_stops(self):
        name = grid.next_policy(self.root)
        self.assertEqual(name, 'wd1_wt0_seed0')
        self.assertEqual(self.run_mock.call_count, 2)                       # train + disjoint, nothing else
        s = grid.status(self.root, quiet=True)
        self.assertEqual(s['policies']['wd1_wt0_seed0'], grid.COMPLETE)
        self.assertEqual(s['policies']['wd1_wt0_seed1'], grid.NOT_STARTED)
        self.assertEqual(s['next'], 'wd1_wt0_seed1')
        self.assertTrue((self.root / 'wd1_wt0_seed0' / 'COMPLETE.json').is_file())
        self.assertEqual(grid.next_policy(self.root), 'wd1_wt0_seed1')
        self.assertEqual(self.run_mock.call_count, 4)

    def test_next_refuses_incomplete_and_never_wipes_or_resumes(self):
        with patch.object(grid, 'run_command', side_effect=subprocess.CalledProcessError(1, ['fake'])):
            with self.assertRaises(subprocess.CalledProcessError):
                grid.next_policy(self.root)
        s = grid.status(self.root, quiet=True)
        self.assertEqual(s['policies']['wd1_wt0_seed0'], grid.INCOMPLETE)
        self.assertIsNone(s['next'])
        self.run_mock.reset_mock()
        with self.assertRaisesRegex(RuntimeError, 'INCOMPLETE policy blocks'):
            grid.next_policy(self.root)
        self.run_mock.assert_not_called()
        self.assertTrue((self.root / 'stages' / 'wd1_wt0_seed0_train.started.json').is_file())   # preserved, not wiped

    def test_next_refuses_live_isaac_process(self):
        with patch.object(grid, 'live_processes', return_value=['1234 python train_ap.py']):
            with self.assertRaisesRegex(RuntimeError, 'still running'):
                grid.next_policy(self.root)
        self.run_mock.assert_not_called()

    def test_restart_only_incomplete_and_moves_aside(self):
        with self.assertRaisesRegex(RuntimeError, 'NOT_STARTED'):
            grid.restart(self.root, 'wd1_wt0_seed0')
        grid.next_policy(self.root)
        with self.assertRaisesRegex(RuntimeError, 'COMPLETE'):
            grid.restart(self.root, 'wd1_wt0_seed0')
        with patch.object(grid, 'run_command', side_effect=subprocess.CalledProcessError(1, ['fake'])):
            with self.assertRaises(subprocess.CalledProcessError):
                grid.next_policy(self.root)                                  # wd1_wt0_seed1 now INCOMPLETE
        dest = grid.restart(self.root, 'wd1_wt0_seed1')
        self.assertTrue((dest / 'RESTARTED.json').is_file())
        self.assertTrue((dest / 'stages' / 'wd1_wt0_seed1_train.started.json').is_file())     # moved, not deleted
        s = grid.status(self.root, quiet=True)
        self.assertEqual(s['policies']['wd1_wt0_seed1'], grid.NOT_STARTED)
        self.assertEqual(s['policies']['wd1_wt0_seed0'], grid.COMPLETE)     # untouched
        self.assertEqual(grid.next_policy(self.root), 'wd1_wt0_seed1')
        with self.assertRaisesRegex(RuntimeError, 'neither a policy nor a configuration'):
            grid.restart(self.root, 'nope')

    def test_validate_needs_three_complete_seeds_and_is_one_time(self):
        with self.assertRaisesRegex(RuntimeError, 'not COMPLETE'):
            grid.validate(self.root, 'wd1_wt0')
        self.complete(range(3))
        self.run_mock.reset_mock()
        result = grid.validate(self.root, 'wd1_wt0')
        self.assertEqual(self.run_mock.call_count, 1 + 3 * (3 + 2))          # circle_geometry + per policy: 3 cells, score, geometry
        self.assertEqual(result['median_correct'], 50)
        self.assertIn('DESCRIPTIVE ONLY', result['note'])
        self.assertEqual(grid.status(self.root, quiet=True)['configs']['wd1_wt0'], grid.VALIDATED)
        self.run_mock.reset_mock()
        with self.assertRaisesRegex(RuntimeError, 'already VALIDATED'):
            grid.validate(self.root, 'wd1_wt0')
        self.run_mock.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, 'not COMPLETE'):
            grid.validate(self.root, 'wd0_wt0')
        with self.assertRaisesRegex(RuntimeError, 'unknown configuration'):
            grid.validate(self.root, 'wd3_wt0')

    def test_validate_reuses_circle_geometry_and_partial_validation_needs_restart(self):
        self.complete(range(6))
        grid.validate(self.root, 'wd1_wt0')
        self.run_mock.reset_mock()
        grid.validate(self.root, 'wd0_wt0')
        self.assertEqual(self.run_mock.call_count, 3 * 5)                    # circle_geometry skipped (DONE)
        self.complete(range(3))
        calls = {'n': 0}

        def fail_on_second_cell(job, log_path, env):
            calls['n'] += 1
            if calls['n'] == 2:
                raise subprocess.CalledProcessError(1, ['fake'])
            fake_run(job, log_path, env)
        with patch.object(grid, 'run_command', side_effect=fail_on_second_cell):
            with self.assertRaises(subprocess.CalledProcessError):
                grid.validate(self.root, 'wd5_wt0')
        self.assertEqual(grid.status(self.root, quiet=True)['configs']['wd5_wt0'], grid.INCOMPLETE)
        with self.assertRaisesRegex(RuntimeError, 'partial validation'):
            grid.validate(self.root, 'wd5_wt0')
        grid.restart(self.root, 'wd5_wt0')
        self.assertEqual(grid.status(self.root, quiet=True)['configs']['wd5_wt0'], grid.NOT_VALIDATED)
        self.assertEqual(grid.status(self.root, quiet=True)['policies']['wd5_wt0_seed0'], grid.COMPLETE)   # training untouched
        grid.validate(self.root, 'wd5_wt0')

    def test_select_needs_all_six_validated_and_uses_median_with_registered_tiebreak(self):
        with self.assertRaisesRegex(RuntimeError, 'not VALIDATED'):
            grid.select_winner(self.root)
        self.complete(range(18))
        for c in self.plan['configs']:
            grid.validate(self.root, c)
        # rewrite the STORED scores: wd0_wt0 wins on the median despite wd5_wt0 having one large outlier; tie wd0_wt0 vs wd0_wt1 -> w_time 0
        for n, p in self.plan['policies'].items():
            correct = {'wd0_wt0': 110, 'wd0_wt1': 110, 'wd5_wt0': [200, 100, 100][p['training_seed']]}.get(p['config'], 90)
            grid.write(p['score'], dict(correct=correct, rows=[]))
            grid.write(p['geometry'], dict(penetration_rows=21, creep_envs=1))
        grid.write(self.root / 'circle_geometry.json', dict(penetration_rows=10))
        # the rewritten files no longer match the done-markers' hashes: selection must read the stored cells only via the markers' verification
        with self.assertRaisesRegex(RuntimeError, 'not VALIDATED'):
            grid.select_winner(self.root)
        for j in list(self.root.glob('stages/*_score.done.json')) + list(self.root.glob('stages/*_geometry.done.json')) + [self.root / 'stages' / 'circle_geometry.done.json']:
            d = json.loads(j.read_text())
            d['sha256'] = {p: grid.digest(p) for p in d['sha256']}
            j.write_text(json.dumps(d))
        w = grid.select_winner(self.root)
        self.assertEqual((w['config'], w['median_correct']), ('wd0_wt0', 110))
        sel = json.loads((self.root / 'selection.json').read_text())
        self.assertTrue(all(r['penetration_flag_gt_2x_circle'] for r in sel['policies']))
        self.assertEqual(sel['commit'], 'deadbeef' * 5)

    def test_modified_plan_and_changed_source_refused(self):
        (self.root / 'plan.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'Prepared plan changed'):
            grid.next_policy(self.root)
        src = self.root / 'pinned.txt'
        src.write_text('a')
        plan = grid.make_plan(self.root, 'c' * 40, {str(src): grid.digest(src)})
        grid.write(self.root / 'plan.json', plan)
        (self.root / 'plan.sha256').write_text(grid.digest(self.root / 'plan.json') + '\n')
        src.write_text('b')
        with self.assertRaisesRegex(RuntimeError, 'Source changed'):
            grid.next_policy(self.root)
        self.run_mock.assert_not_called()

    def test_prepare_refuses_dirty_pinned_tree_and_existing_root(self):
        with patch.object(grid, 'pinned_sources', return_value={}), patch.object(grid, 'git_state', return_value=('c' * 40, ['isaac_so_arm101/x.py'])):
            with self.assertRaisesRegex(RuntimeError, 'not committed'):
                grid.prepare(self.root / 'fresh')
        with patch.object(grid, 'pinned_sources', return_value={}), patch.object(grid, 'git_state', return_value=('c' * 40, [])):
            grid.prepare(self.root / 'fresh')
            with self.assertRaises(FileExistsError):
                grid.prepare(self.root / 'fresh')

    def test_missing_pinned_checkpoint_is_an_error(self):
        real = grid.Path.is_file
        target = str(grid.ISAAC / 'logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt')
        with patch.object(grid.Path, 'is_file', lambda self: False if str(self) == target else real(self)):
            with self.assertRaisesRegex(FileNotFoundError, 'model_399.pt'):
                grid.pinned_sources()


if __name__ == '__main__':
    unittest.main()
