"""One corrected-evaluator seed-2 session; preserve the original grid unchanged."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ISAAC = Path('/mnt/data/isaac_so_arm101')
FORK = Path('/mnt/data/oscbf-piper-fork')
ROOT = ISAAC / 'p3_results/phaseD/grid_e0_vfwindow_20260914'
OLD = ISAAC / 'p3_results/phaseD/grid_e0'
PY = ISAAC / '.venv/bin/python'
LAUNCHER = FORK / 'tools/ap_phase_d_grid.py'
NAME = 'wd1_wt0_seed2'


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def prepare():
    spec = importlib.util.spec_from_file_location('grid', LAUNCHER)
    grid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grid)
    grid.guard_idle()
    verification = json.loads((Path(__file__).parent / 'verification.json').read_text())
    for filename, digest in verification['source_sha256'].items():
        assert grid.digest(filename) == digest, f'Verified source changed: {filename}'
    grid.prepare(ROOT)
    plan = grid.load_plan(ROOT)
    save(ROOT / 'plan.before_amendment.json', plan)
    amendment = {
        'date': '2026-09-14',
        'authorization': 'Operator: "ok just relaunch the session" after the evaluator fix and seed carryover issue were explained.',
        'scope': 'Launch only training seed 2, then scene-disjointness and CPU health checks. No automatic validation or additional training.',
        'reason': 'Original seed 2 failed before iteration 0 in visibility-evaluator startup validation; existing verified raster-window fix committed.',
        'original_root': str(OLD),
        'original_plan_sha256': grid.digest(OLD / 'plan.json'),
        'commit': plan['commit'],
        'sequence_change': 'Seed 2 scheduled first in this new root to fulfill Session 3 relaunch; all other policies remain NOT_STARTED.',
        'legacy_seeds': 'Seeds 0/1 and the failed seed-2 attempt remain unchanged in the old root. No legacy COMPLETE markers imported or relabelled.',
        'comparability': 'Old/new evaluator equivalence across historical training trajectories is unproven. Do not report these as three seeds trained under identical source pins.',
        'verification': verification,
        'remaining_before_confirmatory_use': 'Full confirmation/comparator impact audit and required readout; future training/validation is not launched by this supervisor.',
    }
    save(ROOT / 'AMENDMENT.json', amendment)
    plan['order'] = [NAME] + [n for n in plan['order'] if n != NAME]
    plan['scope'] = 'Corrected-evaluator grid with explicit Session 3 seed-2-first amendment; see AMENDMENT.json. This session authorizes only seed 2.'
    plan['amendment'] = str(ROOT / 'AMENDMENT.json')
    plan['source_sha256'][str(ROOT / 'AMENDMENT.json')] = grid.digest(ROOT / 'AMENDMENT.json')
    plan['source_sha256'][str(Path(__file__).resolve())] = grid.digest(__file__)
    save(ROOT / 'plan.json', plan)
    (ROOT / 'plan.sha256').write_text(grid.digest(ROOT / 'plan.json') + '\n')
    grid.verify_pins(plan)
    assert grid.status(ROOT, quiet=True)['next'] == NAME
    with (ROOT / 'session.log').open('x') as log:
        proc = subprocess.Popen([str(PY), '-u', str(Path(__file__).resolve()), 'run'], cwd=ISAAC,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'})
    save(ROOT / 'supervisor.json', {'pid': proc.pid, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'policy': NAME})
    print(f'Started supervisor {proc.pid}; log {ROOT / "session.log"}', flush=True)


def run():
    command = [str(PY), '-u', str(LAUNCHER), 'next', '--root', str(ROOT), '--execute']
    rc = subprocess.call(command, cwd=ISAAC)
    save(ROOT / 'session_result.json', {'training_launcher_exit_code': rc, 'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
    if rc:
        return rc
    health = subprocess.call([str(PY), str(FORK / 'tools/ap_phase_d_health.py'), str(ROOT / NAME),
                              '--out', str(ROOT / 'health_seed2.json')], cwd=ISAAC)
    save(ROOT / 'session_result.json', {'training_launcher_exit_code': rc, 'health_exit_code': health,
                                       'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
    return health


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['run']:
        sys.exit(run())
    else:
        raise SystemExit('Expected prepare or run')
