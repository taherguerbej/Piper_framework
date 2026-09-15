"""Run the authorized final corrected wd1_wt0 seed, then health; never validate or advance."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ISAAC = Path('/mnt/data/isaac_so_arm101')
FORK = Path('/mnt/data/oscbf-piper-fork')
ROOT = ISAAC / 'p3_results/phaseD/grid_e0_vfwindow_20260914'
PY = ISAAC / '.venv/bin/python'
LAUNCHER = FORK / 'tools/ap_phase_d_grid.py'
NAME = 'wd1_wt0_seed1'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2) + '\n')


def grid_module():
    spec = importlib.util.spec_from_file_location('grid', LAUNCHER)
    grid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grid)
    return grid


def check():
    grid = grid_module()
    grid.guard_idle()
    plan = grid.load_plan(ROOT)
    grid.verify_pins(plan)
    state = grid.status(ROOT, plan, quiet=True)
    if state['next'] != NAME:
        raise RuntimeError(f'Refusing to launch a different or incomplete session: {state}')
    return grid, plan


def launch():
    grid, plan = check()
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    with (HERE / 'session.log').open('x') as log:
        proc = subprocess.Popen([str(PY), '-u', str(Path(__file__)), 'run'], cwd=ISAAC,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
    record = {'pid': proc.pid, 'started_at': stamp(), 'policy': NAME, 'root': str(ROOT),
              'plan_sha256': grid.digest(ROOT / 'plan.json'), 'source_commit': plan['commit'],
              'supervisor_sha256': grid.digest(__file__),
              'scope': 'One training seed, scene-disjointness and CPU health only; no validation or next seed.'}
    save('launch.json', record)
    print(json.dumps(record, indent=2), flush=True)


def run():
    check()
    rc = subprocess.call([str(PY), '-u', str(LAUNCHER), 'next', '--root', str(ROOT), '--execute'], cwd=ISAAC)
    result = {'policy': NAME, 'training_launcher_exit_code': rc, 'finished_at': stamp()}
    save('result.json', result)
    if rc:
        return rc
    if not (ROOT / NAME / 'COMPLETE.json').is_file():
        raise RuntimeError('Launcher returned success without this policy COMPLETE marker')
    health = subprocess.call([str(PY), str(FORK / 'tools/ap_phase_d_health.py'), str(ROOT / NAME),
                              '--out', str(ROOT / 'health_seed1.json')], cwd=ISAAC)
    result.update(health_exit_code=health, finished_at=stamp())
    save('result.json', result)
    return health


if __name__ == '__main__':
    if sys.argv[1:] == ['launch']:
        launch()
    elif sys.argv[1:] == ['run']:
        sys.exit(run())
    else:
        raise SystemExit('Expected launch or run')
