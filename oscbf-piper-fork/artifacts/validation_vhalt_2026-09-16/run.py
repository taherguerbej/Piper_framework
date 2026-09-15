"""Authorized serial comparator support -> one-time validation -> frozen V-HALT readout."""
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
FORK = HERE.parents[1]
ISAAC = Path('/mnt/data/isaac_so_arm101')
ROOT = ISAAC/'p3_results/phaseD/grid_e0_vfwindow_20260914'
PREP = FORK/'artifacts/session5_seed1_2026-09-15'
PY = ISAAC/'.venv/bin/python'
sys.path.insert(0, str(FORK/'tools'))
import ap_phase_d_grid as grid


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(name, obj):
    p = HERE/name
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)


def preflight():
    plan = grid.load_plan(ROOT)
    grid.verify_pins(plan)
    f = json.loads((PREP/'analysis_freeze.json').read_text())
    if grid.digest(ROOT/'plan.json') != f['training_plan_sha256']:
        raise RuntimeError('Training plan differs from analysis freeze')
    for p, h in f['source_sha256'].items():
        if grid.digest(p) != h:
            raise RuntimeError(f'Frozen preparation changed: {p}')
    confirm = json.loads((PREP/'prepared/evaluator_comparator_confirmation.json').read_text())
    if confirm['status'] != 'PASS':
        raise RuntimeError('Comparator compatibility unresolved')
    for field in ('source_sha256', 'evidence'):
        for p, h in confirm[field].items():
            if grid.digest(p) != h:
                raise RuntimeError(f'Compatibility evidence changed: {p}')
    for seed in (0,1,2):
        name = f'wd1_wt0_seed{seed}'
        if grid.policy_state(ROOT, plan, name) != grid.COMPLETE:
            raise RuntimeError(f'Incomplete training: {name}')
        marker = json.loads((ROOT/name/'COMPLETE.json').read_text())
        for p, h in marker['sha256'].items():
            if grid.digest(p) != h:
                raise RuntimeError(f'Completed training artifact changed: {p}')
        if json.loads((ROOT/f'health_seed{seed}.json').read_text())['implementation_flags']:
            raise RuntimeError(f'Unresolved health flags: {name}')
    return plan


def random_cells(plan, jobs, env):
    import numpy as np
    sys.path.insert(0, str(grid.SCRIPTS))
    from report_ap_paired_stats import scene_fingerprint
    from phasea_common import load_cell, load_contract_frozen, outcomes
    from ap1_common import random_heading_table
    contract = load_contract_frozen()
    fingerprints = []
    # Prevent a second launcher operation on this root throughout comparator support.
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for j in jobs:
            grid.guard_idle()
            grid.verify_pins(plan)
            cell = Path(j['cell'])
            if cell.exists():
                raise RuntimeError(f'Existing evidence preserved; no automatic replay: {cell}')
            seed = j['scene_seed']
            save('progress.json', {'phase':'random_support', 'scene_seed':seed, 'updated_at':stamp()})
            save(f'random_{seed}.started.json', {'command':j['command'], 'started_at':stamp(),
                  'training_plan_sha256':grid.digest(ROOT/'plan.json')})
            print(f'RUN random support {seed}', flush=True)
            with (HERE/f'random_{seed}.log').open('x') as log:
                subprocess.run(j['command'], cwd=ISAAC, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            grid.verify_pins(plan)
            data = load_cell(cell)
            if int(data['per_env']['seed']) != seed or data['json']['ap2']['driver'] != 'random':
                raise RuntimeError('Comparator identity mismatch')
            actual = data['ap2']['phi_random']
            expected = random_heading_table(seed, 128, len(actual))
            if not np.array_equal(actual, expected):
                raise RuntimeError('Frozen random heading stream mismatch')
            keys = scene_fingerprint(cell)
            reference = scene_fingerprint(ISAAC/f'p3_results/phaseC/validation/circle_seed{seed}')
            if not np.array_equal(keys, reference):
                raise RuntimeError('Random/circle scene pairing mismatch')
            fingerprints.extend(keys.tolist())
            result = outcomes(data, contract)
            if len(result) != 128:
                raise RuntimeError('Comparator cell incomplete')
            for v in data.values():
                if hasattr(v,'close'): v.close()
            save(f'random_{seed}.done.json', {'command':j['command'], 'finished_at':stamp(),
                 'paired_scenes':128, 'random_stream':'EXACT',
                 'sha256':{str(p):grid.digest(p) for p in sorted(cell.iterdir()) if p.is_file()}})
            print(f'DONE random support {seed}; 128 paired scenes, frozen random stream verified', flush=True)
    if len(fingerprints)!=384 or len(set(fingerprints))!=384:
        raise RuntimeError('Invalid pooled comparator population')


def run():
    phase = 'preflight'
    try:
        plan = preflight()
        grid.guard_idle()
        if grid.config_state(ROOT, plan, 'wd1_wt0') != grid.NOT_VALIDATED:
            raise RuntimeError('Validation already started; no replay')
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        jobs = json.loads((PREP/'prepared/random_support_plan.json').read_text())['jobs']
        phase = 'random_support'
        random_cells(plan, jobs, env)
        phase = 'policy_validation'
        save('progress.json', {'phase':phase, 'updated_at':stamp()})
        with (HERE/'validation.log').open('x') as log:
            subprocess.run([str(PY), '-u', str(FORK/'tools/ap_phase_d_grid.py'), 'validate', 'wd1_wt0',
                            '--root', str(ROOT), '--execute'], cwd=ISAAC, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        phase = 'readout'
        save('progress.json', {'phase':phase, 'updated_at':stamp()})
        cpuenv = env | {'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
        with (HERE/'readout.log').open('x') as log:
            subprocess.run([str(PY), '-u', str(FORK/'tools/ap_phase_d_readout.py'),
                           '--manifest', str(PREP/'prepared/validation_readout_manifest.json'),
                           '--out', str(HERE/'readout.json')], cwd=FORK, env=cpuenv,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((HERE/'readout.json').read_text())
        decision = result['V_HALT']
        save('decision.json', {'V_HALT':decision, 'decided_at':stamp(), 'readout_sha256':grid.digest(HERE/'readout.json'),
              'analysis_freeze_sha256':grid.digest(PREP/'analysis_freeze.json'),
              'meaning':'Continue original grid in frozen order' if decision=='PASS' else 'Adaptive halt: remaining 15 policies NOT RUN; enter registered diagnostics',
              'G1':'NOT_TESTED — benchmark-only', 'next_gpu_launched':False})
        save('result.json', {'status':'COMPLETE', 'V_HALT':decision, 'finished_at':stamp()})
        save('progress.json', {'phase':'complete', 'V_HALT':decision, 'updated_at':stamp()})
        print(f'COMPLETE V-HALT {decision}. No additional GPU job launched.', flush=True)
    except BaseException as exc:
        save('result.json', {'status':'ERROR', 'phase':phase, 'error':repr(exc), 'finished_at':stamp(),
                            'instruction':'Preserve partial evidence; no automatic retry or scientific FAIL'})
        traceback.print_exc()
        raise


def launch():
    preflight(); grid.guard_idle()
    env = dict(os.environ); env.pop('PYTHONPATH',None)
    with (HERE/'session.log').open('x') as log:
        p = subprocess.Popen([str(PY), '-u', str(Path(__file__)), 'run'], cwd=FORK, env=env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    save('launch.json', {'pid':p.pid, 'started_at':stamp(), 'runner_sha256':grid.digest(__file__),
                        'scope':'Three random support cells, one-time three-policy validation, frozen readout; no training/diagnostic launch'})
    print(f'Launched validation supervisor {p.pid}; logs {HERE}', flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['launch']: launch()
    elif sys.argv[1:] == ['run']: run()
    else: raise SystemExit('Expected launch or run')
