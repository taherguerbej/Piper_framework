"""Phase D grid launcher — ONE POLICY PER OPERATOR SESSION (PHASE_B_PREREG_2026-09-13.md §5 + §8 amendment "Phase D EXECUTION").

  prepare  --root R                 write R/plan.json (frozen order, commit SHA, 337 pinned hashes); refuses an existing root or a dirty pinned tree
  status   --root R                 per policy COMPLETE / INCOMPLETE / NOT_STARTED, per configuration VALIDATED / INCOMPLETE / NOT_VALIDATED, next policy
  next     --root R --execute       train the FIRST NOT_STARTED policy in the frozen order (train + scene-disjointness check), write COMPLETE, exit
  validate --root R --execute CONFIG  ONE-TIME: the three COMPLETE seeds of CONFIG, each once on validation 22345/6/7, score + geometry, interim median
  restart  --root R --execute NAME  the ONLY destructive command: an INCOMPLETE policy (or a configuration's INCOMPLETE validation) is moved to
                                    R/_restarted/<NAME>_<ts>/ and its stage markers cleared; refused for COMPLETE / VALIDATED / NOT_STARTED
  select   --root R                 after all six configurations are VALIDATED: §5.4 median rule from the STORED validation cells, never re-run
  score / geometry                  the scoring and F2b-geometry stages (also used internally)

Never: a continuous full-grid run, an automatic resume, an automatic wipe, a benchmark (12345-7) evaluation, `--overwrite`.
Every command re-verifies plan.sha256 and every pinned file before touching anything; a change is a hard refusal.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ISAAC = Path('/mnt/data/isaac_so_arm101')
FORK = Path(__file__).resolve().parents[1]
GIT_ROOT = Path('/mnt/data')
PY = ISAAC / '.venv/bin/python'
CPU = Path('/mnt/data/miniconda3/envs/oscbf/bin/python')
SEEDS = (22345, 22346, 22347)
SCRIPTS = ISAAC / 'scripts/rsl_rl'
# PHASE_B §5.1 reward grid (frozen): w_dense {0, 1, 5} x w_time {0, 1/300}; §4 / §8: I = 2000, N = 128, training seeds 0, 1, 2
DENSE_GRID = (0, 1, 5)
TIME_GRID = (0, 1 / 300)
TRAINING_SEEDS = (0, 1, 2)
ITERS, NUM_ENVS = 2000, 128
#: PHASE_B §8 amendment 2026-09-13 "Phase D EXECUTION" item 2 — the frozen training order (configurations; seeds 0, 1, 2 within each)
CONFIG_ORDER = ((1, 0), (0, 0), (5, 0), (1, 1 / 300), (0, 1 / 300), (5, 1 / 300))
LIVE_PATTERN = 'train_ap[.]py|ap1_osc[.]py|ap_rl_isolation_smoke[.]py|ap_rl_smoke[.]py'
COMPLETE, INCOMPLETE, NOT_STARTED = 'COMPLETE', 'INCOMPLETE', 'NOT_STARTED'
VALIDATED, NOT_VALIDATED = 'VALIDATED', 'NOT_VALIDATED'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def config_name(dense, time_cost):
    return f'wd{dense}_wt{int(time_cost > 0)}'


def policy_name(dense, time_cost, seed):
    return f'{config_name(dense, time_cost)}_seed{seed}'


# ------------------------------------------------------------------------------------------------------------ pins / git
def pinned_sources():
    paths = list(SCRIPTS.glob('*.py')) + list((ISAAC / 'src/isaac_so_arm101').rglob('*.py'))
    paths += list((ISAAC / 'src/isaac_so_arm101/robots').rglob('*.urdf'))
    paths += list((FORK / 'oscbf/core').glob('*.py')) + list((FORK / 'oscbf/assets/piper').rglob('*.urdf'))
    paths += list(ISAAC.glob('AP_EPISODE_CONTRACT_first_stop_v1*'))
    for seed in SEEDS:
        paths += list((ISAAC / f'p3_results/phaseC/validation/circle_seed{seed}').glob('*.npz'))
    for package in ('rsl_rl', 'isaaclab_rl'):
        paths += list((ISAAC / f'.venv/lib/python3.11/site-packages/{package}').rglob('*.py'))
    # Explicitly named pins (checkpoints, contract, prereg, this file) must exist: a missing one is a broken dependency.
    explicit = [ISAAC / 'PHASE_B_PREREG_2026-09-13.md', Path(__file__),
                ISAAC / 'logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt',
                ISAAC / 'p3_results/ap0/student_retrain/phasec_seed20260901/phaseC_seed20260901_selected.pt']
    explicit += [ISAAC / f'p3_results/phaseC/validation/circle_seed{seed}/{f}' for seed in SEEDS
                 for f in ('ap2.npz', 'adapter.npz', 'per_env.npz', 'start_state.npz')]
    missing = [str(p) for p in explicit if not p.is_file()]
    if missing:
        raise FileNotFoundError('pinned dependency missing: ' + ', '.join(missing))
    paths += explicit
    return {str(p.resolve()): digest(p) for p in sorted(set(paths)) if p.is_file()}


def git_state(pins):
    """(commit SHA, dirty pinned paths). Ignored files (venv, checkpoints) never show in --porcelain; tracked or untracked ones do."""
    sha = subprocess.run(['git', '-C', str(GIT_ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    inside = [p for p in pins if Path(p).is_relative_to(GIT_ROOT)]
    dirty = []
    for i in range(0, len(inside), 200):
        out = subprocess.run(['git', '-C', str(GIT_ROOT), 'status', '--porcelain', '--untracked-files=all', '--', *inside[i:i + 200]],
                             capture_output=True, text=True, check=True).stdout
        dirty += [line[3:] for line in out.splitlines() if line.strip()]
    return sha, dirty


def verify_pins(plan):
    for path, sha in plan['source_sha256'].items():
        if not Path(path).is_file() or digest(path) != sha:
            raise RuntimeError(f'Source changed since preparation: {path}')


def load_plan(root):
    if digest(root / 'plan.json') != (root / 'plan.sha256').read_text().strip():
        raise RuntimeError('Prepared plan changed')
    plan = json.loads((root / 'plan.json').read_text())
    if plan.get('version') != 2:
        raise RuntimeError('plan.json is not a version-2 (one-policy-per-session) plan; prepare a fresh root')
    return plan


# ------------------------------------------------------------------------------------------------------------ the plan
def eval_args(cell, checkpoint, seed):
    return [str(PY), '-u', str(SCRIPTS / 'ap1_osc.py'), '--outdir', str(cell),
            '--checkpoint', str(ISAAC / 'logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt'),
            '--num-envs', '128', '--right-anchor-q', '-0.7249', '2.4940', '-2.3962', '1.0888', '0.7642', '-0.2077',
            '--right-anchor-cmd', '-0.7253', '2.3935', '-2.4704', '1.0927', '0.7608', '-0.2077',
            '--kp', '1.0', '--wmax', '0.12', '--leaf-k', '1', '--leaf-place', 'ray', '--ray-band', 'train',
            '--reset-mode', 'direct', '--start-strata', '0.15', '0.15', '0.70', '--supersample', '4', '--range-barrier', '0.05',
            '--mode', 'ap2', '--j6', 'free', '--amplitude', '0.30', '--wall-aware', '--ap2-steps', '300', '--ap2-horizon', '150',
            '--ap2-post', '60', '--post-stop-hold', 'joint', '--reenter-vf-hat', '0.80', '--reenter-hold', '10',
            '--student-spec', 'student-gate-base-rd1d-diag', '--stop-gate', 'claim', '--stop-vf-hat-max', '1.036',
            '--stop-rule', 'vf_hat', '--driver', 'policy', '--policy-ckpt', str(checkpoint), '--seed', str(seed), '--log-obs-v1']


def make_plan(root, commit, pins):
    root = Path(root)
    assert DENSE_GRID == (0, 1, 5) and TIME_GRID == (0, 1 / 300) and TRAINING_SEEDS == (0, 1, 2), 'PHASE_B §5.1 (frozen grid)'
    assert sorted(CONFIG_ORDER) == sorted((d, t) for d in DENSE_GRID for t in TIME_GRID), 'the frozen order must cover the grid exactly once'
    circles = [str(ISAAC / f'p3_results/phaseC/validation/circle_seed{s}') for s in SEEDS]
    jobs, policies, configs, order = {}, {}, {}, []

    def add(name, command, outputs):
        jobs[name] = dict(command=[str(c) for c in command], outputs=[str(o) for o in outputs])

    add('circle_geometry', [CPU, __file__, 'geometry', '--out', root / 'circle_geometry.json', '--cells', *circles], [root / 'circle_geometry.json'])
    for dense, time_cost in CONFIG_ORDER:
        cname = config_name(dense, time_cost)
        configs[cname] = dict(dense=dense, time_cost=time_cost, policies=[], validation_jobs=[],
                              result=str(root / 'validation' / f'{cname}.json'))
        for seed in TRAINING_SEEDS:
            name = policy_name(dense, time_cost, seed)
            train = root / name / 'train'
            ck = train / f'model_{ITERS}.pt'
            add(name + '_train', [PY, '-u', SCRIPTS / 'train_ap.py', '--w-dense', dense, '--w-time', repr(time_cost),
                                  '--training-seed', seed, '--iters', ITERS, '--num-envs', NUM_ENVS, '--outdir', train],
                [ck, train / 'summary.json', train / 'runner_cfg.json', train / 'env_cfg.json', train / 'train_starts.npz'])
            add(name + '_disjoint', [PY, SCRIPTS / 'test_ap_scene_disjoint.py', '--train', train / 'train_starts.npz', '--validation', *circles], [])
            cells = []
            for s in SEEDS:
                cell = root / name / f'validation_seed{s}'
                cells.append(cell)
                add(f'{name}_val{s}', eval_args(cell, ck, s),
                    [cell / f for f in ('ap1_osc.json', 'ap2.npz', 'adapter.npz', 'per_env.npz', 'start_state.npz', 'obs_v1.npz')])
            score = root / name / 'score.json'
            geometry = root / name / 'geometry.json'
            add(name + '_score', [PY, __file__, 'score', '--out', score, '--cells', *cells], [score])
            add(name + '_geometry', [CPU, __file__, 'geometry', '--out', geometry, '--cells', *cells], [geometry])
            policies[name] = dict(name=name, config=cname, dense=dense, time_cost=time_cost, training_seed=seed, dir=str(root / name),
                                  checkpoint=str(ck), train_jobs=[name + '_train', name + '_disjoint'],
                                  validation_jobs=[f'{name}_val{s}' for s in SEEDS] + [name + '_score', name + '_geometry'],
                                  score=str(score), geometry=str(geometry))
            configs[cname]['policies'].append(name)
            configs[cname]['validation_jobs'] += policies[name]['validation_jobs']
            order.append(name)
    return dict(version=2, scope='E0 full registered grid (PHASE_B §5.1: w_dense {0,1,5} x w_time {0,1/300} x seeds {0,1,2}); '
                                 'ONE policy per session in the frozen order; validation only; no benchmark evaluation',
                commit=commit, prepared_at=time.strftime('%Y-%m-%dT%H:%M:%S'), dense_grid=list(DENSE_GRID), time_grid=list(TIME_GRID),
                training_seeds=list(TRAINING_SEEDS), iters=ITERS, num_envs=NUM_ENVS, order=order, policies=policies, configs=configs,
                jobs=jobs, source_sha256=pins)


def prepare(root):
    root = Path(root)
    pins = pinned_sources()
    sha, dirty = git_state(pins)
    if dirty:
        raise RuntimeError('pinned files are not committed (commit first, then prepare): ' + ', '.join(dirty[:10]) + (' …' if len(dirty) > 10 else ''))
    root.mkdir(parents=True, exist_ok=False)
    plan = make_plan(root, sha, pins)
    write(root / 'plan.json', plan)
    (root / 'plan.sha256').write_text(digest(root / 'plan.json') + '\n')
    print(f'Prepared {len(plan["policies"])} policies at commit {sha[:9]}: frozen order {plan["order"][0]} … {plan["order"][-1]}; '
          f'{len(plan["jobs"])} stages; {len(pins)} pinned files. No training launched.')


# ------------------------------------------------------------------------------------------------------------ status
def stage_state(root, plan, job):
    st = root / 'stages'
    done, started = st / f'{job}.done.json', st / f'{job}.started.json'
    if done.exists():
        prior = json.loads(done.read_text())
        if prior['command'] != plan['jobs'][job]['command'] or any(not Path(p).is_file() or digest(p) != h for p, h in prior['sha256'].items()):
            return 'CORRUPT'
        return 'DONE'
    if started.exists() or any(Path(p).exists() for p in plan['jobs'][job]['outputs']):
        return 'PARTIAL'
    return 'NONE'


def policy_state(root, plan, name):
    p = plan['policies'][name]
    states = [stage_state(root, plan, j) for j in p['train_jobs']]
    if all(s == 'DONE' for s in states) and (Path(p['dir']) / 'COMPLETE.json').is_file():
        return COMPLETE
    if all(s == 'NONE' for s in states) and not Path(p['dir']).exists():
        return NOT_STARTED
    return INCOMPLETE


def config_state(root, plan, cname):
    c = plan['configs'][cname]
    states = [stage_state(root, plan, j) for j in c['validation_jobs']]
    if all(s == 'DONE' for s in states) and Path(c['result']).is_file():
        return VALIDATED
    if all(s == 'NONE' for s in states) and not Path(c['result']).exists():
        return NOT_VALIDATED
    return INCOMPLETE


def status(root, plan=None, quiet=False):
    plan = plan or load_plan(root)
    pol = {n: policy_state(root, plan, n) for n in plan['order']}
    cfg = {c: config_state(root, plan, c) for c in plan['configs']}
    nxt = next((n for n in plan['order'] if pol[n] == NOT_STARTED), None) if INCOMPLETE not in pol.values() else None
    if not quiet:
        print(f'plan {root}  commit {plan["commit"][:9]}  prepared {plan["prepared_at"]}')
        for c in plan['configs']:
            print(f'  {c:8s} {cfg[c]:14s} ' + '  '.join(f'{n.rsplit("_", 1)[1]}:{pol[n]}' for n in plan['configs'][c]['policies']))
        print(f'  circle_geometry: {stage_state(root, plan, "circle_geometry")}')
        print(f'  next policy: {nxt or ("(blocked by an INCOMPLETE policy — restart NAME)" if INCOMPLETE in pol.values() else "(all trained)")}')
    return dict(policies=pol, configs=cfg, next=nxt)


# ------------------------------------------------------------------------------------------------------------ running stages
def live_processes():
    r = subprocess.run(['pgrep', '-af', LIVE_PATTERN], capture_output=True, text=True)
    return [line for line in r.stdout.splitlines() if 'pgrep' not in line]


def run_command(job, log_path, env):
    with Path(log_path).open('x') as log:
        subprocess.run(job['command'], cwd=ISAAC, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_stage(root, plan, name):
    job = plan['jobs'][name]
    st = root / 'stages'
    st.mkdir(exist_ok=True)
    state = stage_state(root, plan, name)
    if state == 'DONE':
        return 'skipped'
    if state == 'CORRUPT':
        raise RuntimeError(f'Completed stage changed: {name}')
    if state == 'PARTIAL':
        raise RuntimeError(f'Partial/pre-existing stage preserved: {name}; inspect stages/{name}.log, then `restart` its policy or configuration explicitly')
    verify_pins(plan)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.update(PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1')
    write(st / f'{name}.started.json', dict(job=job, started_at=time.strftime('%Y-%m-%dT%H:%M:%S')))
    print('Running', name, flush=True)
    t0 = time.perf_counter()
    run_command(job, st / f'{name}.log', env)
    if any(not Path(p).is_file() for p in job['outputs']):
        raise RuntimeError(f'Missing expected output: {name}')
    write(st / f'{name}.done.json', dict(command=job['command'], sha256={p: digest(p) for p in job['outputs']}, wall_s=time.perf_counter() - t0))
    return 'ran'


def _locked(root, fn):
    with (root / 'run.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another launcher command holds run.lock on this root')
        return fn()


def guard_idle():
    live = live_processes()
    if live:
        raise RuntimeError('an Isaac stage is still running on this rig (one process at a time): ' + ' | '.join(live)[:300])


def next_policy(root):
    plan = load_plan(root)

    def go():
        verify_pins(plan)
        s = status(root, plan, quiet=True)
        if INCOMPLETE in s['policies'].values():
            bad = [n for n, v in s['policies'].items() if v == INCOMPLETE]
            raise RuntimeError(f'INCOMPLETE policy blocks `next`: {bad}; `restart NAME --execute` restarts it from scratch (never automatic)')
        if s['next'] is None:
            raise RuntimeError('all 18 policies are trained; nothing to do')
        guard_idle()
        name = s['next']
        p = plan['policies'][name]
        t0 = time.perf_counter()
        for job in p['train_jobs']:
            run_stage(root, plan, job)
        marker = dict(policy=name, commit=plan['commit'], completed_at=time.strftime('%Y-%m-%dT%H:%M:%S'), wall_h=(time.perf_counter() - t0) / 3600,
                      sha256={o: digest(o) for j in p['train_jobs'] for o in plan['jobs'][j]['outputs']})
        write(Path(p['dir']) / 'COMPLETE.json', marker)
        print(f'COMPLETE {name} in {marker["wall_h"]:.2f} h — session over; the GPU is free. `status` shows the next policy.', flush=True)
        return name
    return _locked(root, go)


def validate(root, cname):
    plan = load_plan(root)
    if cname not in plan['configs']:
        raise RuntimeError(f'unknown configuration {cname}; one of {list(plan["configs"])}')

    def go():
        verify_pins(plan)
        c = plan['configs'][cname]
        s = status(root, plan, quiet=True)
        incomplete = [n for n in c['policies'] if s['policies'][n] != COMPLETE]
        if incomplete:
            raise RuntimeError(f'validate {cname}: seeds not COMPLETE: {incomplete}')
        if s['configs'][cname] == VALIDATED:
            raise RuntimeError(f'{cname} is already VALIDATED — the stored cells are its one registered validation (PHASE_B §5.4 / §8); never re-run')
        if s['configs'][cname] == INCOMPLETE:
            raise RuntimeError(f'{cname} has a partial validation; `restart {cname} --execute` clears it explicitly')
        guard_idle()
        run_stage(root, plan, 'circle_geometry')
        for job in c['validation_jobs']:
            run_stage(root, plan, job)
        rows = []
        for n in c['policies']:
            p = plan['policies'][n]
            sc = json.loads(Path(p['score']).read_text())
            ge = json.loads(Path(p['geometry']).read_text())
            rows.append(dict(policy=n, training_seed=p['training_seed'], correct=sc['correct'], rows=sc['rows'],
                             penetration_rows=ge['penetration_rows'], creep_envs=ge['creep_envs']))
        result = dict(config=cname, dense=c['dense'], time_cost=c['time_cost'], commit=plan['commit'], validated_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                      policies=rows, median_correct=statistics.median(r['correct'] for r in rows), n=384,
                      note='INTERIM, DESCRIPTIVE ONLY (PHASE_B §8 Phase D EXECUTION item 4): cannot change the order, rewards, PPO, seeds, I, '
                           'the stop, the scorer, or whether remaining cells run. These cells are the registered one-time §5.4 validation.')
        write(c['result'], result)
        print(f'VALIDATED {cname}: correct-stop@300 per seed {[r["correct"] for r in rows]} / 384, median {result["median_correct"]} (interim, descriptive)', flush=True)
        return result
    return _locked(root, go)


def restart(root, name):
    plan = load_plan(root)

    def go():
        s = status(root, plan, quiet=True)
        guard_idle()
        if name in plan['policies']:
            if s['policies'][name] != INCOMPLETE:
                raise RuntimeError(f'restart refused: policy {name} is {s["policies"][name]}, only INCOMPLETE policies are restarted')
            jobs = plan['policies'][name]['train_jobs']
            paths = [Path(plan['policies'][name]['dir'])]
        elif name in plan['configs']:
            if s['configs'][name] != INCOMPLETE:
                raise RuntimeError(f'restart refused: validation of {name} is {s["configs"][name]}, only an INCOMPLETE validation is restarted')
            jobs = plan['configs'][name]['validation_jobs']
            paths = [Path(plan['policies'][n]['dir']) / f'validation_seed{sd}' for n in plan['configs'][name]['policies'] for sd in SEEDS]
            paths += [Path(plan['policies'][n][k]) for n in plan['configs'][name]['policies'] for k in ('score', 'geometry')]
            paths.append(Path(plan['configs'][name]['result']))
        else:
            raise RuntimeError(f'restart: {name} is neither a policy nor a configuration of this plan')
        dest = root / '_restarted' / f'{name}_{time.strftime("%Y%m%d-%H%M%S")}'
        dest.mkdir(parents=True, exist_ok=False)
        moved = []
        for p in paths:
            if p.exists():
                shutil.move(str(p), str(dest / p.relative_to(root)))
                moved.append(str(p))
        for j in jobs:
            for suffix in ('.started.json', '.done.json', '.log'):
                f = root / 'stages' / f'{j}{suffix}'
                if f.exists():
                    (dest / 'stages').mkdir(exist_ok=True)
                    shutil.move(str(f), str(dest / 'stages' / f.name))
                    moved.append(str(f))
        write(dest / 'RESTARTED.json', dict(name=name, moved=moved, at=time.strftime('%Y-%m-%dT%H:%M:%S')))
        print(f'restart {name}: {len(moved)} paths moved to {dest} (nothing deleted); it is NOT_STARTED again', flush=True)
        return dest
    return _locked(root, go)


# ------------------------------------------------------------------------------------------------------------ score / geometry / select
def score(cells, out):
    import numpy as np
    sys.path.insert(0, str(SCRIPTS))
    from phasea_common import load_cell, load_contract_frozen, outcomes
    from report_ap_paired_stats import scene_fingerprint
    contract = load_contract_frozen()
    rows, fingerprints = [], []
    if len(cells) != 3:
        raise ValueError('Exactly three validation cells required')
    for cell, seed in zip(cells, SEEDS):
        d = load_cell(cell)
        if int(d['per_env']['seed']) != seed:
            raise ValueError('Wrong validation seed order')
        keys = scene_fingerprint(cell)
        reference = scene_fingerprint(ISAAC / f'p3_results/phaseC/validation/circle_seed{seed}')
        if not np.array_equal(keys, reference):
            raise ValueError('Validation scene pairing mismatch')
        fingerprints.extend(keys.tolist())
        result = outcomes(d, contract)
        rows.append(dict(seed=seed, n=len(result), correct=int(sum(o.correct_stop_at_300 for o in result)),
                         false_stop=int(sum(o.termination_reason == 'FALSE_STOP' for o in result)),
                         timeout=int(sum(o.termination_reason == 'TIMEOUT' for o in result))))
    if len(fingerprints) != 384 or len(set(fingerprints)) != 384:
        raise ValueError('Invalid/duplicate validation population')
    write(out, dict(rows=rows, correct=sum(r['correct'] for r in rows), n=384))


def geometry(cells, out):
    import numpy as np
    sys.path.insert(0, str(SCRIPTS))
    import phasea_f2b_sphere_clearance as f2
    f2.ROOT = Path('/mnt/data')
    f2.OUT = out.with_suffix('')
    f2.OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for cell in cells:
        r = f2.analyse(cell)
        if r['validation_max_abs_origin_diff_m'] >= 1e-3:
            raise ValueError('Sphere/Isaac origin mapping check failed')
        with np.load(cell / 'per_env.npz') as pe:
            q = pe['q_right']
            drift = np.abs(q - q[20:21]).max(axis=(0, 2))
        r.update(creep_reference_row=20, creep_envs_gt_0p015=int((drift > .015).sum()), max_creep_rad=float(drift.max()))
        rows.append(r)
    write(out, dict(model='Phase-B F2b: 17 spheres, right camera mirrored; proxy geometry, not mesh contact', rows=rows,
                    penetration_rows=sum(r['n_penetration_rows'] for r in rows), creep_envs=sum(r['creep_envs_gt_0p015'] for r in rows)))


def select_winner(root):
    plan = load_plan(root)
    s = status(root, plan, quiet=True)
    not_val = [c for c, v in s['configs'].items() if v != VALIDATED]
    if not_val:
        raise RuntimeError(f'select refused: configurations not VALIDATED: {not_val} (all six are mandatory before selection)')
    baseline = json.loads((root / 'circle_geometry.json').read_text())
    configs, rows = [], []
    for cname, c in plan['configs'].items():
        items = []
        for n in c['policies']:
            p = plan['policies'][n]
            result = json.loads(Path(p['score']).read_text())
            geom = json.loads(Path(p['geometry']).read_text())
            row = dict(name=n, config=cname, dense=c['dense'], time_cost=c['time_cost'], training_seed=p['training_seed'], correct=result['correct'],
                       penetration_rows=geom['penetration_rows'], creep_envs=geom['creep_envs'],
                       penetration_flag_gt_2x_circle=geom['penetration_rows'] > 2 * baseline['penetration_rows'])
            rows.append(row)
            items.append(row)
        if sorted(r['training_seed'] for r in items) != list(TRAINING_SEEDS):
            raise ValueError(f'Missing/duplicate policy seeds in {cname}')
        configs.append(dict(config=cname, dense=c['dense'], time_cost=c['time_cost'], median_correct=statistics.median(r['correct'] for r in items)))
    winner = sorted(configs, key=lambda x: (-x['median_correct'], x['dense'], x['time_cost']))[0]
    write(root / 'selection.json', dict(winner=winner, configs=configs, policies=rows, commit=plan['commit'],
                                        scope='Validation-selected configuration from the STORED one-time validation cells; all three training seeds '
                                              'retained; no benchmark superiority claim; the benchmark run is a separate, later stage'))
    print(f'winner {winner["config"]} (median correct {winner["median_correct"]}); selection.json written; NO benchmark evaluation was run')
    return winner


# ------------------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'status', 'next', 'validate', 'restart', 'select'):
        p = sub.add_parser(name)
        p.add_argument('--root', type=Path, required=True)
        if name in ('next', 'validate', 'restart'):
            p.add_argument('--execute', action='store_true', required=True, help='the explicit go; nothing runs without it')
        if name in ('validate', 'restart'):
            p.add_argument('name')
    for name in ('score', 'geometry'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, required=True)
        p.add_argument('--cells', type=Path, nargs='+', required=True)
    args = ap.parse_args(argv)
    if args.cmd in ('score', 'geometry'):
        globals()[args.cmd]([c.resolve() for c in args.cells], args.out.resolve())
    elif args.cmd == 'prepare':
        prepare(args.root.resolve())
    elif args.cmd == 'status':
        status(args.root.resolve())
    elif args.cmd == 'next':
        next_policy(args.root.resolve())
    elif args.cmd == 'validate':
        validate(args.root.resolve(), args.name)
    elif args.cmd == 'restart':
        restart(args.root.resolve(), args.name)
    else:
        select_winner(args.root.resolve())


if __name__ == '__main__':
    main()
