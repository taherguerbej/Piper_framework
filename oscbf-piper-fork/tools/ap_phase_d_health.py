"""End-of-session TRAINING-HEALTH readout for one Phase D policy (PHASE_B §8 "Phase D EXECUTION" item 5). CPU only, no Isaac.

  env -u PYTHONPATH /mnt/data/isaac_so_arm101/.venv/bin/python tools/ap_phase_d_health.py p3_results/phaseD/grid_e0/wd1_wt0_seed0

Reads what the run left on disk (summary.json, episodes.csv, the tensorboard events, model_<I>.pt) and prints
  throughput / VRAM / reset retries / flagged starts,
  A/B/C bucket fractions and episode length over the whole run and over its last quarter,
  the per-dim action-noise std trajectory (Policy/noise_std_dim{0,1}) and the mean reward,
  the actor's raw MEAN-ACTION NORM on stored VALIDATION observations (policy_f3_val22345/obs_v1.npz, seed 22345 — never a
  benchmark cell) and its ratio to the std: with the normalise-raw mapper a growing raw mean makes the noise irrelevant while the
  executed speed stays bounded (the analogue of the clipped-noise runaway), so |mu| / sigma is the number to watch.
Then a list of IMPLEMENTATION flags (NaN, std runaway, mean runaway, dead-zone actions, exhausted resets, throughput far off F3).
A flag is grounds to halt for repair (recorded as an amendment). A bucket fraction or a reward level is a RESULT and grounds for nothing.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ISAAC = Path('/mnt/data/isaac_so_arm101')
VAL_OBS = ISAAC / 'p3_results/phaseC/confirm_2026-09-13/policy_f3_val22345/obs_v1.npz'   # validation seed 22345 observations
F3_S_PER_ITER, INIT_STD, DEAD = 5.30, 1.0, 0.05


def scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(run_dir), size_guidance={'scalars': 0})
    ea.Reload()
    return {t: np.array([(e.step, e.value) for e in ea.Scalars(t)]) for t in ea.Tags()['scalars']}


def actor_mean_norm(ckpt, runner_cfg, obs_npz):
    import torch
    from tensordict import TensorDict
    from rsl_rl.modules import ActorCritic
    sys.path.insert(0, str(ISAAC / 'scripts/rsl_rl'))
    import rl_ap_obs_spec_v1 as S
    rc = json.loads(Path(runner_cfg).read_text())
    pc = {k: v for k, v in rc['policy'].items() if k != 'class_name'}
    dummy = TensorDict({'policy': torch.zeros(1, S.OBS_DIM * S.FRAME_STACK), 'critic': torch.zeros(1, 6)}, batch_size=[1])
    actor = ActorCritic(dummy, rc['obs_groups'], 2, **pc)
    sd = torch.load(str(ckpt), map_location='cpu', weights_only=False)['model_state_dict']
    actor.load_state_dict(sd)
    actor.eval()
    X = np.load(obs_npz)['X']                                   # (T+1, N, 17): o_0..o_T per env
    T1, N, D = X.shape
    rows = []
    for t in range(T1):
        idx = [max(t - (S.FRAME_STACK - 1) + i, 0) for i in range(S.FRAME_STACK)]     # frame stack, o_0 repeated at the start (as the env does)
        rows.append(np.concatenate([X[i] for i in idx], axis=1))
    obs = torch.as_tensor(np.concatenate(rows, 0), dtype=torch.float32)
    with torch.no_grad():
        mu = actor.act_inference(TensorDict({'policy': obs}, batch_size=[obs.shape[0]])).numpy()
    std = sd['std'].numpy() if 'std' in sd else np.exp(sd['log_std'].numpy())
    norm = np.linalg.norm(mu, axis=1)
    return dict(rows=int(obs.shape[0]), mu_norm_p50=float(np.median(norm)), mu_norm_p05=float(np.percentile(norm, 5)), mu_norm_p95=float(np.percentile(norm, 95)),
                mu_norm_max=float(norm.max()), frac_below_dead=float((norm <= DEAD).mean()), mu_absmax_per_dim=np.abs(mu).max(0).tolist(),
                std=std.tolist(), ratio_p50=float(np.median(norm) / max(std.max(), 1e-9)), finite=bool(np.isfinite(mu).all()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('policy_dir', type=Path)
    ap.add_argument('--obs', type=Path, default=VAL_OBS)
    ap.add_argument('--out', type=Path, default=None, help='JSON report (default p3_results/phaseD/health/<policy>.json — OUTSIDE the grid root, which is never mutated)')
    a = ap.parse_args()
    pdir = a.policy_dir.resolve()
    train = pdir / 'train' if (pdir / 'train').is_dir() else pdir
    summ = json.loads((train / 'summary.json').read_text())
    ck = Path(summ['checkpoint']) if Path(summ['checkpoint']).is_file() else train / f"model_{summ['iters']}.pt"
    rep = dict(policy=pdir.name, iters=summ['iters'], s_per_iter=summ['s_per_iter'], env_steps_per_s=summ['env_steps_per_s'], vram_peak_gb=summ['vram_peak_gb'],
               resets=summ['resets'], reset_attempts=summ['reset_attempts'], reset_tries_max=summ.get('reset_tries_max'), flagged_starts=summ.get('flagged_starts', 0),
               reject_hist=summ['reject_hist'])
    # episodes: total_steps, env, bucket, k, start_vf, end_vf
    ep = np.genfromtxt(train / 'episodes.csv', delimiter=',', dtype=None, encoding='utf-8', names=['step', 'env', 'bucket', 'k', 'start_vf', 'end_vf'])
    ep = np.atleast_1d(ep)

    def buckets(e):
        n = max(len(e), 1)
        return dict(n=int(len(e)), A=float((e['bucket'] == 'CORRECT_STOP').mean()), B=float((e['bucket'] == 'FALSE_STOP').mean()),
                    C=float((e['bucket'] == 'TIMEOUT').mean()), len_mean=float(e['k'].mean()), len_median=float(np.median(e['k'])),
                    end_vf_mean=float(e['end_vf'].mean()))
    last_q = ep[ep['step'] >= 0.75 * ep['step'].max()]
    rep['episodes_all'] = buckets(ep)
    rep['episodes_last_quarter'] = buckets(last_q)
    sc = scalars(train)
    tb = {}
    for tag in ('Policy/noise_std_dim0', 'Policy/noise_std_dim1', 'Policy/mean_noise_std', 'Train/mean_reward', 'Loss/entropy', 'Loss/learning_rate'):
        if tag in sc:
            v = sc[tag][:, 1]
            tb[tag] = dict(first=float(v[0]), last=float(v[-1]), min=float(v.min()), max=float(v.max()), n=int(len(v)), finite=bool(np.isfinite(v).all()),
                           last_quarter_slope_per_100it=float(np.polyfit(sc[tag][len(v) * 3 // 4:, 0], v[len(v) * 3 // 4:], 1)[0] * 100) if len(v) >= 8 else None)
    rep['tensorboard'] = tb
    rep['actor_on_validation_obs'] = actor_mean_norm(ck, train / 'runner_cfg.json', a.obs)
    m = rep['actor_on_validation_obs']
    flags = []
    if not m['finite'] or not all(t['finite'] for t in tb.values()):
        flags.append('NON-FINITE values (actor output or logged scalars)')
    for d in (0, 1):
        t = tb.get(f'Policy/noise_std_dim{d}')
        if t and (t['last'] > 3 * INIT_STD or (t['last_quarter_slope_per_100it'] or 0) > 0.05 * INIT_STD):
            flags.append(f'std runaway on dim{d}: last {t["last"]:.3f}, last-quarter slope {t["last_quarter_slope_per_100it"]:+.3f}/100 it')
    if m['mu_norm_p50'] > 20 * max(m['std']):
        flags.append(f'mean-action runaway: |mu| median {m["mu_norm_p50"]:.2f} vs std max {max(m["std"]):.3f} (ratio {m["ratio_p50"]:.0f})')
    if m['frac_below_dead'] > 0.20:
        flags.append(f'dead-zone actions: {100 * m["frac_below_dead"]:.0f} % of validation rows below |a| = {DEAD} (direction held)')
    if rep['reset_tries_max'] is not None and rep['reset_tries_max'] >= 20:
        flags.append('a reset hit the retry budget')
    if rep['flagged_starts']:
        flags.append(f'{rep["flagged_starts"]} flagged starts')
    if abs(rep['s_per_iter'] - F3_S_PER_ITER) / F3_S_PER_ITER > 0.5:
        flags.append(f'throughput {rep["s_per_iter"]:.2f} s/it is > 50 % off F3 ({F3_S_PER_ITER} s/it)')
    rep['implementation_flags'] = flags
    rep['note'] = ('Flags are IMPLEMENTATION health (may halt for repair, recorded as an amendment). Bucket fractions, episode lengths and rewards are '
                   'RESULTS: they change nothing (PHASE_B §8 Phase D EXECUTION item 5).')
    out = a.out or ISAAC / 'p3_results/phaseD/health' / f'{pdir.name}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    e, q = rep['episodes_all'], rep['episodes_last_quarter']
    print(f"{rep['policy']}: {rep['iters']} it, {rep['s_per_iter']:.2f} s/it, {rep['env_steps_per_s']:.1f} env-steps/s, VRAM {rep['vram_peak_gb']:.2f} GB, "
          f"resets {rep['resets']} (tries max {rep['reset_tries_max']}), flagged starts {rep['flagged_starts']}")
    print(f"  episodes all n={e['n']}: A {e['A']:.3f} B {e['B']:.3f} C {e['C']:.3f} len {e['len_mean']:.0f}  |  last quarter n={q['n']}: A {q['A']:.3f} B {q['B']:.3f} C {q['C']:.3f} len {q['len_mean']:.0f}")
    for tag, t in tb.items():
        print(f"  {tag:24s} first {t['first']:8.4f}  last {t['last']:8.4f}  min {t['min']:8.4f}  max {t['max']:8.4f}  last-quarter slope {t['last_quarter_slope_per_100it']}")
    print(f"  actor on {m['rows']} validation obs rows: |mu| p05/p50/p95/max {m['mu_norm_p05']:.3f}/{m['mu_norm_p50']:.3f}/{m['mu_norm_p95']:.3f}/{m['mu_norm_max']:.3f}, "
          f"std {np.round(m['std'], 4).tolist()}, |mu|/sigma p50 {m['ratio_p50']:.1f}, below dead zone {100 * m['frac_below_dead']:.1f} %")
    print('  IMPLEMENTATION FLAGS: ' + ('; '.join(flags) if flags else 'none') + f'\n  report: {out}')
    return 1 if flags else 0


if __name__ == '__main__':
    sys.exit(main())
