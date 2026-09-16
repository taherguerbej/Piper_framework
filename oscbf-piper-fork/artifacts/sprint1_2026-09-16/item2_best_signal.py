"""SPRINT1_PREREG Item 2: deployable BEST signal -- argmax regret vs the true best, per episode, pre-stop rows."""
import json, numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
OUT = Path('/mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16')
ROWS = {'circle': lambda s: I/f'phaseC/validation/circle_seed{s}',
        'random': lambda s: I/f'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}',
        'rl_seed1': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}',
        'hat_W3': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W3_seed{s}',
        'hat_W30': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
SIGS = ['vf_hat', 'c_hat', 'mean10_vf_hat', 'mean10_c_hat', 'c_hat_x_vf_hat']
def m10(x):
    out = np.full_like(x, np.nan); c = np.nancumsum(np.nan_to_num(x), axis=0); out[9:] = (c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:]), c[:-10]], 0)) / 10.0; return out
res = {n: {s: dict(regret=[], sep=[], regret_top3=[]) for s in SIGS} for n in ROWS}; skipped = {n: 0 for n in ROWS}
for name, f in ROWS.items():
    for s in SEEDS:
        d = f(s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz')
        ex = a['exited'][:B]; first = np.where(ex.any(0), ex.argmax(0), B)
        vf = a['vf'][:B].astype(float); vh = ad['vf_hat'][:B].astype(float); ch = ad['c_hat'][:B].astype(float)
        S = {'vf_hat': vh, 'c_hat': ch, 'mean10_vf_hat': m10(vh), 'mean10_c_hat': m10(ch), 'c_hat_x_vf_hat': ch * vh}
        for e in range(vf.shape[1]):
            n = int(first[e]);
            if n < 10: skipped[name] += 1; continue
            t = vf[:n, e]; kt = int(t.argmax()); best = t[kt]
            for sn, sv in S.items():
                x = sv[:n, e]
                if not np.isfinite(x).any(): skipped[name] += 1; continue
                ks = int(np.nanargmax(x)); res[name][sn]['regret'].append(best - t[ks]); res[name][sn]['sep'].append(abs(ks - kt))
                top3 = np.argsort(np.nan_to_num(x, nan=-np.inf))[-3:]; res[name][sn]['regret_top3'].append(best - t[top3].max())
rep = {}
print(f"{'row':9s} {'signal':15s} {'p50':>6s} {'p90':>6s} {'p95':>6s} {'P<=.05':>7s} {'P<=.10':>7s} {'sep p50':>8s} {'top3 p90':>9s}  n")
for name in ROWS:
    rep[name] = {}
    for sn in SIGS:
        r = np.array(res[name][sn]['regret']); sp = np.array(res[name][sn]['sep']); r3 = np.array(res[name][sn]['regret_top3'])
        rep[name][sn] = dict(n=int(r.size), p50=float(np.median(r)), p90=float(np.percentile(r,90)), p95=float(np.percentile(r,95)), P05=float((r<=0.05).mean()), P10=float((r<=0.10).mean()), sep_p50=float(np.median(sp)), top3_p90=float(np.percentile(r3,90)))
        q = rep[name][sn]; print(f"{name:9s} {sn:15s} {q['p50']:6.3f} {q['p90']:6.3f} {q['p95']:6.3f} {q['P05']:7.3f} {q['P10']:7.3f} {q['sep_p50']:8.0f} {q['top3_p90']:9.3f}  {q['n']}")
print("\n=== POOLED over seven rows; freeze rule = lowest pooled p90 subject to within 0.02 of the best S on EVERY row ===")
pooled = {sn: np.concatenate([res[n][sn]['regret'] for n in ROWS]) for sn in SIGS}
p90 = {sn: float(np.percentile(v, 90)) for sn, v in pooled.items()}
best_per_row = {n: min(rep[n][sn]['p90'] for sn in SIGS) for n in ROWS}
every = {sn: all(rep[n][sn]['p90'] - best_per_row[n] <= 0.02 for n in ROWS) for sn in SIGS}
for sn in SIGS: print(f"  {sn:15s} pooled p90 {p90[sn]:.3f}  every-row clause {'PASS' if every[sn] else 'fail: ' + ','.join(n for n in ROWS if rep[n][sn]['p90'] - best_per_row[n] > 0.02)}")
elig = [sn for sn in SIGS if every[sn]]; frozen = min(elig, key=lambda s: p90[s]) if elig else min(SIGS, key=lambda s: p90[s])
pool3 = float(np.percentile(np.concatenate([res[n][frozen]['regret_top3'] for n in ROWS]), 90))
verdict = 'SUPPORTED (argmax of one scalar)' if p90[frozen] <= 0.10 else ('FALSIFIED (p90 > 0.20)' if p90[frozen] > 0.20 else 'SUPPORTED WITH TOP-3 STORE')
print(f"\n  FROZEN BEST signal: {frozen}  (every-row clause {'satisfied' if elig else 'NOT satisfied by any S -- pooled winner frozen, losing rows named above'})")
print(f"  pooled p90 regret {p90[frozen]:.3f}  ->  {verdict};  best-of-top-3 pooled p90 regret {pool3:.3f}")
print(f"  episodes skipped (< 10 pre-stop rows or all-NaN signal): {skipped}")
rep['pooled_p90'] = p90; rep['frozen'] = frozen; rep['verdict'] = verdict; rep['top3_pooled_p90'] = pool3; rep['skipped'] = skipped
json.dump(rep, open(OUT/'item2_best_signal.json', 'w'), indent=1)
