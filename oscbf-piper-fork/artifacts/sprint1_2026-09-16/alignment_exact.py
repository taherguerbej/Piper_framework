"""Exact (identity-based) alignment test replacing the inconclusive correlation check of SPRINT1_PREREG §Data.
(i)  adapter.latched == ap2.latched row-for-row (the harness's own assertion, ap1_osc.py:1283)
(ii) adapter.r_true[k] == per_env.range_m[k] (both privileged camera->target distance) at lag 0, and NOT at lag +-1 on moving rows
(iii) per_env.vf == ap2.vf row-for-row
If all hold, adapter row k <-> ap2.vf row k is the same post-step state (exact), and the contract's s_k = vf[k-1] is the
DECISION-index convention (decision k is taken from the observation returned by step k-1), not a log offset."""
import numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
ROWS = {'circle': lambda s: I/f'phaseC/validation/circle_seed{s}',
        'random': lambda s: I/f'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}',
        'rl_seed1': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}',
        'hat_W3': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W3_seed{s}',
        'hat_W30': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
print(f"{'row':9s} {'(i) latched eq':>14s} {'(ii) |r_true-range_m| max lag0 / lag-1 / lag+1 (mm)':>52s} {'moving rows':>11s} {'(iii) vf eq max|d|':>18s}")
allok = True
for name, f in ROWS.items():
    eq_l = True; d0 = dm = dp = 0.0; mv = 0; dvf = 0.0
    for s in SEEDS:
        d = f(s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); pe = np.load(d/'per_env.npz')
        eq_l &= bool(np.array_equal(ad['latched'], a['latched']))
        rt = ad['r_true'].astype(float); rm = pe['range_m'].astype(float)
        moving = np.abs(np.diff(rm, axis=0)) > 1e-4                       # camera moved between k-1 and k
        d0 = max(d0, np.abs(rt - rm).max() * 1000)
        dm = max(dm, np.abs(rt[1:] - rm[:-1])[moving].max() * 1000) if moving.any() else dm   # r_true[k] vs range_m[k-1]
        dp = max(dp, np.abs(rt[:-1] - rm[1:])[moving].max() * 1000) if moving.any() else dp   # r_true[k] vs range_m[k+1]
        mv += int(moving.sum())
        dvf = max(dvf, np.abs(pe['vf'].astype(float) - a['vf'].astype(float)).max())
    ok = eq_l and d0 < 0.01 and dm > 0.1 and dp > 0.1 and dvf < 1e-6; allok &= ok
    print(f"{name:9s} {str(eq_l):>14s} {d0:14.4f} / {dm:9.2f} / {dp:9.2f}{'':18s} {mv:11d} {dvf:18.2e}  {'PASS' if ok else 'FAIL'}")
print("\nVERDICT:", "adapter row k <-> ap2.vf row k is EXACT same-row on all seven rows" if allok else "alignment NOT established -- stop")
