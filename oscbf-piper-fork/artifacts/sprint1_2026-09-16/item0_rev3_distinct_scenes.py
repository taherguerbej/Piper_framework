"""Item 0 rev 3 (amendment 3 §1): the same surface with DISTINCT SCENES (seed, env) as the counting unit, pooled over the seven
rows; min-count = >= 20 distinct scenes AND >= 200 decisions; far-cell statistic = P(e_lat <= 20). Plus the CLAIM-GATED table
(what BEST's verify step would deliver): latched e_lat on claim==True pre-stop rows, by range bin."""
import json, numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
ROWS = {'circle': 'phaseC/validation/circle_seed{s}', 'random': 'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}', 'rl_seed1': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}', 'hat_W3': 'tier1_memory_hat_2026-09-16/hat_W3_seed{s}', 'hat_W30': 'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
VF_E = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1e9]; VF_L = ['0.50-0.60','0.60-0.70','0.70-0.80','0.80-0.85','0.85-0.90','0.90-0.95','>=0.95']
R_E = [0.20, 0.30, 0.40, 0.50, 0.65]; R_L = ['0.20-0.30','0.30-0.40','0.40-0.50','0.50-0.65']
cols = {k: [] for k in ('scene','vf','r','elat','claim','ch')}
for name, pat in ROWS.items():
    for s in SEEDS:
        d = I/pat.format(s=s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); N = a['vf'].shape[1]
        ex = a['exited'][:B]; first = np.where(ex.any(0), ex.argmax(0), B)
        P = ad['p_est_root'][:B].astype(float); cs = np.cumsum(P, 0); m10 = np.full_like(P, np.nan); m10[9:] = (cs[9:] - np.concatenate([np.zeros((1,N,3)), cs[:-10]], 0)) / 10
        el = np.linalg.norm(m10 - a['target_root'][None], axis=-1) * 1000
        kk, ee = np.meshgrid(np.arange(B), np.arange(N), indexing='ij'); pre = (kk < first[None, :]) & (kk >= 9)
        cols['scene'].append((s * 1000 + ee)[pre]); cols['vf'].append(a['vf'][:B].astype(np.float64)[pre]); cols['r'].append(ad['r_true'][:B].astype(float)[pre])
        cols['elat'].append(el[pre]); cols['claim'].append(ad['claim'][:B][pre]); cols['ch'].append(ad['c_hat'][:B].astype(float)[pre])
D = {k: np.concatenate(v) for k, v in cols.items()}
def cell(m):
    e = D['elat'][m]; ns = len(np.unique(D['scene'][m]))
    return dict(n_dec=int(m.sum()), n_scenes=int(ns), stated=bool(m.sum() >= 200 and ns >= 20),
                p50=float(np.median(e)) if e.size else None, p95=float(np.percentile(e, 95)) if e.size else None, mx=float(e.max()) if e.size else None,
                P20=float((e <= 20).mean()) if e.size else None, P30=float((e <= 30).mean()) if e.size else None)
vb = np.digitize(D['vf'], VF_E) - 1; rb = np.digitize(D['r'], R_E) - 1; ok = (vb >= 0) & (vb < 7) & (rb >= 0) & (rb < 4)
S = [[cell(ok & (vb == i) & (rb == j)) for j in range(4)] for i in range(7)]
print("=== Item 0 rev 3: PRIMARY e_lat, POOLED, unit = DISTINCT SCENES. Each cell: p95 mm [P(<=20)] n_dec/n_scenes ('!' = REFUSED: < 20 scenes or < 200 decisions) ===")
print("  vf \\ r      " + "".join(f"{l:>24s}" for l in R_L))
for i in range(7):
    print(f"  {VF_L[i]:10s}  " + "".join(f"{c['p95']:6.1f} [{c['P20']:.3f}] {c['n_dec']:6d}/{c['n_scenes']:<3d}{'' if c['stated'] else '!'}  " for c in S[i]))
region = [(VF_L[i], R_L[j]) for i in range(5) for j in range(4) if S[i][j]['stated'] and S[i][j]['p95'] <= 20]
top_fail = [(VF_L[6], R_L[j], round(S[6][j]['p95'], 1), round(S[6][j]['P20'], 3)) for j in range(4) if S[6][j]['stated'] and S[6][j]['p95'] > 20]
refused = [(VF_L[i], R_L[j], S[i][j]['n_scenes']) for i in range(7) for j in range(4) if not S[i][j]['stated']]
print(f"\n  0.11 (rev 3): sub-0.90 cells with p95 <= 20 mm and stated: {region}")
print(f"  premise falsifier, >=0.95 cells stated but p95 > 20: {top_fail if top_fail else 'none'}")
print(f"  REFUSED cells (distinct scenes < 20): {refused}")
print("\n=== D2 VERIFY CRITERION: latched e_lat on CLAIM==True pre-stop rows (any true vf), by range bin, unit = distinct scenes ===")
print(f"  {'range':10s} {'n_dec':>7s} {'scenes':>6s} {'p50':>6s} {'p95':>6s} {'max':>7s} {'P<=20':>6s} {'P<=30':>6s} | true-clear frac")
for j in range(4):
    m = D['claim'] & (rb == j); c = cell(m); tc = float((D['vf'][m] >= 0.9).mean()) if m.any() else float('nan')
    print(f"  {R_L[j]:10s} {c['n_dec']:7d} {c['n_scenes']:6d} {c['p50']:6.1f} {c['p95']:6.1f} {c['mx']:7.1f} {c['P20']:6.3f} {c['P30']:6.3f} | {tc:.3f}")
m = D['claim']; c = cell(m); print(f"  {'ALL':10s} {c['n_dec']:7d} {c['n_scenes']:6d} {c['p50']:6.1f} {c['p95']:6.1f} {c['mx']:7.1f} {c['P20']:6.3f} {c['P30']:6.3f} | {float((D['vf'][m] >= 0.9).mean()):.3f}")
m2 = D['claim'] & (D['r'] <= 0.40); c2 = cell(m2); print(f"  {'r<=0.40':10s} {c2['n_dec']:7d} {c2['n_scenes']:6d} {c2['p50']:6.1f} {c2['p95']:6.1f} {c2['mx']:7.1f} {c2['P20']:6.3f} {c2['P30']:6.3f}")
print("  (claim = c_hat >= 0.90 & border >= 20 px & fk_clear; single-frame claims, not the 10-consecutive hold — the hold can only tighten this)")
json.dump(dict(surface=S, region=region, top_fail=top_fail, refused=refused), open('/mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/item0_rev3_distinct_scenes.json', 'w'), indent=1)
