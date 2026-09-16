"""Item 2 follow-up (descriptive, dev pool): which DEPLOYABLE store rule picks the frame with the best true vf, and how good is the
LATCHED estimate at that frame? Population: TIMEOUT episodes (D2's return population) and all episodes. Rules are causal: each picks
a row from the episode's own pre-stop history using only c_hat / claim / row index."""
import numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
ROWS = {'circle': 'phaseC/validation/circle_seed{s}', 'random': 'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}', 'rl_seed1': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}', 'hat_W3': 'tier1_memory_hat_2026-09-16/hat_W3_seed{s}', 'hat_W30': 'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
RULES = ['argmax_c_all', 'last_claim', 'argmax_c_claim', 'recent_of_top3_c_claim', 'recent_of_top3_c_all', 'last_row']
def pick(rule, ch, cl):
    n = ch.size; idx = np.arange(n); claim_rows = idx[cl]
    if rule == 'argmax_c_all': return int(np.nanargmax(ch))
    if rule == 'last_row': return n - 1
    if rule == 'recent_of_top3_c_all': return int(np.max(np.argsort(np.nan_to_num(ch, nan=-1))[-3:]))
    if claim_rows.size == 0: return None
    if rule == 'last_claim': return int(claim_rows[-1])
    if rule == 'argmax_c_claim': return int(claim_rows[np.nanargmax(ch[claim_rows])])
    if rule == 'recent_of_top3_c_claim': return int(np.max(claim_rows[np.argsort(ch[claim_rows])[-3:]]))
res = {pop: {r: dict(reg=[], elat=[], vfp=[], noclaim=0) for r in RULES} for pop in ('timeouts', 'all')}
for name, pat in ROWS.items():
    for s in SEEDS:
        d = I/pat.format(s=s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); N = a['vf'].shape[1]
        ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1); vf = a['vf'].astype(np.float64); ch = ad['c_hat'].astype(float); cl = ad['claim'].astype(bool)
        P = ad['p_est_root'].astype(float); cs = np.cumsum(P, 0); m10 = np.full_like(P, np.nan); m10[9:] = (cs[9:] - np.concatenate([np.zeros((1,N,3)), cs[:-10]], 0)) / 10
        el = np.linalg.norm(m10 - a['target_root'][None], axis=-1) * 1000
        for e in range(N):
            n = k1[e] if k1[e] >= 0 else B
            if n < 10: continue
            t = vf[:n, e]; best = t.max()
            for pop in (('timeouts',) if k1[e] < 0 else ()) + ('all',):
                for r in RULES:
                    k = pick(r, ch[:n, e], cl[:n, e])
                    if k is None: res[pop][r]['noclaim'] += 1; k = pick('recent_of_top3_c_all', ch[:n, e], cl[:n, e])   # fallback when no claim exists
                    res[pop][r]['reg'].append(best - t[k]); res[pop][r]['elat'].append(el[k, e] if k >= 9 else np.nan); res[pop][r]['vfp'].append(t[k])
for pop in ('timeouts', 'all'):
    n = len(res[pop]['last_row']['reg'])
    print(f"=== {pop.upper()} (n={n} episodes; regret = max true vf - true vf at the picked row; e_lat = latched estimate AT that row) ===")
    print(f"  {'rule':26s} {'reg p50':>8s} {'reg p90':>8s} {'P<=.10':>7s} {'vf@pick p50':>11s} | {'e_lat p50':>9s} {'p95':>6s} {'max':>7s} {'P<=20':>6s} | {'no-claim fallback':>17s}")
    for r in RULES:
        q = res[pop][r]; reg = np.array(q['reg']); el = np.array(q['elat']); el = el[np.isfinite(el)]; vfp = np.array(q['vfp'])
        print(f"  {r:26s} {np.median(reg):8.3f} {np.percentile(reg,90):8.3f} {(reg<=0.10).mean():7.3f} {np.median(vfp):11.3f} | {np.median(el):9.1f} {np.percentile(el,95):6.1f} {el.max():7.0f} {(el<=20).mean():6.3f} | {q['noclaim']:17d}")
