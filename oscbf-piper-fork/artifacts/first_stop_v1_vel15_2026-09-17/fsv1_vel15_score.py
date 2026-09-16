"""first_stop_v1 comparators on vel15 (FIRST_STOP_V1_VEL15_PREREG_2026-09-17.md): A/B/C/ever-clear per driver under the live rule (1.036);
paired vel15 - 0.15 under first_stop_v1 (plant axis); circle - random on vel15 under v1; the four registered numbers on one line."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
NEW = {'circle': I/'first_stop_v1_vel15_2026-09-17/circle_seed{s}', 'random': I/'first_stop_v1_vel15_2026-09-17/random_seed{s}'}
OLD = {'circle': I/'phaseC/validation/circle_seed{s}', 'random': I/'phaseD/validation_random_support_20260915/random_seed{s}'}
V2 = {'circle': I/'vel15_comparators_2026-09-16/circle_seed{s}', 'random': I/'vel15_comparators_2026-09-16/random_seed{s}'}
def score(d):
    a = np.load(d/'ap2.npz'); ss = np.load(d/'start_state.npz'); VF = a['vf'].astype(np.float64); N = VF.shape[1]; e = np.arange(N)
    hi = json.load(open(d/'ap1_osc.json'))['ap2']['stop_vf_hat_max']
    ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
    T = np.where(k1 > 0, VF[np.maximum(k1-1, 0), e], ss['vf'].astype(np.float64)); A = (k1 >= 0) & (T >= 0.9)
    clear = (np.concatenate([ss['vf'][None].astype(np.float64), VF[:B]], 0) >= 0.9).any(0)
    return dict(A=A, B=(k1 >= 0) & ~A, C=k1 < 0, clear=clear, start=ss['vf'].astype(np.float64), hi=hi)
keys = [(s, i) for s in SEEDS for i in range(128)]; res = {}
print(f"{'row':8s} {'plant':6s} {'rule':6s} {'A':>4s} {'B':>4s} {'C':>4s} {'clear':>5s}")
for drv in NEW:
    for plant, pat in (('0.15', OLD[drv]), ('vel15', NEW[drv])):
        recs = [score(Path(str(pat).format(s=s))) for s in SEEDS]; cat = lambda k: np.concatenate([r[k] for r in recs])
        assert all(abs(r['hi'] - 1.036) < 1e-9 for r in recs), f"{drv} {plant}: cell not under 1.036"
        res[(drv, plant)] = dict(A=cat('A'), B=cat('B'), C=cat('C'), clear=cat('clear'), start=cat('start'))
        r = res[(drv, plant)]; print(f"{drv:8s} {plant:6s} {'v1':6s} {r['A'].sum():4d} {r['B'].sum():4d} {r['C'].sum():4d} {r['clear'].sum():5d}")
print("\n=== paired, same scenes: vel15 - 0.15 under first_stop_v1 (plant axis, descriptive) ===")
for drv in NEW:
    o, n = res[(drv, '0.15')], res[(drv, 'vel15')]; assert np.allclose(o['start'], n['start']), 'scenes differ'
    p = paired(n['A'].astype(int), o['A'].astype(int), keys, keys)
    print(f"{drv:8s} A {o['A'].sum()} -> {n['A'].sum()}  Δ {p['delta_hat']:+.4f} ({int(n['A'].sum()-o['A'].sum()):+d})  Tango95 [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}]  | ever-clear {o['clear'].sum()} -> {n['clear'].sum()}  (vel15 A/A band ±0.99 pp per driver, measured under 1.2)")
c, r_ = res[('circle', 'vel15')], res[('random', 'vel15')]; p = paired(c['A'].astype(int), r_['A'].astype(int), keys, keys)
print(f"\ncircle - random on vel15 under first_stop_v1: {c['A'].sum()} vs {r_['A'].sum()}  Δ {p['delta_hat']:+.4f} Tango95 [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}]   (0.15: 161 vs 148)")
v2c = sum(int(score(Path(str(V2['circle']).format(s=s)))['A'].sum()) for s in SEEDS) if all(Path(str(V2['circle']).format(s=s)).exists() for s in SEEDS) else None
v2r = sum(int(score(Path(str(V2['random']).format(s=s)))['A'].sum()) for s in SEEDS) if v2c is not None else None
print(f"\n=== the vel15 line's registered comparator rows (validation pool 22345-7, 384 scenes) ===")
print(f"  first_stop_v1 (1.036): circle {c['A'].sum()} / random {r_['A'].sum()}   |   acceptance_v2 (1.2): circle {v2c} / random {v2r}   |   0.15 line under v1: circle 161 / random 148")
