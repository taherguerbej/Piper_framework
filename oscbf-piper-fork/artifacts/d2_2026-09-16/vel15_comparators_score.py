"""New-line comparators under vel15: circle and random on 22345-7, scored under acceptance_v2 (the new line's search stop) with the
contract's A/B/C, true-clear, and paired against the FROZEN 0.15 rows scene by scene (descriptive: the plant is the axis)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
NEW = {'circle': I/'vel15_comparators_2026-09-16/circle_seed{s}', 'random': I/'vel15_comparators_2026-09-16/random_seed{s}'}
OLD = {'circle': I/'phaseC/validation/circle_seed{s}', 'random': I/'phaseD/validation_random_support_20260915/random_seed{s}'}
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def score(d, hi):
    a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); ss = np.load(d/'start_state.npz'); VF = a['vf'].astype(np.float64); N = VF.shape[1]; e = np.arange(N)
    ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
    T = np.where(k1 > 0, VF[np.maximum(k1-1, 0), e], ss['vf'].astype(np.float64)); A = (k1 >= 0) & (T >= 0.9)
    # replay under the OTHER bound (superset/subset) so both rows can be read under acceptance_v2
    vh = ad['vf_hat'].astype(float); cl = ad['claim'].astype(bool); h = (count10(cl & np.isfinite(vh) & (vh >= 0.9) & (vh <= hi)) >= 10)[:B]; j = np.where(h.any(0), h.argmax(0), -1)
    Ar = (j >= 0) & (VF[np.maximum(j, 0), e] >= 0.9)
    clear = (np.concatenate([ss['vf'][None].astype(np.float64), VF[:B]], 0) >= 0.9).any(0)
    return dict(A=A, B=(k1 >= 0) & ~A, C=k1 < 0, A_v2=Ar, clear=clear, start=ss['vf'])
print(f"{'row':8s} {'plant':6s} {'A':>4s} {'B':>4s} {'C':>4s} {'clear':>5s} | A under acceptance_v2 (replay) | live rule in the cell")
res = {}
for drv in NEW:
    for plant, pat, hi in (('0.15', OLD[drv], 1.2), ('vel15', NEW[drv], 1.2)):
        recs = [score(Path(str(pat).format(s=s)), hi) for s in SEEDS]; cat = lambda k: np.concatenate([r[k] for r in recs])
        res[(drv, plant)] = dict(A=cat('A'), A_v2=cat('A_v2'), B=cat('B'), C=cat('C'), clear=cat('clear'), start=cat('start'))
        r = res[(drv, plant)]; print(f"{drv:8s} {plant:6s} {r['A'].sum():4d} {r['B'].sum():4d} {r['C'].sum():4d} {r['clear'].sum():5d} | {r['A_v2'].sum():4d}                          | {'acceptance_v2 (1.2), live' if plant == 'vel15' else 'first_stop_v1 live; A_v2 = replay under 1.2'}")
keys = [(s, i) for s in SEEDS for i in range(128)]
print("\n=== paired, same scenes: vel15 vs 0.15, both read under acceptance_v2 (1.2) ===")
for drv in NEW:
    o, n = res[(drv, '0.15')], res[(drv, 'vel15')]; assert np.allclose(o['start'], n['start']), "scenes differ"
    p = paired(n['A_v2'].astype(int), o['A_v2'].astype(int), keys, keys)
    print(f"{drv:8s} A_v2 {o['A_v2'].sum()} -> {n['A_v2'].sum()}  Δ {p['delta_hat']:+.4f} ({int(n['A_v2'].sum()-o['A_v2'].sum()):+d})  Tango95 [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}]  | ever-clear {o['clear'].sum()} -> {n['clear'].sum()}")
print("\n=== the NEW LINE's registered comparator rows (vel15, acceptance_v2): ===")
for drv in NEW: r = res[(drv, 'vel15')]; print(f"  {drv:8s} correct_stop_at_300 = {r['A'].sum()}/384   (B {r['B'].sum()}, C {r['C'].sum()}, ever-clear {r['clear'].sum()})")
o, n = res[('circle', 'vel15')], res[('random', 'vel15')]; p = paired(o['A'].astype(int), n['A'].astype(int), keys, keys)
print(f"  circle - random under vel15: Δ {p['delta_hat']:+.4f} Tango95 [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}]  (0.15 line: circle 161 vs random 148 under v1)")
