"""vel15 A/A floor (VEL15_AA_PREREG_2026-09-16.md): repeat vs original, paired on the same 384 scenes per driver; primary A = correct stop at
300 under the live rule (acceptance_v2). Band = Tango95 half-width (pp); single-cell floor = max |dA| per 128; pooled band over 12 cell-pairs."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
ORIG = I/'vel15_comparators_2026-09-16'; REP = I/'vel15_aa_2026-09-16'
def score(d):
    a = np.load(d/'ap2.npz'); ss = np.load(d/'start_state.npz'); VF = a['vf'].astype(np.float64); N = VF.shape[1]; e = np.arange(N)
    ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
    T = np.where(k1 > 0, VF[np.maximum(k1-1, 0), e], ss['vf'].astype(np.float64)); A = (k1 >= 0) & (T >= 0.9)
    return dict(A=A, k1=k1, start=ss['vf'].astype(np.float64), stop=k1 >= 0)
keys = [(s, i) for s in SEEDS for i in range(128)]; allo, allr, allk = [], [], []
print(f"{'driver':7s} {'orig A':>6s} {'rep A':>6s} {'dA':>4s}  Tango95           band(pp)  discordant  k1-shifts  per-cell dA")
for drv in ('circle', 'random'):
    o = [score(ORIG/f'{drv}_seed{s}') for s in SEEDS]; r = [score(REP/f'{drv}_seed{s}') for s in SEEDS]
    for x, y in zip(o, r): assert np.array_equal(x['start'], y['start']), 'scenes differ'
    O = np.concatenate([x['A'] for x in o]); R = np.concatenate([x['A'] for x in r]); kO = np.concatenate([x['k1'] for x in o]); kR = np.concatenate([x['k1'] for x in r])
    p = paired(R.astype(int), O.astype(int), keys, keys); band = 100 * (p['tango95'][1] - p['tango95'][0]) / 2
    per = [int(y['A'].sum() - x['A'].sum()) for x, y in zip(o, r)]
    print(f"{drv:7s} {O.sum():6d} {R.sum():6d} {int(R.sum()-O.sum()):+4d}  [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}]  ±{band:.2f}    {int((O != R).sum()):4d}        {int((kO != kR).sum()):4d}      {per}")
    if p['tango95'][0] > 0 or p['tango95'][1] < 0: print(f"   DRIFT on {drv}: the interval excludes 0 -- reported as drift, not noise (prereg)")
    allo.append(O); allr.append(R); allk += [(drv, s, i) for s in SEEDS for i in range(128)]
O = np.concatenate(allo); R = np.concatenate(allr); p = paired(R.astype(int), O.astype(int), allk, allk)
cells = [abs(int(np.load(REP/f'{d}_seed{s}/ap2.npz')['exited'][:B+1].any(0).sum()) - int(np.load(ORIG/f'{d}_seed{s}/ap2.npz')['exited'][:B+1].any(0).sum())) for d in ('circle','random') for s in SEEDS]
print(f"\npooled (12 cell-pairs, 768 scene-pairs): dA {int(R.sum()-O.sum()):+d}  Tango95 [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}]  -> vel15 A/A band ±{100*(p['tango95'][1]-p['tango95'][0])/2:.2f} pp")
per = []
for d in ('circle','random'):
    for s in SEEDS: per.append(abs(int(score(REP/f'{d}_seed{s}')['A'].sum()) - int(score(ORIG/f'{d}_seed{s}')['A'].sum())))
print(f"single-cell floor = max |dA| per 128 over the six cells: {max(per)}  (per cell {per}; 0.15 line: ~1)")
