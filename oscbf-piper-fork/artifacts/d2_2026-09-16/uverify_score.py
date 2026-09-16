"""USABLE_VIEW_V2_PREREG §2 U-verify on D2-1b held windows (exact; the pose is static). Rule: claim & isfinite(vf_hat) & vf_hat <= 1.2, 10
consecutive; delivered estimate = window mean over the 10 firing rows. Primary accurate at <= 20 mm (30 mm beside); veto: max <= 30, n(>30)=0.
Paired BEST - INPLACE on the 175 common contract timeouts, Tango 95 %. Also the registered acceptance_v2 for reference, and the regime split."""
import os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path(os.environ.get('D2_ROOT', '/mnt/data/isaac_so_arm101/p3_results/d2_1b_2026-09-16')); SEEDS = [int(x) for x in os.environ.get('D2_SEEDS', '22345,22346,22347').split(',')]; B = 300
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
RULES = {'acceptance_v2 (registered D2 verify)': lambda cl, vh: cl & np.isfinite(vh) & (vh >= 0.9) & (vh <= 1.2),
         'usable_view_v2 (this prereg)': lambda cl, vh: cl & np.isfinite(vh) & (vh <= 1.2)}
BANDS = [(0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 9)]
for rname, f in RULES.items():
    S = {'best': {}, 'inplace': {}}; stats = {arm: dict(fire=0, acc20=0, acc30=0, bad=0, ev=[], band=np.zeros(4, int), badlist=[]) for arm in S}
    for arm in S:
        for s in SEEDS:
            d = I/f'{arm}_seed{s}'; a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); sched = a['d2_schedule']; vs = B + int(sched[1]) + int(sched[2]); VER = int(sched[3])
            ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1); to = a['returning'][-1] & (k1 < 0)
            cl = ad['claim'].astype(bool); vh = ad['vf_hat'].astype(float); P = ad['p_est_root'].astype(float); T = a['target_root']; VF = a['vf'].astype(float); ch = ad['c_hat'].astype(float)
            h = count10(f(cl, vh)[vs:vs+VER-1]) >= 10; j = np.where(h.any(0), h.argmax(0), -1)
            for i in np.flatnonzero(to):
                ok = 0
                if j[i] >= 0:
                    row = vs + j[i]; ev = np.linalg.norm(P[row-9:row+1, i].mean(0) - T[i]) * 1000; st = stats[arm]; st['fire'] += 1; st['ev'].append(ev)
                    st['acc20'] += int(ev <= 20); st['acc30'] += int(ev <= 30); ok = int(ev <= 20)
                    if ev > 30: st['bad'] += 1; st['badlist'].append((s, int(i), round(ev, 1), round(vh[row, i], 2), round(ch[row, i], 2), round(VF[row, i], 2)))
                    if ev <= 20:
                        for bi, (lo, hi) in enumerate(BANDS):
                            if lo <= VF[row, i] < hi: st['band'][bi] += 1
                S[arm][(s, int(i))] = ok
    common = sorted(set(S['best']) & set(S['inplace'])); b = np.array([S['best'][k] for k in common]); ii = np.array([S['inplace'][k] for k in common]); r = paired(b, ii, common, common)
    print(f"=== {rname} ===")
    for arm, st in stats.items():
        ev = np.array(st['ev']); print(f"  {arm:8s} fires {st['fire']:3d} | accurate<=20 {st['acc20']:3d}  <=30 {st['acc30']:3d} | inaccurate>30 {st['bad']:2d} | e_ver p50 {np.median(ev) if ev.size else float('nan'):5.1f} p95 {np.percentile(ev,95) if ev.size else float('nan'):5.1f} max {ev.max() if ev.size else float('nan'):5.1f} | accurate by true-vf band <0.5/0.5-0.7/0.7-0.9/>=0.9: {st['band'].tolist()}" + (f" | >30 mm: {st['badlist']}" if st['badlist'] else ""))
    veto = all(st['bad'] == 0 for st in stats.values()); dA = int(b.sum() - ii.sum())
    print(f"  PRIMARY (accurate <= 20 mm) paired on {len(common)} common timeouts: BEST {int(b.sum())} vs INPLACE {int(ii.sum())}  Δ {r['delta_hat']:+.4f} ({dA:+d})  Tango95 [{r['tango95'][0]:+.4f},{r['tango95'][1]:+.4f}]  discordant {r.get('n_discordant','?')} | veto (max<=30, n>30=0): {'OK' if veto else 'VETOED'}")
    if 'usable' in rname: print(f"  U-VERIFY on the dev pool (sizing, not confirmation): {'WINS' if r['tango95'][0] > 0 and dA >= 6 and veto else 'does not win'} (Tango lb > 0 AND Δ >= +6 AND veto)")
