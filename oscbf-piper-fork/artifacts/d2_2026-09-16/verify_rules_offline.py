"""EXACT offline evaluation of alternative VERIFY rules on D2-1a's held verify windows (the pose is static, so no trajectory
dependence): (a) acceptance_v2 = claim & 0.90<=vf_hat<=1.2, 10 consecutive [registered]; (b) usable_view_v2 candidate = claim only,
10 consecutive (no vf_hat band); (c) claim & vf_hat<=1.2 (upper bound kept, lower dropped). Delivered estimate = mean p_est_root over
the 10 firing rows; e_ver vs truth; verified_and_accurate (<=30 mm); false verifies (>30 mm) with max. Reported for ALL returning envs
and for the REACHED subset, both arms. Descriptive — the registered D2-1 primary is rule (a)."""
import os, numpy as np
from pathlib import Path
I = Path(os.environ.get('D2_ROOT', '/mnt/data/isaac_so_arm101/p3_results/d2_1a_2026-09-16')); SEEDS = [22345, 22346, 22347]; B = 300
RULES = {'(a) acceptance_v2: claim & 0.90<=vf_hat<=1.2': lambda cl, vh: cl & np.isfinite(vh) & (vh >= 0.9) & (vh <= 1.2),
         '(b) claim only (no band)': lambda cl, vh: cl,
         '(c) claim & vf_hat<=1.2 (upper only)': lambda cl, vh: cl & (~np.isfinite(vh) | (vh <= 1.2))}
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
for arm in ('best', 'inplace'):
    res = {r: dict(n=0, nr=0, fire=0, acc=0, false=0, fire_r=0, acc_r=0, false_r=0, ev=[], ef=[], vf=[]) for r in RULES}
    for s in SEEDS:
        d = I/f'{arm}_seed{s}'
        if not (d/'ap2.npz').exists(): continue
        a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); sched = a['d2_schedule']; RET, SET, VER = int(sched[1]), int(sched[2]), int(sched[3]); vs = B + RET + SET
        ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1); ret = a['returning'][-1] & (k1 < 0)   # registered population: contract TIMEOUTS (re-entered envs excluded)
        rr = a['d2_return_reached']; cl = ad['claim'].astype(bool); vh = ad['vf_hat'].astype(float); P = ad['p_est_root'].astype(float); T = a['target_root']; VF = a['vf'].astype(float)
        for rname, f in RULES.items():
            hot = f(cl, vh)[vs:vs+VER-1]                       # harness-aligned: the counter is reset AT decision vs (after reading row vs-1); decisions vs+1.. read rows vs..
            h = count10(hot) >= 10; j = np.where(h.any(0), h.argmax(0), -1)   # first row (within the window) completing a 10-run
            r = res[rname]
            for i in np.flatnonzero(ret):
                r['n'] += 1; r['nr'] += int(rr[i])
                if j[i] >= 0:
                    row = vs + j[i]; est = P[row-9:row+1, i].mean(0); ev = np.linalg.norm(est - T[i]) * 1000; acc = ev <= 30
                    r['fire'] += 1; r['acc'] += int(acc); r['false'] += int(not acc); r['ev'].append(ev); r['vf'].append(VF[row, i])
                    if not acc: r['ef'].append(ev)
                    if rr[i]: r['fire_r'] += 1; r['acc_r'] += int(acc); r['false_r'] += int(not acc)
    print(f"=== {arm.upper()} arm: verify rules on the held window (n returning = {res[list(RULES)[0]]['n']}, reached = {res[list(RULES)[0]]['nr']}) ===")
    print(f"  {'rule':46s} {'fires':>5s} {'VER&ACC':>7s} {'false':>5s} {'e_ver p50':>9s} {'p95':>6s} {'max':>7s} | {'reached: fires':>14s} {'VER&ACC':>7s} {'false':>5s} | {'true vf@fire p50':>16s}")
    for rname, r in res.items():
        ev = np.array(r['ev']); print(f"  {rname:46s} {r['fire']:5d} {r['acc']:7d} {r['false']:5d} {np.median(ev) if ev.size else float('nan'):9.1f} {np.percentile(ev,95) if ev.size else float('nan'):6.1f} {ev.max() if ev.size else float('nan'):7.0f} | {r['fire_r']:14d} {r['acc_r']:7d} {r['false_r']:5d} | {np.median(r['vf']) if r['vf'] else float('nan'):16.3f}")
