"""D2_PLANT_VEL15_PREREG §3-§4: pair the vel15 run (D2_NEW) against the frozen D2-1b cells (D2_REF) scene by scene.
Endpoints: return_reached on common timeouts (primary), joint-4 envelope excursions during search, search A/B/C shift, verified-and-accurate
under acceptance_v2 and usable_view_v2 (<=20 mm), vetoes (max e_ver <= 30, 0 inaccurate), mechanics descriptives. Decision rule printed."""
import os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
REF = Path(os.environ.get('D2_REF', '/mnt/data/isaac_so_arm101/p3_results/d2_1b_2026-09-16')); NEW = Path(os.environ.get('D2_NEW', '/mnt/data/isaac_so_arm101/p3_results/d2_1c_vel15_2026-09-16'))
SEEDS = [22345, 22346, 22347]; B = 300
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def cell(d):
    a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); pe = np.load(d/'per_env.npz'); ss = np.load(d/'start_state.npz'); sched = a['d2_schedule']; RET, SET, VER = map(int, sched[1:4]); vs = B + RET + SET
    ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1); VF = a['vf'].astype(np.float64); N = VF.shape[1]; e = np.arange(N)
    T0 = np.where(k1 > 0, VF[np.maximum(k1-1, 0), e], ss['vf']); A = (k1 >= 0) & (T0 >= 0.9); Bm = (k1 >= 0) & ~A; to = a['returning'][-1] & (k1 < 0)
    Q = pe['q_left'].astype(float); lo, hi = pe['limits_lo'], pe['limits_hi']; j4out = ((Q[:B, :, 3] > hi[3] + 0.05) | (Q[:B, :, 3] < lo[3] - 0.05)).any(0)
    cl = ad['claim'].astype(bool); vh = ad['vf_hat'].astype(float); P = ad['p_est_root'].astype(float); T = a['target_root']
    def ver(hot):
        h = count10(hot[vs:vs+VER-1]) >= 10; j = np.where(h.any(0), h.argmax(0), -1); out = np.zeros(N, int); ev = np.full(N, np.nan)
        for i in e[to]:
            if j[i] >= 0: row = vs + j[i]; ev[i] = np.linalg.norm(P[row-9:row+1, i].mean(0) - T[i]) * 1000; out[i] = int(ev[i] <= 20)
        return out, ev
    v2, ev2 = ver(cl & np.isfinite(vh) & (vh >= 0.9) & (vh <= 1.2)); uv, evu = ver(cl & np.isfinite(vh) & (vh <= 1.2))
    dq = np.abs(Q[B+RET-1] - a['d2_q_best']).max(1)
    return dict(A=A, B=Bm, to=to, reached=a['d2_return_reached'].astype(bool), j4out=j4out, v2=v2, uv=uv, ev2=ev2, evu=evu, dq=dq, start=ss['vf'], N=N)
for arm in ('best', 'inplace'):
    R = {}; Nn = {}; keys = []
    for s in SEEDS:
        if not (NEW/f'{arm}_seed{s}'/'ap2.npz').exists(): print(f"{arm} seed {s}: new cell missing"); continue
        R[s] = cell(REF/f'{arm}_seed{s}'); Nn[s] = cell(NEW/f'{arm}_seed{s}'); keys += [(s, i) for i in range(R[s]['N'])]
        assert np.allclose(R[s]['start'], Nn[s]['start']), "scenes differ"
    if not R: continue
    cat = lambda D, k: np.concatenate([D[s][k] for s in R])
    rA, nA, rB, nB, rto, nto = cat(R,'A'), cat(Nn,'A'), cat(R,'B'), cat(Nn,'B'), cat(R,'to'), cat(Nn,'to')
    print(f"=== {arm.upper()} (n={len(keys)}; ref = frozen D2-1b 0.15, new = vel15) ===")
    print(f"  search: A {rA.sum()} -> {nA.sum()} (Δ {int(nA.sum()-rA.sum()):+d}; floor ±3) | B {rB.sum()} -> {nB.sum()} | timeouts {rto.sum()} -> {nto.sum()} | common timeouts {(rto & nto).sum()}")
    rj, nj = cat(R,'j4out'), cat(Nn,'j4out'); print(f"  joint-4 outside the envelope during SEARCH: {rj.sum()}/{len(keys)} -> {nj.sum()}/{len(keys)}   (falsifier: >= 20/128 per cell under 1.5 = {nj.sum()/len(R):.1f} per cell)")
    common = rto & nto; rr, nr = cat(R,'reached'), cat(Nn,'reached'); ck = [k for k, m in zip(keys, common) if m]
    pr = paired(nr[common].astype(int), rr[common].astype(int), ck, ck)
    print(f"  PRIMARY return_reached on {common.sum()} common timeouts: {rr[common].sum()} -> {nr[common].sum()}  Δ {pr['delta_hat']:+.4f} ({int(nr[common].sum()-rr[common].sum()):+d})  Tango95 [{pr['tango95'][0]:+.4f},{pr['tango95'][1]:+.4f}]")
    rd, nd = cat(R,'dq'), cat(Nn,'dq'); print(f"  |dq| at return end (timeouts) p50/p95: {np.median(rd[rto]):.4f}/{np.percentile(rd[rto],95):.3f} -> {np.median(nd[nto]):.4f}/{np.percentile(nd[nto],95):.3f} rad")
    for lab, k, ek in (('acceptance_v2', 'v2', 'ev2'), ('usable_view_v2', 'uv', 'evu')):
        rv, nv = cat(R,k), cat(Nn,k); re_, ne_ = cat(R,ek), cat(Nn,ek); pv = paired(nv[common], rv[common], ck, ck)
        nbad = int((ne_ > 30).sum()); rbad = int((re_ > 30).sum())
        print(f"  verified&accurate<=20 ({lab}): {rv[rto].sum()} -> {nv[nto].sum()} (all timeouts) | common: {rv[common].sum()} -> {nv[common].sum()} Δ {pv['delta_hat']:+.4f} [{pv['tango95'][0]:+.4f},{pv['tango95'][1]:+.4f}] | inaccurate>30: {rbad} -> {nbad} | max e_ver {np.nanmax(re_) if np.isfinite(re_).any() else float('nan'):.1f} -> {np.nanmax(ne_) if np.isfinite(ne_).any() else float('nan'):.1f} mm")
    if arm == 'best':
        adopt = pr['tango95'][0] > 0 and (nr[common].sum() - rr[common].sum()) >= 6 and nj.sum() < rj.sum() and int((cat(Nn,'evu') > 30).sum()) == 0 and int((cat(Nn,'ev2') > 30).sum()) == 0 and abs(int(nA.sum() - rA.sum())) <= 3
        print(f"  DECISION (§4): {'ADOPT vel15 as the D2 plant' if adopt else 'DO NOT ADOPT — see the failing clause above'}")
