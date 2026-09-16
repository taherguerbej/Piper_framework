"""Follow-ups to the adversarial review (CPU, read-only). 1: reconcile STEP96 (median-by-episode) vs C3 (pooled) on WHICH gate
refuses true-clear frames, restricted to the acceptance-failure episodes. 2: e_lat of frames refused by FK/border ONLY (c_hat>=0.90,
true-clear) -- are the geometric gates over-refusing well-localised frames? 3: the winner's B pool tail and vf_hat at its stops.
4: d_hi1.2 on the fresh pool (POST-HOC read, labelled; the registered confirmation is d_hi-inf only)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results'); B = 300; LO, HI = 0.90, 1.036
ROWS = {'circle': ('phaseC/validation/circle_seed{s}', [22345,22346,22347]),
        'random': ('phaseD/validation_random_support_20260915/random_seed{s}', [22345,22346,22347]),
        'rl_seed0': ('phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}', [22345,22346,22347]),
        'rl_seed1': ('phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}', [22345,22346,22347]),
        'rl_seed2': ('phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}', [22345,22346,22347]),
        'hat_W3': ('tier1_memory_hat_2026-09-16/hat_W3_seed{s}', [22345,22346,22347]),
        'hat_W30': ('tier1_memory_hat_2026-09-16/hat_W30_seed{s}', [22345,22346,22347])}
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def load(d):
    a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); ss = np.load(d/'start_state.npz')
    vf = a['vf'].astype(np.float64); ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1); N = vf.shape[1]
    T = np.empty((B+1, N)); T[0] = ss['vf']; T[1:] = vf[:B]
    P = ad['p_est_root'].astype(float); cs = np.cumsum(P, 0); m10 = np.full_like(P, np.nan); m10[9:] = (cs[9:] - np.concatenate([np.zeros((1,)+P.shape[1:]), cs[:-10]], 0)) / 10
    return dict(vf=vf, T=T, k1=k1, N=N, ch=ad['c_hat'].astype(float), vh=ad['vf_hat'].astype(float), bd=ad['border_px'] >= 20, fk=ad['fk_clear'].astype(bool),
                cl=ad['claim'].astype(bool), elat=np.linalg.norm(m10 - a['target_root'][None], axis=-1) * 1000)
def first_hold(hot): h = (count10(hot) >= 10)[:B]; return np.where(h.any(0), h.argmax(0), -1)

print("=== 1. WHICH GATE refuses true-clear frames, ACCEPTANCE-FAILURE episodes only (held clear >=10, never accepted 10) ===")
print("   pooled-by-decision fractions of refused true-clear frames  |  median-by-episode of the same fractions (the STEP96 statistic)")
print(f"{'row':9s} {'n_ep':>4s} {'n_ref':>6s} | {'c>=.9(geo only)':>15s} {'fk':>6s} {'bord':>6s} {'c<.9 gate ok':>12s} {'c<.7 ok':>8s} | {'med fk':>7s} {'med bd':>7s} {'med c<.9':>9s}")
for name, (pat, seeds) in ROWS.items():
    pooled = dict(n=0, geo=0, fk=0, bd=0, cok=0, c7=0); meds = dict(fk=[], bd=[], c=[]); nep = 0
    for s in seeds:
        c = load(I/pat.format(s=s))
        for e in range(c['N']):
            k1 = c['k1'][e]; n = k1 if k1 >= 0 else B
            if k1 >= 0 and c['T'][k1, e] >= 0.9: continue                   # converted
            if k1 >= 0: continue                                            # false stop first
            clear = c['vf'][:n, e] >= 0.9
            if not clear.any(): continue
            # acceptance-failure: longest clear run >= 10 (fixation would be < 10)
            r = 0; best = 0
            for v in clear: r = r+1 if v else 0; best = max(best, r)
            if best < 10: continue
            nep += 1
            ref = clear & ~c['cl'][:n, e]
            if not ref.any(): continue
            ch = c['ch'][:n, e][ref]; fk = ~c['fk'][:n, e][ref]; bd = ~c['bd'][:n, e][ref]
            geo = (ch >= 0.9); cok = (ch < 0.9) & ~fk & ~bd; c7 = (ch < 0.7) & ~fk & ~bd
            pooled['n'] += ref.sum(); pooled['geo'] += geo.sum(); pooled['fk'] += fk.sum(); pooled['bd'] += bd.sum(); pooled['cok'] += cok.sum(); pooled['c7'] += c7.sum()
            meds['fk'].append(fk.mean()); meds['bd'].append(bd.mean()); meds['c'].append((ch < 0.9).mean())
    n = max(pooled['n'], 1)
    print(f"{name:9s} {nep:4d} {pooled['n']:6d} | {pooled['geo']/n:15.3f} {pooled['fk']/n:6.3f} {pooled['bd']/n:6.3f} {pooled['cok']/n:12.3f} {pooled['c7']/n:8.3f} | {np.median(meds['fk']):7.3f} {np.median(meds['bd']):7.3f} {np.median(meds['c']):9.3f}")

print("\n=== 2. Are the geometric gates over-refusing GOOD frames? e_lat on pre-stop TRUE-CLEAR frames with c_hat>=0.90 & vf_hat in band, split by gate ===")
print(f"{'subset':34s} {'n_dec':>7s} {'n_ep':>5s} {'p50':>6s} {'p95':>7s} {'P<=20':>6s}")
acc = {k: [] for k in ('claim ok (accepted)', 'FK-refused only', 'border-refused only', 'both refused')}; eps = {k: set() for k in acc}
for name, (pat, seeds) in ROWS.items():
    for s in seeds:
        c = load(I/pat.format(s=s))
        for e in range(c['N']):
            k1 = c['k1'][e]; n = k1 if k1 >= 0 else B; kk = np.arange(9, n)
            if kk.size == 0: continue
            base = (c['vf'][kk, e] >= 0.9) & (c['ch'][kk, e] >= 0.9) & np.isfinite(c['vh'][kk, e]) & (c['vh'][kk, e] >= LO) & (c['vh'][kk, e] <= HI)
            fk = c['fk'][kk, e]; bd = c['bd'][kk, e]; el = c['elat'][kk, e]
            for key, m in (('claim ok (accepted)', base & fk & bd), ('FK-refused only', base & ~fk & bd), ('border-refused only', base & fk & ~bd), ('both refused', base & ~fk & ~bd)):
                if m.any(): acc[key].extend(el[m].tolist()); eps[key].add((name, s, e))
for key, v in acc.items():
    v = np.array(v)
    if v.size == 0: print(f"{key:34s} {0:7d} {0:5d}   (empty subset)"); continue
    print(f"{key:34s} {v.size:7d} {len(eps[key]):5d} {np.median(v):6.1f} {np.percentile(v,95):7.1f} {(v<=20).mean():6.3f}")

print("\n=== 3. The winner's (d_hi-inf) false stops: e_lat tail and vf_hat at the stop; and correct v1 stops it converts to false ===")
fsE = []; vhs = []; conv = 0; conv_scenes = []
for name, (pat, seeds) in ROWS.items():
    for s in seeds:
        c = load(I/pat.format(s=s)); e = np.arange(c['N'])
        band1 = c['cl'] & np.isfinite(c['vh']) & (c['vh'] >= LO) & (c['vh'] <= HI); band2 = c['cl'] & np.isfinite(c['vh']) & (c['vh'] >= LO)
        j1, j2 = first_hold(band1), first_hold(band2)
        Bm = (j2 >= 0) & (c['vf'][np.maximum(j2, 0), e] < 0.9); fsE.extend(c['elat'][j2[Bm], e[Bm]].tolist()); vhs.extend(c['vh'][j2[j2 >= 0], e[j2 >= 0]].tolist())
        cv = (j1 >= 0) & (c['vf'][np.maximum(j1, 0), e] >= 0.9) & Bm; conv += int(cv.sum()); conv_scenes.extend([(name, s, int(i)) for i in e[cv]])
fsE = np.array(fsE); vhs = np.array(vhs)
print(f"winner B pool n={fsE.size}: e_lat p50 {np.median(fsE):.1f} p95 {np.percentile(fsE,95):.1f} max {fsE.max():.0f} | > 20 mm: {(fsE>20).sum()} ({100*(fsE>20).mean():.1f} %) | > 30 mm: {(fsE>30).sum()} ({100*(fsE>30).mean():.1f} %) | > 100 mm: {(fsE>100).sum()}")
print(f"vf_hat at ALL winner stops n={vhs.size}: > 1.036: {(vhs>1.036).sum()} | > 1.2: {(vhs>1.2).sum()} | > 1.5: {(vhs>1.5).sum()} | > 2.0: {(vhs>2.0).sum()} | max {vhs.max():.2f}")
print(f"correct v1 stops converted to FALSE stops by the winner (fires earlier at a worse view): {conv} pooled; scenes: {sorted(set((s,e) for _,s,e in conv_scenes))}")

print("\n=== 4. POST-HOC (not the registered confirmation, which is d_hi-inf only): d_hi1.2 and d_hi1.1 on the FRESH pool 42345-7, paired vs v1 ===")
CI = Path('/mnt/data/isaac_so_arm101/p3_results/sprint1_confirm_42345')
for hi, lab in ((HI, 'v1 (1.036)'), (1.1, 'd_hi1.1'), (1.2, 'd_hi1.2'), (np.inf, 'd_hi-inf (registered winner)')):
    S1, S2, K, Bn, fs = [], [], [], 0, []
    for s in (42345, 42346, 42347):
        c = load(CI/f'circle_seed{s}'); e = np.arange(c['N'])
        j1 = first_hold(c['cl'] & np.isfinite(c['vh']) & (c['vh'] >= LO) & (c['vh'] <= HI)); j2 = first_hold(c['cl'] & np.isfinite(c['vh']) & (c['vh'] >= LO) & (c['vh'] <= hi))
        S1.extend(((j1 >= 0) & (c['vf'][np.maximum(j1,0), e] >= 0.9)).astype(int)); S2.extend(((j2 >= 0) & (c['vf'][np.maximum(j2,0), e] >= 0.9)).astype(int)); K.extend([(s, int(i)) for i in e])
        Bm = (j2 >= 0) & (c['vf'][np.maximum(j2,0), e] < 0.9); Bn += int(Bm.sum()); fs.extend(c['elat'][j2[Bm], e[Bm]].tolist())
    S1, S2 = np.array(S1), np.array(S2); r = paired(S2, S1, K, K); fs = np.array(fs)
    print(f"{lab:28s} A {int(S2.sum()):3d}/384  Δ {r['delta_hat']:+.4f}  Tango95 [{r['tango95'][0]:+.4f},{r['tango95'][1]:+.4f}]  B {Bn:3d}  false-stop e_lat p95 {np.percentile(fs,95) if fs.size else float('nan'):5.1f} max {fs.max() if fs.size else 0:5.0f}")
