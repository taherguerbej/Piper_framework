"""Own check of the critic's two headline-changing claims. (A) far-range tail = a few scenes: distinct (seed, env) scenes among
far-range (r>=0.40) pre-stop rows with e_lat > 300 mm, share of the top 5, and the far-cell p95 with the worst 3 scenes removed.
(B) the conjunct-break accounting under the winner: of held-clear timeouts remaining under d_hi-inf, how many would convert if
c_hat, or border/FK, or both were perfect (accept = vf_hat band only, or c_hat only, ...)."""
import numpy as np
from pathlib import Path
from collections import Counter
I = Path('/mnt/data/isaac_so_arm101/p3_results'); B = 300; LO, HI = 0.90, 1.036
ROWS = {'circle': 'phaseC/validation/circle_seed{s}', 'random': 'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}', 'rl_seed1': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': 'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}', 'hat_W3': 'tier1_memory_hat_2026-09-16/hat_W3_seed{s}', 'hat_W30': 'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
SEEDS = [22345, 22346, 22347]
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def load(d):
    a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); vf = a['vf'].astype(np.float64); ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
    P = ad['p_est_root'].astype(float); cs = np.cumsum(P, 0); m10 = np.full_like(P, np.nan); m10[9:] = (cs[9:] - np.concatenate([np.zeros((1,)+P.shape[1:]), cs[:-10]], 0)) / 10
    return dict(vf=vf, k1=k1, N=vf.shape[1], ch=ad['c_hat'].astype(float), vh=ad['vf_hat'].astype(float), bd=ad['border_px'] >= 20, fk=ad['fk_clear'].astype(bool),
                cl=ad['claim'].astype(bool), r=ad['r_true'].astype(float), elat=np.linalg.norm(m10 - a['target_root'][None], axis=-1) * 1000)
# ---- (A)
tail = Counter(); far_rows = []   # (scene, vfbin, elat)
for name, pat in ROWS.items():
    for s in SEEDS:
        c = load(I/pat.format(s=s))
        for e in range(c['N']):
            n = c['k1'][e] if c['k1'][e] >= 0 else B; kk = np.arange(9, n)
            far = c['r'][kk, e] >= 0.40; el = c['elat'][kk, e]; vf = c['vf'][kk, e]
            for k_, f_, e_, v_ in zip(kk, far, el, vf):
                if f_: far_rows.append(((s, e), v_, e_, c['r'][k_, e]))
            tail[(s, e)] += int((far & (el > 300)).sum())
tot = sum(tail.values()); top = tail.most_common(5)
print(f"(A) far-range (r>=0.40) pre-stop rows with e_lat > 300 mm: {tot} rows from {sum(1 for v in tail.values() if v)} distinct scenes; top-5 scenes hold {100*sum(v for _,v in top)/tot:.0f} %: {top}")
worst3 = set(k for k, _ in tail.most_common(3))
for lo, hi, lab in ((0.95, 9, '>=0.95'), (0.90, 0.95, '0.90-0.95')):
    for rlo, rhi in ((0.40, 0.50), (0.50, 0.65)):
        allv = np.array([e_ for sc, v_, e_, r_ in far_rows if lo <= v_ < hi and rlo <= r_ < rhi]); ex3 = np.array([e_ for sc, v_, e_, r_ in far_rows if lo <= v_ < hi and rlo <= r_ < rhi and sc not in worst3])
        scenes = len(set(sc for sc, v_, e_, r_ in far_rows if lo <= v_ < hi and rlo <= r_ < rhi))
        print(f"    cell ({lab}, {rlo:.2f}-{rhi:.2f}): p95 all {np.percentile(allv,95):6.1f} (n {allv.size}, distinct scenes {scenes}) -> without the 3 worst tail scenes {np.percentile(ex3,95):6.1f} (n {ex3.size})")
# ---- (B)
rem = 0; fix = Counter()
for name, pat in ROWS.items():
    for s in SEEDS:
        c = load(I/pat.format(s=s)); e = np.arange(c['N'])
        band_inf = np.isfinite(c['vh']) & (c['vh'] >= LO)
        jw = np.where((count10(c['cl'] & band_inf) >= 10)[:B].any(0), (count10(c['cl'] & band_inf) >= 10)[:B].argmax(0), -1)
        for i in e:
            if jw[i] >= 0: continue                                            # winner stopped (A or B)
            clear = c['vf'][:B, i] >= 0.9
            run = 0; best = 0
            for v in clear: run = run + 1 if v else 0; best = max(best, run)
            if best < 10: continue                                            # not a held-clear timeout
            rem += 1
            geo = c['bd'][:B, i] & c['fk'][:B, i]; conf = c['ch'][:B, i] >= 0.9; bnd = band_inf[:B, i]
            for key, hot in (('perfect c_hat', geo & bnd), ('perfect border+FK', conf & bnd), ('perfect both (band only)', bnd), ('perfect band too (always)', np.ones(B, bool))):
                if (count10(hot) >= 10).any(): fix[key] += 1
print(f"(B) held-clear timeouts remaining under the winner: {rem} pooled; would convert with " + "; ".join(f"{k}: {v}" for k, v in fix.items()))

# ---- (A') the same tail count restricted to TRUE-CLEAR far rows (the >=0.90 cells), worst-3 chosen within that population
tailc = Counter(); rows_c = []
for sc, v_, e_, r_ in far_rows:
    if v_ >= 0.90:
        rows_c.append((sc, v_, e_, r_))
        if e_ > 300: tailc[sc] += 1
totc = sum(tailc.values()); topc = tailc.most_common(5); worst3c = set(k for k, _ in tailc.most_common(3))
print(f"(A') TRUE-CLEAR far rows with e_lat > 300 mm: {totc} rows from {sum(1 for v in tailc.values() if v)} distinct scenes (of {len(set(sc for sc,_,_,_ in rows_c))} clear far scenes); top-5 hold {100*sum(v for _,v in topc)/max(totc,1):.0f} %: {topc}")
for lo, hi, lab in ((0.95, 9, '>=0.95'), (0.90, 0.95, '0.90-0.95')):
    for rlo, rhi in ((0.40, 0.50), (0.50, 0.65)):
        allv = np.array([e_ for sc, v_, e_, r_ in rows_c if lo <= v_ < hi and rlo <= r_ < rhi]); ex3 = np.array([e_ for sc, v_, e_, r_ in rows_c if lo <= v_ < hi and rlo <= r_ < rhi and sc not in worst3c])
        print(f"    cell ({lab}, {rlo:.2f}-{rhi:.2f}): p95 {np.percentile(allv,95):6.1f} P(<=20) {(allv<=20).mean():.3f} -> without the 3 worst CLEAR tail scenes p95 {np.percentile(ex3,95):6.1f} P(<=20) {(ex3<=20).mean():.3f} (n {allv.size} -> {ex3.size})")
