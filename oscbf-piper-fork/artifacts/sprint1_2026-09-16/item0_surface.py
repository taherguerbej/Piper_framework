"""SPRINT1_PREREG Item 0 (sha 24e69bc9...): minimum visibility for reliable localisation. CPU, read-only.
Pre-stop rows only. PRIMARY e_lat = ||mean(p_est_root[k-9..k]) - target_root|| (k>=9); SECONDARY point_err_mm.
Bins true vf x r_true per 0.6; min-count 200 decisions AND 20 episodes (0.7); every decision (0.8); vf_hat counterpart (0.9);
0.10(a) upper-gate rejects; 0.10(b) frozen OLS inflection; sizing bound (0.1) from the STEP96 records."""
import json, numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
OUT = Path('/mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16')
ROWS = {'circle': lambda s: I/f'phaseC/validation/circle_seed{s}',
        'random': lambda s: I/f'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}',
        'rl_seed1': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}',
        'hat_W3': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W3_seed{s}',
        'hat_W30': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
VF_E = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1e9]; VF_L = ['0.50-0.60','0.60-0.70','0.70-0.80','0.80-0.85','0.85-0.90','0.90-0.95','>=0.95']
R_E = [0.20, 0.30, 0.40, 0.50, 0.65]; R_L = ['0.20-0.30','0.30-0.40','0.40-0.50','0.50-0.65']
MIN_DEC, MIN_EP = 200, 20

# ---------- load everything into flat arrays with row / episode ids
cols = {k: [] for k in ('row','ep','vf','vfh','r','e_inst','e_lat','claim','src0','k')}
for ri, (name, f) in enumerate(ROWS.items()):
    for si, s in enumerate(SEEDS):
        d = f(s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz')
        ex = a['exited'][:B]; first = np.where(ex.any(0), ex.argmax(0), B); N = ex.shape[1]
        P = ad['p_est_root'][:B].astype(float); T = a['target_root']
        # trailing 10-mean of the lifted point, defined for k>=9 (cumsum trick)
        cs = np.cumsum(P, axis=0); m10 = np.full_like(P, np.nan); m10[9:] = (cs[9:] - np.concatenate([np.zeros((1,N,3)), cs[:-10]], 0)) / 10.0
        e_lat = np.linalg.norm(m10 - T[None], axis=-1) * 1000
        kk, ee = np.meshgrid(np.arange(B), np.arange(N), indexing='ij')
        pre = kk < first[None, :]
        cols['row'].append(np.full(pre.sum(), ri)); cols['ep'].append((si*1000 + ee)[pre]); cols['k'].append(kk[pre])
        cols['vf'].append(a['vf'][:B][pre].astype(float)); cols['vfh'].append(ad['vf_hat'][:B][pre].astype(float))
        cols['r'].append(ad['r_true'][:B][pre].astype(float)); cols['e_inst'].append(ad['point_err_mm'][:B][pre].astype(float))
        cols['e_lat'].append(e_lat[pre]); cols['claim'].append(ad['claim'][:B][pre]); cols['src0'].append(ad['src'][:B][pre] == 0)
D = {k: np.concatenate(v) for k, v in cols.items()}
names = list(ROWS); print(f"pre-stop rows loaded: {D['vf'].size}  (e_lat undefined on k<9: {int(np.isnan(D['e_lat']).sum())} rows, excluded from PRIMARY only)")

def cell_stats(m):
    """m = boolean mask of rows; returns the 0.5 tail stats for both estimates + diagnostics."""
    el = D['e_lat'][m]; fin = np.isfinite(el); el = el[fin]; ei = D['e_inst'][m]
    n_ep = len(np.unique(D['row'][m] * 100000 + D['ep'][m]))
    ml = np.zeros_like(m); ml[np.flatnonzero(m)[fin]] = True          # rows that actually enter the PRIMARY p95 (k >= 9)
    n_ep_lat = len(np.unique(D['row'][ml] * 100000 + D['ep'][ml]))
    def tail(x):
        return dict(n=int(x.size), med=float(np.median(x)), p90=float(np.percentile(x,90)), p95=float(np.percentile(x,95)), mx=float(x.max()),
                    P20=float((x<=20).mean()), P30=float((x<=30).mean())) if x.size else None
    return dict(n_dec=int(m.sum()), n_ep=int(n_ep), n_dec_lat=int(ml.sum()), n_ep_lat=int(n_ep_lat),
                stated=bool(m.sum() >= MIN_DEC and n_ep >= MIN_EP), stated_lat=bool(ml.sum() >= MIN_DEC and n_ep_lat >= MIN_EP),
                lat=tail(el), inst=tail(ei), claim_frac=float(D['claim'][m].mean()) if m.any() else None, src0_frac=float(D['src0'][m].mean()) if m.any() else None)

def surface(vfsrc, rows=None):
    vb = np.digitize(vfsrc, VF_E) - 1; rb = np.digitize(D['r'], R_E) - 1
    base = (vb >= 0) & (vb < 7) & (rb >= 0) & (rb < 4) & (rows if rows is not None else True)
    return [[cell_stats(base & (vb == i) & (rb == j)) for j in range(4)] for i in range(7)]

def print_surface(S, what, key='lat'):
    print(f"\n  {what} -- {key.upper()} p95 mm [P(<=20)]  (n_dec/n_ep; '!' = below min-count, threshold may NOT be stated)")
    print("  vf \\ r      " + "".join(f"{l:>22s}" for l in R_L))
    for i in range(7):
        line = f"  {VF_L[i]:10s}  "
        for j in range(4):
            c = S[i][j]; t = c[key]
            nd, ne, st = (c['n_dec_lat'], c['n_ep_lat'], c['stated_lat']) if key == 'lat' else (c['n_dec'], c['n_ep'], c['stated'])
            line += (f"{t['p95']:6.1f} [{t['P20']:.2f}] {nd:6d}/{ne:<3d}{'' if st else '!'} " if t else f"{'--':>21s} ")
        print(line)

rep = {}
# ---------- 0.1 sizing bound from the STEP96 records
R = np.load('/mnt/data/oscbf-piper-fork/artifacts/conversion_crosstab_2026-09-16/recs.npy', allow_pickle=True).item()
print("\n=== 0.1 SIZING BOUND: never-clear episodes (max true vf < 0.90) whose max true vf lies in [X, 0.90), per row ===")
print(f"{'row':9s} {'never-clear':>11s} " + " ".join(f"X={x:.2f}(pp)" for x in (0.6,0.7,0.8)))
rep['sizing'] = {}
for name in names:
    rr = R[name]; nc = [r['max_vf'] for r in rr if not r['ever_clear']]
    vals = {x: sum(v >= x for v in nc) for x in (0.6,0.7,0.8)}; rep['sizing'][name] = dict(never_clear=len(nc), **{f'X{x}': v for x, v in vals.items()})
    print(f"{name:9s} {len(nc):11d} " + " ".join(f"{vals[x]:4d} ({100*vals[x]/384:4.1f})" for x in (0.6,0.7,0.8)))

# ---------- 0.6 / 0.7 the surface, pooled and per row
S_pool = surface(D['vf']); rep['surface_pooled_true_vf'] = S_pool
print("\n=== 0.6 THE SURFACE, POOLED over seven rows, binned on TRUE vf ===")
print_surface(S_pool, 'PRIMARY (latched/windowed)', 'lat'); print_surface(S_pool, 'SECONDARY (instantaneous)', 'inst')
print("\n  claim fraction / src==0 fraction per cell (0.8 diagnostics):")
print("  vf \\ r      " + "".join(f"{l:>14s}" for l in R_L))
for i in range(7):
    print(f"  {VF_L[i]:10s}  " + "".join(f"{S_pool[i][j]['claim_frac']:6.2f}/{S_pool[i][j]['src0_frac']:<6.2f} " for j in range(4)))
rep['surface_per_row'] = {}
print("\n=== per-row PRIMARY p95 (mm), vf bins x range bins (rows: " + ", ".join(names) + ") ===")
for ri, name in enumerate(names):
    S = surface(D['vf'], D['row'] == ri); rep['surface_per_row'][name] = S
    print(f"  {name:9s} " + " | ".join(" ".join(f"{S[i][j]['lat']['p95']:5.1f}{'' if S[i][j]['stated'] else '!'}" for j in range(4)) for i in range(7)))

# ---------- 0.11 decision rule on the pooled surface
region = [(VF_L[i], R_L[j]) for i in range(5) for j in range(4) if S_pool[i][j]['stated'] and S_pool[i][j]['lat'] and S_pool[i][j]['lat']['p95'] <= 20]
top_fail = [(VF_L[6], R_L[j]) for j in range(4) if S_pool[6][j]['stated'] and S_pool[6][j]['lat']['p95'] > 20]
rep['decision'] = dict(region_below_0p90_p95_le_20=region, premise_falsifier_ge0p95_cells_failing=top_fail)
print("\n=== 0.11 DECISION RULE (pooled, PRIMARY, p95 <= 20 mm, min-count satisfied) ===")
print("  cells with true vf < 0.90 passing:", region if region else "NONE")
print("  >=0.95 cells FAILING p95<=20 (premise falsifier):", top_fail if top_fail else "none")

# ---------- 0.9 deployable counterpart on vf_hat, and the padding
S_hat = surface(np.nan_to_num(D['vfh'], nan=-1.0)); rep['surface_pooled_vf_hat'] = S_hat
print("\n=== 0.9 DEPLOYABLE COUNTERPART: same surface binned on vf_hat (NaN vf_hat excluded) ===")
print_surface(S_hat, 'PRIMARY on vf_hat bins', 'lat')
pad = {}
for j in range(4):
    true_ok = [i for i in range(7) if S_pool[i][j]['stated'] and S_pool[i][j]['lat'] and S_pool[i][j]['lat']['p95'] <= 20]
    hat_ok = [i for i in range(7) if S_hat[i][j]['stated'] and S_hat[i][j]['lat'] and S_hat[i][j]['lat']['p95'] <= 20]
    pad[R_L[j]] = dict(lowest_true_bin=VF_L[min(true_ok)] if true_ok else None, lowest_vfhat_bin=VF_L[min(hat_ok)] if hat_ok else None)
rep['padding'] = pad
print("  padding per range bin (lowest bin with p95<=20): " + "; ".join(f"{k}: true {v['lowest_true_bin']} -> vf_hat {v['lowest_vfhat_bin']}" for k, v in pad.items()))
print("  vf_hat bias on file (ap31/vf_hat_bias.json): median(true/vf_hat) = 0.9899 over 337,316 CLEAR+LIVE frames -- cited, not refit")

# ---------- 0.10 (a) the upper gate's rejects
m = D['vfh'] > 1.036; c = cell_stats(m); rep['upper_gate_rejects'] = dict(**c, true_clear_frac=float((D['vf'][m] >= 0.9).mean()))
print(f"\n=== 0.10(a) UPPER-GATE REJECTS (vf_hat > 1.036), pre-stop, pooled: n={c['n_dec']} decisions / {c['n_ep']} episodes; true-clear among them {100*rep['upper_gate_rejects']['true_clear_frac']:.1f} %")
print(f"  PRIMARY  e_lat : med {c['lat']['med']:.2f}  p90 {c['lat']['p90']:.2f}  p95 {c['lat']['p95']:.2f}  max {c['lat']['mx']:.1f}  P(<=20) {c['lat']['P20']:.3f}")
print(f"  SECONDARY e_inst: med {c['inst']['med']:.2f}  p90 {c['inst']['p90']:.2f}  p95 {c['inst']['p95']:.2f}  max {c['inst']['mx']:.1f}  P(<=20) {c['inst']['P20']:.3f}")
mc = m & (D['vf'] >= 0.9); cc = cell_stats(mc)
print(f"  restricted to TRUE-CLEAR rejects (n={cc['n_dec']}): e_lat p95 {cc['lat']['p95']:.2f}  e_inst p95 {cc['inst']['p95']:.2f}")

# ---------- 0.10 (b) frozen OLS inflection (exploratory)
print("\n=== 0.10(b) EXPLORATORY: per true-vf bin, OLS e_lat ~ r_true; slope [95% CI] mm/m, intercept mm ===")
vb = np.digitize(D['vf'], VF_E) - 1; ols = {}
for i in range(7):
    mm = (vb == i) & np.isfinite(D['e_lat']) & (D['r'] >= 0.2) & (D['r'] < 0.65)
    x = D['r'][mm]; y = D['e_lat'][mm]; X = np.column_stack([np.ones_like(x), x])
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None); yhat = X @ beta; s2 = ((y - yhat)**2).sum() / (len(y) - 2)
    cov = s2 * np.linalg.inv(X.T @ X); se = np.sqrt(np.diag(cov)); lo, hi = beta[1] - 1.96*se[1], beta[1] + 1.96*se[1]
    ols[VF_L[i]] = dict(n=int(mm.sum()), slope=float(beta[1]), ci=[float(lo), float(hi)], intercept=float(beta[0]), range_dominated=bool(lo > 0 or hi < 0))
    print(f"  {VF_L[i]:10s} n={mm.sum():6d}  slope {beta[1]:7.1f} [{lo:7.1f},{hi:7.1f}]  intercept {beta[0]:6.1f}  {'range-dominated' if ols[VF_L[i]]['range_dominated'] else 'slope CI includes 0'}")
infl = None
for i in range(6, -1, -1):
    o = ols[VF_L[i]]
    if (not o['range_dominated']) or o['intercept'] > 20: infl = VF_L[i]; break
rep['ols'] = ols; rep['inflection_bin'] = infl
print(f"  inflection by the frozen rule (descending from >=0.95, first bin where slope CI includes 0 or intercept > 20 mm): {infl}")
print("  NOTE: OLS on autocorrelated within-episode rows -> the CIs are anti-conservative; exploratory only, as pre-registered.")
json.dump(rep, open(OUT/'item0_surface.json', 'w'), indent=1, default=float)
print("\n[rev 2, 2026-09-16] PRIMARY-table counts now = rows entering the PRIMARY p95 (k >= 9); SECONDARY counts = all pre-stop rows. (C1a review.)")
