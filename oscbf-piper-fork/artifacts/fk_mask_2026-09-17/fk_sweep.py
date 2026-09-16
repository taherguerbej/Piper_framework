"""FK_MASK_PREREG (537ead341) + amendment 1 (e27b500ab): offline-EXACT radius sweep on the vel15 comparator rows (circle, random x 22345-7)
and the STEP110 A/A repeats. Family {0.04 control, 0.035, 0.030, 0.025, 0.020, 0.015, 0.010, 0}; acceptance_v2 otherwise verbatim.
Endpoints, splits (i)/(ii), vetoes, every-row criterion, largest-radius tie rule -- all per §4/§6, all candidates reported."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/mnt/data/oscbf-piper-fork/tools'); from ap_phase_d_readout import paired
I = Path('/mnt/data/isaac_so_arm101/p3_results'); DL = Path('/mnt/data/oscbf-piper-fork/artifacts/fk_mask_2026-09-17/dlink')
SEEDS = [22345, 22346, 22347]; B = 300; RADII = [0.04, 0.035, 0.030, 0.025, 0.020, 0.015, 0.010, 0.0]
ROWS = {'circle-orig': ('vel15_comparators_2026-09-16', 'circle'), 'random-orig': ('vel15_comparators_2026-09-16', 'random'),
        'circle-rep': ('vel15_aa_2026-09-16', 'circle'), 'random-rep': ('vel15_aa_2026-09-16', 'random')}
REG = [('margin-only [0.03,0.04)', 0.03, 0.04), ('near [0.02,0.03)', 0.02, 0.03), ('grazing [0.005,0.02)', 0.005, 0.02), ('through-link <0.005', -1, 0.005)]
def count10(x):
    c = np.cumsum(x.astype(np.int32), 0); o = np.full(x.shape, -1, np.int32); o[9:] = c[9:] - np.concatenate([np.zeros((1,)+x.shape[1:], np.int32), c[:-10]], 0); return o
def load(root, drv, s):
    d = I/root/f'{drv}_seed{s}'; a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz'); ss = np.load(d/'start_state.npz')
    VF = a['vf'].astype(np.float64); N = VF.shape[1]; e = np.arange(N); ex = a['exited'][:B+1]; k1 = np.where(ex.any(0), ex.argmax(0), -1)
    T = np.where(k1 > 0, VF[np.maximum(k1-1, 0), e], ss['vf'].astype(np.float64)); A_live = (k1 >= 0) & (T >= 0.9)
    ch = ad['c_hat'].astype(float); bp = ad['border_px'].astype(float); vh = ad['vf_hat'].astype(float); cl = ad['claim'].astype(bool); fk = ad['fk_clear'].astype(bool)
    md = np.load(DL/f'{root}__{drv}_seed{s}.npy').astype(float); P = ad['p_est_root'].astype(float); tgt = a['target_root'].astype(float)
    base = (ch >= 0.90) & (bp >= 20)                                       # claim without the FK conjunct
    assert np.array_equal(cl, base & fk), f"stored claim != (c_hat>=0.9 & border>=20 & fk_clear) on {root}/{drv}_{s}"
    elat = np.linalg.norm(P - tgt[None], axis=-1) * 1000                  # per-row estimate error, mm
    return dict(VF=VF, k1=k1, A_live=A_live, base=base, vh=vh, md=md, elat=elat, P=P, tgt=tgt, N=N, start=ss['vf'].astype(np.float64))
def replay(c, r):
    N = c['N']; e = np.arange(N); claim_r = c['base'] & (c['md'] >= r); hot = claim_r & np.isfinite(c['vh']) & (c['vh'] >= 0.9) & (c['vh'] <= 1.2)
    h = (count10(hot) >= 10)[:B]; j = np.where(h.any(0), h.argmax(0), -1)
    fired = j >= 0; tv = c['VF'][np.maximum(j, 0), e]; A = fired & (tv >= 0.9); Bf = fired & ~A
    # delivered estimate at a stop = mean of the 10 rows ending at row j (the latch); e_lat of the stop
    est = np.stack([c['P'][max(j[i]-9, 0):j[i]+1, i].mean(0) if fired[i] else np.full(3, np.nan) for i in range(N)]); el = np.linalg.norm(est - c['tgt'], axis=-1) * 1000
    return dict(j=j, A=A, B=Bf, fired=fired, el=el, claim_r=claim_r)
cells = {name: [load(root, drv, s) for s in SEEDS] for name, (root, drv) in ROWS.items()}
keys = [(s, i) for s in SEEDS for i in range(128)]
# superset / control check: the control replay (r = 0.04) must equal the live stops except the hot-from-row-0 residual (fires at 9 live vs 10 replay)
print("=== control replay (r = 0.04) vs the live stops ===")
for name, cs in cells.items():
    mis = h0 = 0
    for c in cs:
        rp = replay(c, 0.04); jj = rp['j']; k1 = c['k1']; live = k1 - 1                       # live decision k1 reads adapter row k1-1
        d = np.where(k1 >= 0, jj != live, jj >= 0); hot0 = (c['base'] & (c['md'] >= 0.04) & np.isfinite(c['vh']) & (c['vh'] >= 0.9) & (c['vh'] <= 1.2))[:9].all(0)
        h0 += int((d & (k1 == 9) & hot0).sum()); mis += int((d & ~((k1 == 9) & hot0)).sum())
    print(f"  {name:12s}: unexplained mismatches {mis}  reset-edge residuals {h0}")
res = {}
print("\n=== sweep: A (correct stop @300) per row, pooled over 3 seeds; ΔA vs control; B; vetoes ===")
print(f"{'r':>6s} | " + " | ".join(f"{n:>22s}" for n in ROWS) + " | circle-orig Tango95 vs ctl | false-stop e_lat max (n>30) | failure class: claimable (max e_lat) / STOPs (their max e_lat) | verdict")
for r in RADII:
    row = {}; line = []
    for name, cs in cells.items():
        rps = [replay(c, r) for c in cs]; ctl = [replay(c, 0.04) for c in cs]
        A = np.concatenate([x['A'] for x in rps]); A0 = np.concatenate([x['A'] for x in ctl]); Bf = np.concatenate([x['B'] for x in rps])
        # superset: the candidate fires at or before the control on every env that the control stops
        j = np.concatenate([x['j'] for x in rps]); j0 = np.concatenate([x['j'] for x in ctl]); viol = int(((j0 >= 0) & ((j < 0) | (j > j0))).sum())
        el = np.concatenate([x['el'] for x in rps]); fs = el[Bf]
        # failure class on the real driving rows (k < live k1, or all 300 if timeout): claims through own arm
        cls_n = cls_claim = cls_stop = 0; cls_el = []; cls_stop_el = []
        for c, x in zip(cs, rps):
            for i in range(c['N']):
                lim = c['k1'][i] if c['k1'][i] >= 0 else B; rows = np.arange(lim)
                f = c['base'][rows, i] & (c['VF'][rows, i] < 0.9) & (c['md'][rows, i] < 0.04)
                cls_n += int(f.sum()); adm = f & (c['md'][rows, i] >= r); cls_claim += int(adm.sum()); cls_el += c['elat'][rows, i][adm].tolist()
                if x['fired'][i] and x['j'][i] < lim and f[x['j'][i]]: cls_stop += 1; cls_stop_el.append(float(x['el'][i]))
        row[name] = dict(A=int(A.sum()), dA=int(A.sum() - A0.sum()), B=int(Bf.sum()), viol=viol, fs_max=float(fs.max()) if fs.size else 0.0, fs_n30=int((fs > 30).sum()),
                         cls=(cls_n, cls_claim, cls_stop, max(cls_el) if cls_el else 0.0, max(cls_stop_el) if cls_stop_el else 0.0), Avec=A, A0vec=A0)
        line.append(f"A {A.sum():3d} ΔA {int(A.sum()-A0.sum()):+3d} B {Bf.sum():3d} v{viol}")
    p = paired(row['circle-orig']['Avec'].astype(int), row['circle-orig']['A0vec'].astype(int), keys, keys)
    fsmax = max(v['fs_max'] for v in row.values()); fsn = sum(v['fs_n30'] for v in row.values())
    cls_claim = sum(v['cls'][1] for v in row.values()); cls_stop = sum(v['cls'][2] for v in row.values()); cls_max = max(v['cls'][3] for v in row.values()); cls_n = sum(v['cls'][0] for v in row.values())
    cls_stop_max = max(v['cls'][4] for v in row.values())
    veto_ok = fsmax <= 30 and fsn == 0 and cls_stop_max <= 30
    every = all(v['dA'] >= 0 for v in row.values()) and p['tango95'][0] > 0 and veto_ok and all(v['viol'] == 0 for v in row.values())
    res[r] = dict(row=row, tango=p['tango95'], every=every, veto_ok=veto_ok, B=sum(v['B'] for v in row.values()))
    print(f"{r:6.3f} | " + " | ".join(f"{l:>22s}" for l in line) + f" | [{p['tango95'][0]:+.4f},{p['tango95'][1]:+.4f}] | {fsmax:6.1f} mm ({fsn}) | {cls_claim}/{cls_n} claimable (max e_lat {cls_max:.0f} mm), {cls_stop} STOPs (max e_lat {cls_stop_max:.1f} mm) | {'CONTROL' if r == 0.04 else ('WINS every-row' if every else 'fails' + ('' if veto_ok else ' (VETO)'))}")
wins = [r for r in RADII if r != 0.04 and res[r]['every']]
if wins:
    best = max(wins); ties = [r for r in wins if r == best]
    print(f"\nCANDIDATE = largest winning radius {best:.3f} (winners {wins}); B at candidate {res[best]['B']}")
else:
    print("\nNO CANDIDATE: no radius satisfies the every-row criterion -> the mask is correctly sized at 0.04 on this evidence (§6)")
# split (i): recovered true-clear decisions by d_link regime, per candidate (real driving rows only), pooled over the four rows
print("\n=== split (i): recovered true-clear decisions (refused at 0.04, admitted at r) by d_link regime: n, e_lat p50/p95/max mm; border<20 share ===")
for r in RADII[1:]:
    parts = {n: [] for n, _, _ in REG}; nb = ntot = 0
    for name, cs in cells.items():
        for c in cs:
            for i in range(c['N']):
                lim = c['k1'][i] if c['k1'][i] >= 0 else B; rows = np.arange(lim)
                rec = (c['base'][rows, i] | ((c['VF'][rows, i] >= 0) & False)) & (c['md'][rows, i] < 0.04) & (c['md'][rows, i] >= r) & (c['VF'][rows, i] >= 0.9)
                # 'refused only by FK': c_hat >= 0.90 regardless of border; border overlap reported separately
                rec_any = (np.load if False else (lambda: None))  # placeholder (kept simple)
                ch_ok = c['base'][rows, i]; sel = ch_ok & (c['md'][rows, i] < 0.04) & (c['md'][rows, i] >= r) & (c['VF'][rows, i] >= 0.9)
                ntot += int(sel.sum())
                for nm, lo, hi in REG:
                    m = sel & (c['md'][rows, i] >= lo) & (c['md'][rows, i] < hi); parts[nm] += c['elat'][rows, i][m].tolist()
    s = " | ".join(f"{nm}: n {len(v):5d} e_lat {np.percentile(v,50) if v else float('nan'):5.1f}/{np.percentile(v,95) if v else float('nan'):6.1f}/{max(v) if v else float('nan'):7.1f}" for nm, v in parts.items())
    print(f"r={r:.3f}: total {ntot:5d} | {s}")
