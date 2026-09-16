"""SPRINT1_PREREG §Data mandatory pre-checks (sha 24e69bc9...): (1) same-row alignment of vf_hat with true vf,
(2) latch reconstruction on every latched env, plus (3) bin-coverage diagnostic for Item 0."""
import json, numpy as np
from pathlib import Path
I = Path('/mnt/data/isaac_so_arm101/p3_results'); SEEDS = [22345, 22346, 22347]; B = 300
ROWS = {'circle': lambda s: I/f'phaseC/validation/circle_seed{s}',
        'random': lambda s: I/f'phaseD/validation_random_support_20260915/random_seed{s}',
        'rl_seed0': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed0/validation_seed{s}',
        'rl_seed1': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1/validation_seed{s}',
        'rl_seed2': lambda s: I/f'phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed2/validation_seed{s}',
        'hat_W3': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W3_seed{s}',
        'hat_W30': lambda s: I/f'tier1_memory_hat_2026-09-16/hat_W30_seed{s}'}
out = {}
print("=== (1) ALIGNMENT: corr(vf_hat[k], vf[k]) must beat corr with vf[k-1] and vf[k+1], pre-stop rows ===")
print(f"{'row':9s} {'same':>7s} {'lag-1':>7s} {'lag+1':>7s}  verdict")
for name, f in ROWS.items():
    same = m1 = p1 = []
    xs, y0, ym, yp = [], [], [], []
    for s in SEEDS:
        d = f(s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz')
        ex = a['exited'][:B]; first = np.where(ex.any(0), ex.argmax(0), B)
        vh = ad['vf_hat'][:B]; vf = a['vf'][:B].astype(float)
        for e in range(vh.shape[1]):
            k = np.arange(1, first[e]-1)                      # rows with both neighbours pre-stop
            if k.size < 3: continue
            ok = np.isfinite(vh[k, e])
            xs.append(vh[k, e][ok]); y0.append(vf[k, e][ok]); ym.append(vf[k-1, e][ok]); yp.append(vf[k+1, e][ok])
    x = np.concatenate(xs); c0, cm, cp = [np.corrcoef(x, np.concatenate(y))[0, 1] for y in (y0, ym, yp)]
    v = 'PASS' if (c0 > cm and c0 > cp) else 'FAIL'
    out[name] = {'align': {'same': c0, 'lag_m1': cm, 'lag_p1': cp, 'verdict': v, 'n': int(x.size)}}
    print(f"{name:9s} {c0:7.4f} {cm:7.4f} {cp:7.4f}  {v}  (n={x.size})")

print("\n=== (2) LATCH RECONSTRUCTION: at the first k where latched flips True, win_stable[k] and claim[k-9..k] must all hold ===")
print(f"{'row':9s} {'latched envs':>12s} {'violations':>10s}  {'e_lat@latch p50/p95 mm (reconstructed)':>40s}")
for name, f in ROWS.items():
    nl = viol = 0; elat = []
    for s in SEEDS:
        d = f(s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz')
        L = ad['latched']; cl = ad['claim']; ws = ad['win_stable']; P = ad['p_est_root']; T = a['target_root']
        for e in range(L.shape[1]):
            idx = np.flatnonzero(L[:, e])
            if not idx.size: continue
            kL = int(idx[0]); nl += 1
            if kL < 9 or not ws[kL, e] or not cl[kL-9:kL+1, e].all(): viol += 1; continue
            elat.append(np.linalg.norm(P[kL-9:kL+1, e].mean(0) - T[e]) * 1000)
    out[name]['latch'] = {'latched_envs': nl, 'violations': viol, 'e_lat_p50': float(np.median(elat)), 'e_lat_p95': float(np.percentile(elat, 95))}
    print(f"{name:9s} {nl:12d} {viol:10d}  {np.median(elat):8.2f} / {np.percentile(elat,95):6.2f}")

print("\n=== (3) BIN COVERAGE (diagnostic): pre-stop rows, pooled over seven rows ===")
vf_edges = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]; r_edges = [0.20, 0.30, 0.40, 0.50, 0.65]
H = np.zeros((7, 4), int); r_all = []; vf_all = []
for name, f in ROWS.items():
    for s in SEEDS:
        d = f(s); a = np.load(d/'ap2.npz'); ad = np.load(d/'adapter.npz')
        ex = a['exited'][:B]; first = np.where(ex.any(0), ex.argmax(0), B)
        pre = np.arange(B)[:, None] < first[None, :]
        vf = a['vf'][:B][pre]; r = ad['r_true'][:B][pre]; r_all.append(r); vf_all.append(vf)
        h, _, _ = np.histogram2d(vf, r, bins=[vf_edges, r_edges]); H += h.astype(int)
r_all = np.concatenate(r_all); vf_all = np.concatenate(vf_all)
print(f"  pre-stop rows total {r_all.size}; r_true p1/p50/p99 = {np.percentile(r_all,1):.3f}/{np.median(r_all):.3f}/{np.percentile(r_all,99):.3f} m; "
      f"outside [0.20,0.65): {100*((r_all<0.20)|(r_all>=0.65)).mean():.1f} %; true vf < 0.5: {100*(vf_all<0.5).mean():.1f} %")
print("  decisions per (vf bin x range bin):")
print("  vf \\ r     " + " ".join(f"{r_edges[j]:.2f}-{r_edges[j+1]:.2f}" for j in range(4)))
for i in range(7):
    print(f"  {vf_edges[i]:.2f}-{vf_edges[i+1] if i<6 else 1.0:.2f}  " + " ".join(f"{H[i,j]:9d}" for j in range(4)))
out['coverage'] = H.tolist()
json.dump(out, open('/mnt/data/oscbf-piper-fork/artifacts/sprint1_2026-09-16/prechecks.json', 'w'), indent=1)
