"""Repaired readability audit (scratch, not the repo script). Variants:
 V0  original pairing (dop[j] ~ vf[j+1]-vf[j]), 3-D fit          -> should reproduce 0.272
 V1  correct pairing  (dop[j] ~ vf[j]-vf[j-1]), 3-D fit
 V2  correct pairing, 2-D fit in the plane orthogonal to the CURRENT true ray (the memory driver's rule)
 V2s V2 with vf_hat rows shuffled in time within each env (label-shuffle baseline)
Chance for 'within 45 deg': 2-D uniform = 0.250, 3-D uniform = (1-cos45)/2 = 0.146.
"""
import numpy as np, glob, sys
W, FLOOR, STRIDE = 30, 1.0, 5
rng = np.random.default_rng(0)

def basis(ray):
    r = ray / (np.linalg.norm(ray) + 1e-12)
    a = np.array([0., 0., 1.]) if abs(r[2]) < 0.9 else np.array([1., 0., 0.])
    e1 = np.cross(r, a); e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(r, e1)
    return np.stack([e1, e2], 1)          # (3,2)

def run(cell, variant):
    a = np.load(f"{cell}/adapter.npz"); b = np.load(f"{cell}/ap2.npz")
    vf = b["vf"].astype(float); vfh = a["vf_hat"].astype(float)
    if variant == "V2s":
        vfh = vfh.copy()
        for n in range(vfh.shape[1]):
            vfh[:, n] = vfh[rng.permutation(vfh.shape[0]), n]
    live = a["src"] == 0; amp = b["amp"] > 0
    dop = b["dop"].astype(float); op = a["opt_pos_root"].astype(float); tgt = b["target_root"].astype(float)
    T, N = vf.shape
    d1 = np.diff(vf, axis=0); dh1 = np.diff(vfh, axis=0)          # d1[i] = vf[i+1]-vf[i]
    errs, conds = [], []
    for k in range(W + 1, T, STRIDE):
        if variant == "V0":
            D = dop[k-W:k]; Yt = d1[k-W:k]; Yh = dh1[k-W:k]; lv = live[k-W:k]
        else:                                             # dop[j] pairs with vf[j]-vf[j-1] = d1[j-1]
            D = dop[k-W:k]; Yt = d1[k-W-1:k-1]; Yh = dh1[k-W-1:k-1]; lv = live[k-W-1:k]
        for n in range(N):
            if not (amp[k, n] and lv[:, n].all() and np.isfinite(Yh[:, n]).all()):
                continue
            X = D[:, n, :]
            if variant in ("V2", "V2s"):
                X = X @ basis(tgt[n] - op[k, n])          # (W,2) in the current tangent plane
            G = X.T @ X + 1e-8 * np.eye(X.shape[1])
            ev = np.linalg.eigvalsh(G); conds.append(ev[0] / ev[-1])
            gt = np.linalg.solve(G, X.T @ Yt[:, n]); gh = np.linalg.solve(G, X.T @ Yh[:, n])
            if np.linalg.norm(gt) < FLOOR:
                continue
            c = np.dot(gt, gh) / (np.linalg.norm(gt) * np.linalg.norm(gh) + 1e-12)
            errs.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    errs = np.asarray(errs); conds = np.asarray(conds)
    return len(errs), np.median(errs), np.mean(errs < 45), np.mean(errs < 22.5), np.median(conds)

cells = sorted(glob.glob("p3_results/stage0b/k1_mixed/*_seed1234[567]"))
for variant in ("V0", "V1", "V2", "V2s"):
    rows = [run(c, variant) for c in cells]
    print(f"{variant}: within45 mean {np.mean([r[2] for r in rows]):.3f}  range [{min(r[2] for r in rows):.3f},{max(r[2] for r in rows):.3f}]  "
          f"within22.5 {np.mean([r[3] for r in rows]):.3f}  err p50 {np.mean([r[1] for r in rows]):.0f} deg  "
          f"G eig-ratio med {np.median([r[4] for r in rows]):.2e}  n/cell~{int(np.mean([r[0] for r in rows]))}", flush=True)
# lag-3 sign agreement (the 4-frame stack spans 3 intervals)
sa = []
for c in cells:
    a = np.load(f"{c}/adapter.npz"); b = np.load(f"{c}/ap2.npz")
    vf = b["vf"].astype(float); vfh = a["vf_hat"].astype(float); live = a["src"] == 0; amp = b["amp"] > 0
    for lag in (3, 4, 30):
        dt = vf[lag:] - vf[:-lag]; dth = vfh[lag:] - vfh[:-lag]
        mm = amp[lag:] & live[lag:] & live[:-lag] & np.isfinite(dth) & (np.abs(dt) > 1e-6)
        sa.append((lag, (np.sign(dt[mm]) == np.sign(dth[mm])).mean()))
for lag in (3, 4, 30):
    print(f"sign agree lag {lag}: {np.mean([s for l, s in sa if l == lag]):.3f}")
