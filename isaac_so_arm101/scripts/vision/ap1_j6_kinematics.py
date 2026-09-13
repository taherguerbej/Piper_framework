#!/usr/bin/env python3
"""AP-1 B.4 -- what J6 buys, KINEMATICALLY, before any controller runs.

Pure geometry on STEP45's visibility map (`p3_results/ap0/vismap/viewpoints.npz`): 200 (target,
K = 6 leaf configuration) draws x 20,000 in-frustum viewpoints each, every one already carrying its
6-D left-arm joint vector, its `visible_fraction` and its regime under the LABEL's own rule.
Nothing is re-rendered and nothing is re-evaluated; the split is a subset operation.

  J6 FREE   = the viewpoints as sampled (j6 uniform over the 0.9 envelope, +-1.885 rad).
  J6 LOCKED = the viewpoints whose j6 lies in the band v5-S ACTUALLY occupies, measured from the
              three A = 0 rollouts of STEP46: median -0.19 rad, per-episode range 0.128 rad, so
              |j6 + 0.19| <= 0.064. That is 3.4 % of J6's own travel; the lock is what v5-S does,
              not a limit anyone imposed (its action term is a plain
              `NormalisedJointPositionActionCfg` -- the j5 clip is on `right_joint5`).

THE DENSITY TRAP, handled. Locking j6 keeps ~3 % of the samples, so a "nearest CLEAR viewpoint"
computed over the two sets measures the SAMPLING DENSITY, not the geometry -- STEP45 §2.1 already
flagged the raw nearest-sampled distance as density-limited. Every distance here is therefore
reported three ways: FREE over all candidates, LOCKED over its own candidates, and
FREE-DENSITY-MATCHED, a random subsample of the free CLEAR candidates to exactly the locked
count. Only the last is comparable with LOCKED.
"""
from __future__ import annotations

import argparse, ast, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from isaac_so_arm101.perception import fk, geometry, labels  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--vismap", type=Path, default=ROOT / "p3_results/ap0/vismap")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--j6-centre", type=float, default=-0.19, help="v5-S's realised j6 median (STEP46 A=0 rollouts)")
ap.add_argument("--j6-halfband", type=float, default=0.064, help="half of v5-S's realised per-episode j6 range")
ap.add_argument("--k", default="K6")
ap.add_argument("--max-pairs", type=int, default=4_000_000, help="cap on candidate x source pairs per config per mode")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

DEV = "cuda" if torch.cuda.is_available() else "cpu"
K_NP = labels.default_intrinsics()
W, H = labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT
R_T = labels.TARGET_RADIUS_M
T_OPT = geometry.T_link6_optical()


def _left_base_xyz():
    import xml.etree.ElementTree as ET
    for j in ET.parse(fk._URDF_PATH).getroot().findall("joint"):
        if j.get("name") == "left_base_joint":
            return np.array([float(x) for x in j.find("origin").get("xyz").split()])
    raise RuntimeError("left_base_joint not in the URDF")


LEFT_BASE = _left_base_xyz()


def fk_cam_batch(q):
    """(S,6) -> T_root_optical (S,4,4), float64 torch. Same construction the instrument uses;
    asserted against `perception.fk.left_base_to_link6` on a sample."""
    S = q.shape[0]
    T = torch.eye(4, dtype=torch.float64, device=DEV).expand(S, 4, 4).clone()
    T[:, :3, 3] = torch.tensor(LEFT_BASE, dtype=torch.float64, device=DEV)
    for j in fk.LEFT_ARM_JOINTS:
        Tf = np.eye(4); Tf[:3, :3] = geometry.rpy_to_matrix(j.rpy); Tf[:3, 3] = j.xyz
        Tf = torch.tensor(Tf, dtype=torch.float64, device=DEV)
        ax = torch.tensor(j.axis / np.linalg.norm(j.axis), dtype=torch.float64, device=DEV)
        th = q[:, fk.LEFT_ARM_JOINTS.index(j)]
        Kx = torch.zeros(3, 3, dtype=torch.float64, device=DEV)
        Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -ax[2], ax[1], ax[2], -ax[0], -ax[1], ax[0]
        Rm = (torch.eye(3, dtype=torch.float64, device=DEV) + torch.sin(th)[:, None, None] * Kx
              + (1.0 - torch.cos(th))[:, None, None] * (Kx @ Kx))
        Rot = torch.eye(4, dtype=torch.float64, device=DEV).expand(S, 4, 4).clone(); Rot[:, :3, :3] = Rm
        T = T @ Tf @ Rot
    return T @ torch.tensor(T_OPT, dtype=torch.float64, device=DEV)


def unclipped(q, p_w):
    """Is the target's whole silhouette inside the 224x126 image? Projected centre +- the angular
    radius, the same box `synthetic._footprint_px` builds."""
    T = fk_cam_batch(q)
    R = T[:, :3, :3].transpose(1, 2); t = T[:, :3, 3]
    c = torch.einsum("bij,bj->bi", R, torch.tensor(p_w, dtype=torch.float64, device=DEV)[None, :] - t)
    z = c[:, 2]
    fx, fy, cx, cy = K_NP[0, 0], K_NP[1, 1], K_NP[0, 2], K_NP[1, 2]
    u = c[:, 0] / z.clamp(min=1e-9) * fx + cx; v = c[:, 1] / z.clamp(min=1e-9) * fy + cy
    ru = fx * R_T / (z - R_T).clamp(min=1e-6); rv = fy * R_T / (z - R_T).clamp(min=1e-6)
    return ((z > R_T) & (u - ru >= 0) & (u + ru <= W) & (v - rv >= 0) & (v + rv <= H)).cpu().numpy()


def nearest(src, cand, chunk=2048, dims=6):
    """min_j ||src_i - cand_j|| over the first `dims` joints.

    dims=6 is total joint travel; dims=5 is travel in the POINTING joints only, which is the
    artefact-free comparison: locking j6 cannot change a j1..j5 distance, so any reduction when
    j6 is unlocked is reach that J6 actually adds. The 6-D number is inflated for the free set
    purely because j6 is sampled uniformly over +-1.885 rad and enters the norm.
    """
    if len(src) == 0 or len(cand) == 0:
        return np.full(len(src), np.nan)
    S = torch.tensor(src[:, :dims], dtype=torch.float32, device=DEV)
    C = torch.tensor(cand[:, :dims], dtype=torch.float32, device=DEV)
    out = []
    for a in range(0, len(S), chunk):
        out.append(torch.cdist(S[a:a + chunk], C).min(1).values.cpu().numpy())
    return np.concatenate(out)


def main():
    t0 = time.perf_counter()
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    z = np.load(args.vismap / "viewpoints.npz", allow_pickle=True)
    q = z[f"{args.k}_q"]; vf = z[f"{args.k}_vf"]; reg = z[f"{args.k}_reg"]; cfg = z[f"{args.k}_cfg"]
    df = pd.read_csv(args.vismap / "per_config.csv")
    tgt = np.stack([np.array(ast.literal_eval(s)) for s in df["target_w"]])
    # FK sanity: the batched chain must reproduce the canonical one
    s = np.random.default_rng(0).choice(len(q), 5, replace=False)
    Tt = fk_cam_batch(torch.tensor(q[s], dtype=torch.float64, device=DEV)).cpu().numpy()
    for i, ii in enumerate(s):
        Tr = np.eye(4); Tr[:3, 3] = LEFT_BASE; Tr = Tr @ fk.left_base_to_link6(q[ii]) @ T_OPT
        assert np.abs(Tt[i] - Tr).max() < 1e-10
    print(f"[fk] batched chain == perception.fk on 5 draws; {len(q):,} viewpoints, {cfg.max()+1} configs, K = {args.k}")

    lock = np.abs(q[:, 5] - args.j6_centre) <= args.j6_halfband
    print(f"[lock] j6 in [{args.j6_centre-args.j6_halfband:+.3f}, {args.j6_centre+args.j6_halfband:+.3f}] rad keeps "
          f"{lock.mean()*100:.2f} % of the viewpoints ({lock.sum():,})")
    rng = np.random.default_rng(args.seed)
    rows = []
    for c in range(int(cfg.max()) + 1):
        m = cfg == c
        qi, ri = q[m], reg[m]
        lk = lock[m]
        row = {"config": c, "n_free": int(m.sum()), "n_locked": int(lk.sum())}
        for mode, sel in (("free", np.ones(len(qi), bool)), ("locked", lk)):
            cl = sel & (ri == 0); pa = sel & (ri == 1); hi = sel & (ri == 2)
            n = max(int(sel.sum()), 1)
            row[f"{mode}_share_clear"] = float(cl.sum() / n)
            row[f"{mode}_share_partial"] = float(pa.sum() / n)
            row[f"{mode}_share_hidden"] = float(hi.sum() / n)
            row[f"{mode}_has_clear"] = bool(cl.any())
            row[f"{mode}_n_clear"] = int(cl.sum())
            row[f"{mode}_unclipped_at_clear"] = float(unclipped(torch.tensor(qi[cl], dtype=torch.float64, device=DEV), tgt[c]).mean()) if cl.any() else float("nan")
        # nearest CLEAR from PARTIAL, three ways
        cl_f = np.nonzero((ri == 0))[0]; cl_l = np.nonzero((ri == 0) & lk)[0]
        pa_f = np.nonzero((ri == 1))[0]; pa_l = np.nonzero((ri == 1) & lk)[0]
        sub_p_f = pa_f[rng.choice(len(pa_f), min(len(pa_f), 400), replace=False)] if len(pa_f) else pa_f
        sub_p_l = pa_l[rng.choice(len(pa_l), min(len(pa_l), 400), replace=False)] if len(pa_l) else pa_l
        d_f = nearest(qi[sub_p_f], qi[cl_f])
        d_l = nearest(qi[sub_p_l], qi[cl_l])
        cl_fm = cl_f[rng.choice(len(cl_f), min(len(cl_f), max(len(cl_l), 1)), replace=False)] if len(cl_f) else cl_f
        d_fm = nearest(qi[sub_p_f], qi[cl_fm])
        # j1..j5 metric: same sources (the locked PARTIAL viewpoints), candidates locked vs free
        d_l5 = nearest(qi[sub_p_l], qi[cl_l], dims=5)
        d_f5 = nearest(qi[sub_p_l], qi[cl_f], dims=5)
        d_fm5 = nearest(qi[sub_p_l], qi[cl_fm], dims=5)
        for tag, d in (("free", d_f), ("locked", d_l), ("free_matched", d_fm),
                       ("j15_locked", d_l5), ("j15_free", d_f5), ("j15_free_matched", d_fm5)):
            row[f"nearest_clear_{tag}_med"] = float(np.nanmedian(d)) if len(d) else float("nan")
            row[f"nearest_clear_{tag}_p90"] = float(np.nanpercentile(d, 90)) if len(d) else float("nan")
        rows.append(row)
        if c % 50 == 0:
            print(f"  config {c:>3}/{cfg.max()+1}  t {time.perf_counter()-t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "j6_kinematics.csv", index=False)

    def agg(k):
        v = R[k].values.astype(float); v = v[np.isfinite(v)]
        return {"med": float(np.median(v)), "mean": float(v.mean()), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "n": int(len(v))}

    S = {"j6_band": [args.j6_centre - args.j6_halfband, args.j6_centre + args.j6_halfband],
         "j6_urdf_limits": [float(fk.LEFT_ARM_JOINTS[5].lower), float(fk.LEFT_ARM_JOINTS[5].upper)],
         "frac_viewpoints_locked": float(lock.mean()), "n_configs": len(R),
         "configs_with_clear_free": int(R["free_has_clear"].sum()), "configs_with_clear_locked": int(R["locked_has_clear"].sum()),
         "n_locked_median": float(R["n_locked"].median()), "n_clear_locked_median": float(R["locked_n_clear"].median())}
    for k in ("free_share_clear", "locked_share_clear", "free_share_partial", "locked_share_partial",
              "free_share_hidden", "locked_share_hidden", "free_unclipped_at_clear", "locked_unclipped_at_clear",
              "nearest_clear_free_med", "nearest_clear_locked_med", "nearest_clear_free_matched_med",
              "nearest_clear_free_p90", "nearest_clear_locked_p90", "nearest_clear_free_matched_p90",
              "nearest_clear_j15_locked_med", "nearest_clear_j15_free_med", "nearest_clear_j15_free_matched_med",
              "nearest_clear_j15_locked_p90", "nearest_clear_j15_free_p90", "nearest_clear_j15_free_matched_p90"):
        S[k] = agg(k)
    S["wall_clock_s"] = time.perf_counter() - t0
    (out / "j6_kinematics.json").write_text(json.dumps(S, indent=2))
    print("\n" + "=" * 92)
    print(f"{'quantity':<34}{'J6 FREE':>16}{'J6 LOCKED':>16}{'FREE, density-matched':>24}")
    for lab, a, b, cm in (("share CLEAR (med over configs)", "free_share_clear", "locked_share_clear", None),
                          ("share PARTIAL", "free_share_partial", "locked_share_partial", None),
                          ("share HIDDEN", "free_share_hidden", "locked_share_hidden", None),
                          ("unclipped at CLEAR", "free_unclipped_at_clear", "locked_unclipped_at_clear", None),
                          ("nearest CLEAR med (rad)", "nearest_clear_free_med", "nearest_clear_locked_med", "nearest_clear_free_matched_med"),
                          ("nearest CLEAR p90 (rad)", "nearest_clear_free_p90", "nearest_clear_locked_p90", "nearest_clear_free_matched_p90"),
                          ("j1-j5 nearest CLEAR med", "nearest_clear_j15_free_med", "nearest_clear_j15_locked_med", "nearest_clear_j15_free_matched_med"),
                          ("j1-j5 nearest CLEAR p90", "nearest_clear_j15_free_p90", "nearest_clear_j15_locked_p90", "nearest_clear_j15_free_matched_p90")):
        print(f"{lab:<34}{S[a]['med']:>16.4f}{S[b]['med']:>16.4f}" + (f"{S[cm]['med']:>24.4f}" if cm else " " * 24))
    print(f"{'configs with a CLEAR viewpoint':<34}{S['configs_with_clear_free']:>16}{S['configs_with_clear_locked']:>16}")
    print(f"{'candidates per config (median)':<34}{20000:>16}{S['n_locked_median']:>16.0f}")
    print(f"\nwrote {out}/j6_kinematics.{{csv,json}}   {S['wall_clock_s']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
