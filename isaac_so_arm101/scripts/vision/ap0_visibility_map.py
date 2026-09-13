#!/usr/bin/env python3
"""AP-0 VISIBILITY-MAP INSTRUMENT -- is pose-dependent occlusion LEARNABLE, before any policy exists?

    env -u PYTHONPATH .venv/bin/python -u scripts/vision/ap0_visibility_map.py --out p3_results/ap0/vismap

Pure geometry, no rollout, no renderer, no robot body. For each (target, leaf configuration) draw
the target's `visible_fraction` is evaluated at up to `--poses` camera poses sampled UNIFORMLY in
the left arm's 0.9 joint envelope and kept only where the target is in the frustum
(`labels.in_frustum`: z > 0.10 m, centre inside the 224x126 image). The camera pose is
FK(q) @ T_link6_optical in the ROOT frame (left base at +0.15 y), the NOMINAL mount. Poses with
the lens below the base plate (z <= 0) are dropped.

THE QUANTITY is the P3 label's own: `synthetic.visible_fraction_from_depth` -- the depth-buffer
nearest-surface rule on the analytic silhouette -- with the leaves' analytic depth as the buffer
(`occluders.leaf_visible_fraction`). The batched evaluator below reproduces that function on a
window that provably contains the silhouette (the projected bounding box of the sphere's
bounding cube) and is checked against the literal function on `--check` random (config, pose)
pairs: exact equality in float64, and the float32 production path's disagreement is REPORTED.

LEAF CONFIGURATIONS nest: one draw of LEAF_K_MAX = 10 discs per config, K in {3, 6, 10} = the
first K. So the three difficulty levels share targets, poses and the first discs -- a PAIRED
comparison across K, not three independent studies. Regimes: vf < 0.10 HIDDEN, > 0.90 CLEAR,
else PARTIAL (labels.TAU_LO/TAU_HI); every evaluated pose is in frustum by construction, so
HIDDEN here means 'fully occluded while looking at it'.

REPORTED PER K (pre-registered gates in brackets):
  * regime share over the sampled in-frustum viewpoints;
  * PARTIAL viewpoints: does the same configuration have a CLEAR viewpoint among its sampled
    poses (the envelope is a box in joint space, so a straight-line path inside it exists to any
    such pose) [>= 80 %]; the distance to the nearest CLEAR pose by a DIRECTIONAL LINE SEARCH --
    28 directions (+-each joint, 16 random unit vectors), steps of `--step-rad` out to
    `--search-rad`, clipped to the envelope; the first CLEAR hit's distance, min over directions;
    med / p90 and the share found within 0.25 / 0.5 rad. (The nearest SAMPLED CLEAR pose is
    reported beside it and is density-limited: 20k uniform samples in the 6-D envelope sit
    ~0.4 rad apart, so that column measures the sampling, not the geometry.)
  * gradient at PARTIAL viewpoints: |dvf| = max over the 12 single-joint perturbations of
    +-`--perturb-rad` (0.05 rad, clipped to the envelope) of |vf(q') - vf(q)|; 'learnable' =
    |dvf| > `--dvf-bar` (0.02) [>= 50 %]. The mean over the 12 is reported beside it.
    QUANTISATION: a 25 mm target at 0.5 m is ~58 px, so ONE pixel is ~0.02 of vf -- the bar. The
    same gradient is therefore ALSO evaluated on a `--supersample`x sub-pixel grid (same rule,
    finer raster; not the label, a diagnostic), and the leaf |dvf| is compared with the
    sphere-ray control's, which has no viewpoint dependence beyond perspective + quantisation;
  * HOME (v5-S's start pose HOME_POSE_K1): the regime of each configuration seen from HOME, and
    how often that would trigger RECOVER (PARTIAL) or SEARCH (HIDDEN / out of frustum)
    [K = 6: PARTIAL on 20-60 % of configs -- else K needs retuning, not the instrument];
  * HIDDEN viewpoints: line-search distance to the nearest PARTIAL-or-better pose (the SEARCH
    cost: the first pose where vf >= TAU_LO), and to the nearest PARTIAL specifically.
CONTROLS on the same instrument:
  * sphere-ray: the pilot's occluder -- `plan_ray_sphere_partial` at a reference pose, then
    RE-PLANTED in every camera frame at the same (z fraction, lateral offset) relative to the
    target ray, which is what `p3_isaac_replication._plan_occluder` does per frame [~0 %
    learnable: the STEP30 section 3 finding reproduced -- its vf has no viewpoint derivative
    beyond perspective distortion and pixel quantisation];
  * sphere-world (extra, context): the SAME sphere frozen in the world at the reference pose --
    a world-fixed sphere IS pose-dependent; the pilot's problem is the planting, not the shape.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from isaac_so_arm101.bridge import action_space  # noqa: E402
from isaac_so_arm101.perception import fk, geometry, labels, occluders, synthetic  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--k", type=int, nargs="+", default=list(occluders.LEAF_K_LEVELS))
ap.add_argument("--configs", type=int, default=200)
ap.add_argument("--poses", type=int, default=20000)
ap.add_argument("--pool", type=int, default=1_500_000, help="uniform envelope draws the in-frustum poses are taken from")
ap.add_argument("--seed", type=int, default=20260905)
ap.add_argument("--perturb-rad", type=float, default=0.05)
ap.add_argument("--dvf-bar", type=float, default=0.02)
ap.add_argument("--supersample", type=int, default=4, help="sub-pixel grid factor for the second gradient pass (diagnostic)")
ap.add_argument("--partial-cap", type=int, default=4000, help="max viewpoints per config in the gradient test (0 = all)")
ap.add_argument("--search-cap", type=int, default=400, help="max PARTIAL (and HIDDEN) viewpoints per config in the line search")
ap.add_argument("--search-rad", type=float, default=0.5)
ap.add_argument("--step-rad", type=float, default=0.025)
ap.add_argument("--search-dirs", type=int, default=16, help="random directions added to the 12 axis directions")
ap.add_argument("--check", type=int, default=300, help="random (config, pose) pairs checked against the literal function")
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()

T0 = time.perf_counter()
DEV = torch.device(args.device)
K_NP = labels.default_intrinsics()
W, H = labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT
HW = (H, W)
R_T = labels.TARGET_RADIUS_M
TOL = synthetic.DEPTH_OCCLUSION_TOL_M
PAD = 512
K_LEVELS = sorted(int(k) for k in args.k)
assert max(K_LEVELS) <= occluders.LEAF_K_MAX
LEV = [0] + K_LEVELS          # column 0 = NO leaves: edge clipping only; column li+1 = K_LEVELS[li]
CAM1 = (float(K_NP[0, 0]), float(K_NP[1, 1]), float(K_NP[0, 2]), float(K_NP[1, 2]), W, H, PAD)
SS = int(args.supersample)
CAMSS = (CAM1[0] * SS, CAM1[1] * SS, CAM1[2] * SS, CAM1[3] * SS, W * SS, H * SS, PAD * SS)


# ------------------------------------------------------------------ constants read, not typed
def _ast_assign(path: Path, name: str):
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.value is not None:
                return ast.literal_eval(node.value)
    raise RuntimeError(f"{name} not found in {path}")


def _ast_ranges(path: Path) -> dict:
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "Ranges":
            kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg.startswith("pos_")}
            if len(kw) == 3:
                return kw
    raise RuntimeError(f"Ranges(...) not found in {path}")


def _left_base_xyz(urdf: Path) -> np.ndarray:
    for j in ET.parse(urdf).getroot().findall("joint"):
        if j.get("name") == "left_base_joint":
            o = j.find("origin")
            assert o.get("rpy", "0 0 0").split() == ["0", "0", "0"]
            return np.array([float(x) for x in o.get("xyz").split()])
    raise RuntimeError("left_base_joint not in URDF")


SRC = ROOT / "src" / "isaac_so_arm101"
_R = _ast_ranges(SRC / "training" / "dual_piper_v5r_env_cfg.py")
BOX_LO = np.array([_R["pos_x"][0], _R["pos_y"][0], _R["pos_z"][0]])
BOX_HI = np.array([_R["pos_x"][1], _R["pos_y"][1], _R["pos_z"][1]])
HOME = np.array(_ast_assign(ROOT / "scripts" / "rsl_rl" / "v5s_regime.py", "HOME_POSE_K1"), dtype=np.float64)
LEFT_BASE = _left_base_xyz(fk._URDF_PATH)
ENV = action_space.training_envelope("left")
LO, HI = np.asarray(ENV.soft_lo, np.float64), np.asarray(ENV.soft_hi, np.float64)
S_ENV = np.asarray(ENV.s, np.float64)
T_L6_OPT = geometry.T_link6_optical()


# ------------------------------------------------------------------ FK, batched (float64)
def _fixed_mats():
    out = []
    for j in fk.LEFT_ARM_JOINTS:
        T = np.eye(4); T[:3, :3] = geometry.rpy_to_matrix(j.rpy); T[:3, 3] = j.xyz
        out.append((torch.tensor(T, dtype=torch.float64, device=DEV), torch.tensor(j.axis / np.linalg.norm(j.axis), dtype=torch.float64, device=DEV)))
    return out


FIXED = _fixed_mats()
T_BASE = torch.eye(4, dtype=torch.float64, device=DEV); T_BASE[:3, 3] = torch.tensor(LEFT_BASE, dtype=torch.float64, device=DEV)
T_OPT = torch.tensor(T_L6_OPT, dtype=torch.float64, device=DEV)


def fk_cam(q: torch.Tensor) -> torch.Tensor:
    """(S,6) rad -> T_root_optical (S,4,4), float64: T_root_leftbase @ prod(fixed_j @ Rot(axis_j, q_j)) @ T_link6_optical."""
    S = q.shape[0]
    T = T_BASE.expand(S, 4, 4).clone()
    for i, (Tf, axis) in enumerate(FIXED):
        th = q[:, i]
        Kx = torch.zeros(3, 3, dtype=torch.float64, device=DEV)
        Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
        Rm = torch.eye(3, dtype=torch.float64, device=DEV) + torch.sin(th)[:, None, None] * Kx + (1.0 - torch.cos(th))[:, None, None] * (Kx @ Kx)
        Rot = torch.eye(4, dtype=torch.float64, device=DEV).expand(S, 4, 4).clone(); Rot[:, :3, :3] = Rm
        T = T @ Tf @ Rot
    return T @ T_OPT


def _check_fk():
    rng = np.random.default_rng(0)
    q = LO + rng.random((5, 6)) * (HI - LO)
    Tt = fk_cam(torch.tensor(q, device=DEV)).cpu().numpy()
    for i in range(5):
        Tref = np.eye(4); Tref[:3, 3] = LEFT_BASE
        Tref = Tref @ fk.left_base_to_link6(q[i]) @ T_L6_OPT
        assert np.abs(Tt[i] - Tref).max() < 1e-10, np.abs(Tt[i] - Tref).max()


_check_fk()


# ------------------------------------------------------------------ the batched evaluator
CUBE = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=torch.float64, device=DEV)
EMPTY3 = torch.zeros((0, 3), dtype=torch.float64, device=DEV)


def vf_batch(Rc, tc, p_w, disc_c_w, disc_n_w, disc_r, sph_c_cam, sph_r, levels, cam=CAM1, dtype=torch.float32):
    """visible_fraction of the target at every camera pose, for every disc-prefix level.

    Rc (B,3,3), tc (B,3): camera pose in the root frame. p_w (3,): target centre, root frame.
    disc_c_w (K,3), disc_n_w (K,3), disc_r (K,): leaves in the root frame (K may be 0).
    sph_c_cam: None or (B,Ns,3) occluder sphere centres already in each pose's CAMERA frame, radii
    sph_r (Ns,). `levels`: disc-prefix counts to report (spheres are always all in). `cam` =
    (fx, fy, cx, cy, W, H, pad); CAMSS is the supersampled raster. Returns (vf (B,L), n_vis (B,L),
    n_fp (B,)) as float64.

    Reproduces `synthetic.visible_fraction_from_depth(target, occluder_depth, K)` exactly at
    cam=CAM1: same pixel-centre rays, same sphere hit test, same `_footprint_px` box and pad,
    same tolerance. Checked at run time against the literal function (see --check).
    """
    fx, fy, cx, cy, Wc, Hc, pad = cam
    B = Rc.shape[0]
    RcT = Rc.transpose(1, 2)
    c = torch.einsum("bij,bj->bi", RcT, p_w[None, :] - tc)                    # (B,3) target in cam
    z = c[:, 2]
    corners = c[:, None, :] + R_T * CUBE[None, :, :]                            # (B,8,3)
    cz = corners[..., 2].clamp(min=1e-6)
    cu = corners[..., 0] / cz * fx + cx; cv = corners[..., 1] / cz * fy + cy
    ok = z > R_T
    iu0 = torch.where(ok, torch.floor(cu.min(1).values) - 1, torch.zeros_like(z)).long()
    iu1 = torch.where(ok, torch.ceil(cu.max(1).values) + 1, torch.zeros_like(z)).long()
    iv0 = torch.where(ok, torch.floor(cv.min(1).values) - 1, torch.zeros_like(z)).long()
    iv1 = torch.where(ok, torch.ceil(cv.max(1).values) + 1, torch.zeros_like(z)).long()
    zr = (z - R_T).clamp(min=1e-6)
    ru = fx * R_T / zr; rv = fy * R_T / zr
    u0 = c[:, 0] / z.clamp(min=1e-9) * fx + cx; v0 = c[:, 1] / z.clamp(min=1e-9) * fy + cy
    fu_lo = torch.floor(torch.clamp(u0 - ru - 2, max=0.0)).clamp(min=-pad); fu_hi = torch.ceil(torch.clamp(u0 + ru + 2, min=float(Wc))).clamp(max=Wc + pad)
    fv_lo = torch.floor(torch.clamp(v0 - rv - 2, max=0.0)).clamp(min=-pad); fv_hi = torch.ceil(torch.clamp(v0 + rv + 2, min=float(Hc))).clamp(max=Hc + pad)
    S = int(max(int((iu1 - iu0).max().item()) + 1, int((iv1 - iv0).max().item()) + 1, 1))
    S = min(S, 2 * pad + max(Wc, Hc))
    ar = torch.arange(S, device=DEV)
    iu = iu0[:, None, None] + ar[None, None, :]                                  # (B,1,S)
    iv = iv0[:, None, None] + ar[None, :, None]                                  # (B,S,1)
    uu = (iu.to(dtype) + 0.5); vv = (iv.to(dtype) + 0.5)
    dx = (uu - cx) / fx; dy = (vv - cy) / fy
    dd = dx * dx + dy * dy + 1.0                                                  # (B,S,S)
    c_ = c.to(dtype)
    dc = dx * c_[:, 0, None, None] + dy * c_[:, 1, None, None] + c_[:, 2, None, None]
    cc = (c_ * c_).sum(1) - R_T * R_T
    disc = dc * dc - dd * cc[:, None, None]
    hit = disc > 0.0
    t_t = (dc - torch.sqrt(torch.where(hit, disc, torch.zeros_like(disc)))) / dd
    hit = hit & (t_t > 0.0)
    in_img = (iu >= 0) & (iu < Wc) & (iv >= 0) & (iv < Hc)
    in_fp = (iu >= fu_lo[:, None, None].long()) & (iu < fu_hi[:, None, None].long()) & (iv >= fv_lo[:, None, None].long()) & (iv < fv_hi[:, None, None].long())
    n_fp = (hit & in_fp).sum((1, 2)).double()
    inf = torch.full_like(t_t, float("inf"))
    other = inf.clone()
    if sph_c_cam is not None:
        sc = sph_c_cam.to(dtype)
        for s_ in range(sc.shape[1]):
            cs = sc[:, s_, :]; r_s = float(sph_r[s_])
            dcs = dx * cs[:, 0, None, None] + dy * cs[:, 1, None, None] + cs[:, 2, None, None]
            ccs = (cs * cs).sum(1) - r_s * r_s
            ds = dcs * dcs - dd * ccs[:, None, None]
            hs = ds > 0.0
            ts = (dcs - torch.sqrt(torch.where(hs, ds, torch.zeros_like(ds)))) / dd
            hs = hs & (ts > 0.0)
            other = torch.minimum(other, torch.where(hs, ts, inf))
    n_vis = []
    Kd = int(disc_c_w.shape[0])
    if Kd:
        dcam = torch.einsum("bij,bkj->bki", RcT, disc_c_w[None, :, :].expand(B, Kd, 3) - tc[:, None, :]).to(dtype)
        ncam = torch.einsum("bij,kj->bki", RcT, disc_n_w).to(dtype)
    lev_i = 0
    for k in range(Kd + 1):
        if k > 0:
            cd = dcam[:, k - 1, :]; nd = ncam[:, k - 1, :]; r_d = float(disc_r[k - 1])
            denom = dx * nd[:, 0, None, None] + dy * nd[:, 1, None, None] + nd[:, 2, None, None]
            num = (cd * nd).sum(1)
            safe = denom.abs() > 1e-12
            td = torch.where(safe, num[:, None, None] / torch.where(safe, denom, torch.ones_like(denom)), inf)
            hd = torch.isfinite(td) & (td > 0.0)
            px = dx * td - cd[:, 0, None, None]; py = dy * td - cd[:, 1, None, None]; pz = td - cd[:, 2, None, None]
            hd = hd & ((px * px + py * py + pz * pz) <= r_d * r_d)
            other = torch.minimum(other, torch.where(hd, td, inf))
        if lev_i < len(levels) and levels[lev_i] == k:
            nearer = torch.isfinite(other) & ((t_t - other) > TOL)
            n_vis.append((hit & in_img & ~nearer).sum((1, 2)).double())
            lev_i += 1
    n_vis = torch.stack(n_vis, 1)
    vf = torch.where(n_fp[:, None] > 0, (n_vis / n_fp.clamp(min=1)[:, None]).clamp(max=1.0), torch.zeros_like(n_vis))
    return vf, n_vis, n_fp


ELEM_BUDGET = 25_000_000   # elements per (B,S,S) tensor per chunk (~100 MB float32, ~12 live temporaries)


def window_side(c, cam):
    """Per-pose side (px) of the window `vf_batch` will raster: the projected bbox of the bounding cube."""
    fx, fy, cx, cy, Wc, Hc, pad = cam
    corners = c[:, None, :] + R_T * CUBE[None, :, :]
    cz = corners[..., 2].clamp(min=1e-6)
    cu = corners[..., 0] / cz * fx + cx; cv = corners[..., 1] / cz * fy + cy
    ok = c[:, 2] > R_T
    su = torch.ceil(cu.max(1).values) - torch.floor(cu.min(1).values) + 3
    sv = torch.ceil(cv.max(1).values) - torch.floor(cv.min(1).values) + 3
    side = torch.where(ok, torch.maximum(su, sv), torch.ones_like(su))
    return side.clamp(max=2 * pad + max(Wc, Hc))


def _disc_tensors(discs):
    if len(discs) == 0:
        return EMPTY3, EMPTY3, np.zeros(0)
    return (torch.tensor(np.array([d.centre for d in discs]), dtype=torch.float64, device=DEV),
            torch.tensor(np.array([d.normal for d in discs]), dtype=torch.float64, device=DEV),
            np.array([d.radius_m for d in discs], dtype=np.float64))


def eval_poses(T_cam, p_w, discs, levels, sph=None, cam=CAM1, dtype=torch.float32):
    """vf (N,L), n_vis (N,L), n_fp (N,) at N camera poses T_cam (N,4,4). `sph` = None, or
    ('ray', z_frac, off (3,), r) for the ray-planted sphere, or ('world', centre_w (3,), r) for a
    world-fixed sphere. Sorted-by-window batching."""
    N = T_cam.shape[0]
    L = len(levels)
    if N == 0:
        z = torch.zeros((0, L), dtype=torch.float64, device=DEV)
        return z, z.clone(), torch.zeros(0, dtype=torch.float64, device=DEV)
    Rc, tc = T_cam[:, :3, :3], T_cam[:, :3, 3]
    c_all = torch.einsum("bij,bj->bi", Rc.transpose(1, 2), p_w[None, :] - tc)
    side = window_side(c_all, cam)
    order = torch.argsort(side)
    side_sorted = side[order]
    dc_w, dn_w, dr = _disc_tensors(discs)
    sph_r = ()
    s_cam_all = None
    if sph is not None and sph[0] == "ray":
        _, zf, off, r_o = sph
        s_cam_all = (c_all * zf + off[None, :])[:, None, :]; sph_r = (r_o,)
    elif sph is not None and sph[0] == "world":
        _, s_w, r_o = sph
        s_cam_all = torch.einsum("bij,bj->bi", Rc.transpose(1, 2), s_w[None, :] - tc)[:, None, :]; sph_r = (r_o,)
    vf = torch.zeros((N, L), dtype=torch.float64, device=DEV); nv = torch.zeros_like(vf); nf = torch.zeros(N, dtype=torch.float64, device=DEV)
    a = 0
    while a < N:
        # chunk so that B * S^2 stays under the element budget (the supersampled raster is 16x the pixels)
        S_hi = int(side_sorted[min(a + args.batch, N) - 1].item())
        B = max(1, min(args.batch, ELEM_BUDGET // max(S_hi * S_hi, 1)))
        idx = order[a:a + B]
        v, n_vis, n_fp = vf_batch(Rc[idx], tc[idx], p_w, dc_w, dn_w, dr, None if s_cam_all is None else s_cam_all[idx], sph_r, levels, cam=cam, dtype=dtype)
        vf[idx] = v; nv[idx] = n_vis; nf[idx] = n_fp
        a += B
    return vf, nv, nf


def in_frustum_mask(T_cam, p_w):
    Rc, tc = T_cam[:, :3, :3], T_cam[:, :3, 3]
    c = torch.einsum("bij,bj->bi", Rc.transpose(1, 2), p_w[None, :] - tc)
    z = c[:, 2]
    u = c[:, 0] / z * K_NP[0, 0] + K_NP[0, 2]; v = c[:, 1] / z * K_NP[1, 1] + K_NP[1, 2]
    return (z > labels.Z_NEAR_M) & (u >= 0) & (u < W) & (v >= 0) & (v < H), c


def regime_of(vf: torch.Tensor) -> torch.Tensor:
    """0 CLEAR / 1 PARTIAL / 2 HIDDEN from vf, every pose being in frustum (labels.classify_regime)."""
    return torch.where(vf < labels.TAU_LO, 2, torch.where(vf > labels.TAU_HI, 0, 1))


def nearest_dist(qa, qb, chunk=4096):
    if qb.shape[0] == 0 or qa.shape[0] == 0:
        return torch.full((qa.shape[0],), float("inf"), device=DEV)
    out = torch.empty(qa.shape[0], device=DEV)
    for a in range(0, qa.shape[0], chunk):
        out[a:a + chunk] = torch.cdist(qa[a:a + chunk].float(), qb.float()).min(1).values
    return out


def q_stats(x):
    x = np.asarray(x, dtype=np.float64); x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0, "med": float("nan"), "p90": float("nan")}
    return {"n": int(len(x)), "med": float(np.median(x)), "p90": float(np.percentile(x, 90))}


PERT = torch.zeros((12, 6), dtype=torch.float64, device=DEV)
for j in range(6):
    PERT[2 * j, j] = args.perturb_rad; PERT[2 * j + 1, j] = -args.perturb_rad
LO_T, HI_T = torch.tensor(LO, device=DEV), torch.tensor(HI, device=DEV)
_g = np.random.default_rng(np.random.SeedSequence([args.seed, 7]))
_rand_dirs = _g.normal(size=(args.search_dirs, 6)); _rand_dirs /= np.linalg.norm(_rand_dirs, axis=1, keepdims=True)
DIRS = torch.cat([torch.cat([torch.eye(6, dtype=torch.float64, device=DEV), -torch.eye(6, dtype=torch.float64, device=DEV)], 0),
                  torch.tensor(_rand_dirs, dtype=torch.float64, device=DEV)], 0)                                   # (D,6)
STEPS = torch.arange(1, int(round(args.search_rad / args.step_rad)) + 1, dtype=torch.float64, device=DEV) * args.step_rad   # (M,)


def gradient(q_sel, p_w, discs, levels, sph=None, cam=CAM1):
    """(dvf_max (P,L), dvf_mean (P,L), unclipped (P,)) over the 12 clipped single-joint perturbations of
    q_sel (P,6). `unclipped` = the target's whole silhouette is inside the image at the base pose AND at
    every perturbed pose (clipping-only vf == 1 throughout), so a |dvf| on that population is OCCLUSION
    only -- edge clipping is pose-dependent too, and is the searcher's job, not a leaf effect."""
    P = q_sel.shape[0]
    if P == 0:
        z = torch.zeros((0, len(levels)), device=DEV, dtype=torch.float64)
        return z, z.clone(), torch.zeros(0, dtype=torch.bool, device=DEV)
    T0_ = fk_cam(q_sel)
    vf0, _, _ = eval_poses(T0_, p_w, discs, levels, sph, cam)
    qp = (q_sel[:, None, :] + PERT[None, :, :]).clamp(LO_T, HI_T).reshape(-1, 6)
    Tp = fk_cam(qp)
    vfp, _, _ = eval_poses(Tp, p_w, discs, levels, sph, cam)
    c0, _, _ = eval_poses(T0_, p_w, (), [0], None, cam)
    cp, _, _ = eval_poses(Tp, p_w, (), [0], None, cam)
    unclipped = (c0[:, 0] >= 1.0) & (cp[:, 0].reshape(P, 12) >= 1.0).all(1)
    d = (vfp.reshape(P, 12, -1) - vf0[:, None, :]).abs()
    moved = ((qp.reshape(P, 12, 6) - q_sel[:, None, :]).abs().sum(-1) > 1e-12)
    d = torch.where(moved[:, :, None], d, torch.full_like(d, float("nan")))
    return d.nan_to_num(-1.0).max(1).values.clamp(min=0.0), torch.nanmean(d, 1).nan_to_num(0.0), unclipped


def line_search(q_sel, p_w, discs, levels, sph=None):
    """vf along DIRS x STEPS from each q in q_sel (P,6): returns (P, D, M, L) vf, clipped to the envelope."""
    P = q_sel.shape[0]
    if P == 0:
        return torch.zeros((0, DIRS.shape[0], STEPS.shape[0], len(levels)), dtype=torch.float64, device=DEV)
    qq = (q_sel[:, None, None, :] + DIRS[None, :, None, :] * STEPS[None, None, :, None]).clamp(LO_T, HI_T).reshape(-1, 6)
    vf, _, _ = eval_poses(fk_cam(qq), p_w, discs, levels, sph)
    return vf.reshape(P, DIRS.shape[0], STEPS.shape[0], len(levels))


def first_hit_dist(vf_path, cond):
    """(P,) distance of the first step along any direction where cond(vf) holds; inf if none within --search-rad."""
    ok = cond(vf_path)                                                          # (P,D,M)
    M = ok.shape[2]
    first = torch.where(ok, torch.arange(M, device=DEV)[None, None, :].expand_as(ok), torch.full_like(ok, M, dtype=torch.long))
    fi = first.min(2).values.min(1).values                                      # (P,)
    return torch.where(fi < M, STEPS[fi.clamp(max=M - 1)], torch.full((ok.shape[0],), float("inf"), dtype=torch.float64, device=DEV))


# ------------------------------------------------------------------ the pool
print("=" * 110)
print(f"AP-0 VISIBILITY MAP  configs {args.configs}  poses/config {args.poses}  pool {args.pool}  K {K_LEVELS}  seed {args.seed}  device {DEV}")
print("=" * 110)
print(f"  envelope {ENV.source} factor {ENV.factor}; left base {LEFT_BASE.tolist()}; box lo {BOX_LO.tolist()} hi {BOX_HI.tolist()}")
print(f"  K fx {K_NP[0,0]:.4f} cx,cy {K_NP[0,2]:.1f},{K_NP[1,2]:.1f}  image {W}x{H}  target r {R_T} m  tol {TOL} m  HOME {HOME.tolist()}")
print(f"  gradient: 12 single-joint +-{args.perturb_rad} rad, bar {args.dvf_bar}, supersample x{SS}; line search {DIRS.shape[0]} dirs x {STEPS.shape[0]} steps of {args.step_rad} rad to {args.search_rad} rad")
t = time.perf_counter()
q_pool = torch.tensor(LO, device=DEV) + torch.rand((args.pool, 6), dtype=torch.float64, device=DEV, generator=torch.Generator(device=DEV).manual_seed(args.seed)) * torch.tensor(HI - LO, device=DEV)
T_pool = fk_cam(q_pool)
above = T_pool[:, 2, 3] > 0.0
n_below = int((~above).sum())
q_pool, T_pool = q_pool[above], T_pool[above]
print(f"  pool FK {time.perf_counter()-t:.1f} s; {n_below} poses with the lens below the base plate (z <= 0) dropped, {q_pool.shape[0]} kept")
T_home = fk_cam(torch.tensor(HOME[None, :], device=DEV))

# ------------------------------------------------------------------ configs
per_cfg = []
pool_rows = {k: {"vf": [], "reg": [], "q": [], "cfg": [], "range": []} for k in LEV}
grad_rows = {k: {"dvf_max": [], "dvf_mean": [], "dvf_max_ss": [], "dvf_mean_ss": [], "range": [], "theta": [], "theta_ss": [], "n_partial": 0, "n_unclipped": 0} for k in K_LEVELS}
ctl_rows = {n: {"vf": [], "reg": [], "dvf_max": [], "dvf_mean": [], "dvf_max_ss": [], "dvf_mean_ss": [], "theta": [], "theta_ss": []} for n in ("sphere_ray", "sphere_world")}
dist_rows = {k: {"partial_to_clear_ls": [], "partial_to_clear_nn": [], "hidden_to_partial_ls": [], "hidden_to_nonhidden_ls": [], "partial_has_clear": []} for k in K_LEVELS}
check_pairs = []
n_ctl_planned = 0
t_cfg = time.perf_counter()
for ci in range(args.configs):
    crng = np.random.default_rng(np.random.SeedSequence([args.seed, 1, ci]))
    p_w_np = BOX_LO + crng.random(3) * (BOX_HI - BOX_LO)
    discs = occluders.sample_leaf_discs(crng, p_w_np, occluders.LEAF_K_MAX)
    p_w = torch.tensor(p_w_np, device=DEV)
    infr, c_all = in_frustum_mask(T_pool, p_w)
    idx_all = torch.nonzero(infr).flatten()
    n_avail = int(idx_all.numel())
    idx = idx_all[torch.tensor(crng.permutation(n_avail)[:args.poses], device=DEV)] if n_avail > args.poses else idx_all
    q_c, T_c = q_pool[idx], T_pool[idx]
    rng_c = torch.linalg.norm(c_all[idx], dim=1)
    th_c = torch.rad2deg(torch.arccos((c_all[idx][:, 2] / rng_c).clamp(-1, 1)))     # off-axis angle of the target
    vf, nv, nf = eval_poses(T_c, p_w, discs, LEV)
    reg = regime_of(vf)
    uncl0 = vf[:, 0] >= 1.0                                     # whole silhouette inside the image, no leaves
    infr_h, c_h = in_frustum_mask(T_home, p_w)
    vf_h, _, _ = eval_poses(T_home, p_w, discs, LEV)
    reg_h = regime_of(vf_h)[0]
    home_in = bool(infr_h[0])
    # gradient at PARTIAL-by-leaves viewpoints (union over K, unclipped at the base pose), capped
    part_any = torch.nonzero((reg[:, 1:] == 1).any(1) & uncl0).flatten()
    if args.partial_cap and part_any.numel() > args.partial_cap:
        part_any = part_any[torch.tensor(crng.permutation(part_any.numel())[:args.partial_cap], device=DEV)]
    dmax, dmean, uncl_g = gradient(q_c[part_any], p_w, discs, LEV)
    dmax_ss, dmean_ss, uncl_gss = gradient(q_c[part_any], p_w, discs, LEV, cam=CAMSS)
    # line searches from PARTIAL (to CLEAR) and HIDDEN-by-leaves (to PARTIAL / to non-HIDDEN), capped
    ls_p = part_any[torch.tensor(crng.permutation(part_any.numel())[:args.search_cap], device=DEV)] if part_any.numel() > args.search_cap else part_any
    hid_any = torch.nonzero((reg[:, 1:] == 2).any(1) & uncl0).flatten()
    ls_h = hid_any[torch.tensor(crng.permutation(hid_any.numel())[:args.search_cap], device=DEV)] if hid_any.numel() > args.search_cap else hid_any
    path_p = line_search(q_c[ls_p], p_w, discs, LEV)
    path_h = line_search(q_c[ls_h], p_w, discs, LEV)
    # controls
    ref_c = c_h[0] if home_in else (c_all[idx[0]] if idx.numel() else None)
    ctl = occluders.plan_ray_sphere_partial(crng, ref_c.cpu().numpy(), K_NP, HW, labels.TAU_LO, labels.TAU_HI, target_radius_m=R_T) if ref_c is not None else None
    row = {"config": ci, "target_w": p_w_np.tolist(), "n_in_frustum_pool": n_avail, "n_poses": int(idx.numel()), "home_in_frustum": home_in,
           "home_range_m": float(torch.linalg.norm(c_h[0]).item()), "range_med_m": float(rng_c.median()) if idx.numel() else float("nan"), "control_planned": ctl is not None,
           "unclipped_frac": float(uncl0.double().mean()) if idx.numel() else float("nan"), "K0_home_vf": float(vf_h[0, 0]),
           "K0_home_regime": ("OUT" if not home_in else ["CLEAR", "PARTIAL", "HIDDEN"][int(reg_h[0])])}
    pool_rows[0]["vf"].append(vf[:, 0].cpu().numpy()); pool_rows[0]["reg"].append(reg[:, 0].cpu().numpy()); pool_rows[0]["cfg"].append(np.full(int(idx.numel()), ci)); pool_rows[0]["range"].append(rng_c.cpu().numpy())
    for k0 in ("clear", "partial", "hidden"):
        row[f"K0_share_{k0}"] = float((reg[:, 0] == {"clear": 0, "partial": 1, "hidden": 2}[k0]).double().mean()) if idx.numel() else float("nan")
    for li0, k in enumerate(K_LEVELS):
        li = li0 + 1
        r_k = reg[:, li]
        pool_rows[k]["vf"].append(vf[:, li].cpu().numpy()); pool_rows[k]["reg"].append(r_k.cpu().numpy()); pool_rows[k]["q"].append(q_c.cpu().numpy())
        pool_rows[k]["cfg"].append(np.full(int(idx.numel()), ci)); pool_rows[k]["range"].append(rng_c.cpu().numpy())
        q_p, q_cl, q_hd = q_c[r_k == 1], q_c[r_k == 0], q_c[r_k == 2]
        dist_rows[k]["partial_to_clear_nn"].append(nearest_dist(q_p, q_cl).cpu().numpy())
        dist_rows[k]["partial_has_clear"].append(np.full(int(q_p.shape[0]), bool(q_cl.shape[0] > 0)))
        selp = reg[ls_p, li] == 1
        dist_rows[k]["partial_to_clear_ls"].append(first_hit_dist(path_p[selp], lambda v, li=li: v[..., li] > labels.TAU_HI).cpu().numpy())
        selh = reg[ls_h, li] == 2
        # a found pose must be unclipped (v[..., 0] == 1): PARTIAL by leaves, not by the image border
        dist_rows[k]["hidden_to_partial_ls"].append(first_hit_dist(path_h[selh], lambda v, li=li: (v[..., li] >= labels.TAU_LO) & (v[..., li] <= labels.TAU_HI) & (v[..., 0] >= 1.0)).cpu().numpy())
        dist_rows[k]["hidden_to_nonhidden_ls"].append(first_hit_dist(path_h[selh], lambda v, li=li: (v[..., li] >= labels.TAU_LO) & (v[..., 0] >= 1.0)).cpu().numpy())
        sel_all = (reg[part_any, li] == 1)
        sel = sel_all & uncl_g; sel_ss = sel_all & uncl_gss
        grad_rows[k]["n_partial"] += int(sel_all.sum()); grad_rows[k]["n_unclipped"] += int(sel.sum())
        grad_rows[k]["dvf_max"].append(dmax[sel, li].cpu().numpy()); grad_rows[k]["dvf_mean"].append(dmean[sel, li].cpu().numpy())
        grad_rows[k]["dvf_max_ss"].append(dmax_ss[sel_ss, li].cpu().numpy()); grad_rows[k]["dvf_mean_ss"].append(dmean_ss[sel_ss, li].cpu().numpy())
        grad_rows[k]["range"].append(rng_c[part_any][sel].cpu().numpy()); grad_rows[k]["theta"].append(th_c[part_any][sel].cpu().numpy()); grad_rows[k]["theta_ss"].append(th_c[part_any][sel_ss].cpu().numpy())
        row[f"K{k}_share_clear"] = float((r_k == 0).double().mean()) if idx.numel() else float("nan")
        row[f"K{k}_share_partial"] = float((r_k == 1).double().mean()) if idx.numel() else float("nan")
        row[f"K{k}_share_hidden"] = float((r_k == 2).double().mean()) if idx.numel() else float("nan")
        row[f"K{k}_has_clear"] = bool(q_cl.shape[0] > 0)
        row[f"K{k}_home_regime"] = ("OUT" if not home_in else ["CLEAR", "PARTIAL", "HIDDEN"][int(reg_h[li])])
        row[f"K{k}_home_vf"] = float(vf_h[0, li])
        row[f"K{k}_learnable"] = float((dmax[sel, li] > args.dvf_bar).double().mean()) if int(sel.sum()) else float("nan")
        row[f"K{k}_learnable_ss"] = float((dmax_ss[sel_ss, li] > args.dvf_bar).double().mean()) if int(sel_ss.sum()) else float("nan")
    if ctl is not None:
        n_ctl_planned += 1
        off = torch.zeros(3, dtype=torch.float64, device=DEV); off[ctl.axis] = ctl.lateral_m
        T_ref = T_home[0] if home_in else T_pool[idx[0]]
        s_cam = torch.tensor(ctl.sphere_in_camera(ref_c.cpu().numpy()).centre_cam, device=DEV)
        s_w = T_ref[:3, :3] @ s_cam + T_ref[:3, 3]
        for name, sph in (("sphere_ray", ("ray", ctl.z_frac, off, ctl.radius_m)), ("sphere_world", ("world", s_w, ctl.radius_m))):
            vf_s, _, _ = eval_poses(T_c, p_w, (), [0], sph)
            reg_s = regime_of(vf_s)[:, 0]
            sel_s = torch.nonzero((reg_s == 1) & uncl0).flatten()
            if args.partial_cap and sel_s.numel() > args.partial_cap:
                sel_s = sel_s[torch.tensor(crng.permutation(sel_s.numel())[:args.partial_cap], device=DEV)]
            dm, dme, u1 = gradient(q_c[sel_s], p_w, (), [0], sph)
            dm_ss, dme_ss, u2 = gradient(q_c[sel_s], p_w, (), [0], sph, cam=CAMSS)
            ctl_rows[name]["vf"].append(vf_s[:, 0].cpu().numpy()); ctl_rows[name]["reg"].append(reg_s.cpu().numpy())
            ctl_rows[name]["dvf_max"].append(dm[u1, 0].cpu().numpy()); ctl_rows[name]["dvf_mean"].append(dme[u1, 0].cpu().numpy())
            ctl_rows[name]["dvf_max_ss"].append(dm_ss[u2, 0].cpu().numpy()); ctl_rows[name]["dvf_mean_ss"].append(dme_ss[u2, 0].cpu().numpy())
            ctl_rows[name]["theta"].append(th_c[sel_s][u1].cpu().numpy()); ctl_rows[name]["theta_ss"].append(th_c[sel_s][u2].cpu().numpy())
            row[f"ctl_{name}_share_partial"] = float((reg_s == 1).double().mean())
            row[f"ctl_{name}_learnable"] = float((dm[u1, 0] > args.dvf_bar).double().mean()) if int(u1.sum()) else float("nan")
            row[f"ctl_{name}_learnable_ss"] = float((dm_ss[u2, 0] > args.dvf_bar).double().mean()) if int(u2.sum()) else float("nan")
    per_cfg.append(row)
    if idx.numel():
        for _ in range(max(1, args.check // max(args.configs, 1))):
            j = int(crng.integers(int(idx.numel())))
            check_pairs.append((ci, T_c[j].cpu().numpy(), p_w_np, discs, vf[j].cpu().numpy(), nv[j].cpu().numpy(), float(nf[j])))
    if ci % 20 == 0 or ci == args.configs - 1:
        el = time.perf_counter() - t_cfg
        print(f"  config {ci+1:>4}/{args.configs}  in-frustum pool {n_avail:>7}  poses {int(idx.numel()):>6}  PARTIAL(union) {int(part_any.numel()):>5}  "
              + "  ".join(f"K{k} C/P/H {row[f'K{k}_share_clear']:.2f}/{row[f'K{k}_share_partial']:.2f}/{row[f'K{k}_share_hidden']:.2f}" for k in K_LEVELS)
              + f"   {el:6.0f} s", flush=True)

# ------------------------------------------------------------------ the literal-function check
print("\n  CHECK against the literal `occluders.leaf_visible_fraction` (numpy float64, full image):")
n_exact64 = n_bad64 = n_bad32 = 0; worst32 = 0.0; n_chk = 0
for (ci, T_np, p_w_np, discs, vf32, nv32, nf32) in check_pairs[:args.check]:
    T_inv = geometry.invert_transform(T_np)
    c_cam = geometry.transform_point(T_inv, p_w_np)
    discs_cam = occluders.transform_discs(T_inv, discs)
    vf64, nv64, nf64 = eval_poses(torch.tensor(T_np[None], device=DEV), torch.tensor(p_w_np, device=DEV), discs, LEV, dtype=torch.float64)
    for li, k in enumerate(LEV):
        ref_vf, ref_nv, ref_nf = occluders.leaf_visible_fraction(synthetic.Sphere(c_cam, R_T), discs_cam[:k], K_NP, HW)
        n_chk += 1
        if int(nv64[0, li]) == ref_nv and int(nf64[0]) == ref_nf:
            n_exact64 += 1
        else:
            n_bad64 += 1
            if n_bad64 <= 5:
                print(f"    float64 MISMATCH cfg {ci} K{k}: batched n_vis {int(nv64[0, li])} n_fp {int(nf64[0])} vs literal {ref_nv} {ref_nf}  (c_cam {np.round(c_cam, 4).tolist()})")
        if int(nv32[li]) != ref_nv or int(nf32) != ref_nf:
            n_bad32 += 1; worst32 = max(worst32, abs(float(vf32[li]) - ref_vf))
# the sphere path (controls) against the literal rule on an analytic sphere depth buffer
n_sph = n_sph_bad = 0
for (ci, T_np, p_w_np, discs, vf32, nv32, nf32) in check_pairs[: max(1, args.check // 3)]:
    T_inv = geometry.invert_transform(T_np); c_cam = geometry.transform_point(T_inv, p_w_np)
    if c_cam[2] <= 0.05:
        continue
    prng = np.random.default_rng(ci + 99)
    plan = occluders.RayPlantedSphere(z_frac=float(prng.uniform(0.45, 0.8)), lateral_m=float(prng.uniform(-0.08, 0.08)), axis=int(prng.integers(2)), radius_m=float(prng.uniform(0.03, 0.06)))
    off_ = torch.zeros(3, dtype=torch.float64, device=DEV); off_[plan.axis] = plan.lateral_m
    vb, nvb, nfb = eval_poses(torch.tensor(T_np[None], device=DEV), torch.tensor(p_w_np, device=DEV), (), [0], ("ray", plan.z_frac, off_, plan.radius_m), dtype=torch.float64)
    ref_vf, ref_nv, ref_nf = synthetic.visible_fraction_from_depth(synthetic.Sphere(c_cam, R_T), occluders.analytic_depth(K_NP, HW, spheres=(plan.sphere_in_camera(c_cam),)), K_NP)
    n_sph += 1
    if int(nvb[0, 0]) != ref_nv or int(nfb[0]) != ref_nf:
        n_sph_bad += 1
print(f"    float64 batched == literal: {n_exact64}/{n_chk} exact (n_visible AND n_footprint)   mismatches {n_bad64}")
print(f"    sphere path (controls) vs literal rule on an analytic sphere depth: {n_sph - n_sph_bad}/{n_sph} exact")
print(f"    float32 production path vs literal: {n_bad32}/{n_chk} pixel-count disagreements, worst |dvf| {worst32:.4f}")
check = {"n_checked": n_chk, "float64_exact": n_exact64, "float64_mismatch": n_bad64, "float32_disagree": n_bad32, "float32_worst_abs_dvf": worst32, "sphere_path_checked": n_sph, "sphere_path_exact": n_sph - n_sph_bad}


# ------------------------------------------------------------------ tables
def cat(xs):
    return np.concatenate(xs) if len(xs) else np.zeros(0)


def frac_le(x, r):
    x = np.asarray(x, dtype=np.float64)
    return float((x <= r).mean()) if len(x) else float("nan")


summary = {"args": vars(args) | {"out": str(args.out)},
           "constants": {"K": K_NP.tolist(), "image": [W, H], "target_radius_m": R_T, "tol_m": TOL, "tau": [labels.TAU_LO, labels.TAU_HI], "box_lo": BOX_LO.tolist(), "box_hi": BOX_HI.tolist(),
                         "left_base": LEFT_BASE.tolist(), "home_pose": HOME.tolist(), "envelope": {"lo": LO.tolist(), "hi": HI.tolist(), "s": S_ENV.tolist(), "source": ENV.source, "factor": ENV.factor},
                         "leaf_spec": {"k_levels": K_LEVELS, "radius_m": occluders.LEAF_RADIUS_M, "shell_m": occluders.LEAF_SHELL_M, "nested": True},
                         "line_search": {"dirs": int(DIRS.shape[0]), "step_rad": args.step_rad, "max_rad": args.search_rad}},
           "pool": {"drawn": args.pool, "below_plate_dropped": n_below, "kept": int(q_pool.shape[0])}, "check": check, "per_k": {}, "controls": {}, "gates": {}}
L = [f"# AP-0 visibility map -- {args.configs} configs x <= {args.poses} in-frustum poses, K {K_LEVELS}, seed {args.seed}\n",
     f"Pool {args.pool} uniform envelope draws ({n_below} with the lens below the plate dropped). Every evaluated pose has the target IN FRUSTUM. "
     f"Regime: vf < {labels.TAU_LO} HIDDEN, > {labels.TAU_HI} CLEAR. Gradient: 12 single-joint perturbations of +-{args.perturb_rad} rad, |dvf| = max (mean beside it); "
     f"learnable = |dvf| > {args.dvf_bar}; 'ss' = the same on a x{SS} sub-pixel raster. Line search: {int(DIRS.shape[0])} directions x steps of {args.step_rad} rad to {args.search_rad} rad, clipped to the envelope; "
     f"'nn' = nearest SAMPLED pose (density-limited). Distances in rad, Euclidean over the 6 left joints.\n"]
rg_all = cat(pool_rows[K_LEVELS[0]]["range"])
L.append(f"Target range over the evaluated viewpoints: p10 {np.percentile(rg_all, 10):.3f}  med {np.median(rg_all):.3f}  p90 {np.percentile(rg_all, 90):.3f} m "
         f"(one pixel of a 25 mm target is {100 / (np.pi * (CAM1[0] * R_T / np.median(rg_all)) ** 2):.1f} % of its footprint at the median range).\n")
summary["range_m"] = {"p10": float(np.percentile(rg_all, 10)), "med": float(np.median(rg_all)), "p90": float(np.percentile(rg_all, 90))}
L.append("## Per K (leaves, paired: K=3 c K=6 c K=10 on one draw). K = 0 is the same viewpoints with NO leaves: edge clipping alone.\n")
reg0 = cat(pool_rows[0]["reg"]); n0 = len(reg0)
hr0 = [r["K0_home_regime"] for r in per_cfg]
summary["per_k"]["0"] = {"n_viewpoints": n0, "share": {"CLEAR": float((reg0 == 0).mean()), "PARTIAL": float((reg0 == 1).mean()), "HIDDEN": float((reg0 == 2).mean())},
                         "home": {lab: float(np.mean([h == lab for h in hr0])) for lab in ("CLEAR", "PARTIAL", "HIDDEN", "OUT")},
                         "unclipped_frac": float((cat(pool_rows[0]["vf"]) >= 1.0).mean())}
L.append(f"Unclipped viewpoints (whole silhouette inside the image, no leaves): {100*summary['per_k']['0']['unclipped_frac']:.1f} % of the in-frustum sample. "
         f"Gradient and line-search populations are PARTIAL/HIDDEN BY LEAVES on unclipped viewpoints (base and perturbed), so their |dvf| is occlusion only.\n")
hdr = ("| K | n viewpoints | CLEAR % | PARTIAL % | HIDDEN % | PARTIAL: config has CLEAR % | to CLEAR (line search) med / p90 rad | found <= 0.25 / <= 0.5 rad % | to CLEAR (nn) med rad | "
       "learnable % max / mean | learnable ss % max / mean | med max\\|dvf\\| px / ss | HOME: CLEAR / PARTIAL / HIDDEN / OUT % of configs | HIDDEN -> PARTIAL med / p90 rad (found <= 0.5 %) | HIDDEN -> non-HIDDEN med / p90 rad (found <= 0.5 %) |")
L.append(hdr); L.append("|" + "---|" * (hdr.count("|") - 1))
s0 = summary["per_k"]["0"]
L.append(f"| 0 (no leaves) | {n0} | {100*s0['share']['CLEAR']:.1f} | {100*s0['share']['PARTIAL']:.1f} | {100*s0['share']['HIDDEN']:.1f} | - | - | - | - | - | - | - | "
         f"{100*s0['home']['CLEAR']:.0f} / {100*s0['home']['PARTIAL']:.0f} / {100*s0['home']['HIDDEN']:.0f} / {100*s0['home']['OUT']:.0f} | - | - |")
home_share = {}
for k in K_LEVELS:
    reg_k = cat(pool_rows[k]["reg"]); n = len(reg_k)
    share = [float((reg_k == r).mean()) if n else float("nan") for r in range(3)]
    has = cat(dist_rows[k]["partial_has_clear"]); d_ls = cat(dist_rows[k]["partial_to_clear_ls"]); d_nn = cat(dist_rows[k]["partial_to_clear_nn"])
    d_hp = cat(dist_rows[k]["hidden_to_partial_ls"]); d_hn = cat(dist_rows[k]["hidden_to_nonhidden_ls"])
    dmax = cat(grad_rows[k]["dvf_max"]); dmean = cat(grad_rows[k]["dvf_mean"]); dmax_ss = cat(grad_rows[k]["dvf_max_ss"]); dmean_ss = cat(grad_rows[k]["dvf_mean_ss"])
    hr = [r[f"K{k}_home_regime"] for r in per_cfg]
    hs = {lab: float(np.mean([h == lab for h in hr])) for lab in ("CLEAR", "PARTIAL", "HIDDEN", "OUT")}
    home_share[k] = hs
    pk = {"n_viewpoints": n, "share": {"CLEAR": share[0], "PARTIAL": share[1], "HIDDEN": share[2]},
          "partial": {"n": int(len(has)), "config_has_clear_frac": float(has.mean()) if len(has) else float("nan"),
                      "to_clear_line_search_rad": q_stats(d_ls), "found_within_0p25": frac_le(d_ls, 0.25), "found_within_0p5": frac_le(d_ls, 0.5), "n_searched": int(len(d_ls)),
                      "to_clear_nearest_sampled_rad": q_stats(d_nn)},
          "gradient": {"n": int(len(dmax)), "n_partial_tested": int(grad_rows[k]["n_partial"]), "n_unclipped": int(grad_rows[k]["n_unclipped"]),
                       "learnable_frac_max": float((dmax > args.dvf_bar).mean()) if len(dmax) else float("nan"),
                       "learnable_frac_mean": float((dmean > args.dvf_bar).mean()) if len(dmean) else float("nan"),
                       "learnable_frac_max_ss": float((dmax_ss > args.dvf_bar).mean()) if len(dmax_ss) else float("nan"),
                       "learnable_frac_mean_ss": float((dmean_ss > args.dvf_bar).mean()) if len(dmean_ss) else float("nan"),
                       "dvf_max": q_stats(dmax), "dvf_mean": q_stats(dmean), "dvf_max_ss": q_stats(dmax_ss), "dvf_mean_ss": q_stats(dmean_ss)},
          "home": hs, "hidden": {"n_searched": int(len(d_hp)), "to_partial_line_search_rad": q_stats(d_hp), "to_partial_found_within_0p5": frac_le(d_hp, 0.5),
                                 "to_nonhidden_line_search_rad": q_stats(d_hn), "to_nonhidden_found_within_0p5": frac_le(d_hn, 0.5)},
          "configs_with_any_clear": int(sum(r[f"K{k}_has_clear"] for r in per_cfg))}
    summary["per_k"][str(k)] = pk
    L.append(f"| {k} | {n} | {100*share[0]:.1f} | {100*share[1]:.1f} | {100*share[2]:.1f} | {100*pk['partial']['config_has_clear_frac']:.1f} | "
             f"{pk['partial']['to_clear_line_search_rad']['med']:.3f} / {pk['partial']['to_clear_line_search_rad']['p90']:.3f} | {100*pk['partial']['found_within_0p25']:.1f} / {100*pk['partial']['found_within_0p5']:.1f} | "
             f"{pk['partial']['to_clear_nearest_sampled_rad']['med']:.3f} | {100*pk['gradient']['learnable_frac_max']:.1f} / {100*pk['gradient']['learnable_frac_mean']:.1f} | "
             f"{100*pk['gradient']['learnable_frac_max_ss']:.1f} / {100*pk['gradient']['learnable_frac_mean_ss']:.1f} | {pk['gradient']['dvf_max']['med']:.3f} / {pk['gradient']['dvf_max_ss']['med']:.3f} | "
             f"{100*hs['CLEAR']:.0f} / {100*hs['PARTIAL']:.0f} / {100*hs['HIDDEN']:.0f} / {100*hs['OUT']:.0f} | "
             f"{pk['hidden']['to_partial_line_search_rad']['med']:.3f} / {pk['hidden']['to_partial_line_search_rad']['p90']:.3f} ({100*pk['hidden']['to_partial_found_within_0p5']:.0f}) | "
             f"{pk['hidden']['to_nonhidden_line_search_rad']['med']:.3f} / {pk['hidden']['to_nonhidden_line_search_rad']['p90']:.3f} ({100*pk['hidden']['to_nonhidden_found_within_0p5']:.0f}) |")
L.append("\n## Controls on the same instrument (the pilot's sphere occluder)\n")
L.append("| control | configs planned | n viewpoints | CLEAR % | PARTIAL % | HIDDEN % | learnable % max / mean | learnable ss % max / mean | med max\\|dvf\\| px / ss | p90 max\\|dvf\\| px / ss |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for name, rows_ in ctl_rows.items():
    reg_c = cat(rows_["reg"]); dmax = cat(rows_["dvf_max"]); dmean = cat(rows_["dvf_mean"]); dmax_ss = cat(rows_["dvf_max_ss"]); dmean_ss = cat(rows_["dvf_mean_ss"]); n = len(reg_c)
    share = [float((reg_c == r).mean()) if n else float("nan") for r in range(3)]
    cs = {"configs_planned": n_ctl_planned, "n_viewpoints": n, "share": {"CLEAR": share[0], "PARTIAL": share[1], "HIDDEN": share[2]},
          "gradient": {"n": int(len(dmax)), "learnable_frac_max": float((dmax > args.dvf_bar).mean()) if len(dmax) else float("nan"),
                       "learnable_frac_mean": float((dmean > args.dvf_bar).mean()) if len(dmean) else float("nan"),
                       "learnable_frac_max_ss": float((dmax_ss > args.dvf_bar).mean()) if len(dmax_ss) else float("nan"),
                       "learnable_frac_mean_ss": float((dmean_ss > args.dvf_bar).mean()) if len(dmean_ss) else float("nan"),
                       "dvf_max": q_stats(dmax), "dvf_mean": q_stats(dmean), "dvf_max_ss": q_stats(dmax_ss), "dvf_mean_ss": q_stats(dmean_ss)}}
    summary["controls"][name] = cs
    L.append(f"| {name} | {n_ctl_planned}/{args.configs} | {n} | {100*share[0]:.1f} | {100*share[1]:.1f} | {100*share[2]:.1f} | {100*cs['gradient']['learnable_frac_max']:.1f} / {100*cs['gradient']['learnable_frac_mean']:.1f} | "
             f"{100*cs['gradient']['learnable_frac_max_ss']:.1f} / {100*cs['gradient']['learnable_frac_mean_ss']:.1f} | {cs['gradient']['dvf_max']['med']:.3f} / {cs['gradient']['dvf_max_ss']['med']:.3f} | {cs['gradient']['dvf_max']['p90']:.3f} / {cs['gradient']['dvf_max_ss']['p90']:.3f} |")

# noise-floor-referenced learnability: the leaf |dvf| against the sphere-ray control's p95 (px raster and ss raster)
floor = {}
if len(cat(ctl_rows["sphere_ray"]["dvf_max"])):
    floor["px_p95"] = float(np.percentile(cat(ctl_rows["sphere_ray"]["dvf_max"]), 95)); floor["ss_p95"] = float(np.percentile(cat(ctl_rows["sphere_ray"]["dvf_max_ss"]), 95))
    L.append(f"\nNoise floor from the sphere-ray control (its max|dvf| p95): pixel raster {floor['px_p95']:.3f}, x{SS} raster {floor['ss_p95']:.3f}. Leaf PARTIAL viewpoints above that floor:\n")
    L.append("| K | above px floor % | above ss floor % |"); L.append("|---|---|---|")
    for k in K_LEVELS:
        a_px = float((cat(grad_rows[k]["dvf_max"]) > floor["px_p95"]).mean()); a_ss = float((cat(grad_rows[k]["dvf_max_ss"]) > floor["ss_p95"]).mean())
        summary["per_k"][str(k)]["gradient"]["above_control_p95_px"] = a_px; summary["per_k"][str(k)]["gradient"]["above_control_p95_ss"] = a_ss
        L.append(f"| {k} | {100*a_px:.1f} | {100*a_ss:.1f} |")
summary["noise_floor"] = floor
TH_BINS = [(0, 15), (15, 30), (30, 53)]
L.append(f"\nmax|dvf| by the target's off-axis angle theta (median over unclipped PARTIAL viewpoints; px raster / x{SS} raster). The control's residual is perspective: "
         f"the pilot's sphere is re-planted with a lateral offset along CAMERA x/y, so its coverage is not exactly similar off-axis.\n")
L.append("| theta deg | " + " | ".join(f"K{k}" for k in K_LEVELS) + " | sphere_ray | sphere_world |"); L.append("|" + "---|" * (len(K_LEVELS) + 3))
summary["by_theta"] = {}
for lo_, hi_ in TH_BINS:
    cells = []
    for k in K_LEVELS:
        th = cat(grad_rows[k]["theta"]); ths = cat(grad_rows[k]["theta_ss"]); dm = cat(grad_rows[k]["dvf_max"]); dms = cat(grad_rows[k]["dvf_max_ss"])
        m = (th >= lo_) & (th < hi_); ms = (ths >= lo_) & (ths < hi_)
        cells.append(f"{np.median(dm[m]):.3f} / {np.median(dms[ms]):.3f} (n {int(m.sum())})" if m.any() and ms.any() else "-")
        summary["by_theta"][f"K{k}_{lo_}_{hi_}"] = {"n": int(m.sum()), "med_px": float(np.median(dm[m])) if m.any() else None, "med_ss": float(np.median(dms[ms])) if ms.any() else None}
    for name in ctl_rows:
        th = cat(ctl_rows[name]["theta"]); ths = cat(ctl_rows[name]["theta_ss"]); dm = cat(ctl_rows[name]["dvf_max"]); dms = cat(ctl_rows[name]["dvf_max_ss"])
        m = (th >= lo_) & (th < hi_); ms = (ths >= lo_) & (ths < hi_)
        cells.append(f"{np.median(dm[m]):.3f} / {np.median(dms[ms]):.3f} (n {int(m.sum())})" if m.any() and ms.any() else "-")
        summary["by_theta"][f"{name}_{lo_}_{hi_}"] = {"n": int(m.sum()), "med_px": float(np.median(dm[m])) if m.any() else None, "med_ss": float(np.median(dms[ms])) if ms.any() else None}
    L.append(f"| [{lo_}, {hi_}) | " + " | ".join(cells) + " |")

g = {}
for k in K_LEVELS:
    pk = summary["per_k"][str(k)]
    g[f"K{k}_path_exists_ge_0p80"] = {"value": pk["partial"]["config_has_clear_frac"], "pass": bool(pk["partial"]["config_has_clear_frac"] >= 0.80)}
    g[f"K{k}_learnable_ge_0p50"] = {"value": pk["gradient"]["learnable_frac_max"], "pass": bool(pk["gradient"]["learnable_frac_max"] >= 0.50)}
if 6 in K_LEVELS:
    g["K6_home_partial_in_20_60pct"] = {"value": home_share[6]["PARTIAL"], "pass": bool(0.20 <= home_share[6]["PARTIAL"] <= 0.60)}
if "sphere_ray" in summary["controls"]:
    v = summary["controls"]["sphere_ray"]["gradient"]["learnable_frac_max"]
    g["control_sphere_ray_learnable_approx_0"] = {"value": v, "pass": bool(np.isfinite(v) and v <= 0.05), "bar": "<= 0.05 (STEP30 s3 reproduced) -- pixel raster, as pre-registered"}
    v2 = summary["controls"]["sphere_ray"]["gradient"]["learnable_frac_max_ss"]
    g["control_sphere_ray_learnable_approx_0_ss"] = {"value": v2, "pass": bool(np.isfinite(v2) and v2 <= 0.05), "bar": f"<= 0.05 on the x{SS} raster (diagnostic, not pre-registered)"}
summary["gates"] = g
L.append("\n## Pre-registered gates\n")
L.append("| gate | value | verdict |"); L.append("|---|---|---|")
for name, gg in g.items():
    L.append(f"| {name} | {gg['value']:.4f} | {'PASS' if gg['pass'] else 'FAIL'} |")
L.append(f"\nLiteral-function check: float64 batched == `occluders.leaf_visible_fraction` on {check['float64_exact']}/{check['n_checked']} (config, pose, K) triples "
         f"({check['float64_mismatch']} mismatches); float32 production path disagrees on {check['float32_disagree']}/{check['n_checked']} pixel counts, worst |dvf| {check['float32_worst_abs_dvf']:.4f}; "
         f"sphere path (controls) exact on {check['sphere_path_exact']}/{check['sphere_path_checked']}.")
wall = time.perf_counter() - T0
summary["wall_clock_s"] = wall
L.append(f"\nWall-clock {wall:.0f} s on {DEV} ({torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'cpu'}).")

args.out.mkdir(parents=True, exist_ok=True)
(args.out / "summary.json").write_text(json.dumps(summary, indent=2))
(args.out / "tables.md").write_text("\n".join(L) + "\n")
keys = sorted({k for r in per_cfg for k in r})
with (args.out / "per_config.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(per_cfg)
np.savez_compressed(args.out / "viewpoints.npz", **{f"K{k}_{name}": cat(pool_rows[k][name]) for k in LEV for name in ("vf", "reg", "cfg", "range")},
                    **{f"K{k}_q": np.concatenate(pool_rows[k]["q"]) if pool_rows[k]["q"] else np.zeros((0, 6)) for k in K_LEVELS},
                    **{f"K{k}_grad_max": cat(grad_rows[k]["dvf_max"]) for k in K_LEVELS}, **{f"K{k}_grad_max_ss": cat(grad_rows[k]["dvf_max_ss"]) for k in K_LEVELS},
                    **{f"ctl_{n}_grad_max": cat(ctl_rows[n]["dvf_max"]) for n in ctl_rows}, **{f"ctl_{n}_grad_max_ss": cat(ctl_rows[n]["dvf_max_ss"]) for n in ctl_rows})
print("\n" + "\n".join(L))
print(f"\n  wrote {args.out}/summary.json, tables.md, per_config.csv, viewpoints.npz")
