"""AP-1 shared pieces: the left-arm FK chain with a FULL 6xN Jacobian of the OPTICAL frame, and the
per-env analytic `visible_fraction` evaluator. Imported by `ap1_osc.py`.

Nothing here touches Isaac; `ap1_orbit.py` (STEP46) carries its own copy of the position-only chain
and of `vf_perenv` because it had already produced results when this module was split out -- the two
are asserted equal at run time by the same check both run (`vf_perenv` vs
`occluders.leaf_visible_fraction`, and the Jacobian vs a central difference).
"""
from __future__ import annotations

import numpy as np
import torch

from isaac_so_arm101.perception import fk as _pfk, geometry as _pgeo, labels as _plabels, synthetic

R_T = _plabels.TARGET_RADIUS_M
TOL = synthetic.DEPTH_OCCLUSION_TOL_M
PAD = 512
K_NP = _plabels.default_intrinsics()
W_IMG, H_IMG = _plabels.IMAGE_WIDTH, _plabels.IMAGE_HEIGHT
CAM1 = (float(K_NP[0, 0]), float(K_NP[1, 1]), float(K_NP[0, 2]), float(K_NP[1, 2]), W_IMG, H_IMG, PAD)
_CUBE = {}


def left_base_xyz():
    import xml.etree.ElementTree as ET
    for j in ET.parse(_pfk._URDF_PATH).getroot().findall("joint"):
        if j.get("name") == "left_base_joint":
            return np.array([float(x) for x in j.find("origin").get("xyz").split()])
    raise RuntimeError("left_base_joint not in the URDF")


class LeftChain:
    """T_root_optical and the geometric Jacobian of the OPTICAL frame w.r.t. left_joint1..6."""

    def __init__(self, device):
        self.dev = device
        self.fixed, self.axes = [], []
        for j in _pfk.LEFT_ARM_JOINTS:
            T = np.eye(4); T[:3, :3] = _pgeo.rpy_to_matrix(j.rpy); T[:3, 3] = j.xyz
            self.fixed.append(torch.tensor(T, dtype=torch.float64, device=device))
            self.axes.append(torch.tensor(j.axis / np.linalg.norm(j.axis), dtype=torch.float64, device=device))
        self.T_base = torch.eye(4, dtype=torch.float64, device=device)
        self.T_base[:3, 3] = torch.tensor(left_base_xyz(), dtype=torch.float64, device=device)
        self.T_opt = torch.tensor(_pgeo.T_link6_optical(), dtype=torch.float64, device=device)
        self.urdf_lo = np.array([j.lower for j in _pfk.LEFT_ARM_JOINTS])
        self.urdf_hi = np.array([j.upper for j in _pfk.LEFT_ARM_JOINTS])

    def _rot(self, axis, th):
        B = th.shape[0]
        Kx = torch.zeros(3, 3, dtype=torch.float64, device=self.dev)
        Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
        Rm = (torch.eye(3, dtype=torch.float64, device=self.dev)
              + torch.sin(th)[:, None, None] * Kx + (1.0 - torch.cos(th))[:, None, None] * (Kx @ Kx))
        T = torch.eye(4, dtype=torch.float64, device=self.dev).expand(B, 4, 4).clone(); T[:, :3, :3] = Rm
        return T

    def forward(self, q):
        """q (B,6) -> T (B,4,4), Jv (B,3,6), Jw (B,3,6) -- all in the left-base-parent (root) frame."""
        B = q.shape[0]
        T = self.T_base.expand(B, 4, 4).clone()
        origins, axes_w = [], []
        for i, (Tf, ax) in enumerate(zip(self.fixed, self.axes)):
            Tj = T @ Tf
            origins.append(Tj[:, :3, 3]); axes_w.append(torch.einsum("bij,j->bi", Tj[:, :3, :3], ax))
            T = Tj @ self._rot(ax, q[:, i])
        T = T @ self.T_opt
        pe = T[:, :3, 3]
        Jv = torch.stack([torch.cross(axes_w[i], pe - origins[i], dim=-1) for i in range(6)], dim=-1)
        Jw = torch.stack(axes_w, dim=-1)
        return T, Jv, Jw

    def check(self, n=200, h=1e-6, tol=1e-6, verbose=True):
        """Cross-check (a): FK vs `perception.fk`; Jv AND Jw vs a central difference."""
        rng = np.random.default_rng(0)
        q = self.urdf_lo + rng.random((n, 6)) * (self.urdf_hi - self.urdf_lo)
        qt = torch.tensor(q, dtype=torch.float64, device=self.dev)
        T, Jv, Jw = self.forward(qt)
        Tn = T.cpu().numpy(); dfk = 0.0
        for i in range(min(n, 20)):
            Tr = np.eye(4); Tr[:3, 3] = left_base_xyz()
            Tr = Tr @ _pfk.left_base_to_link6(q[i]) @ _pgeo.T_link6_optical()
            dfk = max(dfk, float(np.abs(Tn[i] - Tr).max()))
        Jvn = torch.zeros_like(Jv); Jwn = torch.zeros_like(Jw)
        for k in range(6):
            qp = qt.clone(); qp[:, k] += h; qm = qt.clone(); qm[:, k] -= h
            Tp, _, _ = self.forward(qp); Tm, _, _ = self.forward(qm)
            Jvn[:, :, k] = (Tp[:, :3, 3] - Tm[:, :3, 3]) / (2 * h)
            dR = (Tp[:, :3, :3] - Tm[:, :3, :3]) / (2 * h) @ T[:, :3, :3].transpose(1, 2)
            Jwn[:, 0, k] = dR[:, 2, 1]; Jwn[:, 1, k] = dR[:, 0, 2]; Jwn[:, 2, k] = dR[:, 1, 0]
        dv = float((Jv - Jvn).abs().max()); dw = float((Jw - Jwn).abs().max())
        if verbose:
            print(f"[xcheck a] FK vs perception.fk max|dT| {dfk:.3e}; Jv vs central difference max|dJ| {dv:.3e}; "
                  f"Jw vs central difference max|dJ| {dw:.3e}; bar {tol}  {'PASS' if max(dv, dw) < tol else 'FAIL'}")
        return {"max_dT_vs_fk": dfk, "max_dJv_vs_fd": dv, "max_dJw_vs_fd": dw, "n_states": n, "h": h, "bar": tol,
                "pass": bool(max(dv, dw) < tol)}


MAXWIN = {"S": 0, "zmin": float("inf")}
#: Elements per (B,S,S) tensor per chunk. The raster keeps ~12 float32 temporaries live plus a few
#: per disc, so the peak is tens of times the budget in bytes; Isaac already holds 6.8 of the 7.5 GB
#: of VRAM, so this is sized for the ~700 MB actually free, not for the card.
ELEM_BUDGET = int(__import__("os").environ.get("AP1_ELEM_BUDGET", 700_000))
#: STEP49: one x4 cell (j6locked_A0.30_seed12346) OOM'd at 700k with the process at 6.51 GiB; the
#: per-chunk result is identical to the unchunked one (the rule is per-pose), so a smaller budget
#: only costs time. Override with AP1_ELEM_BUDGET for a retry.


def _window_bounds(c_cam, cam):
    """Integer raster window per pose, (iu0, iu1, iv0, iv1) inclusive, and its side.

    The window is the projected bounding box of the target's bounding cube (a convex polytope in
    front of the camera projects to the convex hull of its projected vertices, which contains the
    sphere's silhouette), padded by one pixel, then CLIPPED to the label's grid `[-pad, W+pad) x
    [-pad, H+pad)` -- the grid `synthetic._footprint_px` counts on. Nothing outside that grid is ever
    counted by either evaluator (`in_fp` / `in_img` lie inside it), so clipping changes no count; it
    bounds the side by `2*pad + max(W, H)`, so the cap below never truncates a window again.
    STEP84 (2026-09-14): before the clip, the window started at the projected corner minimum and was
    truncated to the cap from there; a target a few cm from the lens and off-axis projects a corner
    thousands of px out, the truncated window missed the label's grid, and the counts (never the
    silhouette rule) fell below the reference -- `ap_rl_env._validate_vf_evaluator` caught it on scene
    seed 30014 (`vf evaluator mismatch 0.0 26706`). Poses whose window was not truncated are bit-identical.
    """
    fx, fy, cx, cy, Wc, Hc, pad = cam
    dev = c_cam.device
    cube = _CUBE.get(dev)
    if cube is None:
        cube = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                            dtype=torch.float64, device=dev)
        _CUBE[dev] = cube
    z = c_cam[:, 2]
    corners = c_cam[:, None, :] + R_T * cube[None, :, :]
    cz = corners[..., 2].clamp(min=1e-6)
    cu = corners[..., 0] / cz * fx + cx; cv = corners[..., 1] / cz * fy + cy
    ok_ = z > R_T
    zero = torch.zeros_like(z)
    iu0 = torch.where(ok_, torch.floor(cu.min(1).values) - 1, zero).clamp(min=-pad).long()
    iu1 = torch.where(ok_, torch.ceil(cu.max(1).values) + 1, zero).clamp(max=Wc + pad - 1).long()
    iv0 = torch.where(ok_, torch.floor(cv.min(1).values) - 1, zero).clamp(min=-pad).long()
    iv1 = torch.where(ok_, torch.ceil(cv.max(1).values) + 1, zero).clamp(max=Hc + pad - 1).long()
    side = torch.maximum(iu1 - iu0, iv1 - iv0).clamp(min=0) + 1
    return iu0, iu1, iv0, iv1, side


def vf_perenv(c_cam, dc, dn, dr, cam, dtype=torch.float32):
    """Batch wrapper: the raster window is per-pose, so a near target can blow the budget on its
    own. Poses are sorted by window side and processed in chunks sized to `ELEM_BUDGET`; the
    per-chunk result is identical to the unchunked one (the rule is per-pose)."""
    fx, fy, cx, cy, Wc, Hc, pad = cam
    _, _, _, _, side = _window_bounds(c_cam, cam)          # clipped: side <= 2*pad + max(W, H), so a tile grid over it is complete
    order = torch.argsort(side)
    B = c_cam.shape[0]
    vf = torch.zeros(B, dtype=torch.float64, device=c_cam.device)
    nv = torch.zeros_like(vf); nf = torch.zeros_like(vf)
    a = 0
    while a < B:
        S_hi = float(side[order[min(a + B, B) - 1]].item())
        nchunk = max(1, min(B - a, int(ELEM_BUDGET // max(S_hi * S_hi, 1.0))))
        S_hi = float(side[order[a + nchunk - 1]].item())
        nchunk = max(1, min(nchunk, int(ELEM_BUDGET // max(S_hi * S_hi, 1.0))))
        idx = order[a:a + nchunk]
        S_this = int(side[idx].max().item())
        if nchunk == 1 and S_this * S_this > ELEM_BUDGET:
            # STEP49: ONE pose can exceed the budget on its own -- a target outside the image but in
            # front of the camera projects its corners to the window cap (2*pad + max(W,H) = 4992 px at
            # x4, 25 M elements, ~1.4 GB of temporaries; it OOM'd both J6-locked A = 0.30 retries at
            # step ~600). The window is rastered in TILES and the integer pixel counts summed, which is
            # exactly the unchunked result (every pixel counted once, integer sums).
            tl = max(1, int(ELEM_BUDGET ** 0.5))
            n1 = torch.zeros(1, dtype=torch.float64, device=c_cam.device); n2 = torch.zeros_like(n1)
            for u0 in range(0, S_this, tl):
                for v0 in range(0, S_this, tl):
                    _, t1, t2 = _vf_core(c_cam[idx], dc[idx], dn[idx], dr[idx], cam, dtype,
                                         tile=(u0, min(u0 + tl, S_this), v0, min(v0 + tl, S_this)))
                    n1 += t1; n2 += t2
            v = torch.where(n2 > 0, (n1 / n2.clamp(min=1)).clamp(max=1.0), torch.zeros_like(n1))
        else:
            v, n1, n2 = _vf_core(c_cam[idx], dc[idx], dn[idx], dr[idx], cam, dtype)
        vf[idx] = v; nv[idx] = n1; nf[idx] = n2
        a += nchunk
    return vf, nv, nf


def _vf_core(c_cam, dc, dn, dr, cam, dtype=torch.float32, tile=None):
    """visible_fraction of the target behind PER-ENV discs, by the LABEL's own rule.

    c_cam (B,3) target centre in camera frame; dc/dn (B,K,3), dr (B,K) discs in camera frame. Same
    pixel-centre rays, same sphere hit test, same `_footprint_px` box and pad, same tolerance as
    `synthetic.visible_fraction_from_depth`; `cam` may be supersampled.
    """
    dev = c_cam.device
    fx, fy, cx, cy, Wc, Hc, pad = cam
    z = c_cam[:, 2]
    iu0, iu1, iv0, iv1, side = _window_bounds(c_cam, cam)   # clipped to the label's grid (STEP84)
    zr = (z - R_T).clamp(min=1e-6)
    ru = fx * R_T / zr; rv = fy * R_T / zr
    u0 = c_cam[:, 0] / z.clamp(min=1e-9) * fx + cx; v0 = c_cam[:, 1] / z.clamp(min=1e-9) * fy + cy
    fu_lo = torch.floor(torch.clamp(u0 - ru - 2, max=0.0)).clamp(min=-pad); fu_hi = torch.ceil(torch.clamp(u0 + ru + 2, min=float(Wc))).clamp(max=Wc + pad)
    fv_lo = torch.floor(torch.clamp(v0 - rv - 2, max=0.0)).clamp(min=-pad); fv_hi = torch.ceil(torch.clamp(v0 + rv + 2, min=float(Hc))).clamp(max=Hc + pad)
    S = int(side.max().item())
    assert S <= 2 * pad + max(Wc, Hc), S                    # the clip guarantees it; the old cap truncated here
    # The window is bounded by the chunker's element budget, not by a fixed cap: in the full 0.9
    # command envelope the OSC can bring the camera to 8 cm of a 25 mm target, where the 4x window
    # is ~800 px. That is a real configuration, so it is RECORDED (module counter) rather than
    # asserted away -- an abort here cost 12 runs of the control arm before this was understood.
    MAXWIN["S"] = max(MAXWIN["S"], S)
    MAXWIN["zmin"] = min(MAXWIN["zmin"], float(z.min()))
    ar = torch.arange(S, device=dev)
    aru, arv = (ar, ar) if tile is None else (ar[tile[0]:tile[1]], ar[tile[2]:tile[3]])   # STEP49 tiling
    iu = iu0[:, None, None] + aru[None, None, :]
    iv = iv0[:, None, None] + arv[None, :, None]
    uu = iu.to(dtype) + 0.5; vv = iv.to(dtype) + 0.5
    dx = (uu - cx) / fx; dy = (vv - cy) / fy
    dd = dx * dx + dy * dy + 1.0
    c_ = c_cam.to(dtype)
    dcp = dx * c_[:, 0, None, None] + dy * c_[:, 1, None, None] + c_[:, 2, None, None]
    cc = (c_ * c_).sum(1) - R_T * R_T
    disc = dcp * dcp - dd * cc[:, None, None]
    hit = disc > 0.0
    t_t = (dcp - torch.sqrt(torch.where(hit, disc, torch.zeros_like(disc)))) / dd
    hit = hit & (t_t > 0.0)
    in_img = (iu >= 0) & (iu < Wc) & (iv >= 0) & (iv < Hc)
    in_fp = (iu >= fu_lo[:, None, None].long()) & (iu < fu_hi[:, None, None].long()) & (iv >= fv_lo[:, None, None].long()) & (iv < fv_hi[:, None, None].long())
    n_fp = (hit & in_fp).sum((1, 2)).double()
    inf = torch.full_like(t_t, float("inf"))
    other = inf.clone()
    dcd = dc.to(dtype); dnd = dn.to(dtype)
    for k in range(dc.shape[1]):
        cd = dcd[:, k, :]; nd = dnd[:, k, :]; r_d = dr[:, k].to(dtype)
        denom = dx * nd[:, 0, None, None] + dy * nd[:, 1, None, None] + nd[:, 2, None, None]
        num = (cd * nd).sum(1)
        safe = denom.abs() > 1e-12
        td = torch.where(safe, num[:, None, None] / torch.where(safe, denom, torch.ones_like(denom)), inf)
        hd = torch.isfinite(td) & (td > 0.0)
        px = dx * td - cd[:, 0, None, None]; py = dy * td - cd[:, 1, None, None]; pz = td - cd[:, 2, None, None]
        hd = hd & ((px * px + py * py + pz * pz) <= (r_d * r_d)[:, None, None])
        other = torch.minimum(other, torch.where(hd, td, inf))
    nearer = torch.isfinite(other) & ((t_t - other) > TOL)
    n_vis = (hit & in_img & ~nearer).sum((1, 2)).double()
    vf = torch.where(n_fp > 0, (n_vis / n_fp.clamp(min=1)).clamp(max=1.0), torch.zeros_like(n_vis))
    return vf, n_vis, n_fp


# ------------------------------------------------------------------ the (o) executor's joint-bound projection
def wall_project(Jv, Jw, rt, up, q, lo, hi, v_tan, rho, lam, wall_margin, ncols):
    """The G-row rule, verbatim from `OSC.step` (STEP50 task 3): row j of the damped pseudo-inverse of the
    task the controller solves maps a commanded task velocity to joint j's rate; a joint within `wall_margin`
    of its bound AND driven further in by `v_tan` is a WALL, and its row is projected out of `v_tan`.
    Returns (v_exec (B,3), into (B,ncols) bool, G (B,ncols,3)). Shared with the offline map tools so the
    map is scored on the executor's own rule; the OSC path is asserted bit-identical by the A/A cell."""
    dev = v_tan.device
    Jv0, Jw0 = Jv[:, :, :ncols], Jw[:, :, :ncols]
    P0 = torch.stack([rt, up], dim=1)
    M0 = torch.cat([Jv0, rho * torch.einsum("bij,bjk->bik", P0, Jw0)], dim=1)
    I0 = torch.eye(ncols, dtype=torch.float64, device=dev)
    G = torch.linalg.solve(M0.transpose(1, 2) @ M0 + (lam ** 2) * I0, M0.transpose(1, 2))[:, :, :3]
    qd_v = torch.einsum("bjk,bk->bj", G, v_tan)                       # each joint's rate from v_tan alone
    m_hi = hi[:, :ncols] - q[:, :ncols]
    m_lo = q[:, :ncols] - lo[:, :ncols]
    into = ((m_hi < wall_margin) & (qd_v > 0)) | ((m_lo < wall_margin) & (qd_v < 0))
    if bool(into.any()):
        Gm = G * into.double()[:, :, None]                            # only the walls keep their rows
        Gram = torch.einsum("bjk,blk->bjl", Gm, Gm)
        Gram = Gram + 1e-9 * torch.eye(ncols, dtype=torch.float64, device=dev)
        w = torch.linalg.solve(Gram, torch.einsum("bjk,bk->bj", Gm, v_tan))
        v_tan = v_tan - torch.einsum("bjk,bj->bk", Gm, w)             # null space of the wall rows
    return v_tan, into, G


RANDOM_DRIVER_TAG = 5151   #: SeedSequence tag of the random-direction driver (A5); adapter leaf tags are 4243/4244


def random_heading_table(seed, N, T, tag=RANDOM_DRIVER_TAG):
    """(T, N) float64 headings phi ~ U[0, 2 pi), one INDEPENDENT stream per env keyed by (seed, tag, env),
    exactly the adapter's per-env SeedSequence precedent (v5s_student_adapter.py:94, 99). Column i is a
    prefix-stable stream: more rows or more envs never change existing entries, so the row stays paired
    with the scene by (scene_seed, env_id) and is bit-reproducible."""
    out = np.empty((int(T), int(N)), dtype=np.float64)
    for i in range(int(N)):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(tag), int(i)]))
        out[:, i] = rng.uniform(0.0, 2.0 * np.pi, int(T))
    return out


def tangent_basis(fh):
    """The OSC's local tangent basis at a unit ray `fh` (B,3): rt = fh x z (horizontal), up = rt x fh."""
    B = fh.shape[0]; dev = fh.device
    zw = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
    rt = torch.cross(fh, zw.expand(B, 3), dim=-1)
    deg = rt.norm(dim=-1) < 1e-6
    rt = torch.where(deg[:, None], torch.cross(fh, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=dev).expand(B, 3), dim=-1), rt)
    rt = rt / rt.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    up = torch.cross(rt, fh, dim=-1); up = up / up.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return rt, up


# ------------------------------------------------------------------ D1d: the red-blob mask, batched
def red_mask_t(rgb_u8, depth):
    """`baseline_estimate.detect_red_blob(strict=False).mask`, batched in torch.

    The permissive rule is elementwise, so this is the SAME rule, not an approximation:
    `m = (r > max(g,b) + PERM_MARGIN) & (r > PERM_R_MIN)`, intersected with a finite positive
    depth, and emptied per frame where fewer than `PERM_MIN_PX` pixels survive -- which is the
    `return None` branch, and which makes the disk intersection empty so the head's existing
    `ok = False` fallback (z_learned) fires. Asserted against the numpy function by
    `check_red_mask` on live frames.
    """
    from isaac_so_arm101.perception import baseline_estimate as be
    r = rgb_u8[..., 0].to(torch.int16); g = rgb_u8[..., 1].to(torch.int16); b = rgb_u8[..., 2].to(torch.int16)
    m = (r > torch.maximum(g, b) + be.PERM_MARGIN) & (r > be.PERM_R_MIN)
    m = m & torch.isfinite(depth) & (depth > 0)
    keep = m.flatten(1).sum(1) >= be.PERM_MIN_PX
    return m & keep[:, None, None]


def check_red_mask(rgb_u8, depth, verbose=True):
    """Every pixel of every frame, against the numpy detector."""
    import numpy as _np
    from isaac_so_arm101.perception import baseline_estimate as be
    mt = red_mask_t(rgb_u8, depth).cpu().numpy()
    rn = rgb_u8.cpu().numpy(); dn = depth.float().cpu().numpy()
    bad = 0
    for i in range(rn.shape[0]):
        det = be.detect_red_blob(rn[i], dn[i], strict=False)
        ref = det.mask if det is not None else _np.zeros(dn[i].shape, dtype=bool)
        bad += int((ref != mt[i]).sum())
    if verbose:
        print(f"[D1d] batched red mask vs baseline_estimate.detect_red_blob on {rn.shape[0]} live frames: "
              f"{bad} differing pixels  {'PASS' if bad == 0 else 'FAIL'}")
    return {"n_frames": int(rn.shape[0]), "differing_px": bad, "pass": bad == 0}
