#!/usr/bin/env python3
"""P4 SMOKE, PART 2 -- head (b) under deviation D1, then the seed-averaged Phase B.

    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_smoke_p2.py --phase control
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_smoke_p2.py --phase a
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_smoke_p2.py --phase b --head a --seed N
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_smoke_p2.py --phase report    --runs DIR...
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_smoke_p2.py --phase spotcheck --runs DIR...

Successor to `p4_smoke.py` (STEP17), which is left untouched as the record of Phase A.

DEVIATION D1 (task text, echoed verbatim):
  D1a -- section 4.3's depth route is changed from a single bilinear tap to the adopted
  core_percentile reduction, reconciling section 4.3 with the P2/P3 depth-reduction
  contract; motivated by STEP17 section 2 (route floor 4.097 mm with PERFECT GT keypoints
  vs 1.087 mm core_percentile on the same 64 frames).
  D1b -- the keypoint logit map is mapped through the ACTUAL scale (H/h, W/w),
  never a hardcoded x4 (STEP17 section 3A; the /16-vs-/14 lesson from STEP7).
  The head's architecture -- spatial softmax, keypoint expectation, range offset --
  is UNCHANGED.
  NOT changed: section 4.4's term weights. Pre-registered: at the plateau L_heat is
  ~97.5% of head (b)'s loss, so a weak head-(b) Phase B may reflect term scaling,
  not the design -- report, do not fix here.

DEVIATION D1c (resume task, 2026-09-02, echoed verbatim):
  D1c -- section 4.3's range offset is applied ALONG THE RAY (section 4.3 prose, line 368;
  recover_point_cam), not added to z (section 4.3 formula). The formula contradicts the
  prose and cannot pass line 368's own <1 mm synthetic-sphere test above ~16deg
  bearing; STEP20 section 2 measures the discrepancy at r(1/cos(theta)-1) = 3.0 mm
  median on the Phase A frames. STEP17 section 2's "3.8x reduction" attribution is
  retracted per STEP20 -- the reduction is worth 2.1x on top of the offset fix
  (1.9x alone), the offset 3.6x.
  D1a, D1b unchanged. Section 4.4 weights still NOT changed; L_heat-dominance caveat
  (96% at step 1999, STEP20 section 3) still pre-registered.

STANDING-RULE ADDITION (resume task): any control must differ from the treatment on
exactly ONE axis -- a multi-axis control is not a control.

PRE-REGISTERED BEFORE PHASE B (STEP19 section 6):
  * head (b)'s training loss is noisy on the 485 weighted PARTIAL frames BY DESIGN: the
    1 px disk has no mask, so a near occluder over the centroid returns the occluder's
    depth and nothing learnable on the depth route can correct it. Eval is CLEAR-only;
    the PARTIAL spot-check frames are where it shows.
  * the stored depth is float16: half-spacing 0.12 / 0.24 / 0.49 mm below 0.5 m /
    0.5-1 m / 1-2 m. Inside the 0.524 mm GT floor; read long-range p95s with it in mind.
  * the line-368 unit test lives in perception/tests/test_geometric_route.py and gates
    the bearing sweep at Z = 0.5 m only (a 1 px disk's sphere-shape floor is 1.38 mm at
    1.0 m -- P2's KAPPA, reported there, not gated).

HOW D1a IS IMPLEMENTED (the head has no mask at inference, so the contract's
`reduce_depth(depth, mask, uv)` cannot be called as-is):
  * neighbourhood = the disk of radius `MIN_CORE_RADIUS_PX` (1.0 px, the contract's pixel
    floor) around the predicted sub-pixel (u, v), over VALID depth pixels; 10th percentile,
    `np.percentile`-linear. This is exactly `reduce_depth(..., mask=valid,
    core_radius_frac=0.0, min_core_radius_px=1.0)` and `check_core_percentile()` asserts
    the torch version equals that call to 1e-12 on real frames.
  * the lookup is piecewise-constant in (u, v), so it carries no gradient to the keypoint;
    (u, v) still trains through L_kp, L_heat and the x/y terms of L_pos. Under the STEP17
    bilinear tap, L_pos also reached the keypoint through z -- a difference in the gradient
    path, recorded, not a difference in the architecture.
  * an empty disk (no valid pixel within 1 px) routes to z_learned, section 4.3's own
    fallback route, rather than `reduce_depth`'s nearest-valid-pixel search. Counted and
    reported; it never fires on the pilot's CLEAR frames.

THE RANGE OFFSET: `--offset ray` is the default under D1c; the ONE canonical implementation
is `geometry.centre_from_surface_depth`, and `check_centre_route()` asserts the head's torch
step equals it (float64, atol 1e-12). `--offset z` (section 4.3's formula, STEP17/STEP20) stays
available for the control phase only.
"""
from __future__ import annotations

import argparse, copy, json, math, os, socket, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "src")
from isaac_so_arm101.perception import baseline_estimate, depth_reduce, geometry, labels  # noqa: E402

R_OFFSET = labels.TARGET_RADIUS_M              # 0.025 m, near surface -> centre
DELTA = 0.02                                   # section 4.4 Huber delta, metres
CORE_R_PX = depth_reduce.MIN_CORE_RADIUS_PX    # 1.0 px -- the contract's floor
CORE_PCT = 10.0                                # the contract's default percentile
DEV = "cuda" if torch.cuda.is_available() else "cpu"

D1_TEXT = __doc__[__doc__.index("DEVIATION D1"):__doc__.index("HOW D1a")]   # D1a/b AND D1c


# ---------------------------------------------------------------- data
class Data:
    """The pilot npz, MATERIALISED ONCE (STEP17 section 6.1: a lazy npz costs 470x per fetch)."""

    def __init__(self, path: str):
        _z = np.load(path)
        self.z = {k: _z[k] for k in _z.files}
        z = self.z
        self.K = z["K"].astype(np.float64)
        self.H, self.W = z["rgb"].shape[1], z["rgb"].shape[2]
        self.SPLIT = z["split"].astype(str)
        self.REG = z["regime"].astype(int)
        self.PW = z["position_weight"].astype(np.float32)
        self.UV = z["uv_star"].astype(np.float32)
        self.PC = z["point_cam_star"].astype(np.float32)
        tr = self.where("train", weighted=True)
        self.MU = self.PC[tr].mean(0)
        self.SD = self.PC[tr].std(0)

    def where(self, split=None, regime=None, weighted=False):
        m = np.ones(len(self.SPLIT), bool)
        if split is not None: m &= (self.SPLIT == split)
        if regime is not None: m &= (self.REG == regime)
        if weighted: m &= (self.PW > 0)
        return np.nonzero(m)[0]

    def batch(self, idx):
        """STAGE0 section 4.1 input [R,G,B,d_norm,mask] plus the RAW depth for the route."""
        rgb = torch.from_numpy(self.z["rgb"][idx].astype(np.float32) / 255.0)
        d = torch.from_numpy(self.z["depth"][idx].astype(np.float32))
        valid = torch.isfinite(d) & (d > 0.01) & (d < 20.0)
        d = torch.where(valid, d, torch.zeros_like(d))
        dn = ((d.clamp(0.10, 2.00) - 0.10) / 1.90) * valid
        x = torch.cat([rgb.permute(0, 3, 1, 2), dn[:, None], valid.float()[:, None]], 1)
        return x, d


D: Data | None = None


# ---------------------------------------------------------------- the D1a route
def core_percentile_t(depth, valid, u, v, r_px=CORE_R_PX, pct=CORE_PCT):
    """Batched torch `core_percentile` over the disk of radius `r_px` around sub-pixel (u, v).

    Pixel CENTRES (index + 0.5), distance <= r, over `valid` pixels; `np.percentile`-linear.
    Returns (z, ok, n): `ok` False where the disk holds no valid pixel. dtype follows `depth`.
    """
    B, H, W = depth.shape
    R = int(math.ceil(r_px)) + 1
    ui, vi = torch.floor(u).long(), torch.floor(v).long()
    offs = torch.arange(-R, R + 1, device=depth.device)
    yy = (vi[:, None, None] + offs[None, :, None]).expand(B, 2 * R + 1, 2 * R + 1)
    xx = (ui[:, None, None] + offs[None, None, :]).expand(B, 2 * R + 1, 2 * R + 1)
    inb = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    yc, xc = yy.clamp(0, H - 1), xx.clamp(0, W - 1)
    bi = torch.arange(B, device=depth.device)[:, None, None]
    d = depth[bi, yc, xc]
    within = ((xc.to(depth.dtype) + 0.5 - u[:, None, None]) ** 2
              + (yc.to(depth.dtype) + 0.5 - v[:, None, None]) ** 2) <= r_px * r_px
    m = valid[bi, yc, xc] & inb & within
    n = m.sum((1, 2))
    s, _ = torch.where(m, d, torch.full_like(d, float("inf"))).flatten(1).sort(1)
    q = (pct / 100.0) * (n - 1).clamp(min=0).to(depth.dtype)
    lo = q.floor().long(); hi = q.ceil().long()
    zlo = s.gather(1, lo[:, None]).squeeze(1); zhi = s.gather(1, hi[:, None]).squeeze(1)
    z = zlo + (zhi - zlo) * (q - lo.to(depth.dtype))
    ok = n > 0
    return torch.where(ok, z, torch.zeros_like(z)), ok, n


def check_core_percentile(n_draws=200):
    """Torch D1a route == `depth_reduce.reduce_depth(core_percentile)` on real frames."""
    rg = np.random.default_rng(1)
    idx = D.where("train", regime=0)
    n_fallback = 0
    for k in range(n_draws):
        i = int(rg.choice(idx))
        dep = D.z["depth"][i].astype(np.float64)
        valid = np.isfinite(dep) & (dep > 0.01) & (dep < 20.0)
        # GT centroid jittered up to +-3 px, and a few draws thrown anywhere in the frame
        if k % 10 == 9:
            u, v = rg.uniform(0, D.W), rg.uniform(0, D.H)
        else:
            u, v = D.UV[i] + rg.uniform(-3, 3, 2)
        ref = depth_reduce.reduce_depth(dep, valid, (u, v), D.K, method="core_percentile",
                                        core_radius_frac=0.0, min_core_radius_px=CORE_R_PX,
                                        percentile=CORE_PCT)
        z, ok, n = core_percentile_t(torch.tensor(dep)[None], torch.tensor(valid)[None],
                                     torch.tensor([u], dtype=torch.float64),
                                     torch.tensor([v], dtype=torch.float64))
        if ref is None or ref.core_radius_px == 0.0:      # reduce_depth's nearest-pixel fallback
            assert not bool(ok[0]), (i, u, v, ref)
            n_fallback += 1
            continue
        assert bool(ok[0]) and int(n[0]) == ref.n_px_used, (i, u, v, int(n[0]), ref)
        assert abs(float(z[0]) - ref.z_m) <= 1e-12, (i, u, v, float(z[0]), ref.z_m)
    print(f"[check] torch core_percentile route == depth_reduce.reduce_depth "
          f"({n_draws} draws on real frames, float64, atol 1e-12; {n_fallback} empty-disk draws "
          f"agreed on the fallback)")


# ---------------------------------------------------------------- model
class Backbone(nn.Module):
    """STAGE0 section 4.3 encoder: 5 convs, GroupNorm(8)+SiLU after each."""
    def __init__(self):
        super().__init__()
        c = [(5, 32, 2), (32, 64, 2), (64, 128, 2), (128, 128, 2), (128, 128, 1)]
        self.net = nn.Sequential(*[m for i, o, s in c for m in
                                   (nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.SiLU())])
    def forward(self, x): return self.net(x)


class HeadDirect(nn.Module):
    """(a) direct-MSE-XYZ. GAP -> MLP -> normalised XYZ."""
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 3))
    def forward(self, f, depth, valid, K):
        return {"xyz_norm": self.mlp(f.mean((2, 3)))}


class HeadGeom(nn.Module):
    """(b) STAGE0 section 4.3 under D1: spatial-softmax keypoint + two-route z + backprojection."""
    def __init__(self, reduction="core_percentile", offset="z"):
        super().__init__()
        self.reduction, self.offset = reduction, offset
        self.kp = nn.Sequential(nn.Conv2d(128, 1, 1),
                                nn.ConvTranspose2d(1, 1, 2, 2), nn.ConvTranspose2d(1, 1, 2, 2))
        self.sc = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, f, depth, valid, K):
        H, W = depth.shape[-2:]
        logit = self.kp(f)                                    # (B,1,h,w)
        B, _, h, w = logit.shape
        p = F.softmax(logit.flatten(2), -1).view(B, 1, h, w)
        # D1b: ACTUAL scale (H/h, W/w) = (3.9375, 4.0) at 224x126, never a hardcoded x4.
        ys = (torch.arange(h, device=logit.device) + 0.5) * (H / h)
        xs = (torch.arange(w, device=logit.device) + 0.5) * (W / w)
        u = (p.sum(2).squeeze(1) * xs).sum(-1)
        v = (p.sum(3).squeeze(1) * ys).sum(-1)
        z_raw, _conf_logit = self.sc(f.mean((2, 3))).unbind(-1)   # conf unused: L_conf out of scope
        z_learn = F.softplus(z_raw)
        if self.reduction == "bilinear":                      # STEP17's route, kept for the control
            gx = (u / (W - 1) * 2 - 1); gy = (v / (H - 1) * 2 - 1)
            grid = torch.stack([gx, gy], -1)[:, None, None]
            zd = F.grid_sample(depth[:, None], grid, "bilinear", align_corners=True).view(-1)
            vd = F.grid_sample(valid[:, None], grid, "bilinear", align_corners=True).view(-1)
            ok = vd > 0.99
        else:                                                 # D1a
            zd, ok, _n = core_percentile_t(depth, valid > 0.5, u.detach(), v.detach())
        z = torch.where(ok, centre_z_t(u, v, zd, K, self.offset), z_learn)
        return {"u": u, "v": v, "z": z, "logit": logit, "route_depth": ok}


def centre_z_t(u, v, z_surface, K, offset="ray"):
    """Torch twin of `geometry.centre_from_surface_depth`'s z: surface depth at the centroid
    pixel -> the CENTRE's z. ray: z_s + r cos(theta) (D1c). z: z_s + r (section 4.3 formula,
    control only). Asserted equal to the canonical function by `check_centre_route()`."""
    if offset == "z":
        return z_surface + R_OFFSET
    xn = (u - K[0, 2]) / K[0, 0]; yn = (v - K[1, 2]) / K[1, 1]
    return z_surface + R_OFFSET / torch.sqrt(1 + xn * xn + yn * yn)


def check_centre_route():
    """backproject_t(u, v, centre_z_t(...)) == geometry.centre_from_surface_depth, both conventions."""
    rg = np.random.default_rng(2)
    Kt = torch.tensor(D.K, dtype=torch.float64)
    for _ in range(200):
        u, v, zs = rg.uniform(0, D.W), rg.uniform(0, D.H), rg.uniform(0.1, 2.0)
        for off in ("ray", "z"):
            a = geometry.centre_from_surface_depth((u, v), zs, D.K, R_OFFSET, offset=off)
            ut, vt = torch.tensor([u], dtype=torch.float64), torch.tensor([v], dtype=torch.float64)
            b = backproject_t(ut, vt, centre_z_t(ut, vt, torch.tensor([zs], dtype=torch.float64), Kt, off),
                              Kt).numpy()[0]
            assert np.allclose(a, b, atol=1e-12), (off, a, b)
    print("[check] torch centre route (offset ray AND z) == geometry.centre_from_surface_depth "
          "(200 draws, float64 both sides, atol 1e-12)")


class Net(nn.Module):
    def __init__(self, head):
        super().__init__(); self.bb = Backbone(); self.head = head
    def forward(self, x, depth_raw, K):
        return self.head(self.bb(x), depth_raw, x[:, 4], K)


def make_net(kind, reduction="core_percentile", offset="z"):
    return Net(HeadDirect() if kind == "a" else HeadGeom(reduction, offset))


def backproject_t(u, v, zz, K):
    """Torch backprojection for TRAINING (autograd); asserted == `geometry.backproject`."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return torch.stack([(u - cx) / fx * zz, (v - cy) / fy * zz, zz], -1)


def check_backproject():
    rg = np.random.default_rng(0)
    for _ in range(200):
        u, v, zz = rg.uniform(0, D.W), rg.uniform(0, D.H), rg.uniform(0.1, 2.0)
        a = geometry.backproject((u, v), zz, D.K)
        b = backproject_t(torch.tensor([u], dtype=torch.float64), torch.tensor([v], dtype=torch.float64),
                          torch.tensor([zz], dtype=torch.float64),
                          torch.tensor(D.K, dtype=torch.float64)).numpy()[0]
        assert np.allclose(a, b, atol=1e-12), (a, b)
    print("[check] torch backprojection == perception/geometry.py::backproject "
          "(200 draws, float64 both sides, atol 1e-12)")


# ---------------------------------------------------------------- losses (section 4.4, unchanged)
def loss_direct(o, tgt_norm, wgt):
    e = ((o["xyz_norm"] - tgt_norm) ** 2).mean(-1)
    return (e * wgt).sum() / wgt.sum().clamp(min=1e-6), {}


def gauss_target(uv, h, w):
    ys = (torch.arange(h, device=uv.device) + 0.5) * (D.H / h)
    xs = (torch.arange(w, device=uv.device) + 0.5) * (D.W / w)
    dy = (ys[None, :, None] - uv[:, 1, None, None]) ** 2
    dx = (xs[None, None, :] - uv[:, 0, None, None]) ** 2
    return torch.exp(-(dx + dy) / (2 * 1.5 ** 2))


def loss_geom(o, pc, uv, wgt, Kt):
    wn = wgt.sum().clamp(min=1e-6)
    p = backproject_t(o["u"], o["v"], o["z"], Kt)
    L_pos = (F.huber_loss(p, pc, reduction="none", delta=DELTA).sum(-1) * wgt).sum() / wn
    L_z = (F.huber_loss(o["z"], pc[:, 2], reduction="none", delta=DELTA) * wgt).sum() / wn
    L_kp = (((o["u"] - uv[:, 0]).abs() + (o["v"] - uv[:, 1]).abs()) / D.W * wgt).sum() / wn
    tgt = gauss_target(uv, *o["logit"].shape[-2:])
    L_h = F.binary_cross_entropy_with_logits(o["logit"].squeeze(1), tgt, reduction="none").mean((1, 2))
    L_h = (L_h * wgt).sum() / wn
    return L_pos + L_z + L_kp + 0.1 * L_h, {"L_pos": float(L_pos), "L_z": float(L_z),
                                            "L_kp": float(L_kp), "L_heat": float(L_h)}


# ---------------------------------------------------------------- eval
@torch.no_grad()
def predict(net, kind, idx, bs=128):
    net.eval(); out = []
    Kt = torch.tensor(D.K, dtype=torch.float32, device=DEV)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x, d = D.batch(b)
        o = net(x.to(DEV), d.to(DEV), Kt)
        if kind == "a":
            xyz = o["xyz_norm"].cpu().numpy() * D.SD + D.MU
        else:
            u, v, zz = (o["u"].cpu().numpy(), o["v"].cpu().numpy(), o["z"].cpu().numpy())
            # EVAL back-projection goes through the CANONICAL function.
            xyz = np.stack([geometry.backproject((u[j], v[j]), zz[j], D.K) for j in range(len(b))])
        out.append(xyz)
    net.train()
    return np.concatenate(out)


def err_mm(pred, idx):
    return np.linalg.norm(pred - D.PC[idx], axis=-1) * 1000.0


def stats(e):
    return {"n": int(len(e)), "med": float(np.median(e)), "p95": float(np.percentile(e, 95))}


def eval_splits(net, kind, splits=("train", "val", "test", "ood")):
    r = {}
    for sp in splits:
        si = D.where(sp, regime=0)
        r[sp] = stats(err_mm(predict(net, kind, si), si))
    return r


# ---------------------------------------------------------------- train
def train(kind, idx, steps, lr, seed, batch, tag, *, offset="z", eval_every=None, val_idx=None,
          curve_every=100):
    torch.manual_seed(seed); np.random.seed(seed)          # identical init both heads at a seed
    net = make_net(kind, offset=offset).to(DEV)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=lr)      # constant LR, no schedule, no warmup
    Kt = torch.tensor(D.K, dtype=torch.float32, device=DEV)
    rg = np.random.default_rng(seed)                       # identical batch order both heads at a seed
    curve, val_curve = [], []
    best = {"val_med": float("inf"), "step": None, "state": None}
    t_train = 0.0; t0 = time.perf_counter()
    for s in range(steps):
        ts = time.perf_counter()
        # uniform over FRAMES (frames cluster 10-per-episode on one settled posture)
        b = rg.choice(idx, size=min(batch, len(idx)), replace=len(idx) < batch)
        x, d = D.batch(b)
        x, d = x.to(DEV), d.to(DEV)
        pc = torch.from_numpy(D.PC[b]).to(DEV)
        uv = torch.from_numpy(D.UV[b]).to(DEV)
        wg = torch.from_numpy(D.PW[b]).to(DEV)
        o = net(x, d, Kt)
        if kind == "a":
            tgt = torch.from_numpy((D.PC[b] - D.MU) / D.SD).to(DEV)
            L, parts = loss_direct(o, tgt, wg)
        else:
            L, parts = loss_geom(o, pc, uv, wg, Kt)
        opt.zero_grad(set_to_none=True); L.backward(); opt.step()
        if DEV == "cuda": torch.cuda.synchronize()
        t_train += time.perf_counter() - ts
        last = (s == steps - 1)
        if s % curve_every == 0 or last:
            sub = idx[:min(len(idx), 256)]
            e = err_mm(predict(net, kind, sub), sub)
            curve.append({"step": s, "loss": float(L), "train_med_mm": float(np.median(e)), **parts})
            print(f"  [{tag}] step {s:>5}  loss {float(L):9.5f}  train med {np.median(e):8.3f} mm",
                  flush=True)
        if eval_every and ((s + 1) % eval_every == 0 or last):
            e = err_mm(predict(net, kind, val_idx), val_idx)
            vm, vp = float(np.median(e)), float(np.percentile(e, 95))
            val_curve.append({"step": s + 1, "val_med_mm": vm, "val_p95_mm": vp})
            if vm < best["val_med"]:                       # SELECTION ON VAL MEDIAN, never test/ood
                best = {"val_med": vm, "step": s + 1,
                        "state": {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}}
            print(f"  [{tag}] step {s + 1:>5}  VAL med {vm:8.3f}  p95 {vp:8.3f} mm"
                  f"{'   <- best' if best['step'] == s + 1 else ''}", flush=True)
    wall = time.perf_counter() - t0
    log = {"params": n_par, "wall_s": wall, "steps": steps, "lr": lr, "batch": batch, "seed": seed,
           "step_ms_train_only": 1000 * t_train / steps, "step_ms_incl_eval": 1000 * wall / steps,
           "curve": curve, "val_curve": val_curve,
           "selected_step": best["step"], "selected_val_med_mm": best["val_med"]}
    return net, log, best["state"]


# ---------------------------------------------------------------- launch bookkeeping
def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "?"


def open_launch(args):
    """Every launch gets its OWN directory (STEP18 section 4); config written BEFORE any work."""
    root = Path(args.out_root)
    lid = args.launch_id or f"{datetime.now():%Y%m%d_%H%M%S}_phase{args.phase}" + (
        f"_head{args.head}_seed{args.seed}" if args.phase == "b" else "")
    out = root / lid
    assert not out.exists(), f"launch dir exists, refusing to share it: {out}"
    out.mkdir(parents=True)
    cfg = {"launch_id": lid, "phase": args.phase, "args": vars(args), "git_head": git_head(),
           "host": socket.gethostname(), "device": DEV, "torch": torch.__version__,
           "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
           "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
           "optimizer": "Adam, constant LR, no schedule, no warmup, no augmentation",
           "reduction": "core_percentile", "core_radius_px": CORE_R_PX, "core_percentile": CORE_PCT,
           "offset": args.offset, "r_offset_m": R_OFFSET, "huber_delta_m": DELTA,
           "checkpoint_selection": "best VAL median (CLEAR), evaluated every --eval-every steps; "
                                   "test/ood reported at that checkpoint only",
           "D1": D1_TEXT, "started": datetime.now().isoformat(timespec="seconds")}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[launch] {out}")
    return out, cfg


# ---------------------------------------------------------------- phases
def phase_control(args, out):
    """GT-(u,v) route floors on the 64 Phase A frames: reduction x offset convention."""
    idx = D.where("train", regime=0)[:64]
    z = D.z; K = D.K; H, W = D.H, D.W
    rows = {k: [] for k in ("bilinear|z", "bilinear|ray", "core_percentile|z", "core_percentile|ray",
                            "mask_core_percentile|z", "mask_core_percentile|ray", "baseline_estimate")}
    n_fb = 0
    for i in idx:
        dep = z["depth"][i].astype(np.float64); u, v = D.UV[i].astype(np.float64)
        pc = D.PC[i].astype(np.float64)
        valid = np.isfinite(dep) & (dep > 0.01) & (dep < 20.0)
        dt = torch.tensor(np.where(valid, dep, 0.0))[None, None]
        g = torch.tensor([[[[u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1]]]], dtype=torch.float64)
        zb = float(F.grid_sample(dt, g, "bilinear", align_corners=True))
        zd = depth_reduce.reduce_depth(dep, valid, (u, v), K, method="core_percentile",
                                       core_radius_frac=0.0, min_core_radius_px=CORE_R_PX)
        n_fb += int(zd.core_radius_px == 0.0)
        det = baseline_estimate.detect_red_blob(z["rgb"][i], dep)
        zm = depth_reduce.reduce_depth(dep, det.mask, (u, v), K, method="core_percentile") if det else None
        be = baseline_estimate.recover_point_cam(z["rgb"][i], dep, K, R_OFFSET)
        for name, zz in (("bilinear", zb), ("core_percentile", zd.z_m),
                         ("mask_core_percentile", zm.z_m if zm else np.nan)):
            pz = geometry.centre_from_surface_depth((u, v), zz, K, R_OFFSET, offset="z")    # section 4.3 formula
            pr = geometry.centre_from_surface_depth((u, v), zz, K, R_OFFSET, offset="ray")  # D1c
            rows[f"{name}|z"].append(np.linalg.norm(pz - pc) * 1e3)
            rows[f"{name}|ray"].append(np.linalg.norm(pr - pc) * 1e3)
        rows["baseline_estimate"].append(np.linalg.norm(be.point_cam - pc) * 1e3 if be else np.nan)
    th = np.deg2rad(np.degrees(np.arccos(D.PC[idx][:, 2] / np.linalg.norm(D.PC[idx], axis=1))))
    conv = 1e3 * R_OFFSET * (1 - np.cos(th)) / np.cos(th)
    res = {"frames": idx.tolist(), "n": len(idx), "empty_disk_fallbacks": n_fb,
           "bearing_deg": {"p05": float(np.percentile(np.degrees(th), 5)), "med": float(np.median(np.degrees(th))),
                           "p95": float(np.percentile(np.degrees(th), 95))},
           "offset_convention_error_mm_analytic r(1-cos)/cos": stats(conv),
           "routes_mm": {k: stats(np.array(v)[np.isfinite(v)]) for k, v in rows.items()}}
    print("\nGT-(u,v) ROUTE FLOORS on the 64 Phase A frames (3-D error, mm):")
    print(f"  bearing deg p05/med/p95 = {res['bearing_deg']['p05']:.2f} / {res['bearing_deg']['med']:.2f} / "
          f"{res['bearing_deg']['p95']:.2f};  analytic offset-convention error med {stats(conv)['med']:.3f} "
          f"p95 {stats(conv)['p95']:.3f} mm")
    for k, s in res["routes_mm"].items():
        print(f"  {k:28s} med {s['med']:7.3f}   p95 {s['p95']:7.3f}   n={s['n']}")
    print(f"  empty-disk fallbacks: {n_fb}")
    (out / "control.json").write_text(json.dumps(res, indent=2))


def phase_a(args, out):
    idx = D.where("train", regime=0)[:64]
    print(f"\nPHASE A-REDO -- head ({args.head}) under D1, offset={args.offset}: overfit {len(idx)} CLEAR "
          f"train frames, {args.steps} steps, LR {args.lr}, batch {args.batch}; "
          f"PASS = best-in-budget train 3-D median < 2 mm\n")
    net, log, _ = train(args.head, idx, args.steps, args.lr, args.seed, args.batch,
                        f"phase-a head-{args.head}", offset=args.offset)
    e = err_mm(predict(net, args.head, idx), idx)
    best = min(c["train_med_mm"] for c in log["curve"])
    log.update({"final": stats(e), "best_in_budget_med_mm": float(best),
                "verdict": "PASS" if best < 2.0 else "FAIL",
                "verdict_basis": "best-in-budget train 3-D median < 2 mm (STEP17 scorer)"})
    if args.head == "b":
        with torch.no_grad():
            x, d = D.batch(idx)
            o = net.eval()(x.to(DEV), d.to(DEV), torch.tensor(D.K, dtype=torch.float32, device=DEV))
            log["route_depth_fraction"] = float(o["route_depth"].float().mean())
            log["kp_abs_err_px"] = stats(np.abs(o["u"].cpu().numpy() - D.UV[idx, 0])
                                         + np.abs(o["v"].cpu().numpy() - D.UV[idx, 1]))
    torch.save(net.state_dict(), out / f"phaseA_head{args.head}.pt")
    (out / "result.json").write_text(json.dumps({"phase": "a", "head": args.head, **log}, indent=2))
    print(f"\n  [phase-a head-{args.head}] best-in-budget {best:.3f} mm  (final step {np.median(e):.3f} mm)"
          f"  -> {log['verdict']}")


def phase_b(args, out):
    idx = D.where("train", weighted=True)                 # 2,640 = 2,155 CLEAR + 485 PARTIAL; HIDDEN excluded
    val_idx = D.where("val", regime=0)
    assert len(idx) == 2640 and len(val_idx) == 240, (len(idx), len(val_idx))
    print(f"\nPHASE B -- head ({args.head}) seed {args.seed}: train on {len(idx)} position-loss frames, "
          f"{args.steps} steps, LR {args.lr}, batch {args.batch}; val every {args.eval_every}\n")
    net, log, best_state = train(args.head, idx, args.steps, args.lr, args.seed, args.batch,
                                 f"phase-b head-{args.head} s{args.seed}", offset=args.offset,
                                 eval_every=args.eval_every, val_idx=val_idx)
    log["splits_final_step"] = eval_splits(net, args.head)
    net.load_state_dict(best_state)
    log["splits_selected"] = eval_splits(net, args.head)
    r = log["splits_selected"]
    log["ood_over_test"] = {"med": r["ood"]["med"] / r["test"]["med"], "p95": r["ood"]["p95"] / r["test"]["p95"]}
    log["budget_binding"] = (log["selected_step"] == args.steps)
    torch.save(net.state_dict(), out / f"phaseB_head{args.head}_seed{args.seed}_selected.pt")
    (out / "result.json").write_text(json.dumps({"phase": "b", "head": args.head, **log}, indent=2))
    print(f"\n  [phase-b head-{args.head} s{args.seed}] selected step {log['selected_step']}"
          f"{'  (BUDGET BINDING)' if log['budget_binding'] else ''}  " + "  ".join(
              f"{s} {r[s]['med']:.2f}/{r[s]['p95']:.2f}" for s in ("train", "val", "test", "ood")))


def load_runs(dirs):
    runs = []
    for d in dirs:
        p = Path(d) / "result.json"
        if p.exists():
            r = json.loads(p.read_text()); r["dir"] = str(d); runs.append(r)
    return runs


def phase_report(args, out):
    runs = [r for r in load_runs(args.runs) if r.get("phase") == "b"]
    assert runs, "no phase-b result.json under --runs"
    import csv
    man = list(csv.DictReader(open(Path(args.data).resolve().parent / "manifest.csv")))
    assert len(man) == len(D.SPLIT)
    be_err = np.array([float(r["err_mm"]) if r["err_mm"] not in ("", "nan") else np.nan for r in man])
    bl = {}
    mean_xyz = D.PC[D.where("train", weighted=True)].mean(0)
    med_rng = float(np.median(np.linalg.norm(D.PC[D.where("train", regime=0)], axis=-1)))
    for sp in ("val", "test", "ood"):
        si = D.where(sp, regime=0)
        bl[sp] = {"(i) train_mean_xyz": stats(err_mm(np.tile(mean_xyz, (len(si), 1)), si)),
                  "(ii) axis_at_train_median_range": stats(err_mm(np.tile([0, 0, med_rng], (len(si), 1)), si)),
                  "(iii) baseline_estimate": stats(be_err[si][np.isfinite(be_err[si])])}
    summary = {"runs": [{k: r[k] for k in ("dir", "head", "seed", "params", "selected_step", "budget_binding",
                                             "step_ms_train_only", "wall_s", "splits_selected",
                                             "splits_final_step", "ood_over_test", "val_curve")} for r in runs],
               "baselines": bl, "train_mean_xyz": mean_xyz.tolist(), "train_median_range_m": med_rng}
    lines = ["# Phase B head-to-head (checkpoint = best VAL median; val is the selection criterion and "
             "therefore optimistic; test/ood are clean)", "",
             "| head | seed | sel. step | val med/p95 | test med/p95 | ood med/p95 | ood/test med | val med, last 4 evals | params | ms/step |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    agg = {}
    for r in sorted(runs, key=lambda r: (r["head"], r["seed"])):
        s = r["splits_selected"]
        trend = " > ".join("%.2f" % c["val_med_mm"] for c in r["val_curve"][-4:])
        lines.append(f"| {r['head']} | {r['seed']} | {r['selected_step']}{' (binding)' if r['budget_binding'] else ''} | "
                     f"{s['val']['med']:.3f}/{s['val']['p95']:.3f} | {s['test']['med']:.3f}/{s['test']['p95']:.3f} | "
                     f"{s['ood']['med']:.3f}/{s['ood']['p95']:.3f} | {r['ood_over_test']['med']:.2f} | "
                     f"{trend} | "
                     f"{r['params']:,} | {r['step_ms_train_only']:.1f} |")
        for sp in ("val", "test", "ood"):
            for m in ("med", "p95"):
                agg.setdefault((r["head"], sp, m), []).append(s[sp][m])
    lines += ["", "## Across-run spread (min / mean / max over runs)", "",
              "| head | split | median mm | p95 mm |", "|---|---|---|---|"]
    spread = {}
    for head in sorted({r["head"] for r in runs}):
        for sp in ("val", "test", "ood"):
            cells = []
            for m in ("med", "p95"):
                v = np.array(agg[(head, sp, m)])
                spread[f"{head}|{sp}|{m}"] = {"min": float(v.min()), "mean": float(v.mean()), "max": float(v.max()), "n": int(len(v))}
                cells.append(f"{v.min():.3f} / {v.mean():.3f} / {v.max():.3f}")
            lines.append(f"| {head} | {sp} | {cells[0]} | {cells[1]} |")
    summary["spread"] = spread
    if {"a", "b"} <= {r["head"] for r in runs}:
        ov = {}
        for sp in ("test", "ood"):
            for m in ("med", "p95"):
                a, b = np.array(agg[("a", sp, m)]), np.array(agg[("b", sp, m)])
                ov[f"{sp}|{m}"] = {"b_beats_a_outside_spread": bool(b.max() < a.min()),
                                   "a_beats_b_outside_spread": bool(a.max() < b.min())}
        summary["non_overlap"] = ov
        lines += ["", "## Non-overlapping-range check (report only; the rule is the operator's)", ""]
        for k, v in ov.items():
            lines.append(f"- {k}: b<a outside spread = {v['b_beats_a_outside_spread']}, "
                         f"a<b outside spread = {v['a_beats_b_outside_spread']}")
    lines += ["", "## Baselines (CLEAR frames of each split, med/p95 mm)", "",
              "| split | (i) train-mean XYZ | (ii) axis @ train-median range | (iii) baseline_estimate |",
              "|---|---|---|---|"]
    for sp in ("val", "test", "ood"):
        b = bl[sp]
        lines.append(f"| {sp} | {b['(i) train_mean_xyz']['med']:.2f}/{b['(i) train_mean_xyz']['p95']:.2f} | "
                     f"{b['(ii) axis_at_train_median_range']['med']:.2f}/{b['(ii) axis_at_train_median_range']['p95']:.2f} | "
                     f"{b['(iii) baseline_estimate']['med']:.3f}/{b['(iii) baseline_estimate']['p95']:.3f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


def phase_spotcheck(args, out):
    import imageio.v3 as iio
    runs = [r for r in load_runs(args.runs) if r.get("phase") == "b"]
    best = {}
    for r in runs:                                          # best run per head = best VAL median
        if r["head"] not in best or r["selected_val_med_mm"] < best[r["head"]]["selected_val_med_mm"]:
            best[r["head"]] = r
    nets = {}
    for k, r in best.items():
        n = make_net(k, offset=args.offset).to(DEV)
        ck = next(Path(r["dir"]).glob("phaseB_*_selected.pt"))
        n.load_state_dict(torch.load(ck, map_location=DEV)); n.eval(); nets[k] = n
    frames = np.concatenate([D.where("test", regime=0)[:4], D.where("test", regime=1)[:4]])
    od = out / "spotcheck"; od.mkdir()
    K = D.K; rows = []

    def mark(img, x, y, c, k=6, r=8, t=1):
        Hh, Ww = img.shape[:2]
        for dd in range(-r, r + 1):
            for tt in range(-t, t + 1):
                for (a, b) in ((int(y * k) + dd, int(x * k) + tt), (int(y * k) + tt, int(x * k) + dd)):
                    if 0 <= a < Hh and 0 <= b < Ww: img[a, b] = c
    for i in frames:
        img = np.kron(D.z["rgb"][i], np.ones((6, 6, 1), np.uint8))
        mark(img, D.UV[i, 0], D.UV[i, 1], np.array([255, 255, 255], np.uint8))          # GT: white
        row = {"frame": int(i), "regime": ["CLEAR", "PARTIAL", "HIDDEN"][D.REG[i]],
               "visible_fraction": float(D.z["visible_fraction"][i])}
        for kind, col in (("a", np.array([0, 0, 0], np.uint8)), ("b", np.array([255, 215, 0], np.uint8))):
            if kind not in nets: continue
            p = predict(nets[kind], kind, np.array([i]))[0]
            row[f"head_{kind}_mm"] = float(np.linalg.norm(p - D.PC[i]) * 1000)
            mark(img, p[0] / p[2] * K[0, 0] + K[0, 2], p[1] / p[2] * K[1, 1] + K[1, 2], col)
        name = f"{row['regime']}_frame{i:04d}.png"; iio.imwrite(od / name, img); row["png"] = name
        rows.append(row)
    (out / "spotcheck.json").write_text(json.dumps({"best_runs": {k: v["dir"] for k, v in best.items()},
                                                    "frames": rows}, indent=2))
    print("GT = white +   head (a) = black +   head (b) = gold +   (test split; best run per head by VAL median)")
    for r in rows:
        print(f"  {r['png']:<24} vf {r['visible_fraction']:.2f}  " + "  ".join(
            f"head {k}: {r[f'head_{k}_mm']:7.3f} mm" for k in ("a", "b") if f"head_{k}_mm" in r))
    print(f"wrote {len(rows)} overlays -> {od}")


# ---------------------------------------------------------------- main
def main():
    global D
    P = argparse.ArgumentParser(description="P4 smoke, part 2 (see module docstring)")
    P.add_argument("--phase", choices=["control", "a", "b", "report", "spotcheck"], required=True)
    P.add_argument("--data", default="p3_results/p4_pilot_5k/isaac_smoke.npz")
    P.add_argument("--out-root", default="p3_results/p4_smoke_p2")
    P.add_argument("--launch-id", default="")
    P.add_argument("--head", choices=["a", "b"], default="b")
    P.add_argument("--seed", type=int, default=20260901)
    P.add_argument("--lr", type=float, default=3e-4)
    P.add_argument("--steps", type=int, default=None, help="default 2000 for phase a, 6000 for phase b")
    P.add_argument("--batch", type=int, default=32)
    P.add_argument("--eval-every", type=int, default=250)
    P.add_argument("--offset", choices=["z", "ray"], default="ray",
                   help="range-offset convention; 'ray' = D1c (training default); 'z' = section 4.3's "
                        "formula, control only")
    P.add_argument("--runs", nargs="*", default=[], help="phase-b launch dirs for report/spotcheck")
    args = P.parse_args()
    if args.steps is None:
        args.steps = {"a": 2000, "b": 6000}.get(args.phase, 0)
    out, _cfg = open_launch(args)
    D = Data(args.data)
    print(f"[data] {D.H}x{D.W}  K fx={D.K[0,0]:.4f}  train position-loss frames "
          f"{len(D.where('train', weighted=True))}  git {git_head()}  device {DEV}")
    check_backproject()
    check_core_percentile()
    check_centre_route()
    t0 = time.perf_counter()
    {"control": phase_control, "a": phase_a, "b": phase_b,
     "report": phase_report, "spotcheck": phase_spotcheck}[args.phase](args, out)
    print(f"\n[done] {out}  wall {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
