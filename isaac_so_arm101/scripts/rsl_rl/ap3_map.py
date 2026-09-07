#!/usr/bin/env python3
"""STEP52 (c): the map at K = 3 under the EXECUTOR's geometry — where is the nearest CLEAR viewpoint,
and does it exist inside the BUDGET?

    AP1_ELEM_BUDGET=4000000 env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap3_map.py \\
        --out p3_results/ap3/c_map --device cuda

No Isaac, no rollout, no renderer: the AP-2 take-over states are read out of the cells
(`per_env.npz`, `ap2.npz`), the K = 3 leaves are REGENERATED from the env's own RNG stream
(`SeedSequence([seed, 4243, env])` -> `occluders.sample_leaf_discs`, the first 3 of the K_MAX draw),
and the label's own ×4 `visible_fraction` (`ap1_common.vf_perenv`) is evaluated on probe poses. The
reconstruction is CHECKED against each cell's logged `vf` at the take-over step before anything is
measured — if the leaves or the camera pose were wrong, that check fails.

From every PARTIAL take-over viewpoint, the nearest CLEAR (vf >= 0.90) viewpoint reachable:

  (i)   by joint distance — STEP45's line search: 28 directions (±each joint, 16 random unit vectors)
        × steps of `--step-rad` out to `--search-rad`, clipped to the cell's OSC box. The camera points
        wherever FK puts it (no re-pointing), which is why this is the loose bound;
  (ii)  at CONSTANT RANGE on the tangential sphere, all `--ndir` directions — the camera is translated
        along the sphere and re-pointed by the minimal rotation taking the old target ray to the new one
        (the oracle-probe convention: the target keeps its pixel, roll preserved);
  (ii') (ii) restricted to EXECUTABLE directions — the (o) projection's G-row rule at the current q
        (`ap1_common.wall_project`), executable = executed/commanded > `--exec-bar`;
  (iii) (ii') with outward radial motion allowed to +`--band-hi` r0, inward forbidden — what the third
        action dimension (STEP52 §1) buys.

DISTANCE is the camera's own path: arc length on the sphere for (ii)/(ii')/(iii) (with
sqrt(arc² + dr²) where a radial offset is used), and the straight-line camera displacement for (i),
which is a lower bound on its path. Existence is reported WITHIN A BUDGET: 150 steps of A = 0.30 buy
7 cm nominal and 0.82–0.89 of that executed (STEP51 §2.2), 300 steps buy 14 cm.

The gap (i)->(ii) is the range barrier's cost; (ii)->(ii') is the walls'; (ii')->(iii) is what outward
buys. Beside each variant: the median RANGE of the CLEAR viewpoints it finds, which is the cost side —
the student's range error grows with range (STEP46's curve).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap1_common as C  # noqa: E402
from isaac_so_arm101.perception import occluders  # noqa: E402

AP2 = ROOT / "p3_results/ap2"
DRIVERS = ("circle", "spiral", "cue", "cue_neg", "memory", "oracle")
SEEDS = (12345, 12346, 12347)
RHO, LAM, WALL_MARGIN = 0.30, 0.02, 0.05          # the (o) executor's, as run by run_ap2_step51.sh
OCC_SEED_STREAM = 4243                            # v5s_student_adapter.RenderEnv._occ_rng
TAU_CLEAR = 0.90
#: STEP46 §3.1 (retrained student, seed 20260901, pilot val): CLEAR 3-D error by GT range bin.
#: The bins are 0.25 m wide, which is COARSER than the ±10 % band (c) decides on — reported, not
#: interpolated. A finer curve is `ap3_student_range_curve.py`.
STUDENT_ERR_BY_RANGE = ((0.25, 0.50, 1.60), (0.50, 0.75, 2.54), (0.75, 1.00, 4.43), (1.00, 2.60, 5.16))


def student_err_mm(r_m):
    """The STEP46 curve read at a range (mm), nearest bin, edges inclusive at the low end."""
    out = np.full(np.shape(r_m), np.nan, dtype=np.float64)
    for lo, hi, med in STUDENT_ERR_BY_RANGE:
        out = np.where((np.asarray(r_m) >= lo) & (np.asarray(r_m) < hi), med, out)
    return out


#: The env draws its leaves at every `_reset_idx`, and a rollout resets TWICE before it starts (the
#: construction reset, then the explicit `env.reset()`), so the episode's configuration is the SECOND
#: draw of each env's stream. Measured, not assumed: draw 2 reproduces the cells' logged vf to 1e-4
#: on 128/128 envs, draws 1 and 3 disagree on ~48 % of them.
N_RESET_DRAWS = 2


def leaf_discs_root(seed, env, target_root, k):
    """The env's own leaves, regenerated: the RNG stream is per (cfg.seed, 4243, env index) and the
    draw is centred on the target, so the disc OFFSETS are frame-free and re-centre onto target_root."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), OCC_SEED_STREAM, int(env)]))
    for _ in range(N_RESET_DRAWS):
        d = occluders.sample_leaf_discs(rng, np.zeros(3), occluders.LEAF_K_MAX)[:k]
    return (np.stack([x.centre for x in d]) + np.asarray(target_root)[None, :],
            np.stack([x.normal for x in d]), np.array([x.radius_m for x in d]))


def align_rot(fh0, fh1):
    """The minimal rotation taking unit fh0 to unit fh1 (Rodrigues), batched (...,3) -> (...,3,3)."""
    v = torch.cross(fh0, fh1, dim=-1); c = (fh0 * fh1).sum(-1)
    Kx = torch.zeros(*v.shape[:-1], 3, 3, dtype=v.dtype, device=v.device)
    Kx[..., 0, 1] = -v[..., 2]; Kx[..., 0, 2] = v[..., 1]; Kx[..., 1, 0] = v[..., 2]
    Kx[..., 1, 2] = -v[..., 0]; Kx[..., 2, 0] = -v[..., 1]; Kx[..., 2, 1] = v[..., 0]
    I3 = torch.eye(3, dtype=v.dtype, device=v.device)
    return I3 + Kx + (Kx @ Kx) / (1.0 + c).clamp(min=1e-6)[..., None, None]


def vf_at(op, Rm, p_tgt, dc_w, dn_w, dr, cam):
    """Analytic vf of the target seen from camera (op, Rm), with world/root-frame discs. All (B,...)."""
    RT = Rm.transpose(-1, -2)
    c_cam = torch.einsum("bij,bj->bi", RT, p_tgt - op)
    dc = torch.einsum("bij,bkj->bki", RT, dc_w - op[:, None, :])
    dn = torch.einsum("bij,bkj->bki", RT, dn_w)
    return C.vf_perenv(c_cam, dc, dn, dr, cam, dtype=torch.float32)[0]


def sphere_probe(op, Rm, p_tgt, dirs_w, arcs, fracs):
    """Probe poses on the viewing sphere. `dirs_w` (B,D,3) unit tangent directions, `arcs` (S,) m,
    `fracs` (R,) radial offsets as a FRACTION of that state's own r0 (outward +, so the band the
    executor can hold is a fraction, not a length). Returns op' (B,P,3), Rm' (B,P,3,3), dist (B,P) —
    the path sqrt(arc² + dr²) — and the range at each pose, with P = D*S*R."""
    B, D = dirs_w.shape[:2]; S, R = arcs.numel(), fracs.numel()
    f0 = p_tgt - op
    r0 = f0.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    fh0 = f0 / r0
    a = (arcs[None, :] / r0).clamp(max=math.pi * 0.5)                                   # (B,S) angles
    # u = unit vector from target to camera after rotating by a in the (-fh, d) plane
    u = (-torch.cos(a)[:, None, :, None] * fh0[:, None, None, :]
         + torch.sin(a)[:, None, :, None] * dirs_w[:, :, None, :])                      # (B,D,S,3)
    rr = r0 * (1.0 + fracs[None, :])                                                    # (B,R) metres
    opp = p_tgt[:, None, None, None, :] + u[..., None, :] * rr[:, None, None, :, None]  # (B,D,S,R,3)
    opp = opp.reshape(B, D * S * R, 3)
    fh1 = p_tgt[:, None, :] - opp
    rng_ = fh1.norm(dim=-1).clamp(min=1e-12)
    fh1 = fh1 / rng_[..., None]
    Rm1 = align_rot(fh0[:, None, :].expand_as(fh1), fh1) @ Rm[:, None]
    arc = arcs[None, None, :, None].expand(B, D, S, R).reshape(B, -1)
    rad = (r0 * fracs[None, :])[:, None, None, :].expand(B, D, S, R).reshape(B, -1)
    return opp, Rm1, torch.sqrt(arc ** 2 + rad ** 2), rng_


def walk_dirs(nrand, seed=0):
    """STEP45's 28: ±each joint, then `nrand` random unit vectors in joint space."""
    d = np.concatenate([np.eye(6), -np.eye(6)], 0)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(nrand, 6)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.concatenate([d, v], 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--drivers", nargs="+", default=list(DRIVERS))
    ap.add_argument("--cells-root", type=Path, default=None,
                    help="AP-3.7: read the take-over states from THIS directory instead of p3_results/ap2. "
                         "Default None = today's behaviour, byte for byte.")
    ap.add_argument("--cell-pattern", default="{d}_A0.30_seed{s}",
                    help="AP-3.7: how a cell directory is named under --cells-root.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--leaf-k", type=int, default=3)
    ap.add_argument("--supersample", type=int, default=4)
    ap.add_argument("--ndir", type=int, default=16)
    ap.add_argument("--exec-bar", type=float, default=0.5)
    ap.add_argument("--max-cm", type=float, default=14.0, help="the 300-step budget; the search stops there")
    ap.add_argument("--step-cm", type=float, default=0.5)
    ap.add_argument("--band-hi", type=float, default=0.10, help="(iii): outward allowance as a fraction of r0")
    ap.add_argument("--n-radial", type=int, default=4, help="(iii): outward offsets, evenly spaced to band-hi")
    ap.add_argument("--step-rad", type=float, default=0.025)
    ap.add_argument("--search-rad", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=4, help="take-over states per raster call")
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after this many PARTIAL states")
    args = ap.parse_args()
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dev = torch.device(args.device)
    chain = C.LeftChain(dev)
    if not chain.check(n=200)["pass"]:
        raise SystemExit("ABORT: cross-check (a) failed")
    SS = args.supersample
    CAMSS = (C.CAM1[0] * SS, C.CAM1[1] * SS, C.CAM1[2] * SS, C.CAM1[3] * SS, C.W_IMG * SS, C.H_IMG * SS, C.PAD * SS)

    # ---------------------------------------------------------------- the take-over states
    st = {k: [] for k in ("q", "tgt", "lo", "hi", "vf_log", "seed", "env", "driver")}
    for d in args.drivers:
        for s in args.seeds:
            cell = (args.cells_root or AP2) / args.cell_pattern.format(d=d, s=s)
            if not (cell / "per_env.npz").exists():
                continue
            z = np.load(cell / "per_env.npz"); z2 = np.load(cell / "ap2.npz")
            i0 = int(z["ctrl_start"])
            sv = z2["start_vf"]                                   # vf at the take-over step, from the run
            part = np.nonzero((sv > 0.10) & (sv < TAU_CLEAR))[0]
            for n in part:
                st["q"].append(z["q_left"][i0 - 1, n].astype(np.float64)); st["tgt"].append(z2["target_root"][n].astype(np.float64))
                st["lo"].append(z["limits_lo"]); st["hi"].append(z["limits_hi"]); st["vf_log"].append(float(sv[n]))
                st["seed"].append(s); st["env"].append(int(n)); st["driver"].append(d)
    if not st["q"]:
        raise SystemExit(f"no AP-2 cells under {args.cells_root or AP2}")
    if args.limit:
        for k in st:
            st[k] = st[k][: args.limit]
    P = len(st["q"])
    q_all = torch.tensor(np.stack(st["q"]), dtype=torch.float64, device=dev)
    tgt_all = torch.tensor(np.stack(st["tgt"]), dtype=torch.float64, device=dev)
    lo_all = torch.tensor(np.stack(st["lo"]), dtype=torch.float64, device=dev)
    hi_all = torch.tensor(np.stack(st["hi"]), dtype=torch.float64, device=dev)
    dcw = np.zeros((P, args.leaf_k, 3)); dnw = np.zeros((P, args.leaf_k, 3)); drw = np.zeros((P, args.leaf_k))
    for i in range(P):
        dcw[i], dnw[i], drw[i] = leaf_discs_root(st["seed"][i], st["env"][i], st["tgt"][i], args.leaf_k)
    dcw = torch.tensor(dcw, device=dev); dnw = torch.tensor(dnw, device=dev); drw = torch.tensor(drw, device=dev)
    print(f"[states] {P} PARTIAL take-over states from {len(args.drivers)} drivers x {len(args.seeds)} seeds", flush=True)

    T0, Jv0, Jw0 = chain.forward(q_all)
    op0 = T0[:, :3, 3]; Rm0 = T0[:, :3, :3]
    vf0 = vf_at(op0, Rm0, tgt_all, dcw, dnw, drw, CAMSS)
    dvf = float((vf0 - torch.tensor(st["vf_log"], device=dev)).abs().max())
    med = float((vf0 - torch.tensor(st["vf_log"], device=dev)).abs().median())
    print(f"[recon] regenerated leaves + FK camera vs the cells' logged vf at take-over: max|dvf| {dvf:.4f}, "
          f"median {med:.6f}  {'PASS' if dvf < 0.01 else 'FAIL'}", flush=True)
    if dvf >= 0.01:
        raise SystemExit("ABORT: the leaf/camera reconstruction does not reproduce the run's vf")
    r0_all = (tgt_all - op0).norm(dim=-1)

    # ---------------------------------------------------------------- the executable direction mask
    fh0 = (tgt_all - op0) / r0_all[:, None]
    rt, up = C.tangent_basis(fh0)
    ang = torch.arange(args.ndir, dtype=torch.float64, device=dev) * (2 * math.pi / args.ndir)
    dirs_w = torch.cos(ang)[None, :, None] * rt[:, None, :] + torch.sin(ang)[None, :, None] * up[:, None, :]
    ratio = torch.zeros(P, args.ndir, dtype=torch.float64, device=dev)
    for i in range(args.ndir):
        v = dirs_w[:, i]
        ve, _, _ = C.wall_project(Jv0, Jw0, rt, up, q_all, lo_all, hi_all, v, RHO, LAM, WALL_MARGIN, 6)
        ratio[:, i] = ve.norm(dim=-1)
    execu = ratio > args.exec_bar
    print(f"[exec] executable directions per state: med {float(execu.double().sum(1).median()):.1f} of {args.ndir}; "
          f"states with none {int((~execu.any(1)).sum())}", flush=True)

    arcs = torch.arange(args.step_cm, args.max_cm + 1e-9, args.step_cm, dtype=torch.float64, device=dev) / 100.0
    # radial offsets as FRACTIONS of each state's own r0 (the band the executor holds is a fraction)
    drs1 = torch.cat([torch.zeros(1, dtype=torch.float64, device=dev),
                      torch.linspace(args.band_hi / args.n_radial, args.band_hi, args.n_radial,
                                     dtype=torch.float64, device=dev)])
    # ---------------------------------------------------------------- the four variants
    res = {k: {"dist": np.full(P, np.inf), "range": np.full(P, np.nan), "extra": np.full(P, np.nan)}
           for k in ("i", "ii", "ii_prime", "iii")}
    wd = torch.tensor(walk_dirs(16), dtype=torch.float64, device=dev)
    nstep = int(round(args.search_rad / args.step_rad))
    dvf_out, clear_gain = [], []
    for a in range(0, P, args.chunk):
        b = min(a + args.chunk, P); B = b - a
        sl = slice(a, b)
        op, Rm, tg = op0[sl], Rm0[sl], tgt_all[sl]
        dc, dn, dr_, r0 = dcw[sl], dnw[sl], drw[sl], r0_all[sl]

        def eval_grid(opp, Rmm):
            """vf over (B,Q) probe poses, rastered flat."""
            Q = opp.shape[1]; Kd = dc.shape[1]
            v = vf_at(opp.reshape(-1, 3), Rmm.reshape(-1, 3, 3),
                      tg[:, None, :].expand(B, Q, 3).reshape(-1, 3),
                      dc[:, None].expand(B, Q, Kd, 3).reshape(-1, Kd, 3),
                      dn[:, None].expand(B, Q, Kd, 3).reshape(-1, Kd, 3),
                      dr_[:, None].expand(B, Q, Kd).reshape(-1, Kd), CAMSS)
            return v.reshape(B, Q)

        def nearest(v, dist, rng_, mask=None):
            """First CLEAR pose by distance, per state."""
            ok = v >= TAU_CLEAR
            if mask is not None:
                ok = ok & mask
            d = torch.where(ok, dist, torch.full_like(dist, float("inf")))
            j = d.argmin(1)
            dm = d.gather(1, j[:, None]).squeeze(1)
            return dm.cpu().numpy(), rng_.gather(1, j[:, None]).squeeze(1).cpu().numpy(), ok

        # (ii) / (ii') / (iii): one grid with the radial offsets, masked three ways
        opp, Rmm, dist, rng_ = sphere_probe(op, Rm, tg, dirs_w[sl], arcs, drs1)
        v = eval_grid(opp, Rmm)
        D, S, R = args.ndir, arcs.numel(), drs1.numel()
        radial0 = torch.zeros(B, D, S, R, dtype=torch.bool, device=dev); radial0[..., 0] = True
        radial0 = radial0.reshape(B, -1)
        exm = execu[sl][:, :, None, None].expand(B, D, S, R).reshape(B, -1)
        for key, m in (("ii", radial0), ("ii_prime", radial0 & exm), ("iii", exm)):
            dm, rm, _ = nearest(v, dist, rng_, m)
            res[key]["dist"][sl] = dm; res[key]["range"][sl] = np.where(np.isfinite(dm), rm, np.nan)
        # (iii) also records the outward FRACTION its answer used, and what outward changes at all:
        # the same (direction, arc) pose at the maximum outward offset against no offset.
        okiii = (v >= TAU_CLEAR) & exm
        diii = torch.where(okiii, dist, torch.full_like(dist, float("inf")))
        jj = diii.argmin(1)
        radial = drs1[None, None, None, :].expand(B, D, S, R).reshape(B, -1)
        res["iii"]["extra"][sl] = np.where(np.isfinite(res["iii"]["dist"][sl]),
                                           radial.gather(1, jj[:, None]).squeeze(1).cpu().numpy(), np.nan)
        vg = v.reshape(B, D, S, R)
        dvf_out.append((vg[..., -1] - vg[..., 0]).abs().flatten(1).cpu().numpy())
        clear_gain.append(((vg[..., 1:] >= TAU_CLEAR).any(-1) & (vg[..., 0] < TAU_CLEAR)).flatten(1).double().mean(1).cpu().numpy())

        # (i) the joint walk: 28 directions x nstep, clipped to the OSC box; distance = camera displacement
        qs = (q_all[sl][:, None, None, :] + wd[None, :, None, :]
              * (torch.arange(1, nstep + 1, dtype=torch.float64, device=dev) * args.step_rad)[None, None, :, None])
        qs = torch.maximum(torch.minimum(qs, hi_all[sl][:, None, None, :]), lo_all[sl][:, None, None, :])
        Qw = qs.shape[1] * qs.shape[2]
        Tw = chain.forward(qs.reshape(-1, 6))[0]
        opw = Tw[:, :3, 3].reshape(B, Qw, 3); Rmw = Tw[:, :3, :3].reshape(B, Qw, 3, 3)
        vw = eval_grid(opw, Rmw)
        dw = (opw - op[:, None, :]).norm(dim=-1)
        rw = (tg[:, None, :] - opw).norm(dim=-1)
        dm, rm, _ = nearest(vw, dw, rw)
        res["i"]["dist"][sl] = dm; res["i"]["range"][sl] = np.where(np.isfinite(dm), rm, np.nan)
        qd = (qs.reshape(B, Qw, 6) - q_all[sl][:, None, :]).norm(dim=-1)
        ok = (vw >= TAU_CLEAR)
        dj = torch.where(ok, qd, torch.full_like(qd, float("inf")))
        res["i"]["extra"][sl] = dj.min(1).values.cpu().numpy()          # the STEP45 joint distance, rad
        if a % (20 * args.chunk) == 0:
            print(f"  {b}/{P}  t {time.perf_counter() - t0:5.0f}s", flush=True)

    # ---------------------------------------------------------------- tables
    BUDGETS = [("2 cm", 0.02), ("4 cm", 0.04), ("5.7 cm (150 steps executed x0.82)", 0.057),
               ("6.2 cm (150 steps executed x0.89)", 0.062), ("7 cm (150 steps nominal)", 0.07),
               ("10 cm", 0.10), ("11.5 cm (300 steps x0.82)", 0.115), ("12.5 cm (300 steps x0.89)", 0.125),
               ("14 cm (300 steps nominal)", 0.14)]
    NAMES = {"i": "(i) joint walk, range free", "ii": "(ii) constant range, all directions",
             "ii_prime": "(ii') constant range, executable directions", "iii": "(iii) (ii') + outward to +10 % r0"}
    L = [f"### (c) the map at K = {args.leaf_k} under the executor's geometry — existence WITHIN BUDGET", "",
         f"{P} PARTIAL take-over states ({', '.join(args.drivers)} × {len(args.seeds)} seeds), leaves regenerated from the "
         f"env RNG and checked against the cells' logged vf (max |dvf| {dvf:.4f}). CLEAR = analytic ×{SS} vf ≥ {TAU_CLEAR}. "
         f"Distance = the camera's own path: arc on the viewing sphere ((ii)–(iii)), straight-line displacement ((i)). "
         f"Search capped at {args.max_cm:.0f} cm.", "",
         "| variant | existence 7 cm | existence 14 cm | dist med (cm) | dist p90 (cm) | unreachable ≤ 14 cm | CLEAR range med (m) | student err at that range (mm) |",
         "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for k in ("i", "ii", "ii_prime", "iii"):
        d = res[k]["dist"]; fin = np.isfinite(d)
        rr = res[k]["range"]
        e7 = float((d <= 0.07).mean()); e14 = float((d <= 0.14).mean())
        summary[k] = {"n": int(P), "exist": {lab: float((d <= v).mean()) for lab, v in BUDGETS},
                      "exist_7cm": e7, "exist_14cm": e14,
                      "dist_cm_med": float(np.median(d[fin]) * 100) if fin.any() else float("nan"),
                      "dist_cm_p90": float(np.percentile(d[fin], 90) * 100) if fin.any() else float("nan"),
                      "unreachable_frac": float((~fin).mean()),
                      "clear_range_m_med": float(np.nanmedian(rr)) if fin.any() else float("nan"),
                      "student_err_mm_at_med": float(student_err_mm(np.nanmedian(rr))) if fin.any() else float("nan")}
        s_ = summary[k]
        L.append(f"| {NAMES[k]} | {e7:.3f} | {e14:.3f} | {s_['dist_cm_med']:.1f} | {s_['dist_cm_p90']:.1f} | "
                 f"{s_['unreachable_frac']:.3f} | {s_['clear_range_m_med']:.3f} | {s_['student_err_mm_at_med']:.2f} |")
    L += ["", "Existence by budget (fraction of PARTIAL take-over states with a CLEAR viewpoint within):", "",
          "| budget | " + " | ".join(NAMES[k] for k in ("i", "ii", "ii_prime", "iii")) + " |",
          "|---|---|---|---|---|"]
    for lab, v in BUDGETS:
        L.append(f"| {lab} | " + " | ".join(f"{summary[k]['exist'][lab]:.3f}" for k in ("i", "ii", "ii_prime", "iii")) + " |")
    gap = {"barrier (i)->(ii)": summary["i"]["exist_14cm"] - summary["ii"]["exist_14cm"],
           "walls (ii)->(ii')": summary["ii"]["exist_14cm"] - summary["ii_prime"]["exist_14cm"],
           "outward (ii')->(iii)": summary["iii"]["exist_14cm"] - summary["ii_prime"]["exist_14cm"]}
    L += ["", "Gaps in existence within 14 cm (points):", ""] + \
         [f"- {k}: {v * 100:+.1f}" for k, v in gap.items()] + \
         ["", "READ THE SIGN of the first gap: (i) is NOT an upper bound on (ii). The joint walk moves the "
          "camera without re-pointing it, so a step that improves the leaf geometry can carry the target out "
          "of the image, where the label rule counts no visible pixels; the tangential sphere re-points at "
          "every probe (the oracle-probe convention). What the pair measures is therefore not the barrier's "
          "cost — the barrier costs nothing here — but that keeping the target FRAMED is worth more than "
          "letting the range float.",
          "", f"**Pre-registration for (f)**: {summary['ii_prime']['unreachable_frac']:.3f} of PARTIAL starts have no "
              f"CLEAR viewpoint within 14 cm under (ii′), and {1 - summary['ii_prime']['exist']['7 cm (150 steps nominal)']:.3f} "
              f"none within 7 cm. That fraction is the BUDGET's, not the planner's, and is subtracted before (f)'s 0.70 "
              f"bar is read. STEP51's oracle reached 0.384 at 150 steps and 0.575 at 300, i.e. "
              f"{0.384 / summary['ii_prime']['exist']['7 cm (150 steps nominal)']:.2f} and "
              f"{0.575 / summary['ii_prime']['exist_14cm']:.2f} of what exists inside the same budget."]
    # the attached decision
    d3, d2 = res["iii"]["dist"], res["ii_prime"]["dist"]
    add = (summary["iii"]["exist_14cm"] - summary["ii_prime"]["exist_14cm"]) * 100
    p90_2 = summary["ii_prime"]["dist_cm_p90"]; p90_3 = summary["iii"]["dist_cm_p90"]
    r_add = res["iii"]["range"][np.isfinite(d3) & ~np.isfinite(d2)]
    err_ratio = (float(np.nanmedian(student_err_mm(r_add))) / summary["ii_prime"]["student_err_mm_at_med"]
                 if r_add.size else float("nan"))
    unlocked = bool((add >= 10.0 or (np.isfinite(p90_3) and p90_3 <= 0.5 * p90_2))
                    and (not np.isfinite(err_ratio) or err_ratio <= 1.5))
    summary["decision_a3"] = {"added_points_14cm": add, "p90_cm_ii_prime": p90_2, "p90_cm_iii": p90_3,
                              "n_newly_reachable": int(r_add.size), "student_err_ratio_added_vs_ii_prime": err_ratio,
                              "train_a3": unlocked}
    dv_out = np.concatenate([x.ravel() for x in dvf_out]); cg = np.concatenate(clear_gain)
    summary["outward_effect"] = {"dvf_max_outward_med": float(np.median(dv_out)), "dvf_max_outward_p90": float(np.percentile(dv_out, 90)),
                                 "dvf_max_outward_max": float(dv_out.max()),
                                 "frac_probe_poses_clear_only_with_outward_med": float(np.median(cg)),
                                 "frac_states_any_such_pose": float((cg > 0).mean())}
    o_ = summary["outward_effect"]
    L += ["", f"What outward changes AT ALL (the same direction and arc, +{args.band_hi:.0%} r0 against none): "
              f"|Δvf| med {o_['dvf_max_outward_med']:.4f}, p90 {o_['dvf_max_outward_p90']:.4f}, max {o_['dvf_max_outward_max']:.3f}; "
              f"probe poses that are CLEAR only with outward: {o_['frac_probe_poses_clear_only_with_outward_med']:.4f} of the grid "
              f"at the median state, and {o_['frac_states_any_such_pose']:.3f} of states have any."]
    L += ["", f"**Decision on `a₃`** (train the third dimension iff (iii) adds ≥ 10 points of existence within 14 cm over "
              f"(ii′), or halves (ii′)'s p90, AND the added viewpoints' student range error stays ≤ 1.5× (ii′)'s): "
              f"added {add:+.1f} points, p90 {p90_3:.1f} vs {p90_2:.1f} cm, {r_add.size} newly reachable states, "
              f"error ratio {err_ratio:.2f} → **{'TRAIN a₃' if unlocked else 'MASK a₃ (r* ≡ r0)'}**.",
          "", f"Student error-vs-range is read from STEP46 §3.1's 0.25 m bins, which are coarser than the ±10 % band; "
              f"the ratio above is therefore 1.00 unless a variant's viewpoints cross a bin edge.",
          "", f"Wall clock {time.perf_counter() - t0:.0f} s."]
    txt = "\n".join(L)
    (out / "c_map.md").write_text(txt + "\n")
    (out / "c_map.json").write_text(json.dumps({"summary": summary, "gaps": gap, "recon_max_dvf": dvf,
                                                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}},
                                               indent=2, default=float))
    np.savez_compressed(out / "c_map.npz", vf0=vf0.cpu().numpy(), r0=r0_all.cpu().numpy(),
                        executable=execu.cpu().numpy(), ratio=ratio.cpu().numpy(),
                        seed=np.array(st["seed"]), env=np.array(st["env"]), driver=np.array(st["driver"]),
                        **{f"{k}_{f}": res[k][f] for k in res for f in ("dist", "range", "extra")})
    print(txt)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
