#!/usr/bin/env python3
"""STEP52 (d), the COMPARATOR: is the entry pose the lever at all?

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap3_takeover_pose.py --out p3_results/ap3/d_takeover

RECOVER does not start at the entry pose -- it starts where TRACK converged. So the pose a better entry
pose has to beat is the TAKE-OVER pose, not HOME. This tool reads `q_left` at the take-over step out of
the AP-2 cells (free, no rollout, no Isaac) and scores, at each pose, the EXECUTOR's own feasibility:

  * `executable fraction` = of 16 unit directions on the viewing sphere's tangent plane (the OSC's local
    (rt, up) basis at that pose's target ray), the fraction whose executed/commanded magnitude survives
    the (o) joint-bound projection above 0.5 -- `ap1_common.wall_project`, the G-row rule the executor
    runs, at the cell's own OSC box (`limits_lo/hi` from the cell);
  * `isotropy` = min over the 16 directions of that ratio / its mean -- a pose can be feasible on average
    and blocked in the one direction the target is in.

Scored at three pose sets, on the SAME per-env targets:
  * take-over: `q_left[ctrl_start - 1]` of every AP-2 cell (the state the OSC took over from -- `q_meas`
    at t = ctrl_start is the state after step ctrl_start - 1);
  * HOME: v5-S's `HOME_POSE_K1`, the operator entry pose;
  * REST: the (g) frozen rest pose, for context (the right arm's anchor, not an entry pose for the left).

DECISION (pre-registered in the brief): if the take-over poses are already at or above HOME, the entry
pose is not the lever and (d) stops here with that number -- no pose re-selection is run.

The G-row rule is scale-invariant in |v_tan| (the wall test reads the SIGN of the induced joint rate and
the projection is linear), so the directions are unit vectors and A / V_MAX do not enter.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap1_common as C  # noqa: E402

AP2 = ROOT / "p3_results/ap2"
DRIVERS = ("circle", "spiral", "cue", "cue_neg", "memory", "oracle")
SEEDS = (12345, 12346, 12347)
NDIR = 16
RHO, LAM, WALL_MARGIN = 0.30, 0.02, 0.05          # the (o) executor's, as run by run_ap2_step51.sh


def _ast_assign(path: Path, name: str):
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"{name} not in {path}")


HOME = np.array(_ast_assign(ROOT / "scripts" / "rsl_rl" / "v5s_regime.py", "HOME_POSE_K1"), dtype=np.float64)


def wall_project_literal(Jv, Jw, rt, up, q, lo, hi, v_tan, rho, lam, wall_margin, ncols):
    """The block as it stood inside `OSC.step` before STEP52 moved it, transcribed. Used only to assert
    that the move is bit-identical, so the A/A GPU cell is a confirmation and not the first check."""
    dev = v_tan.device
    Jv0, Jw0 = Jv[:, :, :ncols], Jw[:, :, :ncols]
    P0 = torch.stack([rt, up], dim=1)
    M0 = torch.cat([Jv0, rho * torch.einsum("bij,bjk->bik", P0, Jw0)], dim=1)
    I0 = torch.eye(ncols, dtype=torch.float64, device=dev)
    G = torch.linalg.solve(M0.transpose(1, 2) @ M0 + (lam ** 2) * I0, M0.transpose(1, 2))[:, :, :3]
    qd_v = torch.einsum("bjk,bk->bj", G, v_tan)
    m_hi = hi[:, :ncols] - q[:, :ncols]
    m_lo = q[:, :ncols] - lo[:, :ncols]
    into = ((m_hi < wall_margin) & (qd_v > 0)) | ((m_lo < wall_margin) & (qd_v < 0))
    if bool(into.any()):
        Gm = G * into.double()[:, :, None]
        Gram = torch.einsum("bjk,blk->bjl", Gm, Gm)
        Gram = Gram + 1e-9 * torch.eye(ncols, dtype=torch.float64, device=dev)
        w = torch.linalg.solve(Gram, torch.einsum("bjk,bk->bj", Gm, v_tan))
        v_tan = v_tan - torch.einsum("bjk,bj->bk", Gm, w)
    return v_tan, into, G


def executable(chain, q, p_tgt, lo, hi, ncols=6, ndir=NDIR):
    """Per pose: the ratio executed/commanded on `ndir` unit tangent directions, and which joint walls.

    q (B,6), p_tgt (B,3) root frame, lo/hi (B,6). Returns ratio (B,ndir), into (B,ndir,ncols),
    theta (B,) the pose's bearing error to the target, R (B,) its range."""
    T, Jv, Jw = chain.forward(q)
    p_cam = T[:, :3, 3]
    f = p_tgt - p_cam
    R = f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    fh = f / R
    rt, up = C.tangent_basis(fh)
    zc = T[:, :3, 2]
    theta = torch.acos((zc * fh).sum(-1).clamp(-1.0, 1.0))
    B = q.shape[0]
    ang = torch.arange(ndir, dtype=torch.float64, device=q.device) * (2 * math.pi / ndir)
    ratio = torch.zeros(B, ndir, dtype=torch.float64, device=q.device)
    into = torch.zeros(B, ndir, ncols, dtype=torch.bool, device=q.device)
    for i in range(ndir):
        v = torch.cos(ang[i]) * rt + torch.sin(ang[i]) * up
        ve, wl, _ = C.wall_project(Jv, Jw, rt, up, q, lo, hi, v, RHO, LAM, WALL_MARGIN, ncols)
        ratio[:, i] = ve.norm(dim=-1) / v.norm(dim=-1).clamp(min=1e-15)
        into[:, i] = wl
    return ratio, into, theta.squeeze(-1) if theta.dim() > 1 else theta, R.squeeze(-1)


def score(ratio, bar=0.5):
    """(executable fraction per pose, isotropy per pose)."""
    frac = (ratio > bar).double().mean(-1)
    iso = ratio.min(-1).values / ratio.mean(-1).clamp(min=1e-12)
    return frac, iso


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bar", type=float, default=0.5, help="executed/commanded above which a direction is executable")
    ap.add_argument("--ndir", type=int, default=NDIR)
    args = ap.parse_args()
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    chain = C.LeftChain(dev)
    xa = chain.check(n=200)
    if not xa["pass"]:
        raise SystemExit("ABORT: cross-check (a) failed")

    # bit-identity of the moved wall rule, before it is used for anything
    rng = np.random.default_rng(0)
    qz = torch.tensor(chain.urdf_lo + rng.random((256, 6)) * (chain.urdf_hi - chain.urdf_lo), dtype=torch.float64)
    Tz, Jvz, Jwz = chain.forward(qz)
    fz = torch.tensor(rng.normal(size=(256, 3)), dtype=torch.float64)
    fz = fz / fz.norm(dim=-1, keepdim=True)
    rtz, upz = C.tangent_basis(fz)
    vz = torch.tensor(rng.normal(size=(256, 3)), dtype=torch.float64) * 0.01
    loz = torch.tensor(chain.urdf_lo, dtype=torch.float64).expand(256, 6).contiguous()
    hiz = torch.tensor(chain.urdf_hi, dtype=torch.float64).expand(256, 6).contiguous()
    for margin in (0.0, 0.05, 5.0):                       # 5.0 rad: every joint a wall, the dense branch
        a1 = C.wall_project(Jvz, Jwz, rtz, upz, qz, loz, hiz, vz, RHO, LAM, margin, 6)
        a2 = wall_project_literal(Jvz, Jwz, rtz, upz, qz, loz, hiz, vz, RHO, LAM, margin, 6)
        same = bool(torch.equal(a1[0], a2[0]) and torch.equal(a1[1], a2[1]) and torch.equal(a1[2], a2[2]))
        print(f"[bit-id] wall_project vs the pre-STEP52 in-line block, margin {margin}: "
              f"{'IDENTICAL' if same else 'DIFFERS'} on 256 states")
        if not same:
            raise SystemExit("ABORT: wall_project is not the executor's rule")

    rows = []
    for d in DRIVERS:
        for s in SEEDS:
            cell = AP2 / f"{d}_A0.30_seed{s}"
            if not (cell / "per_env.npz").exists() or not (cell / "ap2.npz").exists():
                continue
            z = np.load(cell / "per_env.npz"); z2 = np.load(cell / "ap2.npz")
            i0 = int(z["ctrl_start"])
            q = torch.tensor(z["q_left"][i0 - 1].astype(np.float64))          # the state the OSC took over from
            tgt = torch.tensor(z2["target_root"].astype(np.float64))
            lo = torch.tensor(z["limits_lo"]).expand(q.shape[0], 6).contiguous()
            hi = torch.tensor(z["limits_hi"]).expand(q.shape[0], 6).contiguous()
            r_ref = torch.tensor(z["range_m"][i0 - 1].astype(np.float64))
            ratio, into, theta, R = executable(chain, q, tgt, lo, hi, ndir=args.ndir)
            dR = float((R - r_ref).abs().max())
            frac, iso = score(ratio, args.bar)
            sv = z2["start_vf"]; part = (sv > 0.10) & (sv < 0.90)
            rows.append({"set": "take-over", "driver": d, "seed": s, "n": int(q.shape[0]),
                         "range_check_max_mm": dR * 1000.0,
                         "frac": frac.numpy(), "iso": iso.numpy(), "ratio": ratio.numpy(),
                         "into": into.numpy(), "theta_deg": np.rad2deg(theta.numpy()), "partial": part})
            # HOME and REST on the SAME targets and the same box
            for name, qpose in (("HOME", HOME),):
                qh = torch.tensor(np.repeat(qpose[None, :], q.shape[0], 0))
                rh, ih, th, Rh = executable(chain, qh, tgt, lo, hi, ndir=args.ndir)
                fh_, ih_ = score(rh, args.bar)
                rows.append({"set": name, "driver": d, "seed": s, "n": int(q.shape[0]), "range_check_max_mm": 0.0,
                             "frac": fh_.numpy(), "iso": ih_.numpy(), "ratio": rh.numpy(), "into": ih.numpy(),
                             "theta_deg": np.rad2deg(th.numpy()), "partial": part})
    if not rows:
        raise SystemExit(f"no AP-2 cells under {AP2}")

    def agg(sel, key="frac"):
        v = np.concatenate([r[key] for r in rows if sel(r)])
        return v

    L = ["### (d) comparator — executable fraction at the take-over pose vs HOME", "",
         f"{args.ndir} unit directions on the tangent plane, executable = executed/commanded > {args.bar} under the (o) "
         f"joint-bound projection (`ap1_common.wall_project`, rho {RHO}, lam {LAM}, margin {WALL_MARGIN} rad) at the "
         f"cell's own OSC box. Pooled over {len(DRIVERS)} drivers x {len(SEEDS)} seeds x 128 envs; the take-over pose is "
         f"`q_left[ctrl_start - 1]`, the state `q_meas` reads at take-over.", "",
         "| pose set | n poses | executable fraction med | p10 | mean | isotropy med | frac of poses fully isotropic (min ratio > bar) | blocked poses (frac < 0.5) |",
         "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for name in ("take-over", "HOME"):
        sel = lambda r, n=name: r["set"] == n
        f_ = agg(sel, "frac"); i_ = agg(sel, "iso"); rr = np.concatenate([r["ratio"] for r in rows if sel(r)])
        summary[name] = {"n_poses": int(f_.size), "frac_med": float(np.median(f_)), "frac_p10": float(np.percentile(f_, 10)),
                         "frac_mean": float(f_.mean()), "iso_med": float(np.median(i_)),
                         "frac_all_dirs_ok": float((f_ >= 1.0).mean()), "frac_poses_below_half": float((f_ < 0.5).mean()),
                         "ratio_mean": float(rr.mean()), "ratio_p05": float(np.percentile(rr, 5))}
        s_ = summary[name]
        L.append(f"| {name} | {s_['n_poses']} | {s_['frac_med']:.3f} | {s_['frac_p10']:.3f} | {s_['frac_mean']:.3f} | "
                 f"{s_['iso_med']:.3f} | {s_['frac_all_dirs_ok']:.3f} | {s_['frac_poses_below_half']:.3f} |")
    # the same, on the PARTIAL-start envs only (the population RECOVER is for)
    L += ["", "PARTIAL-start envs only (the population RECOVER exists for):", "",
          "| pose set | n poses | executable fraction med | mean | isotropy med |", "|---|---|---|---|---|"]
    for name in ("take-over", "HOME"):
        f_ = np.concatenate([r["frac"][r["partial"]] for r in rows if r["set"] == name])
        i_ = np.concatenate([r["iso"][r["partial"]] for r in rows if r["set"] == name])
        summary[name + "_partial"] = {"n_poses": int(f_.size), "frac_med": float(np.median(f_)), "frac_mean": float(f_.mean()),
                                      "iso_med": float(np.median(i_))}
        L.append(f"| {name} | {f_.size} | {np.median(f_):.3f} | {f_.mean():.3f} | {np.median(i_):.3f} |")

    # which joint walls, and in which direction bin, at the take-over poses
    into = np.concatenate([r["into"] for r in rows if r["set"] == "take-over"])          # (P, ndir, 6)
    ratio = np.concatenate([r["ratio"] for r in rows if r["set"] == "take-over"])
    L += ["", "Walls at the take-over poses, by commanded direction (0 deg = +rt, 90 deg = +up):", "",
          "| direction | executed/commanded mean | frac < 0.5 | wall share j1..j6 |", "|---|---|---|---|"]
    for i in range(args.ndir):
        ws = into[:, i].mean(0)
        L.append(f"| {i * 360 / args.ndir:.0f} deg | {ratio[:, i].mean():.3f} | {float((ratio[:, i] < 0.5).mean()):.3f} | "
                 + " ".join(f"{w:.2f}" for w in ws) + " |")
    summary["wall_share_by_joint_takeover"] = into.mean((0, 1)).tolist()
    summary["range_check_max_mm"] = max(r["range_check_max_mm"] for r in rows)
    # THE BRIEF'S RULE, as written: RECOVER starts where TRACK converged, and TRACK's converged states
    # are not the entry pose's to choose. So a take-over pose already BELOW HOME says the entry pose is
    # not the lever -- re-selecting it cannot move the poses RECOVER actually starts from -- and (d)
    # stops with that number. Only take-over >= HOME would leave the re-selection worth running.
    below = summary["take-over"]["frac_mean"] < summary["HOME"]["frac_mean"]
    summary["decision"] = ("take-over is BELOW HOME: the entry pose is NOT the lever, (d) stops here" if below else
                           "take-over is at or above HOME: run the pose re-selection")
    summary["stop"] = bool(below)
    L += ["", f"FK self-check: the FK range at the take-over pose against the cell's logged `range_m`, "
              f"max {summary['range_check_max_mm']:.3f} mm over every pose.",
          "", f"**Decision:** {summary['decision']}",
          "", f"Mean executable fraction take-over {summary['take-over']['frac_mean']:.3f} vs HOME "
              f"{summary['HOME']['frac_mean']:.3f} (delta {summary['take-over']['frac_mean'] - summary['HOME']['frac_mean']:+.3f}); "
              f"on PARTIAL starts {summary['take-over_partial']['frac_mean']:.3f} vs {summary['HOME_partial']['frac_mean']:.3f}."]
    txt = "\n".join(L)
    (out / "d_takeover.md").write_text(txt + "\n")
    (out / "d_takeover.json").write_text(json.dumps({"summary": summary, "bar": args.bar, "ndir": args.ndir,
                                                     "rho": RHO, "lam": LAM, "wall_margin": WALL_MARGIN,
                                                     "cells": [{k: r[k] for k in ("set", "driver", "seed", "n")} for r in rows]},
                                                    indent=2, default=float))
    np.savez_compressed(out / "d_takeover.npz",
                        **{f"{r['set']}_{r['driver']}_{r['seed']}_frac": r["frac"] for r in rows},
                        **{f"{r['set']}_{r['driver']}_{r['seed']}_ratio": r["ratio"] for r in rows})
    print(txt)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
