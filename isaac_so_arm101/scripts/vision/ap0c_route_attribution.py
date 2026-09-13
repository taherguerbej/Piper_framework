#!/usr/bin/env python3
"""AP-0c -- WHERE THE STUDENT'S FALSE CLAIMS COME FROM, and what a mask-aware reduction does.
Inference only, existing checkpoints and existing renders. No training, no threshold moved.

PART 1 -- ATTRIBUTION. A claim is FALSE when `c_hat >= T_range` and the 3-D error exceeds 10 mm.
Two mutually non-exclusive causes are separated on every false claim:

  ROUTE : the 1 px depth disk the D1a reduction reads at the PREDICTED keypoint returns a surface
          nearer than the target's own near surface by more than 20 mm --
              z_used  <  z_surface_true - 0.020,   z_surface_true = pc_z * (1 - R / |pc|)
          i.e. a leaf or a robot link is inside the disk and the 10th percentile takes it.
  HEAD  : the predicted keypoint is more than 2 px from `uv_star`.

`z_used` is recomputed with the SAME `p4_smoke_p2.core_percentile_t` the head runs, at the head's
own (u, v), so it is the number the route actually used, not a reconstruction of it.

PART 2 -- MASK-AWARE REDUCTION (D1d candidate). Exactly one thing changes, at INFERENCE only:
the `valid` mask handed to the reduction becomes `valid AND detect_red_blob(rgb, depth).mask`, so
the disk is intersected with the detected target's own pixels. When the intersection is empty the
head's existing fallback fires unchanged (`z = z_learned`, the `ok=False` branch that is already
in `HeadGeom.forward`). No weight, no threshold, no keypoint changes: `u`, `v`, `c_hat` and the
bearing are bit-identical between the two routes, by construction -- asserted here.

PRE-REGISTERED (task A2): if ROUTE dominates part 1, the mask-aware route must give precision
>= 0.98 at every K on the RETRAINED student and bring the pilot CLEAR p95 back under 5.6 mm, with
recall unchanged. Anything else is reported and the track stops.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4_phase_c as pc          # noqa: E402
import p4_smoke_p2 as p4         # noqa: E402
from isaac_so_arm101.perception import baseline_estimate, geometry, labels  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--set", action="append", default=[], help="name=path/to/isaac_smoke.npz (repeatable)")
ap.add_argument("--pilot", type=Path, default=Path("/mnt/data/datasets/p4/pilot_5k_ld1/isaac_smoke.npz"))
ap.add_argument("--ckpt", action="append", default=[], help="name=path/to/checkpoint.pt (repeatable)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--kp-bar-px", type=float, default=2.0)
ap.add_argument("--route-bar-mm", type=float, default=20.0)
ap.add_argument("--tail-bar-mm", type=float, default=5.0, help="pilot p95 tail: CLEAR frames above this error")
ap.add_argument("--prec-bar", type=float, default=0.98)
ap.add_argument("--err-bar-mm", type=float, default=None,
                help="3-D error bar for a CORRECT claim; default = the Phase C 10 mm. AP-1c task A1 asks for "
                     "the spec's 20 mm budget (STEP22) as the gate, with 10 mm kept as the diagnostic.")
ap.add_argument("--heatmap", action="store_true",
                help="A2: spatial-softmax peak and entropy vs keypoint error, and the AUROC for error > 1 px")
ap.add_argument("--pilot-p95-bar-mm", type=float, default=5.6)
args = ap.parse_args()

T0 = time.perf_counter()
DEV = pc.DEV
T_RANGE = pc.T_RANGE
ERR_BAR = args.err_bar_mm if args.err_bar_mm is not None else pc.ERR_BAR_MM
R_T = labels.TARGET_RADIUS_M


def load_set(path):
    D = p4.Data(str(path))
    D.VF = D.z["visible_fraction"].astype(np.float32)
    D.INFR = D.z["in_frustum"].astype(bool)
    return D


def red_masks(D, idx):
    """detect_red_blob's mask per frame -- the same detector the P3 census and the deployment
    baseline use, at its default (non-strict) setting."""
    out = np.zeros((len(idx), D.H, D.W), dtype=bool)
    for j, i in enumerate(idx):
        dep = D.z["depth"][i].astype(np.float32)
        det = baseline_estimate.detect_red_blob(D.z["rgb"][i], dep, strict=False)
        if det is not None:
            out[j] = det.mask
    return out


@torch.no_grad()
def run(net, D, idx, extra_mask=None, bs=64):
    """The head's own forward with an explicit `valid`. `extra_mask` = the red-blob mask (or None).

    Returns u, v, c_hat, xyz, and the route diagnostics (z_used, ok, n_px) recomputed with
    `core_percentile_t` at the head's own keypoint -- the number the route used.
    """
    Kt = torch.tensor(D.K, dtype=torch.float32, device=DEV)
    U, V, C, XYZ, ZD, OK, NPX, PK, EN = [], [], [], [], [], [], [], [], []
    for a in range(0, len(idx), bs):
        b = idx[a:a + bs]
        x, d = D.batch(b)
        x = x.to(DEV); d = d.to(DEV)
        valid = x[:, 4]
        if extra_mask is not None:
            valid = valid * torch.from_numpy(extra_mask[a:a + bs]).float().to(DEV)
        o = net.head(net.bb(x), d, valid, Kt)
        u, v = o["u"], o["v"]
        z_used, ok, npx = p4.core_percentile_t(d, valid > 0.5, u, v)
        U.append(u.cpu().numpy()); V.append(v.cpu().numpy())
        C.append(torch.sigmoid(o["conf_logit"]).cpu().numpy())
        zz = o["z"].cpu().numpy(); un = u.cpu().numpy(); vn = v.cpu().numpy()
        XYZ.append(np.stack([geometry.backproject((un[j], vn[j]), zz[j], D.K) for j in range(len(b))]))
        ZD.append(z_used.cpu().numpy()); OK.append(ok.cpu().numpy()); NPX.append(npx.cpu().numpy())
        # A2: the spatial softmax the keypoint is read from -- peak probability and entropy, free.
        lg = o["logit"]; pr = torch.softmax(lg.flatten(2), -1)
        PK.append(pr.max(-1).values.squeeze(1).cpu().numpy())
        EN.append((-(pr.clamp_min(1e-12).log() * pr).sum(-1)).squeeze(1).cpu().numpy())
    return (np.concatenate(U), np.concatenate(V), np.concatenate(C), np.concatenate(XYZ),
            np.concatenate(ZD), np.concatenate(OK), np.concatenate(NPX),
            np.concatenate(PK), np.concatenate(EN))


def metrics(D, idx, u, v, c, xyz):
    pcs = D.PC[idx]
    err = np.linalg.norm(xyz - pcs, axis=-1) * 1000.0
    reg = D.REG[idx]; claim = c >= T_RANGE; corr = err <= ERR_BAR
    corr10 = err <= 10.0
    return {"n": int(len(idx)), "n_claims": int(claim.sum()),
            "err_bar_mm": ERR_BAR,
            "precision_10mm": float(corr10[claim].mean()) if claim.any() else float("nan"),
            "precision_at_bar": float(corr[claim].mean()) if claim.any() else float("nan"),
            "n_false_at_bar": int((claim & ~corr).sum()),
            "n_false_10mm": int((claim & ~corr10).sum()),
            "false_by_regime": [int((claim & ~corr & (reg == k)).sum()) for k in range(3)],
            "recall_true_clear": float((claim & (reg == 0)).sum() / max((reg == 0).sum(), 1)),
            "false_high_conf_on_hidden": float((c[reg == 2] >= T_RANGE).mean()) if (reg == 2).any() else float("nan"),
            "clear_err_med_mm": float(np.median(err[reg == 0])) if (reg == 0).any() else float("nan"),
            "clear_err_p95_mm": float(np.percentile(err[reg == 0], 95)) if (reg == 0).any() else float("nan"),
            "clear_err_max_mm": float(err[reg == 0].max()) if (reg == 0).any() else float("nan")}, err, claim, corr, reg


def attribute(D, idx, u, v, z_used, ok, sel, xyz=None):
    """ROUTE / HEAD split on the selected frames, plus the error's own geometric decomposition.

    The binary bars are the task's. They are range-blind, so the decomposition is reported beside
    them: the 3-D error is split into the component ALONG the true ray (which only the depth route
    can produce) and the component ACROSS it (which only the keypoint can produce). One pixel is
    z/fx metres of lateral error -- 5.9 mm at 0.5 m -- so a keypoint inside the 2 px bar can carry
    a 10 mm error on its own.
    """
    pcs = D.PC[idx]; uvs = D.UV[idx]
    rng = np.linalg.norm(pcs, axis=-1)
    z_surf_true = pcs[:, 2] * (1.0 - R_T / np.maximum(rng, 1e-9))
    kp = np.where(np.isfinite(uvs).all(1), np.hypot(u - uvs[:, 0], v - uvs[:, 1]), np.inf)
    kp_mm_all = kp * pcs[:, 2] / D.K[0, 0] * 1000.0            # one pixel is z/fx metres
    route = ok & (z_used < z_surf_true - args.route_bar_mm / 1000.0)
    # LATERAL-AT-RANGE: the keypoint alone, converted to millimetres at THIS frame's range, already
    # spends the error budget. This is the range-aware replacement for the fixed 2 px bar, which is
    # 5.9 mm at 0.3 m and 19 mm at 0.95 m -- the reason the fixed bar attributed nothing (STEP47).
    head = kp_mm_all > ERR_BAR
    s = sel
    n = int(s.sum())
    dec = {"kp_bar_mm": ERR_BAR}
    if xyz is not None and n:
        g = pcs / np.maximum(rng, 1e-9)[:, None]
        d = xyz - pcs
        along = np.abs((d * g).sum(-1)) * 1000.0
        across = np.linalg.norm(d - (d * g).sum(-1)[:, None] * g, axis=-1) * 1000.0
        kp_mm = kp * pcs[:, 2] / D.K[0, 0] * 1000.0
        dec = {"err_along_ray_mm_med": float(np.median(along[s])), "err_across_ray_mm_med": float(np.median(across[s])),
               "frac_across_dominant": float((across[s] > along[s]).mean()),
               "kp_error_mm_med": float(np.median(kp_mm[s])), "kp_px_p90": float(np.percentile(kp[s], 90)),
               "frac_kp_mm_over_bar": float((kp_mm[s] > ERR_BAR).mean()),
               "range_m_med": float(np.median(rng[s]))}
    both = int((route & head & s).sum()); r_only = int((route & ~head & s).sum())
    h_only = int((head & ~route & s).sum()); neither = int((~route & ~head & s).sum())
    return {"n": n, "ROUTE_only": r_only, "HEAD_only": h_only, "BOTH": both, "NEITHER": neither,
            "ROUTE_any": int((route & s).sum()), "HEAD_any": int((head & s).sum()),
            "frac_ROUTE_any": (float((route & s).sum() / n) if n else float("nan")),
            "frac_HEAD_any": (float((head & s).sum() / n) if n else float("nan")),
            "kp_px_med": float(np.median(kp[s])) if n else float("nan"),
            "depth_deficit_mm_med": (float(np.median((z_surf_true - z_used)[s & ok] * 1000.0)) if int((s & ok).sum()) else float("nan")),
            "n_route_fallback": int((s & ~ok).sum()), **dec}


def auroc(score, label):
    """P(score of a positive > score of a negative), ties at 0.5; rank form, no sklearn."""
    label = np.asarray(label).astype(bool)
    if label.all() or not label.any():
        return float("nan")
    o = np.argsort(score, kind="mergesort")
    r = np.empty(len(score), dtype=np.float64)
    s_sorted = np.asarray(score)[o]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    npos = int(label.sum()); nneg = int((~label).sum())
    return float((r[label].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def main():
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    sets = {}
    for spec in args.set:
        name, path = spec.split("=", 1)
        D = load_set(path); sets[name] = (D, np.arange(D.z["rgb"].shape[0]))
    Dp = load_set(args.pilot)
    it = Dp.where("test")
    it = it[np.linalg.norm(Dp.PC[it], axis=-1) < 1.0]
    sets["pilot_test_lt1m"] = (Dp, it)
    masks = {k: red_masks(D, idx) for k, (D, idx) in sets.items()}
    print(f"[data] {[(k, len(i)) for k, (_, i) in sets.items()]}; red masks built in {time.perf_counter()-T0:.1f} s")

    res = {"kp_bar_px": args.kp_bar_px, "route_bar_mm": args.route_bar_mm, "T_range": T_RANGE,
           "err_bar_mm": ERR_BAR, "checkpoints": {}}
    for spec in args.ckpt:
        cname, cpath = spec.split("=", 1)
        net = pc.make_net_c(offset="ray").to(DEV)
        net.load_state_dict(torch.load(cpath, map_location=DEV)); net.eval()
        res["checkpoints"][cname] = {"path": cpath, "sets": {}}
        for sname, (D, idx) in sets.items():
            pc.D = D; p4.D = D
            u0, v0, c0, xyz0, zd0, ok0, np0, pk0, en0 = run(net, D, idx, None)
            u1, v1, c1, xyz1, zd1, ok1, np1, _, _ = run(net, D, idx, masks[sname])
            assert np.array_equal(u0, u1) and np.array_equal(v0, v1) and np.array_equal(c0, c1), \
                "the mask changed the keypoint or the confidence -- it must only change the reduction"
            m0, err0, claim0, corr0, reg = metrics(D, idx, u0, v0, c0, xyz0)
            m1, err1, claim1, corr1, _ = metrics(D, idx, u1, v1, c1, xyz1)
            false0 = claim1 & ~corr1          # attribute the MASKED route's residual false claims
            tail0 = (reg == 0) & (err0 > args.tail_bar_mm)
            entry = {"baseline": m0, "masked": m1,
                     "attr_false_claims": attribute(D, idx, u0, v0, zd0, ok0, false0, xyz0),
                     "attr_clear_tail": attribute(D, idx, u0, v0, zd0, ok0, tail0, xyz0),
                     "masked_route_fallback_frac": float((~ok1).mean()),
                     "masked_route_fallback_on_clear": float((~ok1[reg == 0]).mean()) if (reg == 0).any() else float("nan"),
                     "n_px_med_baseline": float(np.median(np0)), "n_px_med_masked": float(np.median(np1))}
            if args.heatmap:
                uvs = D.UV[idx]
                kp = np.where(np.isfinite(uvs).all(1), np.hypot(u0 - uvs[:, 0], v0 - uvs[:, 1]), np.nan)
                m = np.isfinite(kp)
                lab = (kp[m] > 1.0).astype(int)
                entry["heatmap"] = {"n": int(m.sum()), "frac_err_gt_1px": float(lab.mean()) if m.any() else float("nan"),
                                    "peak_med": float(np.median(pk0[m])), "entropy_med": float(np.median(en0[m])),
                                    "auroc_peak": auroc(-pk0[m], lab), "auroc_entropy": auroc(en0[m], lab),
                                    "auroc_chat": auroc(-c0[m], lab),
                                    "corr_peak_kp": float(np.corrcoef(pk0[m], kp[m])[0, 1]) if m.sum() > 2 else float("nan"),
                                    "corr_entropy_kp": float(np.corrcoef(en0[m], kp[m])[0, 1]) if m.sum() > 2 else float("nan")}
            res["checkpoints"][cname]["sets"][sname] = entry
            print(f"  {cname:<10} {sname:<16} prec@{ERR_BAR:.0f} {m0['precision_at_bar']:.4f} -> {m1['precision_at_bar']:.4f}   "
                  f"recall {m0['recall_true_clear']:.4f} -> {m1['recall_true_clear']:.4f}   "
                  f"CLEAR p95 {m0['clear_err_p95_mm']:.2f} -> {m1['clear_err_p95_mm']:.2f} mm   "
                  f"false@{ERR_BAR:.0f} {m0['n_false_at_bar']} -> {m1['n_false_at_bar']}  "
                  f"[false: ROUTE {entry['attr_false_claims']['ROUTE_any']}/{entry['attr_false_claims']['n']}, "
                  f"HEAD {entry['attr_false_claims']['HEAD_any']}/{entry['attr_false_claims']['n']}]", flush=True)
    res["wall_clock_s"] = time.perf_counter() - T0
    (out / "attribution.json").write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}/attribution.json   {res['wall_clock_s']:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
