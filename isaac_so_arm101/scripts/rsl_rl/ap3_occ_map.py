#!/usr/bin/env python3
"""STEP52 (g): the occluder-direction map, VALIDATED against the true leaf geometry.

    AP1_ELEM_BUDGET=4000000 env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap3_occ_map.py \\
        --cells 'p3_results/ap3/stop/true_vf_seed*' --out p3_results/ap3/g_occmap --device cuda

THE ESTIMATE, logged online by the adapter (`occ_sector`, `vf_hat_observables`): of the pixels whose
ray meets the sphere at the CLAIMED point, those whose depth buffer is nearer than that sphere by more
than the label's tolerance, histogrammed into 8 sectors of the (rt, up) tangent basis at the CLAIMED
ray, projected into the image. Nothing privileged enters it.

THE TRUTH, computed here: each leaf disc's own occluding pixel count -- n_visible with no discs minus
n_visible with that disc alone, the label evaluator's own counts -- and its centre's direction in the
same tangent basis at the TRUE ray. The truth direction is the count-weighted circular mean.

SCORED on PARTIAL frames that are LIVE (keypoint >= 20 px from the border) and where both sides have
something to say (the estimate found occluding pixels, the truth has an occluding disc):
  * within 22.5 deg -- the SAME sector. Bar: >= 0.85 of scored frames.
  * within 45 deg reported beside it (that is the correct sector OR a neighbour, 3 of 8).
  * coverage: the share of PARTIAL frames that could be scored, with the exclusions counted.

A PASS puts the map in the observation of the history+map arm of Stage 1's ablation. It does NOT make
it required -- the ablation decides whether it helps recovery, which correlation with the leaves cannot.
"""
from __future__ import annotations

import argparse
import glob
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
from ap3_map import N_RESET_DRAWS, OCC_SEED_STREAM  # noqa: E402
from isaac_so_arm101.perception import geometry as _pgeo, occluders  # noqa: E402

N_SECTOR = 8
SECTOR_DEG = 360.0 / N_SECTOR


def true_sector_hist(c_true, dc, dn, dr, cam, rt_c, up_c):
    """The PIXEL-EXACT truth: the analytic occluded pixels of the true silhouette, histogrammed into the
    same sectors as the estimate. Same rays, same hit test, same tolerance as the label rule — this is
    what the depth-buffer estimator would see if the depth buffer and the claim were both perfect, so
    comparing against it isolates the ESTIMATOR from the disc-centre proxy the brief prescribes."""
    fx, fy, cx, cy, W, H, _ = cam
    dev = c_true.device
    dx = ((torch.arange(int(W), device=dev, dtype=torch.float64) + 0.5 - cx) / fx)[None, None, :]
    dy = ((torch.arange(int(H), device=dev, dtype=torch.float64) + 0.5 - cy) / fy)[None, :, None]
    dd = dx * dx + dy * dy + 1.0
    c = c_true
    dcp = dx * c[:, 0, None, None] + dy * c[:, 1, None, None] + c[:, 2, None, None]
    cc = (c * c).sum(1) - C.R_T * C.R_T
    disc = dcp * dcp - dd * cc[:, None, None]
    t_s = (dcp - torch.sqrt(disc.clamp(min=0.0))) / dd
    hit = (disc > 0.0) & (t_s > 0.0)
    nearer = torch.zeros_like(hit)
    for k in range(dc.shape[1]):
        cd = dc[:, k, :]; nd = dn[:, k, :]; rd = dr[:, k]
        den = dx * nd[:, 0, None, None] + dy * nd[:, 1, None, None] + nd[:, 2, None, None]
        num = (cd * nd).sum(1)
        safe = den.abs() > 1e-12
        td = torch.where(safe, num[:, None, None] / torch.where(safe, den, torch.ones_like(den)),
                         torch.full_like(den, float("inf")))
        px = dx * td - cd[:, 0, None, None]; py = dy * td - cd[:, 1, None, None]; pz = td - cd[:, 2, None, None]
        hd = torch.isfinite(td) & (td > 0.0) & ((px * px + py * py + pz * pz) <= (rd * rd)[:, None, None])
        nearer = nearer | (hd & ((t_s - td) > C.TOL))
    occ = hit & nearer
    ox = dx - (c[:, 0] / c[:, 2].clamp(min=1e-9))[:, None, None]
    oy = dy - (c[:, 1] / c[:, 2].clamp(min=1e-9))[:, None, None]
    a = ox * rt_c[:, 0, None, None] + oy * rt_c[:, 1, None, None]
    b = ox * up_c[:, 0, None, None] + oy * up_c[:, 1, None, None]
    sec = torch.floor((torch.atan2(b, a) % (2 * math.pi)) / (2 * math.pi / N_SECTOR)).long().clamp(0, N_SECTOR - 1)
    hist = torch.zeros(c.shape[0], N_SECTOR, dtype=torch.float64, device=dev)
    hist.scatter_add_(1, sec.reshape(c.shape[0], -1), occ.reshape(c.shape[0], -1).double())
    return hist


def circ_mean(ang, w, axis=-1):
    """Weighted circular mean of angles (rad)."""
    s = (np.sin(ang) * w).sum(axis); c = (np.cos(ang) * w).sum(axis)
    return np.arctan2(s, c), np.hypot(s, c)


def ang_diff_deg(a, b):
    d = np.rad2deg(np.abs(np.arctan2(np.sin(a - b), np.cos(a - b))))
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, help="glob of cell directories (adapter.npz + ap2.npz)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stride", type=int, default=10, help="score every Nth control step")
    ap.add_argument("--leaf-k", type=int, default=3)
    ap.add_argument("--supersample", type=int, default=1, help="1 = the label's own raster, as the depth buffer is")
    ap.add_argument("--border-px", type=float, default=20.0)
    args = ap.parse_args()
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    SS = args.supersample
    CAM = (C.CAM1[0] * SS, C.CAM1[1] * SS, C.CAM1[2] * SS, C.CAM1[3] * SS, C.W_IMG * SS, C.H_IMG * SS, C.PAD * SS)
    cells = sorted(Path(p) for p in glob.glob(args.cells))
    cells = [c for c in cells if (c / "adapter.npz").exists()]
    if not cells:
        raise SystemExit(f"no cells matching {args.cells}")

    rows = []
    for cell in cells:
        a = np.load(cell / "adapter.npz"); z = np.load(cell / "ap2.npz")
        if "occ_sector" not in a:
            raise SystemExit(f"{cell} has no occ_sector -- it was not run with a vf_hat_diag student spec")
        seed = int(json.loads((cell / "ap1_osc.json").read_text())["seed"])
        i0 = int(z["ctrl_start"]); T, N = a["c_hat"].shape
        VF = z["vf"][i0:i0 + T]
        tgt = z["target_root"]
        # the episode's leaves, root frame (the ap3_map reconstruction, checked there against logged vf)
        dcw = np.zeros((N, args.leaf_k, 3)); dnw = np.zeros((N, args.leaf_k, 3)); drw = np.zeros((N, args.leaf_k))
        for n in range(N):
            rng = np.random.default_rng(np.random.SeedSequence([seed, OCC_SEED_STREAM, n]))
            for _ in range(N_RESET_DRAWS):
                d = occluders.sample_leaf_discs(rng, np.zeros(3), occluders.LEAF_K_MAX)[: args.leaf_k]
            dcw[n] = np.stack([x.centre for x in d]) + tgt[n]
            dnw[n] = np.stack([x.normal for x in d]); drw[n] = [x.radius_m for x in d]
        dcw_t = torch.tensor(dcw, device=dev); dnw_t = torch.tensor(dnw, device=dev); drw_t = torch.tensor(drw, device=dev)

        for t in range(0, T, args.stride):
            vf = VF[t]
            part = (vf > 0.10) & (vf < 0.90)
            live = a["border_px"][t] >= args.border_px
            sel = np.nonzero(part)[0]
            if sel.size == 0:
                continue
            op = torch.tensor(a["opt_pos_root"][t][sel].astype(np.float64), device=dev)
            Rq = np.stack([_pgeo.quat_wxyz_to_matrix(q) for q in a["opt_quat_w"][t][sel].astype(np.float64)])
            Rm = torch.tensor(Rq, device=dev)
            RT = Rm.transpose(-1, -2)
            c_true = torch.tensor(a["p_cam_true"][t][sel].astype(np.float64), device=dev)
            dc = torch.einsum("bij,bkj->bki", RT, dcw_t[sel] - op[:, None, :])
            dn = torch.einsum("bij,bkj->bki", RT, dnw_t[sel])
            dr = drw_t[sel]
            B, K = dc.shape[0], dc.shape[1]
            zero = torch.zeros(B, 1, 3, dtype=torch.float64, device=dev)
            zn = zero.clone(); zn[..., 2] = 1.0
            zr = torch.zeros(B, 1, dtype=torch.float64, device=dev)
            nv0 = C.vf_perenv(c_true, zero, zn, zr, CAM, dtype=torch.float32)[1]           # visible with no discs
            occ_px = np.zeros((B, K))
            for k in range(K):
                nvk = C.vf_perenv(c_true, dc[:, k:k + 1], dn[:, k:k + 1], dr[:, k:k + 1], CAM, dtype=torch.float32)[1]
                occ_px[:, k] = (nv0 - nvk).clamp(min=0).cpu().numpy()
            # the TRUE direction of each disc, in the tangent basis at the TRUE ray
            fh_c = c_true / c_true.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            fh_w = torch.einsum("bij,bj->bi", Rm, fh_c)
            rt_w, up_w = C.tangent_basis(fh_w)
            rt_c = torch.einsum("bji,bj->bi", Rm, rt_w); up_c = torch.einsum("bji,bj->bi", Rm, up_w)
            fx, fy = CAM[0] / SS, CAM[1] / SS
            ct = c_true.cpu().numpy(); dcn = dc.cpu().numpy()
            rtn = rt_c.cpu().numpy(); upn = up_c.cpu().numpy()
            ox = dcn[..., 0] / np.maximum(dcn[..., 2], 1e-9) - (ct[:, 0] / np.maximum(ct[:, 2], 1e-9))[:, None]
            oy = dcn[..., 1] / np.maximum(dcn[..., 2], 1e-9) - (ct[:, 1] / np.maximum(ct[:, 2], 1e-9))[:, None]
            ang_true = np.arctan2(ox * upn[:, None, 0] + oy * upn[:, None, 1],
                                  ox * rtn[:, None, 0] + oy * rtn[:, None, 1])
            th_true, conc = circ_mean(ang_true, occ_px, axis=1)
            # the pixel-exact truth, in the same sectors as the estimate
            Ht = true_sector_hist(c_true, dc, dn, dr, (C.CAM1[0], C.CAM1[1], C.CAM1[2], C.CAM1[3],
                                                       C.W_IMG, C.H_IMG, C.PAD),
                                  rt_c, up_c).cpu().numpy()
            centres_ = (np.arange(N_SECTOR) + 0.5) * (2 * math.pi / N_SECTOR)
            th_px = centres_[Ht.argmax(1)]
            # the ESTIMATE: the logged sector histogram
            H = a["occ_sector"][t][sel].astype(np.float64)                                  # (B, 8)
            centres = (np.arange(N_SECTOR) + 0.5) * (2 * math.pi / N_SECTOR)
            th_est_arg = centres[H.argmax(1)]
            th_est_cm, _ = circ_mean(np.broadcast_to(centres, H.shape), H, axis=1)
            ok = (H.sum(1) > 0) & (occ_px.sum(1) > 0) & live[sel]
            rows.append({"cell": cell.name, "t": t, "env": sel, "scored": ok,
                         "d_px": ang_diff_deg(th_est_arg, th_px), "n_px_truth": Ht.sum(1),
                         "d_arg": ang_diff_deg(th_est_arg, th_true), "d_cm": ang_diff_deg(th_est_cm, th_true),
                         "n_partial": int(sel.size), "n_live": int(live[sel].sum()),
                         "n_est_empty": int((H.sum(1) == 0).sum()), "n_truth_empty": int((occ_px.sum(1) == 0).sum()),
                         "vf": vf[sel], "occ_n": H.sum(1), "occ_true": occ_px.sum(1)})
        print(f"  {cell.name}: {sum(r['n_partial'] for r in rows if r['cell'] == cell.name)} PARTIAL frame-envs "
              f"at stride {args.stride}", flush=True)

    d_arg = np.concatenate([r["d_arg"][r["scored"]] for r in rows]) if rows else np.array([])
    d_cm = np.concatenate([r["d_cm"][r["scored"]] for r in rows]) if rows else np.array([])
    okpx = [r["scored"] & (r["n_px_truth"] > 0) for r in rows]
    d_px = np.concatenate([r["d_px"][m] for r, m in zip(rows, okpx)]) if rows else np.array([])
    n_part = sum(r["n_partial"] for r in rows); n_scored = int(sum(r["scored"].sum() for r in rows))
    s = {"n_partial_frames": n_part, "n_scored": n_scored, "coverage": n_scored / max(n_part, 1),
         "n_not_live": n_part - sum(r["n_live"] for r in rows),
         "n_estimate_empty": sum(r["n_est_empty"] for r in rows), "n_truth_empty": sum(r["n_truth_empty"] for r in rows),
         "within_22p5_argmax": float((d_arg <= 22.5).mean()) if d_arg.size else float("nan"),
         "within_45_argmax": float((d_arg <= 45.0).mean()) if d_arg.size else float("nan"),
         "within_22p5_circmean": float((d_cm <= 22.5).mean()) if d_cm.size else float("nan"),
         "within_45_circmean": float((d_cm <= 45.0).mean()) if d_cm.size else float("nan"),
         "err_deg_med": float(np.median(d_arg)) if d_arg.size else float("nan"),
         "err_deg_p90": float(np.percentile(d_arg, 90)) if d_arg.size else float("nan"),
         "n_scored_pixel": int(d_px.size),
         "within_22p5_pixel": float((d_px <= 22.5).mean()) if d_px.size else float("nan"),
         "within_45_pixel": float((d_px <= 45.0).mean()) if d_px.size else float("nan"),
         "err_deg_med_pixel": float(np.median(d_px)) if d_px.size else float("nan"),
         "err_deg_p90_pixel": float(np.percentile(d_px, 90)) if d_px.size else float("nan"),
         "bar": 0.85, "stride": args.stride}
    s["pass"] = bool(s["within_22p5_argmax"] >= s["bar"])
    s["pass_pixel"] = bool(s["within_22p5_pixel"] >= s["bar"])
    L = ["### (g) the occluder-direction map, against the true leaf geometry", "",
         f"{len(cells)} cells, every {args.stride}th control step. {n_part} PARTIAL frame-envs; {n_scored} scored "
         f"(coverage {s['coverage']:.3f}). Excluded: {s['n_not_live']} not LIVE (keypoint < {args.border_px:.0f} px "
         f"from the border), {s['n_estimate_empty']} with no occluding pixels found in the claimed footprint, "
         f"{s['n_truth_empty']} where no leaf occludes the true silhouette.", "",
         "| estimator | within 22.5 deg (same sector) | within 45 deg | error med | p90 | bar 0.85 |",
         "|---|---|---|---|---|---|",
         f"| argmax sector, vs the brief's truth (disc centres) | {s['within_22p5_argmax']:.3f} | {s['within_45_argmax']:.3f} | "
         f"{s['err_deg_med']:.1f} deg | {s['err_deg_p90']:.1f} deg | {'PASS' if s['pass'] else 'FAIL'} |",
         f"| count-weighted circular mean, same truth | {s['within_22p5_circmean']:.3f} | {s['within_45_circmean']:.3f} | – | – | – |",
         f"| argmax sector, vs the PIXEL-EXACT truth | {s['within_22p5_pixel']:.3f} | {s['within_45_pixel']:.3f} | "
         f"{s['err_deg_med_pixel']:.1f} deg | {s['err_deg_p90_pixel']:.1f} deg | "
         f"{'PASS' if s['pass_pixel'] else 'FAIL'} |",
         "", "The brief's truth is each disc's CENTRE, weighted by its occluding pixel count. A disc that clips the "
             "silhouette edge occludes far from its centre, so that proxy and the estimator can disagree while the "
             "estimator is right; the pixel-exact row is the same statistic computed from the true geometry instead of "
             "the depth buffer, and it is the one that isolates the ESTIMATOR.",
         ""]
    # is the map reliable when it has enough pixels to speak with? (the argmax of a 3-pixel histogram is noise)
    occn = np.concatenate([r["occ_n"][m] for r, m in zip(rows, okpx)]) if rows else np.array([])
    vf_s = np.concatenate([r["vf"][m] for r, m in zip(rows, okpx)]) if rows else np.array([])
    if d_px.size:
        L += ["| occluding pixels found | n | within 22.5 deg (pixel-exact truth) | within 45 deg | median true vf |",
              "|---|---|---|---|---|"]
        bins = [(0, 5), (5, 20), (20, 50), (50, 10 ** 9)]
        by = {}
        for lo, hi in bins:
            m = (occn >= lo) & (occn < hi)
            if not m.any():
                continue
            by[f"[{lo},{hi})"] = {"n": int(m.sum()), "within_22p5": float((d_px[m] <= 22.5).mean()),
                                  "within_45": float((d_px[m] <= 45.0).mean()), "vf_med": float(np.median(vf_s[m]))}
            e = by[f"[{lo},{hi})"]
            L.append(f"| {lo}–{hi if hi < 10 ** 9 else '∞'} px | {e['n']} | {e['within_22p5']:.3f} | "
                     f"{e['within_45']:.3f} | {e['vf_med']:.2f} |")
        s["by_occ_n"] = by
    L += ["", "A PASS puts the map into the observation of the history+map arm of Stage 1's ablation; it does not make "
              "it required. The ablation decides whether it helps recovery — correlation with the leaves cannot."]
    txt = "\n".join(L)
    (out / "g_occmap.md").write_text(txt + "\n")
    (out / "g_occmap.json").write_text(json.dumps(s, indent=2, default=float))
    np.savez_compressed(out / "g_occmap.npz", d_arg=d_arg, d_cm=d_cm)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
