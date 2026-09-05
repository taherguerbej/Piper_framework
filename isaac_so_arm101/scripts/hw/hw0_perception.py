"""HW-0 -- perception on the real rig, arms PARKED. Runs on a SAVED capture; the rig session is capture only.

Capture format (`--capture cap.npz`): rgb (N,H0,W0,3) uint8 (the ZED colour image as published), depth
(N,H0,W0) float32 metres (depth_registered, NaN/0 = invalid), K (3,3) camera_info intrinsics at (W0,H0),
pos_id (N,) int. `--positions positions.csv`: pos_id,x_m,y_m,z_m,occluder (ruler position of the sphere
CENTRE in the base-plate frame to +-2 mm; occluder = nominal paper coverage 0/0.25/0.5/0.75).
`--T-base-cam T.npy` (4x4, from collect_handeye.py) or the URDF nominal at the left HOME pose.

  1. K / resize: scale-to-width 224 (480x270 -> 224x126 EXACTLY, no pad, no crop), effective K vs
     `labels.default_intrinsics(224,126)`; option (a) `--shift-rows auto` translates the frame by the
     integer row offset so the principal point lands on the trained cy = 63.
  2. (hand-eye is collect_handeye.py's; this script only CONSUMES its T)
  3. O6: per position, temporal depth sigma on the target, reductions core_percentile / core_median /
     centre_pixel at the GT keypoint, range error vs the ruler, per method.
  4. The student on live frames: keypoint / bearing / range error, c_hat, claim precision @10 mm, the
     >10 mm tail named; occluder positions: c_hat and claim rate vs measured coverage.
  5. Contact sheets per position, overlays as in sim (white + GT, gold + student).

`--synthetic-from-pilot` fabricates a capture from the 224x126 pilot npz (upscaled to 480x270) so the
code path runs end to end WITHOUT a rig; its outputs are labelled SYNTHETIC and are not results.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "vision")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from isaac_so_arm101.perception import baseline_estimate, depth_reduce, geometry, labels  # noqa: E402
from isaac_so_arm101.perception.fk import left_base_to_link6  # noqa: E402

W, H = labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT           # 224 x 126
K_SIM = labels.default_intrinsics(W, H)
R_OFF = labels.TARGET_RADIUS_M
HOME_K1 = (-1.4639, 0.2013, -0.2473, -1.2020, -0.7802, -0.3420)   # V3.1 (g)
LEFT_BASE = np.array([0.0, 0.15, 0.0])
METHODS = (depth_reduce.METHOD_CORE_PERCENTILE, depth_reduce.METHOD_CORE_MEDIAN, depth_reduce.METHOD_CENTRE_PIXEL)


# ------------------------------------------------------------------ 1. resize / K
def resize_to_student(rgb, depth, K, shift_rows=0):
    """Scale-to-WIDTH 224 (uniform), then pad/crop rows to 126 symmetrically (a no-op for 16:9), then
    an optional integer vertical shift (option (a)). Returns rgb (H,W,3) uint8, depth (H,W) m, K_eff."""
    from PIL import Image
    H0, W0 = depth.shape
    s = W / W0
    h_s = int(round(H0 * s))
    rgb_s = np.asarray(Image.fromarray(rgb).resize((W, h_s), Image.BILINEAR))
    d = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype(np.float32)
    dep_s = np.asarray(Image.fromarray(d).resize((W, h_s), Image.NEAREST))      # depth: NEAREST, never blend edges
    K_eff = K.copy().astype(np.float64); K_eff[:2] *= s
    pad = H - h_s
    if pad > 0:
        top = pad // 2
        rgb_s = np.pad(rgb_s, ((top, pad - top), (0, 0), (0, 0))); dep_s = np.pad(dep_s, ((top, pad - top), (0, 0)))
        K_eff[1, 2] += top; op = f"pad {pad} rows"
    elif pad < 0:
        top = (-pad) // 2
        rgb_s = rgb_s[top:top + H]; dep_s = dep_s[top:top + H]; K_eff[1, 2] -= top; op = f"crop {-pad} rows"
    else:
        op = "none (16:9 both)"
    if shift_rows:
        rgb_s = np.roll(rgb_s, -shift_rows, 0); dep_s = np.roll(dep_s, -shift_rows, 0)
        if shift_rows > 0: rgb_s[-shift_rows:] = 0; dep_s[-shift_rows:] = 0
        else: rgb_s[:-shift_rows] = 0; dep_s[:-shift_rows] = 0
        K_eff[1, 2] -= shift_rows
    return rgb_s, dep_s, K_eff, op


def k_check(K0, W0, H0, shift):
    s = W / W0; K_eff = K0.copy(); K_eff[:2] *= s; K_eff[1, 2] -= shift
    d = np.abs(K_eff - K_SIM)
    return {"K_camera_info": K0.tolist(), "scale": s, "K_effective_224x126": K_eff.tolist(), "K_student_trained": K_SIM.tolist(),
            "d_fx": float(d[0, 0]), "d_fy": float(d[1, 1]), "d_cx_px": float(d[0, 2]), "d_cy_px": float(d[1, 2]),
            "pass_1e-3_fx": bool(d[0, 0] <= 1e-3), "pass_1e-3_cy": bool(d[1, 2] <= 1e-3), "shift_rows_applied": int(shift),
            "rows_after_scale": int(round(H0 * s)), "pad_or_crop": ("none" if int(round(H0 * s)) == H else ("pad" if round(H0 * s) < H else "crop"))}


# ------------------------------------------------------------------ frames
def T_base_cam_nominal():
    T = np.eye(4); T[:3, 3] = LEFT_BASE
    return T @ left_base_to_link6(np.array(HOME_K1)) @ geometry.T_link6_optical()


def load_positions(path):
    P = {}
    for r in csv.DictReader(open(path)):
        P[int(r["pos_id"])] = {"p_base": np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])]), "occluder": float(r.get("occluder", 0) or 0)}
    return P


def student():
    import torch, p4_phase_c as pc
    net = pc.make_net_c(offset="ray").to(pc.DEV)
    net.load_state_dict(torch.load(str(ROOT / "p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt"), map_location=pc.DEV)); net.eval()
    def predict(rgb_u8, dep, K):
        with torch.no_grad():
            rgb = torch.tensor(rgb_u8, device=pc.DEV).float() / 255.0; d = torch.tensor(dep, device=pc.DEV).float()
            valid = torch.isfinite(d) & (d > 0.01) & (d < 20.0); d = torch.where(valid, d, torch.zeros_like(d))
            dn = ((d.clamp(0.10, 2.00) - 0.10) / 1.90) * valid
            x = torch.cat([rgb.permute(0, 3, 1, 2), dn[:, None], valid.float()[:, None]], 1)
            Kt = torch.tensor(K, dtype=torch.float32, device=pc.DEV)
            o = net(x, d, Kt); p = pc.p4.backproject_t(o["u"], o["v"], o["z"], Kt)
            return o["u"].cpu().numpy(), o["v"].cpu().numpy(), torch.sigmoid(o["conf_logit"]).flatten().cpu().numpy(), p.cpu().numpy()
    return predict


def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("--capture"); P.add_argument("--positions"); P.add_argument("--T-base-cam", default=None)
    P.add_argument("--out", required=True); P.add_argument("--shift-rows", default="0", help="integer, or 'auto' = round(cy_eff - 63)")
    P.add_argument("--synthetic-from-pilot", default=None, help="pilot npz -> fabricated 480x270 capture (SMOKE ONLY)")
    P.add_argument("--n-synth", type=int, default=6)
    a = P.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = {"synthetic": a.synthetic_from_pilot is not None}
    if a.synthetic_from_pilot:
        # SMOKE: pilot frames upscaled to 480x270; ruler positions derived from the pilot's own labels through the nominal T.
        from PIL import Image
        z = np.load(a.synthetic_from_pilot); man = list(csv.DictReader(open(Path(a.synthetic_from_pilot).parent / "manifest.csv")))
        ok = [i for i, r in enumerate(man) if r["regime_name"] == "CLEAR" and r["has_occluder"] in ("False", "0") and 0.3 <= float(r["range_m"]) <= 1.0]
        rng = np.random.default_rng(0); sel = sorted(rng.choice(ok, size=a.n_synth, replace=False).tolist())
        rgb = np.stack([np.asarray(Image.fromarray(z["rgb"][i]).resize((480, 270), Image.NEAREST)) for i in sel])
        dep = np.stack([np.asarray(Image.fromarray(z["depth"][i].astype(np.float32)).resize((480, 270), Image.NEAREST)) for i in sel])
        K0 = z["K"].astype(np.float64).copy(); K0[:2] *= 480 / 224
        rgb = np.repeat(rgb, 5, 0); dep = np.repeat(dep, 5, 0); pos_id = np.repeat(np.arange(a.n_synth), 5)
        T = T_base_cam_nominal()
        positions = {k: {"p_base": geometry.transform_point(T, z["point_cam_star"][i].astype(np.float64)), "occluder": 0.0} for k, i in enumerate(sel)}
        R["synthetic_note"] = "capture fabricated from pilot frames; NOT a measurement"
    else:
        c = np.load(a.capture); rgb, dep, K0, pos_id = c["rgb"], c["depth"].astype(np.float32), c["K"].astype(np.float64), c["pos_id"].astype(int)
        positions = load_positions(a.positions); T = np.load(a.T_base_cam) if a.T_base_cam else T_base_cam_nominal()
    R["T_base_cam_source"] = a.T_base_cam or "URDF nominal at HOME (collect_handeye.py never run)"
    H0, W0 = dep.shape[1:]
    shift = int(round(K0[1, 2] * W / W0 - K_SIM[1, 2])) if a.shift_rows == "auto" else int(a.shift_rows)
    R["k_check"] = k_check(K0, W0, H0, shift)
    kc = R["k_check"]
    print(f"[1] K: camera_info fx {K0[0,0]:.2f} cx {K0[0,2]:.2f} cy {K0[1,2]:.2f} @ {W0}x{H0} -> scaled x{kc['scale']:.4f}: fx {kc['K_effective_224x126'][0][0]:.4f} (trained 85.5066, d {kc['d_fx']:.1e} {'PASS' if kc['pass_1e-3_fx'] else 'FAIL'} 1e-3), "
          f"cx {kc['K_effective_224x126'][0][2]:.2f} (trained 112.0, d {kc['d_cx_px']:.2f} px), cy {kc['K_effective_224x126'][1][2]:.2f} (trained 63.0, d {kc['d_cy_px']:.2f} px {'PASS' if kc['pass_1e-3_cy'] else 'FAIL'}); rows after scale {kc['rows_after_scale']} -> {kc['pad_or_crop']}; shift applied {shift} rows")
    predict = student()
    cam_o = T[:3, 3]; Tinv = geometry.invert_transform(T)
    rows, sheets = [], {}
    R["by_position"] = {}
    for pid in sorted(positions):
        idx = np.where(pos_id == pid)[0]
        if len(idx) == 0: continue
        gt_b = positions[pid]["p_base"]; gt_cam = geometry.transform_point(Tinv, gt_b); gt_range = float(np.linalg.norm(gt_cam)); gt_uv = geometry.project(gt_cam, K_SIM)
        frames = [resize_to_student(rgb[i], dep[i], K0, shift) for i in idx]
        RG = np.stack([f[0] for f in frames]); DP = np.stack([f[1] for f in frames]); K_eff = frames[0][2]
        # blob detection per frame (the GT keypoint proxy on real frames), temporal depth sigma on the blob
        dets = [baseline_estimate.detect_red_blob(RG[k], DP[k]) for k in range(len(idx))]
        det_uv = np.array([d.uv for d in dets if d is not None]); masks = [d.mask for d in dets if d is not None]
        core = np.logical_and.reduce(masks) if masks else None
        sig = float(np.nanmedian(np.nanstd(np.where(DP[:, core] > 0, DP[:, core], np.nan), axis=0))) * 1000 if core is not None and core.any() else float("nan")
        red = {}
        for m in METHODS:
            zs = []
            for k, d in enumerate(dets):
                if d is None: continue
                rd = depth_reduce.reduce_depth(DP[k], d.mask, d.uv, K_eff, method=m)
                if rd is None: continue
                p = geometry.centre_from_surface_depth(d.uv, rd.z_m, K_eff, R_OFF, offset="ray"); zs.append(np.linalg.norm(p))
            zs = np.array(zs)
            red[m] = {"n": int(len(zs)), "range_err_mm_med": float(np.median(zs - gt_range) * 1000) if len(zs) else None, "range_sigma_mm": float(np.std(zs) * 1000) if len(zs) > 1 else None}
        u, v, c, pt = predict(RG, DP, K_eff)
        kp_err = np.hypot(u - gt_uv[0], v - gt_uv[1]) if np.isfinite(gt_uv).all() else np.full(len(u), np.nan)
        kp_err_blob = np.hypot(u - det_uv[:, 0].mean(), v - det_uv[:, 1].mean()) if len(det_uv) else np.full(len(u), np.nan)
        b_hat = pt / np.linalg.norm(pt, axis=1, keepdims=True); b_gt = gt_cam / gt_range
        bearing = np.degrees(np.arccos(np.clip(b_hat @ b_gt, -1, 1)))
        rng_err = (np.linalg.norm(pt, axis=1) - gt_range) * 1000; pt_err = np.linalg.norm(pt - gt_cam, axis=1) * 1000
        claim = c >= 0.90
        cov = float(len(det_uv) and np.mean([m.sum() for m in masks]))
        R["by_position"][str(pid)] = {"n_frames": int(len(idx)), "gt_range_m": gt_range, "occluder_nominal": positions[pid]["occluder"], "blob_px_mean": cov,
                                      "depth_temporal_sigma_mm": sig, "reductions": red,
                                      "student": {"kp_err_px_vs_ruler_med": float(np.nanmedian(kp_err)), "kp_err_px_vs_blob_med": float(np.nanmedian(kp_err_blob)),
                                                  "bearing_err_deg_med_p95": [float(np.median(bearing)), float(np.percentile(bearing, 95))],
                                                  "range_err_mm_med_p95": [float(np.median(rng_err)), float(np.percentile(np.abs(rng_err), 95))],
                                                  "point_err_mm_med_p95": [float(np.median(pt_err)), float(np.percentile(pt_err, 95))],
                                                  "c_hat_med": float(np.median(c)), "claim_frac": float(claim.mean()),
                                                  "claim_precision_10mm": float((pt_err[claim] <= 10).mean()) if claim.any() else None,
                                                  "tail_gt10mm_frames": [int(idx[k]) for k in np.where(claim & (pt_err > 10))[0]]}}
        s = R["by_position"][str(pid)]["student"]
        print(f"[pos {pid}] range {gt_range:.3f} m, occl {positions[pid]['occluder']:.2f}, n {len(idx)}: depth sigma {sig:.2f} mm | "
              + " ".join(f"{m}: {red[m]['range_err_mm_med']:+.1f}±{red[m]['range_sigma_mm'] or 0:.1f} mm" for m in METHODS if red[m]['range_err_mm_med'] is not None)
              + f" | student kp {s['kp_err_px_vs_blob_med']:.2f} px, bearing {s['bearing_err_deg_med_p95'][0]:.2f}/{s['bearing_err_deg_med_p95'][1]:.2f} deg, range {s['range_err_mm_med_p95'][0]:+.1f} mm, c_hat {s['c_hat_med']:.3f}, claim {s['claim_frac']:.2f}, precision@10 {s['claim_precision_10mm']}, tail {len(s['tail_gt10mm_frames'])}")
        # contact sheet: first frame with overlays
        from PIL import Image, ImageDraw
        im = Image.fromarray(RG[0]).resize((W * 3, H * 3), Image.NEAREST); dr = ImageDraw.Draw(im)
        def cross(x, y, col, r=9):
            dr.line([(x - r, y), (x + r, y)], fill=col, width=2); dr.line([(x, y - r), (x, y + r)], fill=col, width=2)
        if np.isfinite(gt_uv).all(): cross((gt_uv[0] - 0.5) * 3, (gt_uv[1] - 0.5) * 3, (255, 255, 255))
        cross((u[0] - 0.5) * 3, (v[0] - 0.5) * 3, (255, 200, 0))
        dr.text((4, 4), f"pos {pid} r {gt_range:.2f} m occl {positions[pid]['occluder']:.2f}  c_hat {c[0]:.2f}  range_hat {np.linalg.norm(pt[0]):.3f}  {'SYNTHETIC' if R['synthetic'] else ''}", fill=(255, 255, 255))
        im.save(out / f"contact_pos{pid:02d}.png")
    # occluder table
    occ = [(v["occluder_nominal"], v["blob_px_mean"], v["student"]["c_hat_med"], v["student"]["claim_frac"]) for v in R["by_position"].values()]
    R["occluder_table"] = [{"nominal": o[0], "blob_px": o[1], "c_hat_med": o[2], "claim_frac": o[3]} for o in occ]
    (out / "hw0.json").write_text(json.dumps(R, indent=2, default=float))
    print(f"wrote {out}/hw0.json and contact sheets" + ("  [SYNTHETIC -- not a measurement]" if R["synthetic"] else ""))


if __name__ == "__main__":
    main()
