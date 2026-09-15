"""Evaluator/comparator compatibility check (CPU, read-only).

The STEP84 fix (62c772abd) changed `_vf_core` ONLY for poses whose un-clipped raster window exceeded the cap
2*pad + max(W, H); every other pose is bit-identical (fix docstring + test_ap1_vf_window.py). So a stored cell
produced BEFORE the fix is compatible with the corrected evaluator iff none of its stored poses hit the cap.
Recomputes the pre-fix window side from the stored p_cam (target in the optical frame) with the x4 camera the
harness used, and counts poses over the cap. Needs no leaf geometry.
"""
import sys, glob, json, numpy as np, torch
sys.path.insert(0, '/mnt/data/isaac_so_arm101/scripts/rsl_rl')
import ap1_common as C
SS = 4
CAMSS = (C.CAM1[0]*SS, C.CAM1[1]*SS, C.CAM1[2]*SS, C.CAM1[3]*SS, C.W_IMG*SS, C.H_IMG*SS, C.PAD*SS)
fx, fy, cx, cy, Wc, Hc, pad = CAMSS
CAP = 2*pad + max(Wc, Hc)
cube = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=torch.float64)

def prefix_side(c_cam):
    """The PRE-FIX (un-clipped) window side, exactly as the old vf_perenv computed it."""
    z = c_cam[:, 2]
    corners = c_cam[:, None, :] + C.R_T * cube[None]
    cz = corners[..., 2].clamp(min=1e-6)
    cu = corners[..., 0]/cz*fx + cx; cv = corners[..., 1]/cz*fy + cy
    ok = z > C.R_T
    su = torch.ceil(cu.max(1).values) - torch.floor(cu.min(1).values) + 3
    sv = torch.ceil(cv.max(1).values) - torch.floor(cv.min(1).values) + 3
    return torch.where(ok, torch.maximum(su, sv), torch.ones_like(su)), ok

out = {"cap_px": CAP, "camera": CAMSS, "cells": {}}
for cell in sorted(glob.glob(sys.argv[1])):
    z = np.load(f"{cell}/ap2.npz")
    pc = torch.from_numpy(z["p_cam"].astype(np.float64)).reshape(-1, 3)
    side, ok = prefix_side(pc)
    over = (side > CAP) & ok
    # the fixed evaluator's own bound for the same poses
    _, _, _, _, side_fixed = C._window_bounds(pc, CAMSS)
    rec = {"poses": int(pc.shape[0]), "behind_or_inside_target": int((~ok).sum()),
           "prefix_side_max_px": float(side.max()), "fixed_side_max_px": int(side_fixed.max()),
           "poses_over_cap": int(over.sum()), "min_range_m": float(pc.norm(dim=-1).min()),
           "stored_vf_window_max_px": json.load(open(f"{cell}/ap1_osc.json")).get("vf_window_max_px")}
    out["cells"][cell] = rec
    print(f"{cell.split('/')[-2]}/{cell.split('/')[-1]:18s} poses {rec['poses']:6d}  prefix side max {rec['prefix_side_max_px']:7.0f} px  "
          f"fixed max {rec['fixed_side_max_px']:5d}  cap {CAP}  OVER CAP {rec['poses_over_cap']}  min range {rec['min_range_m']*100:.1f} cm", flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("compatible:", all(r["poses_over_cap"] == 0 for r in out["cells"].values()))
