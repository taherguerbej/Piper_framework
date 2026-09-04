"""STEP32 / Phase 0: prove the regenerated pilot differs from the old one on LABELS ONLY.

Same seed -> same per-episode settled postures, same target placements, same renders. If any
of those differ, the axis is no longer "labels", and this script says so and exits non-zero.
Then the regime census on the new labels is diffed against STEP24's offline prediction
(2977 / 705 / 1318), which must match EXACTLY if the renders are identical, with the frame
ids of every disagreement.

    python3 scripts/vision/p4_pilot_ld1_identity.py <old_dir> <new_dir>
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

OLD, NEW = Path(sys.argv[1]), Path(sys.argv[2])
PRED = {"CLEAR": 2977, "PARTIAL": 705, "HIDDEN": 1318}          # STEP24 section 3.3

# --- 1. posture / placement / render identity, from the npz (exact, float32) -------------
zo, zn = np.load(OLD / "isaac_smoke.npz"), np.load(NEW / "isaac_smoke.npz")
ident = {}
for k in ("left_q", "T_world_optical", "point_cam_star", "uv_star", "episode_id", "split", "K"):
    ident[k] = bool(np.array_equal(zo[k], zn[k]))
for k in ("rgb", "depth"):
    a, b = zo[k], zn[k]
    eq = np.array_equal(a, b) if a.shape == b.shape else False
    nd = int((a != b).reshape(len(a), -1).any(1).sum()) if a.shape == b.shape else -1
    ident[k] = bool(eq); ident[k + "_frames_differing"] = nd
print("IDENTITY (must all be True for the axis to be labels-only):")
for k, v in ident.items():
    print(f"  {k:<28} {v}")
posture_ok = ident["left_q"] and ident["T_world_optical"] and ident["point_cam_star"] and ident["episode_id"] and ident["split"]
renders_ok = ident["rgb"] and ident["depth"]
print(f"\nPOSTURE/PLACEMENT IDENTICAL: {posture_ok}    RENDERS IDENTICAL: {renders_ok}")

# --- 2. manifest columns that must not move, and the ones that must ------------------
ro = {int(r["step_id"]) + 10 * int(r["episode_id"]): r for r in csv.DictReader(open(OLD / "manifest.csv"))}
rn = {int(r["step_id"]) + 10 * int(r["episode_id"]): r for r in csv.DictReader(open(NEW / "manifest.csv"))}
assert set(ro) == set(rn) and len(ro) == 5000, (len(ro), len(rn))
FROZEN = ("target_x_w", "target_y_w", "target_z_w", "point_cam_x", "point_cam_y", "point_cam_z",
          "u_star", "v_star", "z_star", "horizon_roll_deg", "has_occluder", "n_target_px",
          "n_unoccluded_px", "n_analytic_px", "split", "wanted")
moved = {c: 0 for c in FROZEN}
for i in ro:
    for c in FROZEN:
        if ro[i][c] != rn[i][c]:
            moved[c] += 1
print("\nMANIFEST frozen columns, frames where old != new (string-exact):")
for c, n in moved.items():
    print(f"  {c:<18} {n}")
print("  vf_two_render present in new manifest:", "vf_two_render" in next(iter(rn.values())))
two_render_matches_old_vf = sum(abs(float(rn[i]["vf_two_render"]) - float(ro[i]["visible_fraction"])) < 1e-6 for i in ro)
print(f"  new vf_two_render == old visible_fraction on {two_render_matches_old_vf} / 5000 frames")

# --- 3. regime census and the diff against STEP24's prediction --------------------------
from collections import Counter
cen = Counter(r["regime_name"] for r in rn.values())
print(f"\nREGIME CENSUS new: CLEAR {cen['CLEAR']}  PARTIAL {cen['PARTIAL']}  HIDDEN {cen['HIDDEN']}")
print(f"STEP24 prediction : CLEAR {PRED['CLEAR']}  PARTIAL {PRED['PARTIAL']}  HIDDEN {PRED['HIDDEN']}")
print("CENSUS MATCHES PREDICTION EXACTLY:", all(cen[k] == PRED[k] for k in PRED))
changes = [(i, ro[i]["regime_name"], rn[i]["regime_name"], float(ro[i]["visible_fraction"]), float(rn[i]["visible_fraction"]))
           for i in sorted(ro) if ro[i]["regime_name"] != rn[i]["regime_name"]]
print(f"\nREGIME CHANGES old -> new: {len(changes)} frames (STEP24 offline: 30)")
for i, a, b, va, vb in changes:
    print(f"  frame {i:>4}  {a:<7} -> {b:<7}  vf {va:.3f} -> {vb:.3f}  has_occluder={rn[i]['has_occluder']}")
sys.exit(0 if (posture_ok and renders_ok) else 2)
