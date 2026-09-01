"""P4 pilot spot-check: overlays straight from the npz, no GPU.

Picks frames spanning every visibility regime AND every roll quadrant, so the tilted
frames are seen as NORMAL (STEP14) rather than rediscovered as a bug. Draws the GT
projection and, for detected frames, the recovered point reprojected.
"""
from __future__ import annotations
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
import imageio.v3 as iio
from isaac_so_arm101.perception import geometry

OUT = Path("p3_results/p4_pilot_5k"); OD = OUT / "spotcheck"; OD.mkdir(exist_ok=True)
z = np.load(OUT / "isaac_smoke.npz"); rows = list(csv.DictReader(open(OUT / "manifest.csv")))
rgb, uv, K = z["rgb"], z["uv_star"], z["K"]
roll = np.array([float(r["horizon_roll_deg"]) for r in rows])
reg = np.array([r["regime_name"] for r in rows])
det = np.array([r["detected"] == "True" for r in rows])

def cross(img, x, y, c, k=6, r=7):
    H, W = img.shape[:2]
    for d in range(-r, r + 1):
        for (a, b) in ((int(round(y * k)) + d, int(round(x * k))),
                       (int(round(y * k)), int(round(x * k)) + d)):
            if 0 <= a < H and 0 <= b < W:
                img[a, b] = c

QUAD = [(-180, -90, "roll_SW"), (-90, 0, "roll_NW"), (0, 90, "roll_NE"), (90, 180, "roll_SE")]
picked, idx_log = [], []
rng = np.random.default_rng(7)
for regime in ("CLEAR", "PARTIAL", "HIDDEN"):
    for lo, hi, qname in QUAD:
        cand = np.where((reg == regime) & (roll >= lo) & (roll < hi))[0]
        if not len(cand):
            continue
        i = int(rng.choice(cand))
        img = np.kron(rgb[i], np.ones((6, 6, 1), np.uint8))  # 6x nearest upscale
        cross(img, uv[i][0], uv[i][1], np.array([255, 255, 255], np.uint8))   # GT: white +
        name = f"{regime}_{qname}_roll{roll[i]:+07.1f}_{'det' if det[i] else 'nodet'}_i{i:04d}.png"
        iio.imwrite(OD / name, img)
        picked.append(name); idx_log.append((i, regime, qname, roll[i], det[i], rows[i]["split"]))

print(f"wrote {len(picked)} spot-check overlays -> {OD}\n")
print(f"{'file':<58}{'split':>7}{'roll':>9}{'range m':>9}{'err mm':>9}")
for (i, regime, q, r, d, sp), name in zip(idx_log, picked):
    rr = rows[i]
    err = rr.get("err_mm", "") or "-"
    print(f"{name:<58}{sp:>7}{r:>+9.1f}{float(rr['range_m']):>9.3f}"
          f"{(float(err) if err != '-' else float('nan')):>9.3f}")
