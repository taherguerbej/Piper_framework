"""P0.5 §6 — ANALYTIC PRE-REGISTRATION. Run and freeze BEFORE any sweep.

Writes the PREDICTED geometric floor for every (resolution, distance) cell from
first principles alone. Nothing here reads a measurement; the point is that the
prediction cannot be tuned after seeing the data.

    f_px  = (W/2) / tan(HFOV/2)
    d_px  = f_px * D_target / Z          apparent target diameter, pixels
    N_msk = pi * (d_px/2)^2              pixels the disk covers
    sig_px= 1/sqrt(N_msk)                centroid s.e. of an N-pixel blob
    floor = (Z / f_px) * sig_px          metres of lateral error per that centroid error

A measured cell more than 2x off this is a PIPELINE BUG, not a perception finding.

    env -u PYTHONPATH .venv/bin/python p05_results/prereg_predicted_floor.py
"""
from __future__ import annotations

import csv
import math

HALF_FOV_DEG = 55.0                 # == rewards.left_camera_pointing.half_fov_deg
H_APERTURE = 20.955                 # CAMERA_HORIZONTAL_APERTURE
FOCAL = (0.5 * H_APERTURE) / math.tan(math.radians(HALF_FOV_DEG))
RADIUS = 0.025                      # TARGET_MARKER_RADIUS
D_TARGET = 2 * RADIUS
PATCH = 14                          # DINOv2

RESOLUTIONS = [(98, 70), (154, 112), (224, 168), (308, 224), (448, 322), (518, 294)]
DISTANCES = [("near", 0.30), ("nominal", 0.50), ("far", 0.75)]

OUT = "p05_results/prereg_predicted_floor.csv"


def f_px(w: int) -> float:
    return (w / 2.0) / math.tan(math.radians(HALF_FOV_DEG))


def main() -> None:
    rows = []
    print("=" * 104)
    print("P0.5 §6 — ANALYTIC PRE-REGISTRATION (predicted floor, computed before the sweep)")
    print("=" * 104)
    print(f"  half-FOV {HALF_FOV_DEG} deg   focal {FOCAL:.4f} cm   aperture {H_APERTURE}   "
          f"target diameter {D_TARGET*100:.1f} cm")
    print()
    print(f"{'resolution':>11s} {'patches':>9s} {'f_px':>8s} {'dist':>8s} {'Z m':>6s} "
          f"{'d_px':>7s} {'N_mask':>8s} {'sig_px':>7s} {'cm/px':>7s} {'floor mm':>9s}")
    for w, h in RESOLUTIONS:
        f = f_px(w)
        for dname, Z in DISTANCES:
            d_px = f * D_TARGET / Z
            n_mask = math.pi * (d_px / 2.0) ** 2
            sig_px = 1.0 / math.sqrt(max(n_mask, 1e-9))
            floor_mm = (Z / f) * sig_px * 1000.0
            cm_px = 100.0 * Z / f
            grid = f"{w // PATCH}x{h // PATCH}"
            print(f"{f'{w}x{h}':>11s} {grid:>9s} {f:8.2f} {dname:>8s} {Z:6.2f} "
                  f"{d_px:7.2f} {n_mask:8.1f} {sig_px:7.4f} {cm_px:7.3f} {floor_mm:9.3f}")
            rows.append({
                "resolution": f"{w}x{h}", "width": w, "height": h,
                "patch_grid": grid, "n_patches": (w // PATCH) * (h // PATCH),
                "f_px": round(f, 4), "distance": dname, "Z_m": Z,
                "d_px_pred": round(d_px, 4), "n_mask_pred": round(n_mask, 2),
                "sigma_px_pred": round(sig_px, 6), "cm_per_px": round(cm_px, 5),
                "floor_pred_mm": round(floor_mm, 4),
            })
    with open(OUT, "w", newline="") as fh:
        wri = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wri.writeheader()
        wri.writerows(rows)
    print(f"\n  wrote {len(rows)} predicted cells -> {OUT}")
    print("  NOTE: d_px < ~2 means the target is at/below the sampling limit; the centroid")
    print("        s.e. model stops being meaningful there and detection, not localisation,")
    print("        is the binding constraint.")


if __name__ == "__main__":
    main()
