"""O6 PREP -- decide the depth reduction and finalise a resolution, from Step 7's CSV alone.

    env -u PYTHONPATH .venv/bin/python p05_results/o6_estimator_decision.py

NO GPU. Reads `p05_results/taskb_crossing_fov5264.csv` (3072 rows, 4 resolutions x 384
poses, 52.640 deg field, seed 20260820) and compares the three shrunk-neighbourhood
reductions AGAINST EACH OTHER, per resolution and per standoff.

WHY THE COMPARISON IS UNUSUALLY CLEAN
-------------------------------------
All four reductions are computed on the SAME mask and the SAME centroid, on the same row.
So the bearing term and the pixel bias are byte-identical across methods, and every
difference in 3-D error is PURELY the range term. Method comparisons are therefore exactly
paired -- no pose matching needed, no resampling noise.

WHAT IS REPORTED AND WHY
------------------------
Signed range error, not just |error|. A reduction can win on |error| two ways: by cutting
SPREAD (transfers to any target shape) or by cancelling BIAS (a sphere-sagitta offset that
`depth_reduce.py`'s own docstring warns is shape-dependent -- implied KAPPA spans 0.00 for
a planar face to 2.73 for a cube corner-on). Those have opposite implications for the real
ArUco/planar target, so they are separated here rather than pooled.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict

sys.path.insert(0, "src")
import numpy as np

from isaac_so_arm101.perception import geometry

RADIUS_M = 0.025
CSV = "p05_results/taskb_crossing_fov5264.csv"
SHRUNK = ["core_median", "core_percentile", "centre_pixel"]
METHODS = ["full_mask_median"] + SHRUNK
ORDER = ["144x81", "154x112", "176x99", "224x126"]
DISTS = ["near", "nominal", "far"]
DLAB = {"near": "near 0.30", "nominal": "nominal 0.50", "far": "far 0.75"}


def load():
    return [r for r in csv.DictReader(open(CSV)) if r["detector"] == "permissive"]


def q(v, p):
    if not len(v):
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * p
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] if lo == hi else v[lo] * (hi - k) + v[hi] * (k - lo)


def recover(uv, z, K):
    p = geometry.backproject(uv, z, K)
    return p + RADIUS_M * (p / np.linalg.norm(p))


def per_row(r, method):
    """-> (signed range err mm, 3-D err mm, n_px) for one row under one reduction."""
    z = r[f"z_{method}_m"]
    if not int(r["detected"]) or z in ("", None):
        return None
    w, h = (int(x) for x in r["resolution"].split("x"))
    fx = float(r["fx_px"])
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]])
    ut, vt = float(r["u_true"]), float(r["v_true"])
    ud, vd = float(r["u_det"]), float(r["v_det"])
    zt, zd = float(r["depth_true_m"]), float(z)

    def nrm(u, v):
        x, y = (u - cx) / fx, (v - cy) / fx
        return math.sqrt(x * x + y * y + 1.0)

    rng = (zd * nrm(ud, vd) - zt * nrm(ut, vt)) * 1000.0
    e3 = float(np.linalg.norm(recover((ud, vd), zd, K) - recover((ut, vt), zt, K))) * 1000.0
    n = r.get(f"n_{method}_px", "")
    return rng, e3, (int(n) if n not in ("", None) else 1)


def bucket(rows, method, res=None, dist=None):
    out = []
    for r in rows:
        if res and r["resolution"] != res:
            continue
        if dist and r["distance"] != dist:
            continue
        v = per_row(r, method)
        if v:
            out.append(v)
    return out


def stats(v):
    if not v:
        return None
    rng = np.array([x[0] for x in v])
    e3 = np.array([x[1] for x in v])
    n = np.array([x[2] for x in v])
    return {
        "n": len(v),
        "rng_signed_med": float(np.median(rng)),
        "rng_abs_med": float(np.median(np.abs(rng))),
        "rng_abs_p95": q(np.abs(rng), .95), "rng_abs_p99": q(np.abs(rng), .99),
        "rng_abs_max": float(np.abs(rng).max()),
        "rng_iqr": float(q(rng, .75) - q(rng, .25)),
        "e50": q(e3, .50), "e95": q(e3, .95), "e99": q(e3, .99), "emax": float(e3.max()),
        "npx_mean": float(n.mean()), "npx_min": int(n.min()),
        "npx_1_frac": 100.0 * float((n <= 1).mean()),
    }


def main() -> None:
    rows = load()
    print("=" * 128)
    print("O6 PREP — estimator decision from Step 7's CSV (no GPU). 52.640 deg, N = 384/resolution.")
    print("=" * 128)
    print("\nBearing and pixel bias are IDENTICAL across the four reductions by construction,")
    print("so every difference below is the RANGE term alone.\n")

    # ---- 1. head-to-head, aggregate then per distance ------------------------
    for title, dist in [("AGGREGATE (all three standoffs pooled)", None)] + \
                       [(f"STANDOFF {DLAB[d]} m", d) for d in DISTS]:
        print("\n" + "-" * 128)
        print(f"  {title}")
        print("-" * 128)
        print(f"  {'resolution':>10s} {'method':>17s} {'3-D med':>8s} {'3-D p95':>8s} "
              f"{'3-D p99':>8s} {'3-D max':>8s} {'|rng| med':>9s} {'|rng| p95':>9s} "
              f"{'rng bias':>9s} {'rng IQR':>8s} {'n_px':>6s} {'n=1 %':>6s}")
        for res in ORDER:
            best = {}
            srow = {}
            for m in METHODS:
                s = stats(bucket(rows, m, res, dist))
                srow[m] = s
            best_e50 = min(SHRUNK, key=lambda m: srow[m]["e50"])
            best_e95 = min(SHRUNK, key=lambda m: srow[m]["e95"])
            for m in METHODS:
                s = srow[m]
                mark = ""
                if m in SHRUNK:
                    mark = ("  <- best med" if m == best_e50 else "")
                    if m == best_e95:
                        mark += "  <- best p95"
                print(f"  {res if m == METHODS[0] else '':>10s} {m:>17s} "
                      f"{s['e50']:8.3f} {s['e95']:8.3f} {s['e99']:8.3f} {s['emax']:8.3f} "
                      f"{s['rng_abs_med']:9.3f} {s['rng_abs_p95']:9.3f} "
                      f"{s['rng_signed_med']:+9.3f} {s['rng_iqr']:8.3f} "
                      f"{s['npx_mean']:6.1f} {s['npx_1_frac']:6.1f}{mark}")
            print()

    # ---- 2. paired head-to-head between the shrunk methods -------------------
    print("\n" + "=" * 128)
    print("  PAIRED per-row 3-D deltas BETWEEN shrunk methods (same mask, same centroid)")
    print("=" * 128)
    for dist in [None] + DISTS:
        lab = "pooled" if dist is None else DLAB[dist]
        print(f"\n  {lab}:")
        print(f"  {'resolution':>10s} " + "".join(f"{p:>30s}" for p in
              ("cp - cm", "centre - cm", "centre - cp")))
        for res in ORDER:
            v = {m: bucket(rows, m, res, dist) for m in SHRUNK}
            cells = []
            for a, b in (("core_median", "core_percentile"),
                         ("core_median", "centre_pixel"),
                         ("core_percentile", "centre_pixel")):
                d = np.array([x[1] for x in v[b]]) - np.array([x[1] for x in v[a]])
                ci = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
                sig = "*" if abs(d.mean()) > ci else " "
                cells.append(f"{d.mean():+8.3f} +- {ci:5.3f} {sig}")
            print(f"  {res:>10s} " + "".join(f"{c:>30s}" for c in cells))
    print("\n  (* = significant at 95%. Negative favours the SECOND method named.)")

    # ---- 3. far-standoff robustness ------------------------------------------
    print("\n" + "=" * 128)
    print("  FAR-STANDOFF ROBUSTNESS (0.75 m) — does the fix help or hurt, per resolution?")
    print("=" * 128)
    print(f"  {'resolution':>10s} {'sphere r':>9s} {'0.20*r':>7s} | "
          f"{'full-mask p95':>13s} {'core_med p95':>13s} {'core_pct p95':>13s} "
          f"{'centre p95':>11s} | {'verdict vs doing nothing':>26s}")
    tan = math.tan(math.radians(52.640))
    for res in ORDER:
        w, h = (int(x) for x in res.split("x"))
        fx = w / (2 * tan)
        r_px = fx * RADIUS_M / 0.75
        s = {m: stats(bucket(rows, m, res, "far")) for m in METHODS}
        fm = s["full_mask_median"]["e95"]
        bestm = min(SHRUNK, key=lambda m: s[m]["e95"])
        v = ("HURTS" if s[bestm]["e95"] > fm else "helps")
        print(f"  {res:>10s} {r_px:8.2f}p {0.2*r_px:6.2f}p | "
              f"{fm:13.3f} {s['core_median']['e95']:13.3f} "
              f"{s['core_percentile']['e95']:13.3f} {s['centre_pixel']['e95']:11.3f} | "
              f"{v + ' (best ' + bestm + ' ' + format(s[bestm]['e95'], '.3f') + ')':>26s}")

    print(f"\n  Sample size actually retained at far, by resolution and method:")
    print(f"  {'resolution':>10s} " + "".join(f"{m:>20s}" for m in SHRUNK))
    for res in ORDER:
        cells = []
        for m in SHRUNK:
            s = stats(bucket(rows, m, res, "far"))
            cells.append(f"{s['npx_mean']:.2f} px ({s['npx_1_frac']:.0f}% n=1)")
        print(f"  {res:>10s} " + "".join(f"{c:>20s}" for c in cells))


if __name__ == "__main__":
    main()
