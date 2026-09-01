"""TASK B -- locate the true crossing point: read the ONE screening CSV and report.

    env -u PYTHONPATH .venv/bin/python p05_results/taskb_crossing_analyse.py

Same instrument, same field (52.640 deg), same seed and N as Step 6 run A, with ONE
extra 16:9 candidate -- 144x81, fx = 54.97 -- placed at the fx ~= 54 crossing that
Step 6 sec 3.2 predicted lies BELOW every candidate it screened.

Two things are read off the SAME rows, so the ranking-inversion question needs no
second GPU run: the sweep now writes all four depth reductions per row, so the whole
comparison is recomputed under `core_median` (the shrunk neighbourhood) as well as
under `full_mask_median` (P2's estimator, which produced every published ranking).

`err_mm` is recomputed here rather than read, because the CSV's `err_*` columns are
tied to whichever reduction fed the headline. The recomputation is validated against
the CSV's own `err_mm` under `full_mask_median` before any of it is believed.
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
STEP6_A = "p05_results/step6_screen_fov5264.csv"
METHODS = ["full_mask_median", "core_median", "core_percentile", "centre_pixel"]
ORDER = ["144x81", "154x112", "176x99", "224x126"]


def load(path):
    try:
        return [r for r in csv.DictReader(open(path)) if r["detector"] == "permissive"]
    except FileNotFoundError:
        return []


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * p
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] if lo == hi else v[lo] * (hi - k) + v[hi] * (k - lo)


def _K(w, h, fx):
    return np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]])


def recover(uv, z, K):
    """The sweep's own recover_optical: near surface + one radius along the same ray."""
    p = geometry.backproject(uv, z, K)
    return p + RADIUS_M * (p / np.linalg.norm(p))


def decompose(r, z_use):
    """(bearing deg, signed range err mm, 3-D err mm, du, dv) for one row under one z."""
    if not int(r["detected"]) or z_use in ("", None):
        return None
    w, h = (int(x) for x in r["resolution"].split("x"))
    fx = float(r["fx_px"])
    cx, cy = w / 2.0, h / 2.0
    K = _K(w, h, fx)
    ut, vt = float(r["u_true"]), float(r["v_true"])
    ud, vd = float(r["u_det"]), float(r["v_det"])
    zt, zd = float(r["depth_true_m"]), float(z_use)

    def ray(u, v):
        x, y = (u - cx) / fx, (v - cy) / fx
        n = math.sqrt(x * x + y * y + 1.0)
        return (x / n, y / n, 1.0 / n), n

    (dtx, dty, dtz), nt = ray(ut, vt)
    (ddx, ddy, ddz), nd = ray(ud, vd)
    cos = max(-1.0, min(1.0, dtx * ddx + dty * ddy + dtz * ddz))
    e3 = float(np.linalg.norm(recover((ud, vd), zd, K) - recover((ut, vt), zt, K))) * 1000.0
    return (math.degrees(math.acos(cos)), (zd * nd - zt * nt) * 1000.0, e3, ud - ut, vd - vt)


def summarise(rows, method, col=None):
    """`col` overrides the per-method column: Step 6's CSV predates them and carries only
    `depth_meas_m`, which for that run WAS full_mask_median (its `--depth-reduce` default)."""
    col = col or f"z_{method}_m"
    has_n = f"n_{method}_px" in (rows[0] if rows else {})
    by, det, ncore = defaultdict(list), defaultdict(lambda: [0, 0]), defaultdict(list)
    for r in rows:
        res = r["resolution"]
        det[res][1] += 1
        det[res][0] += int(r["detected"])
        d = decompose(r, r[col])
        if d is not None:
            by[res].append(d)
            if has_n and r[f"n_{method}_px"] not in ("", None):
                ncore[res].append(int(r[f"n_{method}_px"]))
    out = {}
    for res, v in by.items():
        b, rg, e3 = [x[0] for x in v], [abs(x[1]) for x in v], [x[2] for x in v]
        du, dv = [x[3] for x in v], [x[4] for x in v]
        mdu, mdv = sum(du) / len(du), sum(dv) / len(dv)
        out[res] = {
            "n": len(v), "det": 100.0 * det[res][0] / max(det[res][1], 1),
            "fx": float(next(r["fx_px"] for r in rows if r["resolution"] == res)),
            "b50": q(b, .50), "b95": q(b, .95), "r50": q(rg, .50), "r95": q(rg, .95),
            "e50": q(e3, .50), "e95": q(e3, .95), "du": mdu, "dv": mdv,
            "bias": math.hypot(mdu, mdv),
            "ncore": sum(ncore[res]) / len(ncore[res]) if ncore[res] else float("nan"),
        }
    return out


def paired(rows, method, a, b):
    """Per-pose delta b - a on 3-D error, with a 95% CI. Same pose, same frame."""
    col = f"z_{method}_m"
    per = {}
    for r in rows:
        d = decompose(r, r[col])
        if d is not None:
            per.setdefault(r["resolution"], {})[int(r["pose_id"])] = d[2]
    if a not in per or b not in per:
        return None
    ks = sorted(set(per[a]) & set(per[b]))
    d = np.array([per[b][k] - per[a][k] for k in ks])
    return d.mean(), 1.96 * d.std(ddof=1) / math.sqrt(len(d)), len(d)


def table(title, s, cols):
    print(f"\n{title}")
    print("  " + f"{'resolution':>11s} {'fx':>7s} {'det%':>6s} {'3-D med':>9s} {'3-D p95':>9s} "
          f"{'bear med':>9s} {'bear p95':>9s} {'rng med':>8s} {'rng p95':>8s} "
          f"{'pixel bias (du, dv)':>22s} {'|bias|':>7s} {'n_core':>7s}")
    for res in cols:
        if res not in s:
            continue
        d = s[res]
        print("  " + f"{res:>11s} {d['fx']:7.2f} {d['det']:6.1f} {d['e50']:9.3f} {d['e95']:9.3f} "
              f"{d['b50']:9.4f} {d['b95']:9.4f} {d['r50']:8.3f} {d['r95']:8.3f} "
              f"{'(%+.4f, %+.4f)' % (d['du'], d['dv']):>22s} {d['bias']:7.4f} {d['ncore']:7.1f}")


def main() -> None:
    rows = load(CSV)
    if not rows:
        raise SystemExit(f"no rows in {CSV}")
    print("=" * 132)
    print("TASK B — 16:9 crossing probe at 52.640 deg, N = 384/resolution, seed 20260820")
    print("=" * 132)

    # --- validation 1: the recomputation reproduces the CSV's own err_mm --------
    worst = 0.0
    for r in rows:
        d = decompose(r, r["depth_meas_m"])
        if d is not None:
            worst = max(worst, abs(d[2] - float(r["err_mm"])))
    print(f"\n  CHECK 1  max |recomputed err_mm - CSV err_mm| under full_mask_median: "
          f"{worst:.6f} mm   <- the recomputation is the sweep's own algebra")

    # --- validation 2: the three Step 6 resolutions must reproduce Step 6 run A -
    s6_rows = load(STEP6_A)
    s6 = summarise(s6_rows, "full_mask_median", col="depth_meas_m") if s6_rows else {}
    now = summarise(rows, "full_mask_median")
    if s6:
        print("\n  CHECK 2  vs Step 6 run A (identical field, seed, N; this run adds a 4th camera)")
        for res in ORDER:
            if res in s6 and res in now:
                dd = [abs(now[res][k] - s6[res][k]) for k in ("e50", "e95", "b50", "b95", "r50", "r95")]
                print(f"      {res:>9s}  max |delta| over the six statistics: {max(dd):.6f}"
                      f"   {'IDENTICAL' if max(dd) < 1e-9 else 'DIFFERS'}")

    for m in ("full_mask_median", "core_median"):
        s = summarise(rows, m)
        tag = ("P2's estimator (every published ranking)" if m == "full_mask_median"
               else "the shrunk-neighbourhood fix")
        table(f"  ESTIMATOR: {m}  —  {tag}", s, ORDER)
        best3 = min((v["e50"], k) for k, v in s.items())
        print(f"      best 3-D median: {best3[1]} ({best3[0]:.3f} mm)"
              f"   |   best bearing median: "
              f"{min((v['b50'], k) for k, v in s.items())[1]}"
              f"   |   best range median: {min((v['r50'], k) for k, v in s.items())[1]}")

    # --- paired deltas against the reference, under both estimators -------------
    print("\n  PAIRED per-pose 3-D deltas vs the 154x112 reference (mm, 95% CI)")
    for m in ("full_mask_median", "core_median"):
        print(f"    {m}:")
        for res in ORDER:
            if res == "154x112":
                continue
            p = paired(rows, m, "154x112", res)
            if p:
                sig = "significant" if abs(p[0]) > p[1] else "not significant"
                print(f"      {res:>9s} - 154x112 : {p[0]:+7.3f} +- {p[1]:.3f}   n={p[2]}   {sig}")

    # --- the ablations, for completeness ---------------------------------------
    print("\n  The other two reductions (3-D median, mm) — recorded on the same rows")
    print("  " + f"{'resolution':>11s}" + "".join(f"{m:>20s}" for m in METHODS))
    per = {m: summarise(rows, m) for m in METHODS}
    for res in ORDER:
        print("  " + f"{res:>11s}" + "".join(
            f"{per[m][res]['e50']:20.3f}" if res in per[m] else f"{'-':>20s}" for m in METHODS))


if __name__ == "__main__":
    main()
