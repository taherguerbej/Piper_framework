"""STEP 3 — locate the optimum on the 16:9 ladder, under a CHOSEN depth reduction.

    env -u PYTHONPATH .venv/bin/python p05_results/step3_ladder_analyse.py

Reads the two ladder CSVs (52.640 deg and 55.000 deg) and answers the pre-registered
questions in `STEP3_PREREG_2026-09-01.md`:

  * where is `argmin` of the 3-D median, and does the p95 agree
  * do adjacent rungs actually separate (paired per-pose, 95% CI)
  * what is the SIGN of d(range)/d(fx) -- H1 vs H2/H3
  * the same ranking re-read under all four depth reductions, from the SAME rows

RE-RANKING WITHOUT RE-RENDERING
------------------------------
The sweep stores `z_<method>_m` for every method on every row, but `err_mm` only for the
selected one. The other three are reconstructed with the decomposition P2 validated
against the harness's own base-frame `err_mm` to 0.160 mm over 7200 samples:

    range      = z * ||[(u-cx)/fx, (v-cy)/fx, 1]|| + R
    err_3d     = hypot(range_err, range_true * sin(bearing))

Bearing depends only on `uv`, which no depth method changes, so the bearing column is
identical across methods by construction -- that is a check, not a coincidence, and it is
asserted below.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, "src")

RADIUS_M = 0.025
METHODS = ("core_median", "centre_pixel", "core_percentile", "full_mask_median")
RUNS = [("52.640 deg (derived effective FOV)", "p05_results/step3_ladder_core_5264.csv"),
        ("55.000 deg (pinned constant)", "p05_results/step3_ladder_core_5500.csv")]
LADDER = ["112x63", "128x72", "144x81", "160x90", "176x99", "224x126"]
ANCHOR = "154x112"


def load(path):
    if not os.path.exists(path):
        return []
    return [r for r in csv.DictReader(open(path)) if r["detector"] == "permissive"]


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * p
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] if lo == hi else v[lo] * (hi - k) + v[hi] * (k - lo)


def per_row(r, method):
    """-> (bearing_deg, range_err_mm_signed, err3d_mm, du, dv) or None."""
    if not int(r["detected"]):
        return None
    z_key = f"z_{method}_m"
    if r.get(z_key, "") == "":
        return None
    w, h = (int(x) for x in r["resolution"].split("x"))
    cx, cy = w / 2.0, h / 2.0
    fx = float(r["fx_px"])
    ut, vt = float(r["u_true"]), float(r["v_true"])
    ud, vd = float(r["u_det"]), float(r["v_det"])
    zt, zd = float(r["depth_true_m"]), float(r[z_key])

    def ray(u, v):
        x, y = (u - cx) / fx, (v - cy) / fx
        n = math.sqrt(x * x + y * y + 1.0)
        return (x / n, y / n, 1.0 / n), n

    (a, b, c), nt = ray(ut, vt)
    (d, e, f), nd = ray(ud, vd)
    bearing = math.degrees(math.acos(max(-1.0, min(1.0, a * d + b * e + c * f))))
    range_true = zt * nt + RADIUS_M
    range_err = (zd * nd - zt * nt) * 1000.0
    err3d = math.hypot(range_err, range_true * math.sin(math.radians(bearing)) * 1000.0)
    return bearing, range_err, err3d, ud - ut, vd - vt


def summarise(rows, method):
    by = defaultdict(list)
    det = defaultdict(lambda: [0, 0])
    strict = defaultdict(lambda: [0, 0])
    fxs, cores = {}, defaultdict(list)
    for r in rows:
        res = r["resolution"]
        det[res][1] += 1
        det[res][0] += int(r["detected"])
        fxs[res] = float(r["fx_px"])
        if r.get("core_radius_px", "") not in ("", None):
            cores[res].append(float(r["core_radius_px"]))
        v = per_row(r, method)
        if v is not None:
            by[res].append(v)
    out = {}
    for res, v in by.items():
        w, h = (int(x) for x in res.split("x"))
        du = [x[3] for x in v]
        dv = [x[4] for x in v]
        mdu, mdv = sum(du) / len(du), sum(dv) / len(dv)
        out[res] = {
            "w": w, "h": h, "n": len(v), "fx": fxs[res],
            "det": 100.0 * det[res][0] / max(det[res][1], 1),
            "core": (sum(cores[res]) / len(cores[res])) if cores[res] else float("nan"),
            "b50": q([x[0] for x in v], 0.50), "b95": q([x[0] for x in v], 0.95),
            "r50": q([abs(x[1]) for x in v], 0.50), "r95": q([abs(x[1]) for x in v], 0.95),
            "rsigned": sum(x[1] for x in v) / len(v),
            "e50": q([x[2] for x in v], 0.50), "e95": q([x[2] for x in v], 0.95),
            "du": mdu, "dv": mdv, "dmag": math.hypot(mdu, mdv),
        }
    return out


def strict_rate(rows):
    d = defaultdict(lambda: [0, 0])
    for r in rows:
        d[r["resolution"]][1] += 1
        d[r["resolution"]][0] += int(r["detected"])
    return {k: 100.0 * v[0] / max(v[1], 1) for k, v in d.items()}


def table(title, s, strict, order):
    print("\n" + "=" * 124)
    print(title)
    print("=" * 124)
    print(f"{'resolution':>11s} {'fx px':>7s} {'core px':>8s} {'det%':>6s} {'strict%':>8s} "
          f"{'N':>5s} | {'3-D med':>8s} {'3-D p95':>8s} | {'bear med':>9s} {'bear p95':>9s} "
          f"| {'rng med':>8s} {'rng p95':>8s} {'rng bias':>9s} | {'|pix bias|':>10s}")
    print("-" * 124)
    best50 = min((k for k in order if k in s), key=lambda k: s[k]["e50"], default=None)
    best95 = min((k for k in order if k in s), key=lambda k: s[k]["e95"], default=None)
    for res in order:
        if res not in s:
            continue
        d = s[res]
        mark = ""
        if res == best50:
            mark += "  <- argmin 3-D med"
        if res == best95:
            mark += ("  + p95" if mark else "  <- argmin 3-D p95")
        print(f"{res:>11s} {d['fx']:7.2f} {d['core']:8.3f} {d['det']:5.1f}% "
              f"{strict.get(res, float('nan')):7.1f}% {d['n']:5d} | {d['e50']:8.3f} "
              f"{d['e95']:8.3f} | {d['b50']:8.4f}d {d['b95']:8.4f}d | {d['r50']:8.3f} "
              f"{d['r95']:8.3f} {d['rsigned']:+9.3f} | {d['dmag']:10.4f}{mark}")
    print("-" * 124)
    return best50, best95


def paired(rows, method, order):
    by = defaultdict(dict)
    for r in rows:
        v = per_row(r, method)
        if v is not None:
            by[int(r["pose_id"])][r["resolution"]] = v[2]
    print(f"\n  PAIRED ADJACENT-RUNG 3-D DELTAS (same pose, same frame) — "
          f"pre-registered rule 2")
    seq = [k for k in order if any(k in v for v in by.values())]
    for a_, b_ in zip(seq, seq[1:]):
        d = [v[b_] - v[a_] for v in by.values() if a_ in v and b_ in v]
        if not d:
            continue
        n = len(d)
        m = sum(d) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(n - 1, 1))
        ci = 1.96 * sd / math.sqrt(n)
        verdict = ("TIED (CI spans 0)" if abs(m) <= ci
                   else (f"{b_} WORSE" if m > 0 else f"{b_} BETTER"))
        print(f"    {b_:>9s} - {a_:<9s}  {m:+7.3f} +- {ci:.3f} mm   {verdict}")


def main():
    for title, path in RUNS:
        rows = load(path)
        if not rows:
            print(f"\n  MISSING {path}")
            continue
        srows = [r for r in csv.DictReader(open(path)) if r["detector"] == "strict"]
        st = strict_rate(srows)
        order = LADDER + [ANCHOR]
        s = summarise(rows, "core_median")
        b50, b95 = table(f"{title} — estimator core_median (STEP 2)", s, st, order)
        print(f"  argmin 3-D median = {b50}; argmin 3-D p95 = {b95}"
              + ("   (they AGREE)" if b50 == b95 else
                 "   <- THEY DISAGREE; reported, not resolved"))

        # H1 vs H2/H3: the sign of d(range)/d(fx) across the ladder
        pts = [(s[k]["fx"], s[k]["r50"]) for k in LADDER if k in s]
        if len(pts) >= 2:
            rise = pts[-1][1] - pts[0][1]
            print(f"\n  d(range median)/d(fx) across the ladder: "
                  f"{pts[0][1]:.3f} -> {pts[-1][1]:.3f} mm over fx "
                  f"{pts[0][0]:.2f} -> {pts[-1][0]:.2f}  ({rise:+.3f} mm)")
            print("    " + ("H1 SUPPORTED: range no longer rises with fx"
                            if rise <= 0.10 else
                            "H2/H3: range still rises with fx under core_median"))
        paired(rows, "core_median", order)

        # rule 3: the negative control, re-read from the same rows
        print(f"\n  RE-RANKED UNDER ALL FOUR REDUCTIONS (same rows, no re-render) — "
              f"pre-registered rule 3")
        print(f"    {'method':>18s} | " + " ".join(f"{k:>9s}" for k in order))
        base_b = None
        for m in METHODS:
            sm = summarise(rows, m)
            if base_b is None:
                base_b = {k: sm[k]["b50"] for k in sm}
            else:
                worst = max(abs(sm[k]["b50"] - base_b[k]) for k in sm if k in base_b)
                assert worst < 1e-9, f"bearing moved with depth method ({worst}) -- impossible"
            best = min((k for k in order if k in sm), key=lambda k: sm[k]["e50"])
            print(f"    {m:>18s} | "
                  + " ".join(f"{sm[k]['e50']:9.3f}" if k in sm else " " * 9 for k in order)
                  + f"   argmin {best}")
        print("    (3-D median, mm. Bearing is identical across methods by construction "
              "and is asserted.)")


if __name__ == "__main__":
    main()
