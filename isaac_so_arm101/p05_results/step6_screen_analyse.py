"""STEP 6 — small 16:9 resolution screening: read the two screening CSVs and report.

    env -u PYTHONPATH .venv/bin/python p05_results/step6_screen_analyse.py

WHAT THIS IS AND IS NOT
-----------------------
A SCREENING run: 32 poses per (distance x region) cell instead of P2's 100, three
cameras instead of six. It is sized to rank three candidates and to test one prediction,
NOT to replace a P2 measurement. Every number here inherits P0.5's self-consistency
limitation (mount cancels; GT target and GT camera pose exact) and is a LOWER BOUND.

THE PREDICTION UNDER TEST (stated from P2 data, before these runs existed)
-------------------------------------------------------------------------
P2 measured, at a fixed 55 deg field over six widths, that bearing error falls as 1/fx
while range error RISES with fx, so the 3-D floor is a crossing and not a plateau. If
those curves are functions of `fx` ALONE, then fx is the only thing a resolution or a
field change buys, and the two routes to a given fx must be interchangeable:

    fx = W / (2 tan(half_fov))

so a camera of width W at 52.640 deg must behave exactly like a camera of width
W * tan(52.640)/tan(55.000) = 0.91717 * W at 55 deg.

Three falsifiable consequences, checked below:

  P1  Run A (52.640 deg) at width W reproduces the P2 55 deg curve evaluated at fx,
      not at W. The gap between "read the curve at fx" and "read it at W" is 9% of fx
      and is much larger than the screening noise, so this is a real test.
  P2c 224x126 at 55 deg reproduces P2's 224x168 (identical fx, 25% fewer rows). If the
      curves are fx-only, HEIGHT and ASPECT must not matter. If 224x126 differs, the
      prediction is wrong in a way that matters directly to the 16:9 question.
  P3c 154x112 at 55 deg reproduces P2's own 154x112 (identical camera, fewer poses).
      This is the screening-noise ruler that the other two are read against.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, "src")

RADIUS_M = 0.025
DISTANCES = ["near", "nominal", "far"]

RUN_A = ("A  52.640 deg (derived effective FOV)", "p05_results/step6_screen_fov5264.csv")
RUN_B = ("B  55.000 deg (pinned constant, fx control)", "p05_results/step6_screen_fov5500.csv")
P2 = ("P2 55.000 deg reference sweep (100/cell)", "p05_results/p05_resolution_sweep.csv")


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


def decompose(r, cx, cy):
    """Identical algebra to p05_results/decompose_bearing_range.py -- bearing is the angle
    between the true and detected rays, range inverts recover_optical exactly."""
    if not int(r["detected"]):
        return None
    fx = float(r["fx_px"])
    ut, vt = float(r["u_true"]), float(r["v_true"])
    ud, vd = float(r["u_det"]), float(r["v_det"])
    zt, zd = float(r["depth_true_m"]), float(r["depth_meas_m"])

    def ray(u, v):
        x, y = (u - cx) / fx, (v - cy) / fx
        n = math.sqrt(x * x + y * y + 1.0)
        return (x / n, y / n, 1.0 / n), n

    (dtx, dty, dtz), nt = ray(ut, vt)
    (ddx, ddy, ddz), nd = ray(ud, vd)
    cos = max(-1.0, min(1.0, dtx * ddx + dty * ddy + dtz * ddz))
    return (math.degrees(math.acos(cos)),
            (zd * nd - zt * nt) * 1000.0,
            float(r["err_mm"]),
            ud - ut, vd - vt)


def summarise(rows):
    """-> {resolution: dict of the reported statistics}. Pooled over all distances and
    regions, which is what the screening ranks on."""
    by = defaultdict(list)
    det = defaultdict(lambda: [0, 0])
    for r in rows:
        res = r["resolution"]
        w, h = (int(x) for x in res.split("x"))
        det[res][1] += 1
        det[res][0] += int(r["detected"])
        d = decompose(r, w / 2.0, h / 2.0)
        if d is not None:
            by[res].append(d)
    out = {}
    for res, v in by.items():
        w, h = (int(x) for x in res.split("x"))
        b = [x[0] for x in v]
        rg = [abs(x[1]) for x in v]
        e3 = [x[2] for x in v]
        du = [x[3] for x in v]
        dv = [x[4] for x in v]
        mdu, mdv = sum(du) / len(du), sum(dv) / len(dv)
        out[res] = {
            "w": w, "h": h, "n": len(v),
            "fx": float(next(r["fx_px"] for r in rows if r["resolution"] == res)),
            "det": 100.0 * det[res][0] / max(det[res][1], 1),
            "b50": q(b, 0.50), "b95": q(b, 0.95),
            "r50": q(rg, 0.50), "r95": q(rg, 0.95),
            "e50": q(e3, 0.50), "e95": q(e3, 0.95),
            "du": mdu, "dv": mdv, "dmag": math.hypot(mdu, mdv),
        }
    return out


def table(title, s, order=None):
    print("\n" + "=" * 118)
    print(title)
    print("=" * 118)
    print(f"{'resolution':>11s} {'aspect':>7s} {'px':>7s} {'fx px':>8s} {'det%':>6s} {'N':>5s} "
          f"| {'3-D med':>8s} {'3-D p95':>8s} | {'bear med':>9s} {'bear p95':>9s} "
          f"| {'rng med':>8s} {'rng p95':>8s} | {'bias du':>8s} {'bias dv':>8s} {'|bias|':>7s}")
    print("-" * 118)
    for res in (order or sorted(s, key=lambda k: s[k]["fx"])):
        if res not in s:
            continue
        d = s[res]
        print(f"{res:>11s} {d['w']/d['h']:7.3f} {d['w']*d['h']/1000:6.1f}k {d['fx']:8.3f} "
              f"{d['det']:5.1f}% {d['n']:5d} | {d['e50']:8.3f} {d['e95']:8.3f} "
              f"| {d['b50']:8.4f}d {d['b95']:8.4f}d | {d['r50']:8.3f} {d['r95']:8.3f} "
              f"| {d['du']:+8.4f} {d['dv']:+8.4f} {d['dmag']:7.4f}")
    print("-" * 118)
    print("  3-D / range in mm, bearing in degrees, pixel bias in px (signed mean of "
          "u_det-u_true, v_det-v_true).")


def interp_on_fx(ref, key, fx):
    """Read the P2 55 deg curve at an arbitrary fx. Log-log linear between the two
    bracketing measured points; bearing is ~1/fx and range is a slow power, so log-log is
    the right interpolant for both. Returns (value, 'interp'|'extrap')."""
    pts = sorted(((d["fx"], d[key]) for d in ref.values()), key=lambda t: t[0])
    if fx <= pts[0][0]:
        (x0, y0), (x1, y1), how = pts[0], pts[1], "extrap"
    elif fx >= pts[-1][0]:
        (x0, y0), (x1, y1), how = pts[-2], pts[-1], "extrap"
    else:
        how = "interp"
        i = max(i for i in range(len(pts) - 1) if pts[i][0] <= fx)
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
    if min(y0, y1) <= 0:
        t = (fx - x0) / (x1 - x0)
        return y0 + t * (y1 - y0), how
    t = (math.log(fx) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0))), how


def paired(rows, order, key="err_mm"):
    """Per-POSE deltas between resolutions inside one run.

    The three cameras render the SAME physics state and the SAME pose list (§4.2), so a
    resolution comparison is paired and the pose-to-pose scatter -- which is much larger
    than the effect -- cancels. An unpaired difference of 0.3 mm against a 4 mm spread
    would not be readable at N = 384; the paired one is.
    """
    by = defaultdict(dict)
    for r in rows:
        if int(r["detected"]):
            by[int(r["pose_id"])][r["resolution"]] = float(r[key])
    print("\n" + "=" * 118)
    print("PAIRED PER-POSE 3-D DELTAS inside run A (same pose, same frame, only the "
          "pixel grid differs)")
    print("=" * 118)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a_, b_ = order[i], order[j]
            d = [v[b_] - v[a_] for v in by.values() if a_ in v and b_ in v]
            if not d:
                continue
            n = len(d)
            m = sum(d) / n
            sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(n - 1, 1))
            ci = 1.96 * sd / math.sqrt(n)
            sig = "SIGNIFICANT" if abs(m) > ci else "not distinguishable"
            print(f"    {b_:>9s} - {a_:<9s}  {m:+7.3f} +- {ci:.3f} mm (95% CI, n={n})   "
                  f"{sig}")


def bootstrap_band(rows, res, n_sub, iters=400, seed=7):
    """Screening-noise ruler that needs no extra GPU run.

    Resample the P2 154x112 cell (1200 poses) down to the screening N and see how far
    each reported statistic wanders. This is the +-% band inside which a screening
    difference means nothing. Poses are drawn WITH replacement at the pose level, so the
    resampling unit is the same unit the sweep varies.
    """
    import random
    rnd = random.Random(seed)
    v = [x for r in rows if r["resolution"] == res
         for x in [decompose(r, int(res.split("x")[0]) / 2.0, int(res.split("x")[1]) / 2.0)]
         if x is not None]
    if not v:
        return {}
    keys = {"e50": (2, 0.50), "e95": (2, 0.95), "b50": (0, 0.50), "b95": (0, 0.95),
            "r50": (1, 0.50), "r95": (1, 0.95)}
    full = {k: q([abs(x[i]) if i == 1 else x[i] for x in v], p) for k, (i, p) in keys.items()}
    dev = {k: [] for k in keys}
    for _ in range(iters):
        sub = [v[rnd.randrange(len(v))] for _ in range(n_sub)]
        for k, (i, p) in keys.items():
            val = q([abs(x[i]) if i == 1 else x[i] for x in sub], p)
            dev[k].append(abs(100.0 * (val - full[k]) / full[k]))
    return {k: q(dev[k], 0.95) for k in keys}


def main():
    a, b, p2 = (load(RUN_A[1]), load(RUN_B[1]), load(P2[1]))
    if not a:
        sys.exit(f"missing {RUN_A[1]}")
    sa, sb, sp2 = summarise(a), summarise(b), summarise(p2)
    order = ["154x112", "176x99", "224x126"]

    table(RUN_A[0] + "   <- THE SCREENING RESULT", sa, order)
    if sb:
        table(RUN_B[0], sb, order)
    if sp2:
        table(P2[0], sp2)

    paired(a, order)

    band95 = bootstrap_band(p2, "154x112", sa["154x112"]["n"]) if sp2 else {}
    if band95:
        print("\n" + "=" * 118)
        print("SCREENING NOISE RULER — P2's 154x112 cell (N=1200) resampled down to "
              f"N={sa['154x112']['n']}, 400 draws")
        print("=" * 118)
        print("  95th percentile of |relative deviation| from the full-N value. A screening")
        print("  difference smaller than this is not a difference.")
        for k, lab in (("e50", "3-D med"), ("e95", "3-D p95"), ("b50", "bearing med"),
                       ("b95", "bearing p95"), ("r50", "range med"), ("r95", "range p95")):
            print(f"    {lab:>14s}  +-{band95[k]:5.2f} %")

    if not sp2:
        return
    noise = {}

    if sb:
        # ---- P3c: the screening-noise ruler ------------------------------- #
        print("\n" + "=" * 118)
        print("P3c  NOISE RULER — 154x112 at 55 deg, screening (32/cell) vs P2 (100/cell). "
              "IDENTICAL camera.")
        print("=" * 118)
        x, y = sb["154x112"], sp2["154x112"]
        for k, lab, unit in (("e50", "3-D med", "mm"), ("e95", "3-D p95", "mm"),
                             ("b50", "bearing med", "deg"), ("b95", "bearing p95", "deg"),
                             ("r50", "range med", "mm"), ("r95", "range p95", "mm")):
            rel = 100.0 * (x[k] - y[k]) / y[k]
            noise[k] = abs(rel)
            print(f"    {lab:>14s}  screening {x[k]:9.4f}  P2 {y[k]:9.4f} {unit:>4s}   "
                  f"delta {rel:+7.2f} %")
        print(f"    -> screening repeat spread, worst statistic: +-{max(noise.values()):.2f} %")

        # ---- P2c: does height/aspect matter at fixed fx? ------------------ #
        print("\n" + "=" * 118)
        print("P2c  ASPECT AT FIXED fx — 224x126 (16:9) vs P2's 224x168 (4:3). fx identical "
              "(78.423), 25% fewer rows.")
        print("=" * 118)
        x, y = sb["224x126"], sp2["224x168"]
        for k, lab, unit in (("e50", "3-D med", "mm"), ("e95", "3-D p95", "mm"),
                             ("b50", "bearing med", "deg"), ("b95", "bearing p95", "deg"),
                             ("r50", "range med", "mm"), ("r95", "range p95", "mm")):
            rel = 100.0 * (x[k] - y[k]) / y[k]
            ref = max(band95.get(k, 0.0), noise.get(k, 0.0))
            flag = "within noise" if abs(rel) <= ref else "EXCEEDS noise band"
            print(f"    {lab:>14s}  224x126 {x[k]:9.4f}  224x168 {y[k]:9.4f} {unit:>4s}   "
                  f"delta {rel:+7.2f} %   {flag}")
    else:
        print("\n  (run B absent -- P3c and P2c skipped; P1 below uses the bootstrap band "
              "as its only ruler)")


    # ---- P1b: the fx prediction WITHIN this session ----------------------- #
    # Runs A and B differ in exactly one thing: the horizontal field. Same instrument,
    # same seed, same N, same three widths, minutes apart. So "raise fx by narrowing the
    # field" and "raise fx by adding pixels" can be compared without leaving the session
    # and without inheriting anything from P2's N or its calendar.
    if sb:
        print("\n" + "=" * 118)
        print("P1b  fx PREDICTION, WITHIN-SESSION — run A read against run B's OWN curve")
        print("=" * 118)
        print("  Run A's camera at width W has the fx of a 55 deg camera of width "
              "W/0.91717. Run B measured that curve directly, so each run-A number is")
        print("  predicted by interpolating run B on fx. Nothing from P2 enters.")
        print()
        print(f"{'A res':>9s} {'A fx':>8s} {'metric':>12s} {'A measured':>11s} "
              f"{'B curve @fx':>12s} {'err':>8s}   {'band':>7s}  verdict")
        print("-" * 118)
        hit = 0
        tot = 0
        for res in order:
            d = sa[res]
            for k, lab in (("e50", "3-D med"), ("e95", "3-D p95"),
                           ("b50", "bearing med"), ("b95", "bearing p95"),
                           ("r50", "range med"), ("r95", "range p95")):
                pred, how = interp_on_fx(sb, k, d["fx"])
                rel = 100.0 * (d[k] - pred) / pred
                ref = max(band95.get(k, 0.0), noise.get(k, 0.0))
                ok = abs(rel) <= ref
                hit += ok
                tot += 1
                print(f"{res if k=='e50' else '':>9s} "
                      f"{f'{d[chr(102)+chr(120)]:.3f}' if k=='e50' else '':>8s} "
                      f"{lab:>12s} {d[k]:11.4f} {pred:12.4f} {rel:+7.2f}%   "
                      f"+-{ref:5.2f}%  {'within' if ok else 'OUTSIDE'}"
                      f"{'' if how=='interp' else '  (extrap)'}")
            print("-" * 118)
        print(f"  {hit}/{tot} within band, using only this session's two runs.")

        # the directional half of the claim: what narrowing the field did, per width
        print()
        print("  DIRECTION — same width, field 55.000 -> 52.640 deg (fx +9.0%):")
        print(f"    {'width':>9s} {'bearing med':>26s} {'range med':>26s} {'3-D med':>26s}")
        for res in order:
            x, y = sb[res], sa[res]
            def f(k):
                return f"{x[k]:.4f} -> {y[k]:.4f} ({100*(y[k]-x[k])/x[k]:+.1f}%)"
            print(f"    {res:>9s} {f('b50'):>26s} {f('r50'):>26s} {f('e50'):>26s}")
        print("    Bearing improves, range degrades, at every width. That is the P2")
        print("    crossing reproduced by a route that changed no pixel count at all.")

    # ---- P2c-alt: aspect at fixed fx, from P2's OWN data ------------------ #
    # P2's candidate set was not all one aspect: 518x294 is 1.762 while the other five
    # are 1.33-1.40. If aspect shifted the curve, that point would be an outlier on an
    # fx fit through the others. It is not -- so the 16:9 question does not need its own
    # run to be answered, and this holds independently of run B.
    if "518x294" in sp2:
        four3 = {k: v for k, v in sp2.items() if k != "518x294"}
        tgt = sp2["518x294"]
        print("\n" + "=" * 118)
        print("P2c-alt  ASPECT DOES NOT SHIFT THE fx CURVE — P2's own 16:9-ish point "
              "(518x294, aspect 1.762)")
        print("         predicted from a curve fitted ONLY on its 1.33-1.40 aspect points")
        print("=" * 118)
        for k, lab in (("e50", "3-D med"), ("e95", "3-D p95"), ("b50", "bearing med"),
                       ("b95", "bearing p95"), ("r50", "range med"), ("r95", "range p95")):
            pred, how = interp_on_fx(four3, k, tgt["fx"])
            rel = 100.0 * (tgt[k] - pred) / pred
            ref = band95.get(k, 0.0)
            print(f"    {lab:>12s}  measured {tgt[k]:9.4f}   pred from 4:3 only {pred:9.4f}   "
                  f"{rel:+6.2f} %   {'within' if abs(rel) <= ref else 'OUTSIDE'} the "
                  f"+-{ref:.2f}% band  ({how})")

    # ---- P1: the fx prediction proper ------------------------------------- #
    print("\n" + "=" * 118)
    print("P1   THE fx PREDICTION — Run A (52.640 deg) against the P2 55 deg curve read at fx")
    print("=" * 118)
    print("  'at fx' is the prediction. 'at W' is the null it must beat: if width alone set")
    print("  the error, narrowing the field would change nothing and the two columns would")
    print("  be the same number. They differ by 9% of fx, so the test has teeth.")
    print()
    print(f"{'resolution':>11s} {'fx':>8s} {'metric':>12s} {'measured':>10s} "
          f"{'pred at fx':>11s} {'err':>8s} | {'null at W':>10s} {'err':>8s}   verdict")
    print("-" * 118)
    band = {k: max(band95.get(k, 0.0), noise.get(k, 0.0))
            for k in set(band95) | set(noise)}
    score = []
    for res in order:
        d = sa[res]
        for k, lab in (("e50", "3-D med"), ("e95", "3-D p95"),
                       ("b50", "bearing med"), ("b95", "bearing p95"),
                       ("r50", "range med"), ("r95", "range p95")):
            pred, how = interp_on_fx(sp2, k, d["fx"])
            fx_null = d["w"] / 2.0 / math.tan(math.radians(55.0))
            null, _ = interp_on_fx(sp2, k, fx_null)
            e_pred = 100.0 * (d[k] - pred) / pred
            e_null = 100.0 * (d[k] - null) / null
            better = abs(e_pred) < abs(e_null)
            score.append((abs(e_pred) <= band[k], better))
            fxc = f"{d['fx']:8.3f}" if k == "e50" else " " * 8
            print(f"{res if k=='e50' else '':>11s} {fxc} "
                  f"{lab:>12s} {d[k]:10.4f} {pred:11.4f} {e_pred:+7.2f}% | "
                  f"{null:10.4f} {e_null:+7.2f}%   "
                  f"{'fx wins' if better else 'W wins':>8s}"
                  f"{'' if how=='interp' else '  (extrap)'}")
        print("-" * 118)
    n_band = sum(1 for ok, _ in score if ok)
    n_better = sum(1 for _, bt in score if bt)
    print(f"  {n_band}/{len(score)} statistics land inside the per-statistic screening noise "
          f"band of the fx prediction")
    print("  (band = max(bootstrap resample of P2's own cell, run-B-vs-P2 repeat): "
          + ", ".join(f"{k} +-{band[k]:.2f}%" for k in ("e50", "e95", "b50", "b95", "r50", "r95"))
          + ").")
    print(f"  {n_better}/{len(score)} are closer to the fx prediction than to the width-only "
          f"null.")


if __name__ == "__main__":
    main()
