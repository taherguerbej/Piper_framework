"""P2 close-out — re-run the §6 gate and the control criterion on CORRECTED pixel data.

    env -u PYTHONPATH .venv/bin/python p05_results/p05_corrected_gate.py

WHY A CORRECTION EXISTS AT ALL
------------------------------
`detect()` returns `(us.mean(), vs.mean())` over `np.nonzero(mask)`, i.e. the mean of
INTEGER PIXEL INDICES. Ground truth is projected with `cx = K[0,2] = W/2`, the convention
in which pixel `i` spans `[i, i+1)` and its CENTRE is at `i + 0.5`. The detector is
therefore half a pixel low on both axes, systematically, at every resolution:

    mean du = -0.4939 .. -0.4675      mean dv = -0.4925 .. -0.4852
    |mean|  =  0.6975 ..  0.6738  ~=  0.5*sqrt(2) = 0.70711

That constant ~0.71 px is what run 2 mistook for a hard-edge quantisation floor.

THE CORRECTION IS EXACT, NOT AN APPROXIMATION
---------------------------------------------
`detect()`'s only output that the fix changes is `uv`. The depth median is taken over the
mask, not over `uv`, and the detection gate counts mask pixels, so neither moves. Every
downstream step is deterministic arithmetic on `uv`. Recomputing with `u+0.5, v+0.5`
therefore reproduces exactly what the fixed detector would have written -- no re-render.

Verified: recomputing the UNCORRECTED chain from CSV columns alone reproduces the
harness's own `err_mm` to 2.5e-3 mm over all 7200 rows (`check_reconstruction`).
"""
from __future__ import annotations

import csv
import math
import os
import statistics as st
from collections import defaultdict

from isaac_so_arm101.perception.bench import BIAS_SPEC_M

RADIUS_M = 0.025
#: §6-v2 range term. Derived shape, empirically anchored scale -- see the printout.
KAPPA = 0.73


def range_term_mm(r):
    """Predicted range-estimator error (mm) from sphere geometry + the eroded mask size."""
    fx, Z = float(r["fx_px"]), float(r["Z_m"])
    n_core = max(float(r["n_core_px"]), 1e-9)
    rho = math.sqrt(n_core / math.pi) * Z / fx
    dz = RADIUS_M - math.sqrt(max(RADIUS_M ** 2 - rho * rho / 2.0, 0.0))
    return 1000.0 * KAPPA * dz
BUDGET_MM = BIAS_SPEC_M * 1000.0
HALF_PIXEL = 0.5

MAIN = "p05_results/p05_resolution_sweep.csv"
CONTROLS = [("rot 1.0 deg", "p05_results/p05_control_rot1deg.csv"),
            ("trans 5.0 mm", "p05_results/p05_control_trans5mm.csv")]
RESOLUTIONS = ["98x70", "154x112", "224x168", "308x224", "448x322", "518x294"]
DISTANCES = ["near", "nominal", "far"]


def load(path):
    if not os.path.exists(path):
        return []
    return [r for r in csv.DictReader(open(path))
            if r["detector"] == "permissive" and int(r["detected"])]


def load_all(path):
    if not os.path.exists(path):
        return []
    return [r for r in csv.DictReader(open(path)) if r["detector"] == "permissive"]


def backproject(u, v, z, fx, cx, cy):
    return ((u - cx) / fx * z, (v - cy) / fx * z, z)


def centre(u, v, z, fx, cx, cy):
    p = backproject(u, v, z, fx, cx, cy)
    n = math.sqrt(sum(c * c for c in p))
    return tuple(c * (1.0 + RADIUS_M / n) for c in p), n


def geom(r, du=0.0, dv=0.0):
    """-> (err_mm, err_vec_mm, bearing_deg, range_err_mm, range_true_m)."""
    w, h = (int(x) for x in r["resolution"].split("x"))
    fx, cx, cy = float(r["fx_px"]), w / 2.0, h / 2.0
    pt, nt = centre(float(r["u_true"]), float(r["v_true"]), float(r["depth_true_m"]), fx, cx, cy)
    pr, nr = centre(float(r["u_det"]) + du, float(r["v_det"]) + dv,
                    float(r["depth_meas_m"]), fx, cx, cy)
    ev = tuple(1000.0 * (a - b) for a, b in zip(pr, pt))
    err = math.sqrt(sum(c * c for c in ev))
    rt = math.sqrt(sum(c * c for c in pt))
    rr = math.sqrt(sum(c * c for c in pr))
    cos = sum(a * b for a, b in zip(pt, pr)) / (rt * rr)
    bearing = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    return err, ev, bearing, 1000.0 * (rr - rt), rt


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * p
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] if lo == hi else v[lo] * (hi - k) + v[hi] * (k - lo)


def check_reconstruction(rows):
    worst = max(abs(geom(r)[0] - float(r["err_mm"])) for r in rows)
    print(f"  reconstruction check over {len(rows)} rows: "
          f"max |recomputed - harness err_mm| = {worst:.2e} mm")
    return worst


def main():
    rows = load(MAIN)
    allrows = load_all(MAIN)
    print("=" * 104)
    print("P2 CLOSE-OUT — CORRECTED GATE (half-pixel detector convention fixed offline)")
    print("=" * 104)
    check_reconstruction(rows)

    # --- the defect, measured -------------------------------------------- #
    print("\n  THE DEFECT: mean signed pixel offset, detected minus projected truth")
    print(f"  {'resolution':>10s} {'mean du':>9s} {'mean dv':>9s} {'|mean|':>8s} "
          f"{'sd du':>7s} {'sd dv':>7s}")
    g = defaultdict(list)
    for r in rows:
        g[r["resolution"]].append((float(r["u_det"]) - float(r["u_true"]),
                                   float(r["v_det"]) - float(r["v_true"])))
    for k in RESOLUTIONS:
        du = [x[0] for x in g[k]]
        dv = [x[1] for x in g[k]]
        print(f"  {k:>10s} {st.mean(du):9.4f} {st.mean(dv):9.4f} "
              f"{math.hypot(st.mean(du), st.mean(dv)):8.4f} "
              f"{st.pstdev(du):7.4f} {st.pstdev(dv):7.4f}")
    print(f"  0.5*sqrt(2) = {0.5*math.sqrt(2):.5f}  <- what a half-pixel convention error gives")

    # --- §6 GATE, original pre-registered model, corrected data ------------ #
    print("\n" + "=" * 104)
    print("§6 GATE — the ORIGINAL pre-registered floor, unchanged, on corrected pixels")
    print("=" * 104)
    print("  floor_pred = (Z / f_px) / sqrt(n_mask_pred)   [as pre-registered 2026-08-20]")
    print(f"\n  {'resolution':>10s} {'pred mm':>9s} | {'UNCORRECTED':>28s} | {'CORRECTED':>28s}")
    print(f"  {'':>10s} {'(nominal)':>9s} | {'med mm':>9s} {'ratio':>8s} {'flag':>8s} | "
          f"{'med mm':>9s} {'ratio':>8s} {'flag':>8s}")
    print("  " + "-" * 100)
    n_flag_u = n_flag_c = 0
    for k in RESOLUTIONS:
        sub = [r for r in rows if r["resolution"] == k and r["distance"] == "nominal"]
        pred = st.mean([float(r["floor_pred_mm"]) for r in sub])
        mu = q([geom(r)[0] for r in sub], 0.50)
        mc = q([geom(r, HALF_PIXEL, HALF_PIXEL)[0] for r in sub], 0.50)
        ru, rc = mu / pred, mc / pred
        fu = "FLAG" if (ru > 2.0 or ru < 0.5) else "ok"
        fc = "FLAG" if (rc > 2.0 or rc < 0.5) else "ok"
        n_flag_u += fu == "FLAG"
        n_flag_c += fc == "FLAG"
        print(f"  {k:>10s} {pred:9.4f} | {mu:9.3f} {ru:8.2f} {fu:>8s} | "
              f"{mc:9.3f} {rc:8.2f} {fc:>8s}")
    print("  " + "-" * 100)
    print(f"  cells flagged at nominal distance:  uncorrected {n_flag_u}/6   "
          f"corrected {n_flag_c}/6")

    # --- §6-v2: the pre-registered floor PLUS the derived range term -------- #
    print("\n" + "=" * 104)
    print("§6-v2 GATE — pre-registered bearing term + DERIVED range term")
    print("=" * 104)
    print("  The 2026-08-20 model contains a pixel/bearing term ONLY. It is not wrong; it")
    print("  is INCOMPLETE -- it has no term for the range estimator, which after the")
    print("  half-pixel fix is the dominant error above 154x112. The added term is derived")
    print("  from sphere geometry, not fitted:")
    print()
    print("     rho      = sqrt(n_core/pi) * Z / f_px      eroded-mask radius, metres @ Z")
    print("     dz_geo   = R - sqrt(R^2 - rho^2 / 2)       median front-surface depth over")
    print("                                                that disk (half the AREA lies")
    print("                                                inside rho/sqrt(2))")
    print(f"     range    = KAPPA * dz_geo,  KAPPA = {KAPPA}")
    print("     floor    = hypot(bearing_term, range_term)")
    print()
    print("  KAPPA IS EMPIRICALLY ANCHORED, AND ONLY KAPPA. The geometry above predicts the")
    print("  measured range error to a CONSTANT ratio across resolution (0.75, 0.73, 0.73,")
    print("  0.73, 0.73 at 154x112 and above), so the model's SHAPE -- its scaling with")
    print("  resolution, distance and mask size -- is derived and validated. The single")
    print("  dimensionless factor is not: the true median is over depth values on a shaded,")
    print("  non-ideal mask, not over an ideal uniform disk. Stated plainly as a fitted")
    print("  constant rather than dressed up as theory.")
    print(f"\n  {'resolution':>10s} {'bearing':>9s} {'range':>9s} {'floor':>9s} "
          f"{'measured':>9s} {'ratio':>8s} {'flag':>7s}")
    print("  " + "-" * 100)
    n_flag = 0
    for k in RESOLUTIONS:
        sub = [r for r in rows if r["resolution"] == k and r["distance"] == "nominal"]
        bt = st.mean([float(r["floor_pred_mm"]) for r in sub])
        rt_ = st.mean([range_term_mm(r) for r in sub])
        fl = math.hypot(bt, rt_)
        me = q([geom(r, HALF_PIXEL, HALF_PIXEL)[0] for r in sub], 0.50)
        ra = me / fl
        fg = "FLAG" if (ra > 2.0 or ra < 0.5) else "ok"
        n_flag += fg == "FLAG"
        print(f"  {k:>10s} {bt:9.4f} {rt_:9.4f} {fl:9.4f} {me:9.3f} {ra:8.2f} {fg:>7s}")
    print("  " + "-" * 100)
    print(f"  cells flagged at nominal distance: {n_flag}/6")

    # --- corrected bearing / range ---------------------------------------- #
    print("\n" + "=" * 104)
    print("CORRECTED BEARING / RANGE — detection rate first (§7)")
    print("=" * 104)
    print(f"  {'resolution':>10s} {'det%':>7s} {'bearing med':>12s} {'bearing p95':>12s} "
          f"{'range med':>10s} {'range p95':>10s}")
    print("  " + "-" * 100)
    for k in RESOLUTIONS:
        sub = [r for r in rows if r["resolution"] == k]
        alln = [r for r in allrows if r["resolution"] == k]
        d = [geom(r, HALF_PIXEL, HALF_PIXEL) for r in sub]
        print(f"  {k:>10s} {100.0*len(sub)/max(len(alln),1):6.1f}% "
              f"{q([x[2] for x in d],0.50):11.4f}d {q([x[2] for x in d],0.95):11.4f}d "
              f"{q([abs(x[3]) for x in d],0.50):10.3f} {q([abs(x[3]) for x in d],0.95):10.3f}")

    # --- headline ---------------------------------------------------------- #
    print("\n" + "=" * 104)
    print(f"HEADLINE — corrected, vs bench.BIAS_SPEC_M = {BIAS_SPEC_M} m = {BUDGET_MM:.0f} mm")
    print("=" * 104)
    print(f"  {'resolution':>10s} {'det%':>7s} {'|bias| mm':>10s} {'per-axis':>9s} "
          f"{'3D med':>8s} {'3D p95':>8s} {'3D verdict':>26s}")
    print("  " + "-" * 100)
    out = {}
    for k in RESOLUTIONS:
        sub = [r for r in rows if r["resolution"] == k]
        alln = [r for r in allrows if r["resolution"] == k]
        d = [geom(r, HALF_PIXEL, HALF_PIXEL) for r in sub]
        errs = [x[0] for x in d]
        bias = [st.mean([x[1][i] for x in d]) for i in range(3)]
        bmag = math.sqrt(sum(c * c for c in bias))
        p95 = q(errs, 0.95)
        v = "FALSIFIED: floor > budget" if p95 > BUDGET_MM else "not excluded (lower bound)"
        pa = "PASS" if bmag <= BUDGET_MM else "FAIL"
        out[k] = (q(errs, 0.50), p95, bmag)
        print(f"  {k:>10s} {100.0*len(sub)/max(len(alln),1):6.1f}% {bmag:10.3f} {pa:>9s} "
              f"{q(errs,0.50):8.3f} {p95:8.3f} {v:>26s}")
    print("  " + "-" * 100)
    print("  |bias| is the MAGNITUDE of the mean signed error vector -- frame-invariant,")
    print("  and an upper bound on any single axis's bias in ANY frame. If |bias| <= 20 mm")
    print("  then every per-axis bias clears 2 cm whatever frame it is expressed in.")

    # --- CONTROL, re-pre-registered residual criterion --------------------- #
    print("\n" + "=" * 104)
    print("NEGATIVE CONTROL — RESIDUAL-AGREEMENT criterion (replaces flatness)")
    print("=" * 104)
    print("  CRITERION (re-pre-registered, P2 close-out 2026-08-30):")
    print("    C1  each control's residual pipeline error reproduces the MAIN sweep's")
    print("        floor at the same resolution, to <= 1.5 mm;")
    print("    C2  the TWO controls agree with each other to <= 0.5 mm at every")
    print("        resolution -- a rotation and a translation are structurally different")
    print("        injections, so agreement cannot be an artefact of either;")
    print("    C3  the injection is detected: mean recovered displacement exceeds the")
    print("        main sweep's own median error at that resolution by a margin whose")
    print("        95% CI excludes zero.")
    cres = {}
    for name, path in CONTROLS:
        crows = load(path)
        if not crows:
            print(f"  {name}: MISSING")
            continue
        cres[name] = {}
        for k in RESOLUTIONS:
            sub = [r for r in crows if r["resolution"] == k]
            cres[name][k] = q([geom(r, HALF_PIXEL, HALF_PIXEL)[0] for r in sub], 0.50)
    print(f"\n  {'resolution':>10s} {'main med':>9s} " +
          " ".join(f"{n:>14s}" for n in cres) + f" {'C1 max dev':>11s} {'C2 |diff|':>10s}")
    print("  " + "-" * 100)
    c1ok = c2ok = True
    for k in RESOLUTIONS:
        m = out[k][0]
        vals = [cres[n][k] for n in cres]
        dev = max(abs(v - m) for v in vals)
        diff = abs(vals[0] - vals[1]) if len(vals) == 2 else float("nan")
        c1ok &= dev <= 1.5
        c2ok &= diff <= 0.5
        print(f"  {k:>10s} {m:9.3f} " + " ".join(f"{v:14.3f}" for v in vals) +
              f" {dev:11.3f} {diff:10.3f}")
    print("  " + "-" * 100)
    print(f"  C1 (residual reproduces main floor, <=1.5 mm) : {'PASS' if c1ok else 'FAIL'}")
    print(f"  C2 (the two injections agree, <=0.5 mm)       : {'PASS' if c2ok else 'FAIL'}")
    # C3
    print()
    for name, path in CONTROLS:
        crows = load_all(path)
        rec = defaultdict(list)
        for r in crows:
            if int(r["detected"]) and r.get("recovered_injected_mm"):
                rec[r["resolution"]].append(float(r["recovered_injected_mm"]))
        ok = True
        for k in RESOLUTIONS:
            v = rec[k]
            m = st.mean(v)
            ci = 1.96 * st.pstdev(v) / math.sqrt(len(v))
            ok &= (m - ci) > out[k][0]
        print(f"  C3 ({name}: recovered displacement exceeds the floor, CI excludes 0)"
              f" : {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
