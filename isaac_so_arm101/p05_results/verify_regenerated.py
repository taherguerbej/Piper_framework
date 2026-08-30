"""P2 item 1 — do the regenerated CSVs match the close-out's corrected table?

    env -u PYTHONPATH .venv/bin/python p05_results/verify_regenerated.py

The close-out computed its numbers from the PRE-FIX CSVs by adding +0.5 px offline. The
CSVs have since been regenerated with the fixed detector, so the same numbers must now
come out with NO offset applied. Any disagreement means the offline correction and the
real fix are not the same thing.
"""
from __future__ import annotations

import math
import sys

sys.path.insert(0, "p05_results")
from p05_corrected_gate import (RESOLUTIONS, geom, load, load_all, q, range_term_mm,  # noqa: E402
                                MAIN, CONTROLS, BUDGET_MM)
import statistics as st  # noqa: E402

# The close-out's published corrected table (HANDOFF_P2_closeout_2026-08-30.md §5).
EXPECT = {                # |bias|, 3D med, 3D p95, bearing med, bearing p95, rng med, rng p95
    "98x70":   (2.618, 3.404, 10.776, 0.2046, 0.5032, 2.720, 8.446),
    "154x112": (1.917, 3.159,  4.460, 0.1214, 0.2481, 2.760, 4.296),
    "224x168": (2.598, 3.651,  4.793, 0.0848, 0.2092, 3.485, 4.745),
    "308x224": (3.161, 4.215,  5.243, 0.0675, 0.1981, 4.100, 5.229),
    "448x322": (3.711, 4.723,  5.677, 0.0526, 0.1941, 4.661, 5.671),
    "518x294": (3.887, 4.899,  5.814, 0.0498, 0.1940, 4.843, 5.808),
}
GATE_EXPECT = {"98x70": 0.56, "154x112": 0.91, "224x168": 1.00,
               "308x224": 1.02, "448x322": 1.01, "518x294": 1.01}
TOL_MM, TOL_DEG, TOL_RATIO = 0.02, 0.002, 0.02


def main():
    rows, allrows = load(MAIN), load_all(MAIN)
    if not rows:
        sys.exit(f"missing {MAIN}")

    print("=" * 100)
    print("VERIFY — regenerated CSVs vs the close-out's corrected table")
    print("=" * 100)
    print("\n  1. THE FIX IS IN THE DATA: mean signed pixel offset should now be ~0")
    print(f"  {'resolution':>10s} {'mean du':>9s} {'mean dv':>9s}   (pre-fix: -0.49, -0.49)")
    ok_fix = True
    for k in RESOLUTIONS:
        sub = [r for r in rows if r["resolution"] == k]
        du = st.mean([float(r["u_det"]) - float(r["u_true"]) for r in sub])
        dv = st.mean([float(r["v_det"]) - float(r["v_true"]) for r in sub])
        ok_fix &= abs(du) < 0.05 and abs(dv) < 0.05
        print(f"  {k:>10s} {du:9.4f} {dv:9.4f}")
    print(f"  -> {'PASS' if ok_fix else 'FAIL'}: the +0.5 px correction is baked into the data")

    print("\n  2. VALUES MATCH (computed with NO offset -- the data is already correct)")
    hdr = ("resolution", "|bias|", "3D med", "3D p95", "brg med", "brg p95", "rng med", "rng p95")
    print("  " + " ".join(f"{h:>9s}" for h in hdr))
    print("  " + "-" * 88)
    worst = {"mm": 0.0, "deg": 0.0}
    allok = True
    for k in RESOLUTIONS:
        sub = [r for r in rows if r["resolution"] == k]
        d = [geom(r) for r in sub]                     # <-- no offset
        errs = [x[0] for x in d]
        bias = [st.mean([x[1][i] for x in d]) for i in range(3)]
        got = (math.sqrt(sum(c * c for c in bias)), q(errs, 0.50), q(errs, 0.95),
               q([x[2] for x in d], 0.50), q([x[2] for x in d], 0.95),
               q([abs(x[3]) for x in d], 0.50), q([abs(x[3]) for x in d], 0.95))
        exp = EXPECT[k]
        flags = []
        for i, (g_, e_) in enumerate(zip(got, exp)):
            tol = TOL_DEG if i in (3, 4) else TOL_MM
            key = "deg" if i in (3, 4) else "mm"
            worst[key] = max(worst[key], abs(g_ - e_))
            if abs(g_ - e_) > tol:
                flags.append(hdr[i + 1])
        allok &= not flags
        mark = "OK" if not flags else "DIFFERS: " + ",".join(flags)
        print(f"  {k:>9s} " + " ".join(f"{v:9.3f}" for v in got) + f"  {mark}")
        print(f"  {'expected':>9s} " + " ".join(f"{v:9.3f}" for v in exp))
    print("  " + "-" * 88)
    print(f"  worst deviation: {worst['mm']:.4f} mm, {worst['deg']:.5f} deg "
          f"(tolerances {TOL_MM} mm / {TOL_DEG} deg)")
    print(f"  -> {'PASS' if allok else 'FAIL'}")

    print("\n  3. §6-v2 GATE reproduces")
    print(f"  {'resolution':>10s} {'floor':>9s} {'measured':>9s} {'ratio':>7s} "
          f"{'expected':>9s} {'flag':>6s}")
    print("  " + "-" * 88)
    gok = True
    nflag = 0
    for k in RESOLUTIONS:
        sub = [r for r in rows if r["resolution"] == k and r["distance"] == "nominal"]
        fl = math.hypot(st.mean([float(r["floor_pred_mm"]) for r in sub]),
                        st.mean([range_term_mm(r) for r in sub]))
        me = q([geom(r)[0] for r in sub], 0.50)
        ra = me / fl
        fg = "FLAG" if (ra > 2.0 or ra < 0.5) else "ok"
        nflag += fg == "FLAG"
        gok &= abs(ra - GATE_EXPECT[k]) <= TOL_RATIO
        print(f"  {k:>10s} {fl:9.4f} {me:9.3f} {ra:7.2f} {GATE_EXPECT[k]:9.2f} {fg:>6s}")
    print("  " + "-" * 88)
    print(f"  cells flagged: {nflag}/6   -> {'PASS' if (gok and nflag == 0) else 'FAIL'}")

    # controls
    print("\n  4. CONTROLS (C1 <=1.5 mm vs main floor, C2 <=0.5 mm between injections)")
    main_med = {k: q([geom(r)[0] for r in rows if r["resolution"] == k], 0.50)
                for k in RESOLUTIONS}
    cres = {}
    for name, path in CONTROLS:
        cr = load(path)
        if not cr:
            print(f"     {name}: MISSING")
            continue
        cres[name] = {k: q([geom(r)[0] for r in cr if r["resolution"] == k], 0.50)
                      for k in RESOLUTIONS}
    if len(cres) == 2:
        print(f"  {'resolution':>10s} {'main':>8s} " +
              " ".join(f"{n:>14s}" for n in cres) + f" {'C1':>7s} {'C2':>7s}")
        print("  " + "-" * 88)
        c1 = c2 = True
        for k in RESOLUTIONS:
            v = [cres[n][k] for n in cres]
            dev = max(abs(x - main_med[k]) for x in v)
            dif = abs(v[0] - v[1])
            c1 &= dev <= 1.5
            c2 &= dif <= 0.5
            print(f"  {k:>10s} {main_med[k]:8.3f} " + " ".join(f"{x:14.3f}" for x in v) +
                  f" {dev:7.3f} {dif:7.3f}")
        print("  " + "-" * 88)
        print(f"  C1 {'PASS' if c1 else 'FAIL'}   C2 {'PASS' if c2 else 'FAIL'}")

    print("\n" + "=" * 100)
    print(f"OVERALL: {'PASS — repo CSVs now match the close-out' if (ok_fix and allok and gok) else 'FAIL'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
