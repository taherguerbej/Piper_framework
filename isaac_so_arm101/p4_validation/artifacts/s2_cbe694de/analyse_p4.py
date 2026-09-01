"""TEST 4 analysis — PAIRED, offline, from the two CSVs already rendered.

Pairing is by ROW ORDER, which the generator makes exact: for each Z it draws a
placement and renders BOTH sizes at that identical p_w before drawing the next.
The two resolution runs share --seed, and the placement draw depends only on
tan_h (a constant) and tan_v = 0.5*H/fy (invariant under a pure resolution
scale), so the SAME placements were used at 92x67 -- verified below on range_m.

Bearing is reported in mm at the target's own range (theta * Z * 1000) so it is
commensurate with the range term and with HANDOFF 4.1's table.
"""
import csv, math, statistics as st
from pathlib import Path
import numpy as np

SP = Path("/mnt/data/tmp/claude-1000/-mnt-data-oscbf-piper-fork/227f1339-e877-4616-9d40-0ed56eba4363/scratchpad")
def load(f):
    rows = list(csv.DictReader(open(SP / f)))
    for r in rows:
        for k in ("fx","diam_cm","Z_planned","range_m","n_analytic_px","n_mask_px",
                  "err_mm","range_err_mm","recover_bearing_deg","n_core_px","core_radius_px"):
            r[k] = float(r[k]) if r[k] not in ("","nan") else float("nan")
        r["detected"] = r["detected"] == "True"
        r["core_at_floor"] = r["core_at_floor"] == "True"
        r["bearing_mm"] = math.radians(r["recover_bearing_deg"]) * r["range_m"] * 1000.0
        r["abs_range_mm"] = abs(r["range_err_mm"])
    return rows

hi, lo = load("p4_size_154x112.csv"), load("p4_size_92x67.csv")

# --- placement identity across the two resolution runs -----------------------
d = max(abs(a["range_m"] - b["range_m"]) for a, b in zip(hi, lo))
print(f"placement identity across resolutions: max |d range_m| = {d*1000:.4f} mm "
      f"(same draws; the tiny residual is the arm's own re-settle)")
print(f"fx: 154x112 = {hi[0]['fx']:.4f}   92x67 = {lo[0]['fx']:.4f}   "
      f"ratio {lo[0]['fx']/hi[0]['fx']:.4f} (92/154 = {92/154:.4f})\n")

def cell(rows, diam, Z):
    return [r for r in rows if r["diam_cm"] == diam and r["Z_planned"] == Z]

def med(rows, k):
    v = [r[k] for r in rows if r["detected"]]
    return st.median(v) if v else float("nan")

print("="*100)
print("PER-CELL SUMMARY  (median over detected frames; n = placements rendered)")
print(f"{'res':>9} {'diam':>6} {'Z':>6} {'n':>4} {'det%':>6} {'n_anal':>7} {'n_mask':>7} "
      f"{'n_core':>7} {'floor%':>7} {'bearing':>9} {'range':>8} {'total':>8}")
cells = {}
for tag, rows in (("154x112", hi), ("92x67", lo)):
    for Z in (0.3, 0.5):
        for diam in (5.0, 3.0):
            c = cell(rows, diam, Z)
            det = [r for r in c if r["detected"]]
            key = (tag, diam, Z)
            cells[key] = c
            fl = 100*sum(r["core_at_floor"] for r in det)/len(det) if det else float('nan')
            print(f"{tag:>9} {diam:>5.0f}c {Z:>6.2f} {len(c):>4} "
                  f"{100*len(det)/len(c):>5.0f}% {med(c,'n_analytic_px'):>7.0f} "
                  f"{med(c,'n_mask_px'):>7.0f} {med(c,'n_core_px'):>7.1f} {fl:>6.0f}% "
                  f"{med(c,'bearing_mm'):>9.2f} {med(c,'abs_range_mm'):>8.2f} "
                  f"{med(c,'err_mm'):>8.2f}")

def paired(a, b, k):
    """Paired differences b-a over frames where BOTH are detected."""
    dd = [rb[k] - ra[k] for ra, rb in zip(a, b) if ra["detected"] and rb["detected"]]
    if not dd:
        return None
    arr = np.array(dd)
    rng = np.random.default_rng(7)
    boot = np.median(rng.choice(arr, (4000, arr.size)), axis=1)
    pos = int((arr > 0).sum()); n = arr.size
    # two-sided exact sign test
    from math import comb
    kk = min(pos, n - pos)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(kk + 1)) / 2**n)
    return dict(n=n, median=float(np.median(arr)), lo=float(np.percentile(boot, 2.5)),
                hi=float(np.percentile(boot, 97.5)), pos=pos, p=p)

def show(title, A, B, note=""):
    print(f"\n{title}   {note}")
    print(f"  {'metric':<12} {'A med':>9} {'B med':>9} {'paired d':>10} "
          f"{'95% CI':>20} {'B>A':>9} {'sign p':>9}")
    for k, lbl in (("bearing_mm","bearing"), ("abs_range_mm","range"),
                   ("err_mm","total"), ("n_mask_px","n_mask"), ("n_core_px","n_core")):
        r = paired(A, B, k)
        if r is None:
            continue
        print(f"  {lbl:<12} {med(A,k):>9.2f} {med(B,k):>9.2f} {r['median']:>+10.2f} "
              f"[{r['lo']:>+7.2f},{r['hi']:>+7.2f}] {r['pos']:>4}/{r['n']:<4} {r['p']:>9.4f}")

print("\n" + "="*100)
print("4a  THE SIZE CONTRAST at fixed resolution 154x112  (A = 5 cm, B = 3 cm)")
for Z in (0.5, 0.3):
    show(f"  Z = {Z:.2f} m", cells[("154x112",5.0,Z)], cells[("154x112",3.0,Z)],
         "(HANDOFF 4.1 predicts, at 0.5 m: 1.89->2.68 bearing, 0.64->1.10 range, 2.00->2.89 total)"
         if Z == 0.5 else "")

print("\n" + "="*100)
print("4b  THE EQUIVALENCE:  3 cm @ 154x112   vs   5 cm @ 92x67")
print("    (R/Z)*f_px:  3cm@154 -> 0.015/Z*53.916 = %.4f/Z ;  5cm@92 -> 0.025/Z*32.2095 = %.4f/Z"
      % (0.015*53.916, 0.025*32.2095))
for Z in (0.5, 0.3):
    show(f"  Z = {Z:.2f} m", cells[("154x112",3.0,Z)], cells[("92x67",5.0,Z)],
         "(A = 3cm@154x112, B = 5cm@92x67 -- the equivalence predicts NO difference)")

print("\n" + "="*100)
print("CONTROL  the same size across resolutions (A = 5cm@154x112, B = 5cm@92x67):")
for Z in (0.5, 0.3):
    show(f"  Z = {Z:.2f} m", cells[("154x112",5.0,Z)], cells[("92x67",5.0,Z)])
