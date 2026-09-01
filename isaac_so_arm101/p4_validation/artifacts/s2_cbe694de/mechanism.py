"""Attribute 4b's divergence: convert the bearing error back to PIXELS.

If footprint alone set the accuracy, two cells with the same n_mask would have
the same METRIC error. If instead the metric error is a pixel error divided by
f_px, then two cells with the same n_mask have the same PIXEL error and metric
errors in the ratio of their focal lengths. This distinguishes the two.
"""
import csv, math, statistics as st
from pathlib import Path
SP = Path("/mnt/data/tmp/claude-1000/-mnt-data-oscbf-piper-fork/227f1339-e877-4616-9d40-0ed56eba4363/scratchpad")
cells = {}
for f, tag in (("p4_size_154x112.csv","154x112"), ("p4_size_92x67.csv","92x67")):
    for r in csv.DictReader(open(SP/f)):
        if r["detected"] != "True":
            continue
        k = (tag, float(r["diam_cm"]), float(r["Z_planned"]))
        theta = math.radians(float(r["recover_bearing_deg"]))
        cells.setdefault(k, []).append((
            theta * float(r["fx"]),                                   # px centroid error
            theta * float(r["range_m"]) * 1000.0,                     # mm bearing error
            float(r["n_mask_px"]), float(r["fx"])))
print(f"{'cell':>22} {'n_mask':>7} {'fx':>8} {'bearing px':>11} {'bearing mm':>11} "
      f"{'px*sqrt(n)':>11}")
for k in sorted(cells, key=lambda k: (k[2], -k[1], k[0])):
    v = cells[k]
    px = st.median(x[0] for x in v); mm = st.median(x[1] for x in v)
    n = st.median(x[2] for x in v); fx = v[0][3]
    print(f"{k[0]+' '+str(int(k[1]))+'cm @'+f'{k[2]:.2f}m':>22} {n:>7.1f} {fx:>8.3f} "
          f"{px:>11.3f} {mm:>11.2f} {px*math.sqrt(n):>11.3f}")
print("""
Read the two equal-footprint pairs (they are the 4b comparison):
  0.50 m:  3cm@154x112 n=9.0   vs  5cm@92x67 n=8.5
  0.30 m:  3cm@154x112 n=24.5  vs  5cm@92x67 n=24.5
If 'bearing px' matches within a pair while 'bearing mm' does not, the metric
error is a pixel error divided by f_px and FOOTPRINT ALONE DOES NOT SET IT.""")
