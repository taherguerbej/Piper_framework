"""P4 PILOT — judge the 5,000-frame pilot against STEP15 §2's PRE-REGISTERED bands.

    env -u PYTHONPATH .venv/bin/python p3_results/p4_pilot_analyse.py

Verdict rules were fixed BEFORE the pilot ran (HANDOFF_STEP15 §2):
  inside band AND under hard bar  -> PASS
  under bar but outside band      -> INVESTIGATE (a defect, not a new baseline)
  over any hard bar               -> FAIL
"""
from __future__ import annotations
import csv, json
from collections import Counter
import numpy as np

OUT = "p3_results/p4_pilot_5k"
rep = json.load(open(f"{OUT}/report.json"))
rows = list(csv.DictReader(open(f"{OUT}/manifest.csv")))
rt, g6 = rep["round_trip_clear"], rep["gates"]["G6_cam_pose_residual_mm"]["value"] \
    if "gates" in rep and "G6_cam_pose_residual_mm" in rep.get("gates", {}) else (rep["round_trip_clear"], None)

# --- pre-registered bands (STEP15 §2; episode bootstrap of Step 13, B=4000) -----------
BANDS = {  # key in round_trip_clear: (baseline, lo, hi, hard_bar, absolute_on_signed)
    "p95_3d_mm":      (2.2522, 1.9834, 2.5210, 6.690, False),
    "med_3d_mm":      (1.0485, 0.9542, 1.1428, 4.739, False),
    "p95_bearing_deg":(0.1972, 0.1820, 0.2124, 0.3721, False),
    "p95_range_mm":   (1.6072, 1.3591, 1.8553, 6.444, False),
    "mean_du_px":     (0.0023, -0.0248, 0.0295, 0.15, True),
    "mean_dv_px":     (0.0097, -0.0080, 0.0273, 0.15, True),
}
NAMES = {"p95_3d_mm": "G1 3-D p95", "med_3d_mm": "G2 3-D med",
         "p95_bearing_deg": "G3 bearing p95", "p95_range_mm": "G4 range p95",
         "mean_du_px": "G5 mean du", "mean_dv_px": "G5 mean dv"}

print("=" * 100)
print(f"P4 PILOT vs STEP 13 BASELINE   n_CLEAR = {rt['n']}   (baseline n = 303)")
print("=" * 100)
print(f"{'gate':<16}{'baseline':>10}{'pilot':>10}{'accept range':>22}{'bar':>8}{'verdict':>14}")
verdicts = []
for k, (base, lo, hi, bar, signed_abs) in BANDS.items():
    v = rt[k]
    under_bar = (abs(v) if signed_abs else v) <= bar
    in_band = lo <= v <= hi
    verdict = "PASS" if under_bar and in_band else ("INVESTIGATE" if under_bar else "FAIL")
    verdicts.append(verdict)
    print(f"{NAMES[k]:<16}{base:>10.4f}{v:>10.4f}   [{lo:>8.4f},{hi:>8.4f}]{bar:>8.3f}{verdict:>14}")
g6v = rep.get("g6_worst_residual_mm") or max(float(r["cam_pose_residual_mm"]) for r in rows)
print(f"{'G6 pose resid':<16}{'0.7510':>10}{g6v:>10.4f}   {'(absolute bar only)':>22}{1.0:>8.3f}"
      f"{'PASS' if g6v <= 1.0 else 'FAIL':>14}")
verdicts.append("PASS" if g6v <= 1.0 else "FAIL")
worst = ("FAIL" if "FAIL" in verdicts else "INVESTIGATE" if "INVESTIGATE" in verdicts else "PASS")
print(f"\nOVERALL: {worst}")

# --- realized mix, splits, roll ------------------------------------------------------
n = len(rows)
rc = rep["regime_counts"]
print(f"\nregime mix   CLEAR {rc['CLEAR']/n:.3f}  PARTIAL {rc['PARTIAL']/n:.3f}  "
      f"HIDDEN {rc['HIDDEN']/n:.3f}   (wanted 0.60/0.15/0.25 +-0.07)")
sc = Counter(r["split"] for r in rows)
se = Counter()
for r in rows: se[(r["split"], r["episode_id"])] = 1
ec = Counter(k[0] for k in se)
print(f"splits (frames)  " + "  ".join(f"{k} {sc.get(k,0)}" for k in ("train","val","test","ood")))
print(f"splits (episodes)" + "  ".join(f" {k} {ec.get(k,0)}" for k in ("train","val","test","ood")))
ep_split = {}
for r in rows:
    ep_split.setdefault(r["episode_id"], set()).add(r["split"])
leak = [e for e, s in ep_split.items() if len(s) > 1]
print(f"episode leakage across splits: {leak or 'NONE'}")

roll = np.array([float(r["horizon_roll_deg"]) for r in rows])
print(f"\nroll: min {roll.min():+.1f}  med {np.median(roll):+.1f}  max {roll.max():+.1f}   "
      f"|dev from +45.6| > 45deg: {np.mean(np.abs((roll-45.6+180)%360-180)>45)*100:.0f}%")
h, e = np.histogram(roll, bins=12, range=(-180, 180))
for i, c in enumerate(h):
    print(f"  [{e[i]:+7.0f},{e[i+1]:+7.0f})  {c:5d}  {'#' * int(c / 25)}")
ood_band = np.mean((roll >= 120) & (roll < 156)) * 100
print(f"in the OOD band [+120,+156): {ood_band:.1f}% of frames (expect ~10%)")
