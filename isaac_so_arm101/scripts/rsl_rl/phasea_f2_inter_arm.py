"""F2 — would an inter-arm constraint ever bind during AP episodes? (design §2.2). CPU only.

The AP executor (ap1_osc.py OSC.step, :297-489) has NO inter-arm term; only distances are logged:
  per_env.npz['inter_arm_min']  min origin-to-origin distance, left_link3-6 x right_link3-6, m, post-step
  per_env.npz['inter_all_min']  the same over every left_*/right_* body (10 cells only)
  per_env.npz['cbf_env']        fraction of joints pinned by the joint-rate CBF (the constraint that exists)
Bars (pre-declared): 0.20 m = the (o) co-primary; r_sum + 0.03 m = a declared collision proxy
(--r-sum is an ASSUMPTION until read from the oscbf sphere model; origin-to-origin distance d bounds
surface clearance from below by d - r_sum only where both links are sphere-covered at their origins).
Verdict rule: the Phase-E deferral stands iff inter_all_min never falls below r_sum + 0.03 on any
drive row of any cell AND the 0.20 m bar is crossed on < 1 % of drive env-steps.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_f2_inter_arm.py [--r-sum 0.10]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from phasea_common import OUT_ROOT, ROOT, load_cell, md_table, write_csv

BAR_O = 0.20


def phase_masks(d):
    T, N = d["per_env"]["inter_arm_min"].shape
    if "ap2" in d and "amp" in d["ap2"]:
        amp = np.asarray(d["ap2"]["amp"])
        Tm = min(T, amp.shape[0])
        drive = np.zeros((T, N), bool); hold = np.zeros((T, N), bool)
        drive[:Tm] = amp[:Tm] > 0; hold[:Tm] = ~(amp[:Tm] > 0)
        return drive, hold, ("amp>0" if Tm == T else f"amp>0 on first {Tm} of {T} rows; rest unclassified")
    return np.ones((T, N), bool), np.zeros((T, N), bool), "all rows (no ap2 amp)"


def stats(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "min": float(x.min()), "p1": float(np.percentile(x, 1)), "p10": float(np.percentile(x, 10)),
            "p50": float(np.percentile(x, 50))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-sum", type=float, default=0.10, help="declared link-radius sum, m (ASSUMPTION)")
    ap.add_argument("--margin", type=float, default=0.03, help="modelled margin, m (AP_EXECUTION_CONTRACT_v1.md:72)")
    args = ap.parse_args()
    bar_c = args.r_sum + args.margin
    cells = sorted(p.parent for p in (ROOT / "p3_results").rglob("per_env.npz"))
    rows, verdict_fail = [], []
    n_drive_total = n_below_o_total = 0
    for cell in cells:
        pe = np.load(cell / "per_env.npz")
        if "inter_arm_min" not in pe.files:
            continue
        d = load_cell(cell)
        drive, hold, phase_src = phase_masks(d)
        rel = str(cell.relative_to(ROOT / "p3_results"))
        j = d.get("json", {}); drv = j.get("driver") or j.get("ap2", {}).get("driver") or ("sweep" if j.get("mode") == "sweep" else "?")
        for key in ("inter_arm_min", "inter_all_min"):
            if key not in pe.files:
                continue
            x = np.asarray(pe[key], dtype=np.float64)
            for ph, m in (("drive", drive), ("hold", hold)):
                if not m.any():
                    continue
                v = x[m]
                st = stats(v)
                below_o = float((v < BAR_O).mean()); below_c = float((v < bar_c).mean())
                rows.append({"cell": rel, "driver": drv, "metric": key, "phase": ph, "phase_src": phase_src, **st,
                             "frac_below_0.20": below_o, f"frac_below_{bar_c:.3f}": below_c,
                             "min_below_collision_bar": bool(st["min"] < bar_c),
                             "max": float(v.max()), "frac_at_0.300_cap": float((np.abs(v - 0.300) < 1e-4).mean())})
                if key == "inter_all_min" and ph == "drive":
                    n_drive_total += v.size; n_below_o_total += int((v < BAR_O).sum())
                    if st["min"] < bar_c:
                        verdict_fail.append((rel, st["min"]))
        if "cbf_env" in pe.files:
            c = np.asarray(pe["cbf_env"], dtype=np.float64)
            for ph, m in (("drive", drive), ("hold", hold)):
                if m.any():
                    rows.append({"cell": rel, "driver": drv, "metric": "cbf_env_active_frac", "phase": ph, "phase_src": phase_src,
                                 "n": int(m.sum()), "p50": float(np.median(c[m])), "frac_active": float((c[m] > 0).mean()),
                                 "mean_frac_joints_pinned": float(c[m].mean())})
    cols = ["cell", "driver", "metric", "phase", "phase_src", "n", "min", "p1", "p10", "p50", "max", "frac_at_0.300_cap", "frac_below_0.20",
            f"frac_below_{bar_c:.3f}", "min_below_collision_bar", "frac_active", "mean_frac_joints_pinned"]
    out = OUT_ROOT / "F2"
    write_csv(out / "per_cell.csv", rows, cols)
    frac_o = n_below_o_total / max(n_drive_total, 1)
    deferral_stands = (not verdict_fail) and (frac_o < 0.01)
    md = ["# F2 — inter-arm distances during AP episodes", "",
          f"Cells with `inter_arm_min`: {sum(1 for r in rows if r['metric']=='inter_arm_min' and r['phase']=='drive')}; "
          f"with `inter_all_min`: {sum(1 for r in rows if r['metric']=='inter_all_min' and r['phase']=='drive')}.",
          f"Bars: 0.20 m ((o) co-primary); collision proxy r_sum + margin = {args.r_sum:.3f} + {args.margin:.3f} = {bar_c:.3f} m "
          f"(**r_sum is a declared assumption**).", "",
          "**Caveat (review 2026-09-12):** `inter_all_min` is CAPPED at 0.300 m by two structurally fixed pairs (left/right base "
          "links and link1, whose origins sit 0.30 m apart on the fixed bases), so its p50 and anything above it are not clearance; "
          "min, p1, p10 and the below-bar fractions are unaffected, and a URDF-FK check in the review confirmed the sub-0.20 m minima "
          "are q-dependent proximities of moving links, not the fixed pair.", "",
          "## Drive rows, inter_all_min (the honest one: every link pair)"]
    tab = [[r["cell"], r["driver"], r["n"], r["min"], r["p1"], r["p10"], r["p50"], r["frac_below_0.20"], r[f"frac_below_{bar_c:.3f}"]]
           for r in rows if r["metric"] == "inter_all_min" and r["phase"] == "drive"]
    md.append(md_table(["cell", "driver", "n", "min", "p1", "p10", "p50", "<0.20", f"<{bar_c:.3f}"], tab)); md.append("")
    md.append("## Drive rows, inter_arm_min (link3-6 only, 27 cells)")
    tab = [[r["cell"], r["driver"], r["n"], r["min"], r["p1"], r["p10"], r["p50"], r["frac_below_0.20"]]
           for r in rows if r["metric"] == "inter_arm_min" and r["phase"] == "drive"]
    md.append(md_table(["cell", "driver", "n", "min", "p1", "p10", "p50", "<0.20"], tab)); md.append("")
    md.append("## The constraint that DOES exist: joint-rate CBF activity (cbf_env > 0), drive rows")
    tab = [[r["cell"], r["driver"], r["frac_active"], r["mean_frac_joints_pinned"]] for r in rows if r["metric"] == "cbf_env_active_frac" and r["phase"] == "drive"]
    md.append(md_table(["cell", "driver", "frac env-steps active", "mean frac joints pinned"], tab)); md.append("")
    md.append("## Verdict (pre-declared rule)")
    md.append(f"inter_all_min drive env-steps below 0.20 m: {n_below_o_total}/{n_drive_total} = {frac_o:.4%}; "
              f"cells with min below the collision bar {bar_c:.3f} m: {len(verdict_fail)} {verdict_fail}")
    md.append(f"**Phase-E deferral {'STANDS' if deferral_stands else 'DOES NOT STAND — escalate'}** under r_sum = {args.r_sum} m.")
    (out / "summary.json").write_text(json.dumps({"r_sum": args.r_sum, "margin": args.margin, "collision_bar": bar_c,
                                                  "frac_below_0.20_drive_all": frac_o, "cells_below_collision_bar": verdict_fail,
                                                  "deferral_stands": deferral_stands}, indent=1))
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
