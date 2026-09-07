#!/usr/bin/env python3
"""STEP52 (f): the executor-aware ceiling — the gradient planner against D5 and D4, with (c)'s
budget-limited residual subtracted before the bar is read.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap3_f.py --root p3_results/ap3

The planner is the (f) driver of `ap1_osc.py`: the same 16 x {2, 5} cm probe D5 uses, read as a
finite-difference gradient with each direction weighted by what the executor can execute along it,
re-planned every 5 steps. Success is scored on the TRUE exit (analytic vf >= 0.90) at 150 and at 300
steps, pooled over seeds, PARTIAL starts only — the same population and rule as STEP51 §2.1.

Pre-registered (the brief): >= 0.70 at 300. Written down BEFORE the run, from (c): the fraction of
PARTIAL starts with no CLEAR viewpoint within the budget is the BUDGET's, not the planner's, and is
subtracted first. Below 0.60 after that subtraction, the residual is the executor/envelope.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (12345, 12346, 12347)
AA_BAND_ENVS = 2                      # STEP51 §2.4, pooled over ~72 envs


def pooled(cells):
    sv, tex, ex, n = [], [], [], 0
    js = []
    for d in cells:
        if not (d / "ap2.npz").exists():
            continue
        z = np.load(d / "ap2.npz"); js.append(json.loads((d / "ap1_osc.json").read_text()))
        sv.append(z["start_vf"])
        tex.append(z["true_exit_step"] if "true_exit_step" in z.files else z["exit_step"])
        ex.append(z["exit_step"]); n += 1
    if not n:
        return None
    sv = np.concatenate(sv); tex = np.concatenate(tex); ex = np.concatenate(ex)
    part = (sv > 0.10) & (sv < 0.90)
    out = {"n_cells": n, "n_partial": int(part.sum())}
    for H in (150, 300):
        s = part & (tex >= 1) & (tex <= H)
        out[f"success_{H}"] = float(s.sum() / max(part.sum(), 1)); out[f"n_success_{H}"] = int(s.sum())
    w = [j.get("wall_exec", {}) for j in js if j.get("wall_exec")]
    if w:
        out["exec_over_cmd_mean"] = float(np.mean([x["exec_over_cmd_mean"] for x in w]))
        out["frac_fully_blocked"] = float(np.mean([x["frac_fully_blocked"] for x in w]))
    out["in_view"] = float(np.mean([j["in_view_frac"] for j in js]))
    out["inter_arm_min"] = float(np.min([j["inter_arm_min_m"] for j in js]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "p3_results/ap3")
    ap.add_argument("--stop", default="true_vf", help="which (p) stop the planner cells were run with")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()
    rows = {
        f"(f) planner, stop = {args.stop}": pooled([args.root / "f_ceiling" / f"planner_{args.stop}_seed{s}" for s in args.seeds]),
        "D5 greedy oracle (STEP51)": pooled([ROOT / "p3_results/ap2" / f"oracle_A0.30_seed{s}" for s in args.seeds]),
        "D4 memory ascent (STEP51)": pooled([ROOT / "p3_results/ap2" / f"memory_A0.30_seed{s}" for s in args.seeds]),
        "D1 circle (STEP51)": pooled([ROOT / "p3_results/ap2" / f"circle_A0.30_seed{s}" for s in args.seeds]),
    }
    cmap = args.root / "c_map" / "c_map.json"
    resid7 = resid14 = float("nan")
    if cmap.exists():
        cj = json.loads(cmap.read_text())["summary"]["ii_prime"]
        resid7 = 1.0 - cj["exist"]["7 cm (150 steps nominal)"]; resid14 = 1.0 - cj["exist_14cm"]
    L = ["### (f) the executor-aware ceiling", "",
         f"PARTIAL starts pooled over {len(args.seeds)} seeds; success = the TRUE exit (analytic vf ≥ 0.90) within the "
         f"horizon. The A/A band is ±{AA_BAND_ENVS} envs pooled (STEP51 §2.4).", "",
         "| row | PARTIAL starts | success at 150 | success at 300 | exec/cmd | fully blocked | in_view | inter-arm min |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in rows.items():
        if r is None:
            L.append(f"| {k} | — not run — | | | | | | |")
            continue
        L.append(f"| {k} | {r['n_partial']} | {r['success_150']:.3f} ({r['n_success_150']}) | "
                 f"{r['success_300']:.3f} ({r['n_success_300']}) | {r.get('exec_over_cmd_mean', float('nan')):.3f} | "
                 f"{r.get('frac_fully_blocked', float('nan')):.3f} | {r['in_view']:.3f} | {r['inter_arm_min']:.3f} |")
    p = rows[f"(f) planner, stop = {args.stop}"]
    if p and np.isfinite(resid14):
        adj150 = p["success_150"] / max(1.0 - resid7, 1e-9)
        adj300 = p["success_300"] / max(1.0 - resid14, 1e-9)
        L += ["", f"**(c)'s budget-limited residual, written down before this ran**: {resid7:.3f} of PARTIAL starts have "
                  f"no CLEAR viewpoint within 7 cm under (ii′), {resid14:.3f} none within 14 cm. Of what EXISTS inside the "
                  f"budget the planner reaches {adj150:.3f} at 150 and **{adj300:.3f}** at 300.",
              "", f"Pre-registered bar: ≥ 0.70 at 300 — raw {p['success_300']:.3f} "
                  f"({'PASS' if p['success_300'] >= 0.70 else 'FAIL'}); of what exists, {adj300:.3f} "
                  f"({'PASS' if adj300 >= 0.70 else 'FAIL'}). "
                  + ("Below 0.60 of what exists → the residual is the executor/envelope, and Stage 1's target is the "
                     "measured ceiling, not 0.70." if adj300 < 0.60 else "")]
    txt = "\n".join(L)
    (args.root / "f_ceiling.md").write_text(txt + "\n")
    (args.root / "f_ceiling.json").write_text(json.dumps({"rows": rows, "residual_7cm": resid7, "residual_14cm": resid14},
                                                         indent=2, default=float))
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
