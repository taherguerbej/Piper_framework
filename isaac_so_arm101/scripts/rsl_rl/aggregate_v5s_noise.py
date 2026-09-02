"""STEP27 aggregator: variant table with across-seed spreads and the non-overlap verdict.

THE GATE IS A RATIO, and that is a trap this table is built to expose. `moving / static`
cancels any degradation that hits both conditions equally, so a variant can hold the ratio
at 1.03 while `in_view_frac` collapses in BOTH arms. The ratio is the pre-registered
verdict, but `in_view_moving` is reported beside it at equal weight and a large absolute
drop is called out even when the ratio passes.

Non-overlap rule (the only basis for a degradation claim): a variant degrades on a metric
iff its 3-seed [min, max] lies entirely below the baseline's 3-seed [min, max].
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/mnt/data/isaac_so_arm101/p3_results/v5s_noise")
ORDER = ["none", "V1", "V2", "V3", "V4a", "V4b", "V4c", "V5a", "V5b", "V5c", "V6", "V7", "V7c", "V7n"]
LABEL = {
    "none": "baseline (privileged)", "V1": "V1 CLEAR noise", "V2": "V2 PARTIAL noise",
    "V3": "V3 HIDDEN noise", "V4a": "V4a bursts + HOLD camera",
    "V4b": "V4b bursts + HOLD world", "V4c": "V4c bursts + no hold (live)",
    "V5a": "V5a range true (= V4b)", "V5b": "V5b range held", "V5c": "V5c range prior",
    "V6": "V6 prior start (1 s)", "V7": "V7 COMBINED (bursts drop)", "V7c": "V7c COMBINED (OC-1: live thru burst)", "V7n": "V7n combined, no OOF drop",
}


def collect():
    runs = defaultdict(dict)
    for f in sorted(ROOT.glob("*_seed*/v5s_gate.json")):
        d = json.load(open(f))
        var = d.get("variant", "none")
        seed = int(f.parent.name.split("seed")[-1])
        mv = d["roll_distribution"]["moving"].get("tracking_tight_theta_lt_15") or {}
        runs[var][seed] = {
            "ratio": d["gate"]["ratio"],
            "in_view_moving": d["moving"]["in_view_frac"],
            "in_view_static": d["static"]["in_view_frac"],
            "tight_moving": mv.get("frac_of_samples", float("nan")),
            "bearing_p50_moving": d["moving"]["bearing_deg_p50"],
            "diag": d.get("injection_diagnostics_last_condition"),
            "dir": f.parent.name,
        }
    return runs


def span(vals):
    return (min(vals), sum(vals) / len(vals), max(vals))


def main():
    runs = collect()
    base = runs.get("none")
    if not base:
        print("no baseline runs found"); return
    bspan = {k: span([v[k] for v in base.values()]) for k in
             ("ratio", "in_view_moving", "tight_moving")}

    print(f"baseline seeds: {sorted(base)}   n={len(base)}")
    print(f"{'variant':<30}{'n':>2} {'ratio min/mean/max':>26} {'in_view_moving':>26} "
          f"{'tight<15deg':>24}  verdict")
    print("-" * 128)
    table = {}
    for var in ORDER:
        if var not in runs:
            continue
        rr = runs[var]
        s = {k: span([v[k] for v in rr.values()]) for k in
             ("ratio", "in_view_moving", "tight_moving")}
        # non-overlap vs baseline, per metric
        deg = {k: s[k][2] < bspan[k][0] for k in s}
        if var == "none":
            verdict = "reference"
        elif len(rr) < 3:
            # The non-overlap rule needs a spread. A single-seed dip is noise, by the
            # task's own pre-registration, so no degradation may be claimed from one run.
            verdict = f"n={len(rr)}, NO CLAIM (needs 3 seeds)"
        elif deg["ratio"]:
            verdict = "GATE DEGRADED (non-overlap)"
        elif s["ratio"][0] < 0.95:
            verdict = "below 0.95 bar"
        elif deg["in_view_moving"]:
            verdict = "ratio ok, IN-VIEW DEGRADED"
        elif deg["tight_moving"]:
            # The gate cannot see this: theta<15 deg tightens INSIDE the 55 deg cone, so a
            # variant can hold both in_view and the ratio while tracking visibly loosens.
            verdict = "ratio ok, TIGHTNESS DEGRADED"
        else:
            verdict = "no degradation"
        table[var] = {"span": s, "degraded": deg, "verdict": verdict,
                      "seeds": {k: v for k, v in rr.items()}}
        f3 = lambda t: f"{t[0]:.4f}/{t[1]:.4f}/{t[2]:.4f}"
        print(f"{LABEL.get(var,var):<30}{len(rr):>2} {f3(s['ratio']):>26} "
              f"{f3(s['in_view_moving']):>26} {f3(s['tight_moving']):>24}  {verdict}")

    print("\nInjection diagnostics (one seed each): available / out-of-frustum / applied bearing err deg")
    for var in ORDER:
        if var in runs:
            d = list(runs[var].values())[0]["diag"]
            if d:
                print(f"  {LABEL.get(var,var):<30} avail {d['available_frac']:.4f}  "
                      f"oof {d['out_of_frustum_frac']:.4f}  err {d['applied_bearing_err_deg_mean']:8.4f}")
    (ROOT / "aggregate.json").write_text(json.dumps(table, indent=1, default=float))
    print(f"\nwrote {ROOT/'aggregate.json'}")


if __name__ == "__main__":
    main()
