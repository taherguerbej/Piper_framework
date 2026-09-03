"""STEP29 aggregator: the STEP27/28 metrics SPLIT BY CONDITION (static vs moving).

The standing co-primaries are the gate ratio and `tight<15 deg`. The gate is
`in_view_moving / in_view_static` and so is condition-less by construction; `tight<15 deg`
was only ever read off the MOVING rollout (`aggregate_v5s_noise.collect`), even though the
eval already records it for both. STEP29's question -- does a hold that fires on ALL
no-target frames hurt the DEPLOYMENT case (a static target) as much as the moving one --
needs the static column, so this script reads both and applies the same non-overlap rule
per condition.

Availability is likewise per condition here: the injector's accumulators are zeroed by the
full reset opening each rollout, so the historical
`injection_diagnostics_last_condition` field is the MOVING rollout only. Runs made before
`injection_diagnostics_by_condition` existed show "--" in the static column.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/mnt/data/isaac_so_arm101/p3_results/v5s_noise")
ORDER = ["none", "V4a", "V7cCAM", "V9"]
LABEL = {"none": "baseline (privileged)", "V4a": "V4a bursts + HOLD camera",
         "V7cCAM": "V7c-cam (comparator)", "V9": "V9 hold on ALL no-target"}


def collect():
    runs = defaultdict(dict)
    for f in sorted(ROOT.glob("*_seed*/v5s_gate.json")):
        key = f.parent.name.split("_seed")[0]
        if key not in LABEL:
            continue
        d = json.load(open(f))
        rd = d["roll_distribution"]
        by = d.get("injection_diagnostics_by_condition") or {}
        rec = {"ratio": d["gate"]["ratio"]}
        for c in ("static", "moving"):
            rec[f"in_view_{c}"] = d[c]["in_view_frac"]
            rec[f"tight_{c}"] = (rd[c].get("tracking_tight_theta_lt_15") or {}).get(
                "frac_of_samples", float("nan"))
            dg = by.get(c) or ({} if c == "static" else
                               (d.get("injection_diagnostics_last_condition") or {}))
            rec[f"avail_{c}"] = dg.get("available_frac")
            rec[f"err_{c}"] = dg.get("applied_bearing_err_deg_mean")
        runs[key][int(f.parent.name.split("seed")[-1])] = rec
    return runs


def span(v):
    return (min(v), sum(v) / len(v), max(v))


def main():
    runs = collect()
    keys = ["ratio", "tight_static", "tight_moving", "in_view_static", "in_view_moving"]
    sp = {k: {m: span([r[m] for r in v.values()]) for m in keys} for k, v in runs.items()}
    b = sp["none"]
    f3 = lambda t: f"{t[0]:.4f}/{t[1]:.4f}/{t[2]:.4f}"

    print(f"{'variant':<28}{'n':>2}  {'gate ratio':>24}  {'tight<15 STATIC':>24}"
          f"  {'tight<15 MOVING':>24}")
    print("-" * 108)
    for k in ORDER:
        if k not in runs:
            continue
        s = sp[k]
        mark = lambda m: (" DEGRADED" if k != "none" and s[m][2] < b[m][0] else "")
        print(f"{LABEL[k]:<28}{len(runs[k]):>2}  {f3(s['ratio']):>24}  "
              f"{f3(s['tight_static']) + mark('tight_static'):>24}  "
              f"{f3(s['tight_moving']) + mark('tight_moving'):>24}")

    print(f"\n{'variant':<28}  {'in_view STATIC':>24}  {'in_view MOVING':>24}")
    print("-" * 82)
    for k in ORDER:
        if k not in runs:
            continue
        s = sp[k]
        mark = lambda m: (" DEGRADED" if k != "none" and s[m][2] < b[m][0] else "")
        print(f"{LABEL[k]:<28}  {f3(s['in_view_static']) + mark('in_view_static'):>24}  "
              f"{f3(s['in_view_moving']) + mark('in_view_moving'):>24}")

    print(f"\n{'variant':<28}{'seed':>7}  {'avail STATIC':>13}{'avail MOVING':>14}"
          f"{'err STATIC':>12}{'err MOVING':>12}")
    print("-" * 88)
    fmt = lambda x, w, p: ("--".rjust(w) if x is None else f"{x:>{w}.{p}f}")
    for k in ORDER:
        if k not in runs:
            continue
        for sd, r in sorted(runs[k].items()):
            print(f"{LABEL[k]:<28}{sd:>7}  {fmt(r['avail_static'],13,4)}"
                  f"{fmt(r['avail_moving'],14,4)}{fmt(r['err_static'],12,3)}"
                  f"{fmt(r['err_moving'],12,3)}")

    (ROOT / "aggregate_v9_conditions.json").write_text(
        json.dumps({k: {"span": sp[k], "seeds": runs[k]} for k in runs}, indent=1,
                   default=float))
    print(f"\nwrote {ROOT/'aggregate_v9_conditions.json'}")


if __name__ == "__main__":
    main()
