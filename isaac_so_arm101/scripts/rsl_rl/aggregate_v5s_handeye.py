"""STEP30 aggregator: the hand-eye ROTATION sweep on the WORLD hold, at two hold rates.

Two blocks, each self-contained. Within a block the ONLY thing varying is the injected
hand-eye error, and each block carries its own CAMERA-hold comparator at the SAME hold rate
(STEP27 section 6 asks for exactly that pairing) plus the privileged baseline.

  RATE A -- hold on ALL no-target (V9's rate). World hold `V9w<E>` vs camera hold `V9`.
  RATE B -- hold out-of-frustum only (V7c's rate). World hold `V7c` (E=0, from STEP27) and
            `V7cw<E>` vs camera hold `V7cCAM`.

Co-primaries and the non-overlap rule are unchanged: gate ratio and `tight<15 deg`, split by
condition since STEP29, 3 seeds, degradation only on a disjoint [min, max].
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/mnt/data/isaac_so_arm101/p3_results/v5s_noise")

BLOCKS = [
    ("RATE A -- hold on ALL no-target (V9's rate)", [
        ("none", "baseline (privileged)"),
        ("V9", "camera hold  [comparator]"),
        ("V9w0", "world hold, hand-eye  0 deg"),
        ("V9w5", "world hold, hand-eye  5 deg"),
        ("V9w10", "world hold, hand-eye 10 deg"),
        ("V9w20", "world hold, hand-eye 20 deg"),
        ("V9w45", "world hold, hand-eye 45 deg"),
    ]),
    ("RATE B -- hold OUT-OF-FRUSTUM ONLY (V7c's rate)", [
        ("none", "baseline (privileged)"),
        ("V7cCAM", "camera hold  [comparator]"),
        ("V7c", "world hold, hand-eye  0 deg"),
        ("V7cw5", "world hold, hand-eye  5 deg"),
        ("V7cw10", "world hold, hand-eye 10 deg"),
        ("V7cw20", "world hold, hand-eye 20 deg"),
        ("V7cw45", "world hold, hand-eye 45 deg"),
    ]),
]


def collect():
    runs = defaultdict(dict)
    for f in sorted(ROOT.glob("*_seed*/v5s_gate.json")):
        m = re.fullmatch(r"(.+)_seed(\d+)", f.parent.name)
        if not m:
            continue
        key, seed = m.group(1), int(m.group(2))
        d = json.load(open(f))
        rd, by = d["roll_distribution"], (d.get("injection_diagnostics_by_condition") or {})
        rec = {"ratio": d["gate"]["ratio"]}
        for c in ("static", "moving"):
            rec[f"in_view_{c}"] = d[c]["in_view_frac"]
            rec[f"tight_{c}"] = (rd[c].get("tracking_tight_theta_lt_15") or {}).get(
                "frac_of_samples", float("nan"))
        dg = (by.get("moving") or d.get("injection_diagnostics_last_condition") or {})
        rec["avail"] = dg.get("available_frac")
        rec["err_all"] = dg.get("applied_bearing_err_deg_mean")
        rec["err_held"] = dg.get("held_bearing_err_deg_mean")
        rec["held_frac"] = dg.get("held_frac")
        runs[key][seed] = rec
    return runs


def span(v):
    return (min(v), sum(v) / len(v), max(v))


def main():
    runs = collect()
    METS = ["ratio", "tight_static", "tight_moving", "in_view_static", "in_view_moving"]
    sp = {k: {m: span([r[m] for r in v.values()]) for m in METS}
          for k, v in runs.items() if len(v) >= 1}
    f3 = lambda t: f"{t[0]:.4f}/{t[1]:.4f}/{t[2]:.4f}"
    out = {}

    for title, rows in BLOCKS:
        rows = [(k, lab) for k, lab in rows if k in sp]
        if not rows:
            continue
        base, cam = sp["none"], sp[rows[1][0]]
        print("\n" + "=" * 122 + f"\n{title}\n" + "=" * 122)
        print(f"{'row':<30}{'n':>2}  {'gate ratio':>24}  {'tight<15 STATIC':>24}"
              f"  {'tight<15 MOVING':>24}")
        print("-" * 122)
        for k, lab in rows:
            s, n = sp[k], len(runs[k])
            def mark(m, ref, tag):
                return f" {tag}" if k != "none" and s[m][2] < ref[m][0] else ""
            # flagged against BOTH references: the privileged baseline (b) and the
            # camera hold at this same rate (c). A world hold is only worth its cost if
            # it beats (c); it is only CLEAN if it also overlaps (b).
            def cell(m):
                return f3(s[m]) + mark(m, base, "<b") + (
                    mark(m, cam, "<c") if k not in ("none", rows[1][0]) else "")
            print(f"{lab:<30}{n:>2}  {f3(s['ratio']):>24}  {cell('tight_static'):>26}"
                  f"  {cell('tight_moving'):>26}")

        print(f"\n{'row':<30}  {'in_view STATIC':>24}  {'in_view MOVING':>24}"
              f"  {'held frac':>10}{'err HELD deg':>14}{'err all deg':>13}")
        print("-" * 122)
        for k, lab in rows:
            s = sp[k]
            r0 = list(runs[k].values())[0]
            hf = "--" if r0["held_frac"] is None else f"{r0['held_frac']:.4f}"
            eh = "--" if r0["err_held"] is None else f"{r0['err_held']:.3f}"
            ea = "--" if r0["err_all"] is None else f"{r0['err_all']:.3f}"
            print(f"{lab:<30}  {f3(s['in_view_static']):>24}  {f3(s['in_view_moving']):>24}"
                  f"  {hf:>10}{eh:>14}{ea:>13}")
        out[title] = {k: {"span": sp[k], "seeds": runs[k]} for k, _ in rows}

    print("\n  <b = 3-seed span lies entirely below the privileged baseline's")
    print("  <c = 3-seed span lies entirely below the CAMERA hold at the same hold rate")
    (ROOT / "aggregate_handeye.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {ROOT/'aggregate_handeye.json'}")


if __name__ == "__main__":
    main()
