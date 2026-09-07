#!/usr/bin/env python3
"""AP-3.1 item 6: the ceiling re-measured on the pinned executor -- (f)'s scorer, verbatim, on the item-6 cells.

    W_R=1 env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap31_ceiling.py

Two stop rows (privileged true_vf, the (p) stop = live vf_hat), scored at 150/300 on the pooled
PARTIAL-start population (72 = 24 x 3 seeds; NAMED in the table), (c)'s residual subtracted as (f) did.
Beside STEP53 (f): 0.597 raw / 0.693 of reachable -- same anchor, same pool, a clean comparison.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_f import pooled, AA_BAND_ENVS  # noqa: E402

SEEDS = (12345, 12346, 12347)


def main() -> int:
    W = os.environ.get("W_R", "1"); out = ROOT / "p3_results/ap31"
    cj = json.loads((ROOT / "p3_results/ap3/c_map/c_map.json").read_text())["summary"]["ii_prime"]
    resid7 = 1.0 - cj["exist"]["7 cm (150 steps nominal)"]; resid14 = 1.0 - cj["exist_14cm"]
    rows = {"(f) STEP53, task hold, live, stop = true_vf": pooled([ROOT / "p3_results/ap3/f_ceiling" / f"planner_true_vf_seed{s}" for s in SEEDS])}
    for R in ("true_vf", "vf_hat"):
        rows[f"item 6, pinned executor (w_r {W}, joint hold, live), stop = {R}"] = pooled([ROOT / "p3_results/ap31/ceiling" / f"planner_wr{W}_{R}_seed{s}" for s in SEEDS])
    L = [f"### AP-3.1 item 6 — the ceiling on the pinned executor (A = 0.30, live denominator, joint hold + hysteresis, w_r = {W})", "",
         f"Population: the pooled PARTIAL-start pool, 3 seeds (STEP53's 72 = 24 x 3). Success = TRUE exit (vf ≥ 0.90) within the horizon. "
         f"A/A band ±{AA_BAND_ENVS} envs on that pool = ±{AA_BAND_ENVS/72:.3f}.", "",
         "| row | PARTIAL starts | success at 150 | success at 300 | of reachable at 300 | exec/cmd | fully blocked | in_view | inter-arm |",
         "|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for k, r in rows.items():
        if r is None:
            L.append(f"| {k} | — not run — | | | | | | | |"); continue
        adj = r["success_300"] / max(1.0 - resid14, 1e-9); res[k] = {**r, "of_reachable_300": adj}
        L.append(f"| {k} | {r['n_partial']} | {r['success_150']:.3f} ({r['n_success_150']}) | **{r['success_300']:.3f}** ({r['n_success_300']}) | "
                 f"**{adj:.3f}** | {r.get('exec_over_cmd_mean', float('nan')):.3f} | {r.get('frac_fully_blocked', float('nan')):.3f} | {r['in_view']:.3f} | {r['inter_arm_min']:.3f} |")
    L += ["", f"(c)'s residual, pre-registered: {resid7:.3f} of PARTIAL starts have no CLEAR viewpoint within 7 cm, {resid14:.3f} none within 14 cm — "
              f"subtracted before any verdict (the 'of reachable' column). Comparator STEP53 (f): 0.597 raw / 0.693 of reachable at 300.",
          "", "**Stage 1's target = the true_vf row's 'of reachable at 300'; the D4 gap = that row minus D4 memory's 0.575 raw (STEP51) on the same pool. "
              "Written as numbers in the handoff.**"]
    (out / "ceiling.md").write_text("\n".join(L) + "\n"); (out / "ceiling.json").write_text(json.dumps({"rows": res, "resid7": resid7, "resid14": resid14}, indent=2, default=float))
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
