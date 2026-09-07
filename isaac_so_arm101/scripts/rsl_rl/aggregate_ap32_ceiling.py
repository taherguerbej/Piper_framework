#!/usr/bin/env python3
"""AP-3.2: the re-priced deployable ceiling, beside STEP55's 0.548 (deployable, live stop) and 0.699 (privileged).
    STOP_GATE=claim env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap32_ceiling.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_f import pooled  # noqa: E402
SEEDS = (12345, 12346, 12347)


def main() -> int:
    G = os.environ.get("STOP_GATE", "claim"); TAG = G + "gate" + ("_upper" if os.environ.get("VF_HAT_MAX", "inf") != "inf" else "")
    cj = json.loads((ROOT / "p3_results/ap3/c_map/c_map.json").read_text())["summary"]["ii_prime"]; resid14 = 1.0 - cj["exist_14cm"]
    rows = {"STEP55 privileged (true_vf)": pooled([ROOT / f"p3_results/ap31/ceiling/planner_wr1_true_vf_seed{s}" for s in SEEDS]),
            "STEP55 deployable, LIVE stop on LIVE frames": pooled([ROOT / f"p3_results/ap31/ceiling/planner_wr1_vf_hat_seed{s}" for s in SEEDS]),
            ("deployable, stop on " + G.upper() + " frames" + (" + upper gate 1.036" if TAG.endswith("_upper") else "")): pooled([ROOT / f"p3_results/ap32/ceiling/planner_{TAG}_vf_hat_seed{s}" for s in SEEDS])}
    L = ["### AP-3.2 — item 6's deployable row, re-priced", "", "| row | PARTIAL | success@150 | success@300 | of reachable@300 | exec/cmd | inter-arm |", "|---|---|---|---|---|---|---|"]
    out = {}
    for k, r in rows.items():
        if r is None: L.append(f"| {k} | — not run — | | | | | |"); continue
        adj = r["success_300"] / max(1.0 - resid14, 1e-9); out[k] = {**r, "of_reachable_300": adj}
        L.append(f"| {k} | {r['n_partial']} | {r['success_150']:.3f} ({r['n_success_150']}) | **{r['success_300']:.3f}** ({r['n_success_300']}) | **{adj:.3f}** | {r.get('exec_over_cmd_mean', float('nan')):.3f} | {r['inter_arm_min']:.3f} |")
    L += ["", "**Stage 1's target and D4 gap are written from THIS table** (D4 memory 0.575 raw, STEP51, same pool)."]
    (ROOT / "p3_results/ap32/ceiling.md").write_text("\n".join(L) + "\n"); (ROOT / "p3_results/ap32/ceiling.json").write_text(json.dumps(out, indent=2, default=float))
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
