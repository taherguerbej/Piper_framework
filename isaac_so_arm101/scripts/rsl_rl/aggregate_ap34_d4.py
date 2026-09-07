#!/usr/bin/env python3
"""AP-3.4 A (STEP58) — the deployable D4 number, and the four rows on ONE footing.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap34_d4.py

The missing cell: D4 (memory ascent) under (p)'s EXACT stop -- the identical configuration item 6's
deployable planner row used (`--stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat`, joint hold +
hysteresis, `student-gate-base-rd1d-diag`). Everything else is STEP51's memory cell unchanged.

Success is `aggregate_ap3_f.pooled` VERBATIM (PARTIAL starts, TRUE exit within the horizon, pooled over the
three seeds); "of reachable" divides by 1 - (c)'s 14 cm budget residual, exactly as the item-6 table does.
`stops_at_truly_CLEAR` and `never stopped` are `aggregate_ap31_stop.rollout`'s, so a success difference can
be attributed to DRIVING versus STOPPING.

Pre-registered reading (HANDOFF_STEP58 A.0, written before the cells ran): A/A band = +-2 envs = +-0.028
raw. D4 deployable within +-0.028 of the planner's deployable 0.542 -> a learned driver has no measurable
room on this scene at this difficulty. Clearly below -> the planner-over-heuristic margin is real and
Stage 1 has a target.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_f import pooled          # noqa: E402
from aggregate_ap31_stop import rollout     # noqa: E402

SEEDS = (12345, 12346, 12347)
AA_ENVS = 2                                 # the A/A band's PRIMITIVE (STEP51 2.4); ~0.028 raw over ~72 starts
PLANNER_DEPLOYABLE_ROW = "planner deployable  ((p) stop)"   # compared POOL-to-POOL, never to a rounded literal
OUT = ROOT / "p3_results/ap34"

ROWS = [
    ("planner privileged  (true_vf stop)",  "p3_results/ap31/ceiling/planner_wr1_true_vf_seed{s}",              "privileged"),
    ("planner deployable  ((p) stop)",      "p3_results/ap32/ceiling/planner_claimgate_upper_vf_hat_seed{s}",   "(p)"),
    ("D4 memory privileged (STEP51)",       "p3_results/ap2/memory_A0.30_seed{s}",                              "privileged"),
    ("D4 memory deployable ((p) stop)",     "p3_results/ap34/d4/memory_deployable_seed{s}",                     "(p)"),
]


def main() -> int:
    cj = json.loads((ROOT / "p3_results/ap3/c_map/c_map.json").read_text())["summary"]["ii_prime"]
    resid14 = 1.0 - cj["exist_14cm"]
    res, missing = {}, []
    for name, pat, stop in ROWS:
        cells = [ROOT / pat.format(s=s) for s in SEEDS]
        p = pooled(cells)
        if p is None:
            missing.append(name); continue
        r = rollout([c for c in cells if (c / "adapter.npz").exists()])
        res[name] = {"stop": stop, "pooled": p, "rollout": r,
                     "of_reachable_300": p["success_300"] / max(1.0 - resid14, 1e-9)}

    L = ["### AP-3.4 A (STEP58) — the deployable D4, and the four rows on equal footing", "",
         f"128 envs, seeds {list(SEEDS)}, 300-step drive, A_max = 0.30, K = 3, REST anchor, w_r = 1, a3 not "
         f"emitted. Success = `aggregate_ap3_f.pooled` verbatim (PARTIAL starts, TRUE exit); of reachable "
         f"divides by 1 − {resid14:.3f}, (c)'s 14 cm budget residual.", "",
         "| row | stop | PARTIAL | success@150 | **success@300 (raw)** | **of reachable@300** | stops at truly CLEAR | never stopped | exec/cmd |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, _, _ in ROWS:
        if name not in res:
            L.append(f"| {name} | | — not run — | | | | | | |"); continue
        d = res[name]; p, r = d["pooled"], d["rollout"]
        L.append(f"| {name} | {d['stop']} | {p['n_partial']} | {p['success_150']:.3f} ({p['n_success_150']}) | "
                 f"**{p['success_300']:.3f}** ({p['n_success_300']}) | **{d['of_reachable_300']:.3f}** | "
                 f"{r['stops_at_truly_clear']:.3f} ({r['n_stopped']}) | {r['n_never']} | "
                 f"{p.get('exec_over_cmd_mean', float('nan')):.3f} |")

    d4 = res.get("D4 memory deployable ((p) stop)"); pl = res.get(PLANNER_DEPLOYABLE_ROW)
    if d4 is not None and pl is not None:
        # The band is defined in ENVS. Both rows share one pool size, so the env difference is exact and
        # the raw difference is derived from it -- never from the rounded literals in a prior handoff.
        n_pool = pl["pooled"]["n_partial"]
        dn = d4["pooled"]["n_success_300"] - pl["pooled"]["n_success_300"]
        raw = d4["pooled"]["success_300"]; delta = raw - pl["pooled"]["success_300"]
        within = abs(dn) <= AA_ENVS
        edge = abs(dn) == AA_ENVS
        L += ["", f"**Pre-registered reading applied.** D4 deployable **{raw:.3f}** "
                  f"({d4['pooled']['n_success_300']}/{d4['pooled']['n_partial']}) vs planner deployable "
                  f"{pl['pooled']['success_300']:.3f} ({pl['pooled']['n_success_300']}/{n_pool}): "
                  f"Δ = **{dn:+d} envs** = **{delta:+.3f}** raw; A/A band ±{AA_ENVS} envs "
                  f"(±{AA_ENVS / n_pool:.3f} raw) → "
                  + ("**WITHIN one A/A band" + (", and exactly ON its edge" if edge else "") + "**. "
                     "On this scene at this difficulty a learned driver has no MEASURABLE room over the "
                     "memory heuristic; Stage 1's justification must come from elsewhere (harder K, or the "
                     "0.071 stop residual). Do not train into noise."
                     if within else
                     ("**CLEARLY BELOW**. The planner-over-heuristic margin is real under deployable "
                      "conditions and Stage 1 has a target." if dn < 0 else
                      "**CLEARLY ABOVE** the planner — outside the pre-registered pair of outcomes."))]
        pp, pd = res.get("planner privileged  (true_vf stop)"), res.get("D4 memory privileged (STEP51)")
        if pp and pd:
            dnp = pd["pooled"]["n_success_300"] - pp["pooled"]["n_success_300"]
            L += ["", f"For contrast, the SAME pair under the privileged stop: {dnp:+d} envs "
                      f"({pd['pooled']['success_300']:.3f} vs {pp['pooled']['success_300']:.3f}) — "
                      + ("outside" if abs(dnp) > AA_ENVS else "within") + " the band.",
                  "", "**Correction to STEP57 §6:** it quoted \"D4 memory 0.575\" and read the privileged "
                      "gap as \"+0.028, exactly one A/A band\". **0.575 is D5, the greedy ORACLE** "
                      "(`p3_results/ap3/f_ceiling.json`, 42/73); D4 memory privileged is **0.562** (41/73) on "
                      f"the same cells and the same `pooled`. The privileged planner–D4 gap is therefore "
                      f"{abs(dnp)} envs (+{abs(pd['pooled']['success_300'] - pp['pooled']['success_300']):.3f}), "
                      "not one band. The task brief’s four-row table inherited the same slip."]
    if missing:
        L += ["", "NOT RUN: " + ", ".join(missing)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "d4.md").write_text("\n".join(L) + "\n")
    (OUT / "d4.json").write_text(json.dumps({"rows": res, "residual_14cm": resid14, "aa_envs": AA_ENVS}, indent=2, default=float))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
