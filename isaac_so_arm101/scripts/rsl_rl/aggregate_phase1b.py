"""STEP40 / B3 aggregation: three Phase 1b seeds -> one table."""
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("p3_results/v5s_noise")
rows = []
for s in (12345, 12346, 12347):
    f = root / f"B3_phase1b_seed{s}" / "phase1b.json"
    if not f.exists(): continue
    d = json.load(open(f)); r = d["result"]; r["seed"] = s; r["transition"] = d.get("transition"); rows.append(r)
print("| seed | latched k/N | time to latch med/p90 (steps after enable) | false latches | latch err med/p95 mm | reach success given latch | time to reach med/p90 | ee err end med/p90 m | inter-arm during reach q10/q50/min | contact envs | (j') would-be aborts | joint-limit min margin rad | searcher post-latch in_view / tight | B2 xcheck max m (ulp) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    f = lambda x, p="%.0f": "—" if x is None else ("/".join(p % v for v in x) if isinstance(x, list) else p % x)
    print(f"| {r['seed']} | {r['n_latched']}/{r['n_envs']} | {f(r['time_to_latch_steps_med_p90'])} | {r['false_latches_gt10mm']}/{r['n_latched']} | {f(r['latch_err_mm_med_p95'], '%.2f')} | "
          f"{r['reach_success_given_latch']}/{r['n_latched']} = {r['reach_success_frac']:.4f} | {f(r['time_to_reach_steps_after_latch_med_p90'])} | {f(r['ee_err_end_m_med_p90'], '%.4f')} | "
          f"{f(r['min_inter_arm_during_reach_m_q10_50_min'], '%.3f')} | {r['contact_events_envs']} | {r['wb_aborts_jprime']}/{r['n_latched']} | {r['joint_limit_min_margin_rad']:.3f} | "
          f"{f(r['searcher_after_latch_in_view'], '%.3f')} / {f(r['searcher_after_latch_tight15'], '%.3f')} | {r['xcheck_B2_max_residual_m']:.2e} ({r['float32_ulp_world_m']:.1e}) |")
if rows:
    rs = [r["reach_success_frac"] for r in rows]; print(f"\nreach success given latch, 3-seed span: [{min(rs):.4f}, {max(rs):.4f}]; false latches total {sum(r['false_latches_gt10mm'] for r in rows)}/{sum(r['n_latched'] for r in rows)}; (j') would-be aborts total {sum(r['wb_aborts_jprime'] for r in rows)}/{sum(r['n_latched'] for r in rows)}")
    tr_ = [r["transition"] for r in rows if r["transition"]]
    if tr_: print(f"transition realised min clearance per seed: {[round(t['realised_min_clearance_m'],3) for t in tr_]}, held steps {[t['held_steps'] for t in tr_]}")
