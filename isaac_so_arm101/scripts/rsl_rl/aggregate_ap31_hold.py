#!/usr/bin/env python3
"""AP-3.1 item 3: the post-stop hold, on env 90 (STEP53 §8's episode) and on the 3-seed rollout.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap31_hold.py env90
    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap31_hold.py rollout

env90: the post-stop vf trace of env 90 under (a) the STEP53 reference cell, (b) the task hold under
current code (the fair A/B control -- ap2 cells are not bit-reproducible, so the reference trace cannot
repeat), (c) the joint hold + hysteresis. Beside vf: camera travel from the stop, joint wind-up, theta,
re-entries. Pre-registered: the post-stop vf no longer degrades 0.88 -> 0.46.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap31_stop import rollout as roll_cols, false_stops  # noqa: E402


def env_trace(d: Path, n: int):
    z = np.load(d / "ap2.npz"); p = np.load(d / "per_env.npz"); j = json.loads((d / "ap1_osc.json").read_text())
    i0 = int(z["ctrl_start"]); vf = z["vf"][i0:, n].astype(float); ex = int(z["exit_step"][n])
    op = p["opt_pos"][i0:, n].astype(float); q = p["q_left"][i0:, n].astype(float); th = p["theta_deg"][i0:, n].astype(float)
    T = vf.shape[0]
    if ex < 0:
        return {"exit": -1, "T": T, "vf0": float(vf[0]), "note": "never stopped"}
    post = slice(ex, T)
    return {"exit": ex, "T": T, "vf_at_exit": float(vf[ex]), "vf_min_post": float(vf[post].min()),
            "k_min": int(ex + np.argmin(vf[post])), "vf_end": float(vf[-1]), "vf_post_med": float(np.median(vf[post])),
            "cam_travel_mm_max": float(1000 * np.linalg.norm(op[post] - op[ex], axis=-1).max()),
            "cam_travel_mm_end": float(1000 * np.linalg.norm(op[-1] - op[ex])),
            "dq_rad_end": float(np.linalg.norm(q[-1] - q[ex])), "dq_per_joint_end": np.round(q[-1] - q[ex], 3).tolist(),
            "theta_at_exit": float(th[ex]), "theta_end": float(th[-1]), "theta_post_max": float(th[post].max()),
            "n_reenter": int(j.get("ap2", {}).get("n_reenter", 0)), "reenter_steps": j.get("ap2", {}).get("reenter_steps", []),
            "hold": j.get("ap2", {}).get("post_stop_hold", "task"),
            "trace": {int(k): round(float(vf[k]), 3) for k in [ex] + [ex + s for s in (50, 100, 150, 200, 250, 300) if ex + s < T] + [T - 1]}}


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "env90"
    out = ROOT / "p3_results/ap31"
    if mode == "env90":
        cells = [("STEP53 §8 reference (task hold, old run)", ROOT / "p3_results/ap3/a_episode/memory_seed12345"),
                 ("task hold, current code (A/B control)", ROOT / "p3_results/ap31/hold/env90_taskhold_seed12345"),
                 ("JOINT hold + hysteresis (item 3)", ROOT / "p3_results/ap31/hold/env90_jointhold_seed12345")]
        rows = {name: env_trace(d, 90) for name, d in cells if (d / "ap2.npz").exists()}
        L = ["### AP-3.1 item 3 — env 90 (seed 12345, D4, A = 0.30, K = 3, stop = vf_hat, live denominator: the 3-without-2 control)", "",
             "| cell | stop k | vf at stop | vf min (k) | vf end | cam travel max / end mm | |dq| rad | theta stop → end (max) | re-entries |",
             "|---|---|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            if r["exit"] < 0:
                L.append(f"| {name} | never | {r['vf0']:.2f} | | | | | | |"); continue
            L.append(f"| {name} | {r['exit']} | {r['vf_at_exit']:.2f} | **{r['vf_min_post']:.2f}** ({r['k_min']}) | {r['vf_end']:.2f} | "
                     f"{r['cam_travel_mm_max']:.0f} / {r['cam_travel_mm_end']:.0f} | {r['dq_rad_end']:.2f} | "
                     f"{r['theta_at_exit']:.1f} → {r['theta_end']:.1f} ({r['theta_post_max']:.1f}) | {r['n_reenter']} {r['reenter_steps'] or ''} |")
        L += ["", "vf traces from the stop (k: vf):"]
        for name, r in rows.items():
            if r["exit"] >= 0:
                L.append(f"- {name}: " + "  ".join(f"{k}:{v:.2f}" for k, v in r["trace"].items()))
        jh = rows.get("JOINT hold + hysteresis (item 3)")
        if jh and jh["exit"] >= 0:
            ok = jh["vf_min_post"] >= 0.70 or (jh["vf_end"] >= jh["vf_at_exit"] - 0.05)
            L += ["", f"**Pre-registered (post-stop vf no longer degrades 0.88 → 0.46): "
                      f"{'PASS' if ok else 'FAIL'}** — joint hold vf min {jh['vf_min_post']:.2f}, end {jh['vf_end']:.2f}; "
                      f"camera travel {jh['cam_travel_mm_max']:.0f} mm vs the reference's 109 mm."]
        (out / "hold_env90.md").write_text("\n".join(L) + "\n"); (out / "hold_env90.json").write_text(json.dumps(rows, indent=2))
        print("\n".join(L))
    else:
        cells = [ROOT / f"p3_results/ap31/hold/jointhold_seed{s}" for s in (12345, 12346, 12347)]
        have = [c for c in cells if (c / "adapter.npz").exists()]
        r = roll_cols(have)
        live = roll_cols([ROOT / f"p3_results/ap3/stop/vf_hat_seed{s}" for s in (12345, 12346, 12347)])
        L = ["### AP-3.1 item 3 — 3-seed rollout, joint hold + hysteresis, LIVE denominator (item 2 had no winner; stack = live + hold)", "",
             "| arm | stops-at-truly-CLEAR | latch med / p90 mm | latch > 20 mm | never (horizon med / p90) |", "|---|---|---|---|---|"]
        for name, x in (("live, task hold (STEP53)", live), ("live, JOINT hold + hysteresis", r)):
            L.append(f"| {name} | {x['stops_at_truly_clear']:.3f} ({x['n_stopped']}) | {x['latch_med']:.2f} / {x['latch_p90']:.2f} (n {x['n_latch']}) | "
                     f"{x['latch_gt20']:.3f} | {x['n_never']} ({x['horizon_med']:.2f} / {x['horizon_p90']:.2f}) |")
        (out / "hold_rollout.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
