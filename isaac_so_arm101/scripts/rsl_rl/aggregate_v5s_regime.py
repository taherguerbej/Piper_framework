"""STEP34 aggregation: regime R-deploy (D0 random start, D1 home start) vs the old regime (D2),
per condition, 3-seed spans. Pure reads of `v5s_gate.json` + `per_env_{static,moving}.npz`.

    env -u PYTHONPATH .venv/bin/python scripts/rsl_rl/aggregate_v5s_regime.py \
        --root p3_results/v5s_noise --out p3_results/v5s_noise/regime_step34
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FRUSTUM_DEG = 52.640     # v5s_student_noise.FRUSTUM_HALF_FOV_DEG
INJ_START = 29           # injector step 30 == dump index 29 (STEP33 §1)


def first_true(mask, start=0):
    m = mask[start:]
    return np.where(m.any(0), m.argmax(0) + start, -1)


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def span(v):
    v = [float(x) for x in v]
    return {"min": min(v), "max": max(v), "per_seed": v}


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--root", default="p3_results/v5s_noise")
    P.add_argument("--out", default="p3_results/v5s_noise/regime_step34")
    P.add_argument("--variants", nargs="+", default=["D0", "D1", "D2"])
    P.add_argument("--seeds", nargs="+", type=int, default=[12345, 12346, 12347])
    a = P.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_run, rows_env, lines = {}, [], []

    def say(s):
        print(s, flush=True); lines.append(s)

    for v in a.variants:
        for s in a.seeds:
            d = root / f"{v}_seed{s}"
            g = json.load(open(d / "v5s_gate.json"))
            per_run[f"{v}/{s}"] = {"gate_ratio": g["gate"]["ratio"], "regime": g.get("regime")}
            for c in ("static", "moving"):
                z = np.load(d / f"per_env_{c}.npz")
                th = z["theta_deg"]; T, N = th.shape
                settle = int(z["settle_steps"])
                in_fr = th <= FRUSTUM_DEG
                in_cone = th < 55.0
                first = first_true(in_fr, INJ_START)
                first_idx = np.where(first >= 0, first + 1, -1)          # injector index
                first0 = first_true(in_fr, 0)
                never = first_idx < 0
                got = first_idx[~never]
                iv_env = in_cone[settle:].mean(0)
                dmin = z["inter_arm_min_per_env"]
                ro = z["root_pos_w"]
                ry = (z["right_link6_pos_w_sub"][:, :, 1] - ro[None, :, 1])    # (S,N) root-frame y
                cmd = z["cmd_b"]
                n_resample = int((np.abs(np.diff(cmd, axis=0)).sum(-1) > 0).any(1).sum())
                tight = g["roll_distribution"][c]["tracking_tight_theta_lt_15"]["frac_of_samples"]
                r = {
                    "never_acquired_frac": float(never.mean()), "n_never": int(never.sum()),
                    "never_in_frustum_from_reset": float((first0 < 0).mean()),
                    "in_frustum_at_step0_frac": float(in_fr[0].mean()),
                    "first_acq_median": float(np.median(got)) if got.size else float("nan"),
                    "first_acq_p90": q(got, 90),
                    "in_view_frac": g[c]["in_view_frac"],
                    "in_view_frac_from_dump": float(in_cone[settle:].mean()),
                    "tight_lt15": tight,
                    "frac_env_in_view_lt_0p1": float((iv_env < 0.1).mean()),
                    "inter_arm_min_per_env_q10_50_90": [q(dmin, 10), q(dmin, 50), q(dmin, 90)],
                    "inter_arm_min_global": float(dmin.min()),
                    "inter_arm_min_global_json": g[c]["min_inter_arm_after_settle_m"],
                    "right_link6_y_root_at_step0_max": float(ry[0].max()),
                    "right_link6_y_root_max_over_rollout": float(ry.max()),
                    "target_resample_events_in_rollout": n_resample,
                    "q_start_spread_rad": float((z["q_start"].max(0) - z["q_start"].min(0)).max()),
                }
                assert abs(r["in_view_frac"] - r["in_view_frac_from_dump"]) < 1e-5
                assert abs(r["inter_arm_min_global"] - r["inter_arm_min_global_json"]) < 1e-6
                per_run[f"{v}/{s}"][c] = r
                for n in range(N):
                    rows_env.append({"variant": v, "seed": s, "condition": c, "env": n,
                                     "never": bool(never[n]), "first_acq_idx": int(first_idx[n]),
                                     "in_view": float(iv_env[n]), "inter_arm_min": float(dmin[n]),
                                     "right_link6_y_step0": float(ry[0, n]),
                                     "target": z["cmd_b"][0, n].round(4).tolist(),
                                     "right_anchor_q": z["right_anchor_q"][n].round(4).tolist(),
                                     "q_start": z["q_start"][n].round(4).tolist(),
                                     "theta_step0": float(th[0, n]), "theta_min": float(th.min(0)[n]),
                                     "theta_end_mean30": float(th[-30:, n].mean())})
            rg = g.get("regime") or {}
            say(f"  {v}/{s}: ratio {g['gate']['ratio']:.4f}  pool retained {rg.get('pool_retained_frac')}  "
                f"rejected draws {rg.get('n_rejected_draws')}  resample events static/moving "
                f"{per_run[f'{v}/{s}']['static']['target_resample_events_in_rollout']}/"
                f"{per_run[f'{v}/{s}']['moving']['target_resample_events_in_rollout']}  "
                f"right y@0 max static {per_run[f'{v}/{s}']['static']['right_link6_y_root_at_step0_max']:+.4f}")

    spans = {}
    for v in a.variants:
        for c in ("static", "moving"):
            rs = [per_run[f"{v}/{s}"][c] for s in a.seeds]
            spans[f"{v}/{c}"] = {k: span([r[k] for r in rs]) for k in
                                 ("never_acquired_frac", "first_acq_median", "first_acq_p90", "in_view_frac",
                                  "tight_lt15", "frac_env_in_view_lt_0p1", "inter_arm_min_global",
                                  "right_link6_y_root_at_step0_max", "in_frustum_at_step0_frac")}
            spans[f"{v}/{c}"]["inter_arm_min_per_env_q10_50_90_per_seed"] = [r["inter_arm_min_per_env_q10_50_90"] for r in rs]
            spans[f"{v}/{c}"]["n_never_per_seed"] = [r["n_never"] for r in rs]
        spans[f"{v}/gate_ratio"] = span([per_run[f"{v}/{s}"]["gate_ratio"] for s in a.seeds])
        spans[f"{v}/pool_retained_frac"] = [(per_run[f"{v}/{s}"]["regime"] or {}).get("pool_retained_frac") for s in a.seeds]

    say("\n| variant | cond | never-acquired (3 seeds) | first-acq med | first-acq p90 | in_view | tight<15 | inter-arm min per env q10/q50/q90 (seed 1) | global min |")
    say("|---|---|---|---|---|---|---|---|---|")
    for v in a.variants:
        for c in ("static", "moving"):
            S = spans[f"{v}/{c}"]
            f3 = lambda k, fmt: " / ".join(fmt % x for x in S[k]["per_seed"])
            qq = S["inter_arm_min_per_env_q10_50_90_per_seed"][0]
            say(f"| {v} | {c} | {f3('never_acquired_frac', '%.4f')} | {f3('first_acq_median', '%.0f')} | "
                f"{f3('first_acq_p90', '%.0f')} | {f3('in_view_frac', '%.4f')} | {f3('tight_lt15', '%.4f')} | "
                f"{qq[0]:.3f} / {qq[1]:.3f} / {qq[2]:.3f} | {f3('inter_arm_min_global', '%.3f')} |")
        # V3.1 (g): the gate ratio is no longer reported -- in_view(static) = 1.000 makes its
        # denominator 1. It stays in the JSON for the record only.

    # D1 never-acquired envs, listed
    d1 = [r for r in rows_env if r["variant"] == "D1" and r["never"]]
    say(f"\nD1 never-acquired envs (both conditions, 3 seeds): {len(d1)}")
    for r in d1:
        say(f"  seed {r['seed']} {r['condition']:6s} env {r['env']:3d}: target {r['target']}  right anchor q {r['right_anchor_q']}  "
            f"right link6 y@0 {r['right_link6_y_step0']:+.3f}  inter-arm min {r['inter_arm_min']:.3f}  "
            f"theta step0/min/end {r['theta_step0']:.1f}/{r['theta_min']:.1f}/{r['theta_end_mean30']:.1f}")

    (out / "regime_summary.json").write_text(json.dumps({"per_run": per_run, "spans": spans}, indent=2, default=float))
    keys = list(rows_env[0].keys())
    with open(out / "per_env.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows_env:
            f.write(",".join(str(r[k]).replace(",", ";") for k in keys) + "\n")
    (out / "log.txt").write_text("\n".join(lines) + "\n")
    say(f"\nwrote {out}")


if __name__ == "__main__":
    main()
