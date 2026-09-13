"""AP-2 (STEP51): the driver table, from p3_results/ap2/<driver>_A0.30_seed<S>/{ap1_osc.json, ap2.npz}.

Spans are min-max over seeds of the per-seed value; "pooled" quantities put every PARTIAL-start env of the
three seeds in one population (the per-seed populations are 20-30 envs, quantised at ~0.04, so the pooled
medians are the ones to read). The rows are not trajectory-paired across drivers (the student-fed settle is
not reproducible, STEP49 §9); the START populations are the same targets, leaves and seeds.
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "p3_results/ap2"
DRIVERS = [("circle", "D1 circle"), ("spiral", "D2 spiral"), ("cue", "D3 cue-follower"), ("cue_neg", "D3- sign control"),
           ("memory", "D4 memory ascent"), ("oracle", "D5 greedy oracle")]
SEEDS = [12345, 12346, 12347]


def load(d):
    j = json.load(open(d / "ap1_osc.json"))["ap2"]
    z = np.load(d / "ap2.npz")
    return j, z


def main():
    rows, pooled_rows = [], []
    for key, label in DRIVERS:
        per, Z = [], []
        for s in SEEDS:
            d = OUT / f"{key}_A0.30_seed{s}"
            if not (d / "ap1_osc.json").exists():
                continue
            j, z = load(d); j["seed"] = s; per.append(j); Z.append(z)
        if not per:
            continue
        SD = per[0]["drive_steps"]; S = per[0].get("horizon", SD); post = per[0]["post_steps"]
        # ---- pooled over seeds
        sv = np.concatenate([z["start_vf"] for z in Z]); ex = np.concatenate([z["exit_step"] for z in Z])
        part = (sv > 0.10) & (sv < 0.90); hid = sv <= 0.10; clr = sv >= 0.90
        succ = part & (ex >= 1) & (ex <= S); succ_full = part & (ex >= 1) & (ex <= SD)
        path = np.concatenate([z["path_to_exit"] for z in Z]); ratio = np.concatenate([z["ratio_env"] for z in Z])
        fe = np.concatenate([z["false_exit_step"] for z in Z]); vfe = np.concatenate([z["vf_at_false_exit"] for z in Z])
        ld = np.concatenate([z["latch_delay"] for z in Z]); nt = np.concatenate([z["n_turn"] for z in Z])
        vf_end = np.concatenate([z["vf"][int(z["ctrl_start"]) + S - 1] for z in Z])
        wl = np.concatenate([z["wouldbe_latch_err"] if "wouldbe_latch_err" in z.files else np.full(len(z["exit_step"]), np.nan) for z in Z])
        pe = np.concatenate([z["point_err_at_false_exit"] if "point_err_at_false_exit" in z.files else np.full(len(z["exit_step"]), np.nan) for z in Z])
        vf0 = sv
        false_exit = part & (fe >= 0)
        lae = np.isfinite(ld)
        g = lambda x: float(np.median(x)) if np.size(x) else float("nan")
        p90 = lambda x: float(np.percentile(x, 90)) if np.size(x) else float("nan")
        pooled = {"driver": key, "label": label, "n_partial": int(part.sum()), "n_hidden": int(hid.sum()), "n_clear": int(clr.sum()),
                  "success": float(succ.sum() / max(part.sum(), 1)), "n_success": int(succ.sum()),
                  "success_full": float(succ_full.sum() / max(part.sum(), 1)), "n_success_full": int(succ_full.sum()), "drive": SD, "horizon": S,
                  "t_exit_med": g(ex[succ]), "t_exit_p90": p90(ex[succ]), "n_exit_after_drive": int((part & (ex > S)).sum()),
                  "n_transient": int((succ & (ex <= 15)).sum()), "n_beyond": int((succ & (ex > 15)).sum()),
                  "success_beyond_transient": float((succ & (ex > 15)).sum() / max((part & ~(succ & (ex <= 15))).sum(), 1)),
                  "wouldbe_latch_med": g(wl[false_exit]), "wouldbe_latch_p90": p90(wl[false_exit]),
                  "wouldbe_latch_gt20": float((wl[false_exit] > 20.0).mean()) if false_exit.any() and np.isfinite(wl[false_exit]).any() else float("nan"),
                  "point_err_fe_med": g(pe[false_exit]),
                  "path_mm_med": g(path[succ]) * 1000.0, "path_drive_mm_med_fail": g(path[part & ~succ]) * 1000.0,
                  "ratio_med": g(ratio[part]), "ratio_p10": float(np.nanpercentile(ratio[part], 10)) if part.any() else float("nan"),
                  "false_exit": float(false_exit.sum() / max(part.sum(), 1)), "false_exit_vf_med": g(vfe[false_exit]),
                  "false_exit_step_med": g(fe[false_exit]),
                  "latch_after_exit": float((lae & succ).sum() / max(succ.sum(), 1)), "latch_delay_med": g(ld[lae & succ]),
                  "latch_delay_p90": p90(ld[lae & succ]),
                  "clear_latch": float((lae & clr).sum() / max(clr.sum(), 1)),
                  "hidden_exit": float(((ex >= 1) & (ex <= S) & hid).sum() / max(hid.sum(), 1)),
                  "dvf_fail_med": g(vf_end[part & ~succ] - vf0[part & ~succ]), "turns_med": g(nt[part]),
                  "n_seeds": len(per)}
        pooled_rows.append(pooled)
        sp = lambda k: (min(p[k] for p in per), max(p[k] for p in per))
        rows.append({"driver": key, "label": label, "n_partial": [p["n_partial_start"] for p in per],
                     "success": sp("success_within_drive"), "ratio": sp("exec_over_cmd_med"), "false_exit": sp("false_exit_frac"),
                     "latch_after_exit": sp("latch_after_exit_frac"), "live": sp("live_partial_drive"), "in_view": sp("in_view_partial_drive"),
                     "band": [f"{p['band_envs_partial']}/{p['n_partial_start']}" for p in per], "inter": sp("inter_arm_min_partial"),
                     "min_r": sp("min_r_over_r0"), "max_r": sp("max_r_over_r0")})
    f = lambda t, d=3: f"{t[0]:.{d}f}-{t[1]:.{d}f}"
    S = pooled_rows[0]["horizon"]; SD = pooled_rows[0]["drive"]
    L = [f"AP-2 driver table (STEP51). Executor = (o): wall-aware OSC, A = 0.30 (|v| 0.0140 m/s, 0.47 mm/step), K = 3, J6 free, "
         f"barrier 5 %, x4 raster; student = retrained + D1d. Scored at the pinned horizon of {S} steps from take-over (step 90); "
         f"the drive continues to {SD} steps (information column), hold {post} after. "
         f"PARTIAL-start = 0.10 < vf < 0.90 at take-over; HIDDEN-start excluded from every column but its own. "
         f"Exit = the TRUE vf >= 0.90 (one step latent), on which the driver stops and the OSC holds at A = 0. "
         f"False exit = the deployment detector (3 consecutive student claims) fired while driving before the true exit, within the horizon; "
         f"'would-be latch' = the error the (l) latch would have taken there (mean of the next 10 estimated points vs the truth). "
         f"Latch after exit = the (l) latch (10 claims, base-frame 10 mm) within {post} steps of the true exit, latch clock reset at the exit.", "",
         "### Pooled over 3 seeds (the population to read)", "",
         f"| driver | PARTIAL n (H/C) | **success in {S}** | of which in the take-over transient (≤ 15) / beyond | success beyond the transient | success in {SD} | t_exit med / p90 (steps) | path to exit med (mm) | exec/cmd med (p10) | **false exits** (vf then) | would-be latch err med / p90 (mm), > 20 mm | latch after exit (delay med/p90) | CLEAR-start latch | HIDDEN-start exit | dvf on failures | turns med |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in pooled_rows:
        L.append(f"| {p['label']} | {p['n_partial']} ({p['n_hidden']}/{p['n_clear']}) | **{p['success']:.3f}** ({p['n_success']}) | "
                 f"{p['n_transient']} / {p['n_beyond']} | {p['success_beyond_transient']:.3f} | "
                 f"{p['success_full']:.3f} ({p['n_success_full']}) | "
                 f"{p['t_exit_med']:.0f} / {p['t_exit_p90']:.0f} | {p['path_mm_med']:.1f} | "
                 f"{p['ratio_med']:.3f} ({p['ratio_p10']:.3f}) | **{p['false_exit']:.3f}** ({p['false_exit_vf_med']:.2f}) | "
                 f"{p['wouldbe_latch_med']:.1f} / {p['wouldbe_latch_p90']:.1f}, {p['wouldbe_latch_gt20']:.2f} | "
                 f"{p['latch_after_exit']:.3f} ({p['latch_delay_med']:.0f}/{p['latch_delay_p90']:.0f}) | {p['clear_latch']:.3f} | "
                 f"{p['hidden_exit']:.3f} | {p['dvf_fail_med']:+.3f} | {p['turns_med']:.0f} |")
    L += ["", "### Per-seed spans (min-max over seeds), and the (o) co-primaries on the PARTIAL-start envs' driving steps", "",
          "| driver | PARTIAL n per seed | success | exec/cmd med | false exits | latch after exit | in_view | LIVE-zone | band envs | inter-arm min (m) | r/r0 min / max |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['label']} | {'/'.join(map(str, r['n_partial']))} | {f(r['success'])} | {f(r['ratio'])} | {f(r['false_exit'])} | "
                 f"{f(r['latch_after_exit'])} | {f(r['in_view'])} | {f(r['live'])} | {', '.join(r['band'])} | {f(r['inter'])} | "
                 f"{r['min_r'][0]:.3f} / {r['max_r'][1]:.3f} |")
    # ---- A/A against run 1 (same cells, drive 150, re-run with a fresh student-fed settle): the reproducibility band
    R1 = ROOT / "p3_results/ap2_run1"
    if R1.exists():
        L += ["", f"### A/A against run 1 (`p3_results/ap2_run1`, same configuration, scored at {S}) — pooled successes and false exits",
              "", "| driver | run 1 success | run 2 success | run 1 false exits | run 2 false exits | run 1 PARTIAL n per seed | run 2 |", "|---|---|---|---|---|---|---|"]
        for key, label in DRIVERS:
            c1 = [json.load(open(R1 / f"{key}_A0.30_seed{s}/ap1_osc.json"))["ap2"] for s in SEEDS if (R1 / f"{key}_A0.30_seed{s}/ap1_osc.json").exists()]
            p2 = next((p for p in pooled_rows if p["driver"] == key), None)
            if not c1 or p2 is None:
                continue
            n1 = sum(c["n_partial_start"] for c in c1); s1 = sum(c["n_success"] for c in c1); f1 = sum(c["n_false_exit"] for c in c1)
            L.append(f"| {label} | {s1}/{n1} = {s1 / max(n1, 1):.3f} | {p2['n_success']}/{p2['n_partial']} = {p2['success']:.3f} | "
                     f"{f1 / max(n1, 1):.3f} | {p2['false_exit']:.3f} | {'/'.join(str(c['n_partial_start']) for c in c1)} | "
                     f"{'/'.join(str(r['n_partial']).strip('[]').replace(', ', '/') for r in rows if r['driver'] == key)} |")
    txt = "\n".join(L)
    (OUT / "aggregate.md").write_text(txt + "\n")
    (OUT / "aggregate.json").write_text(json.dumps({"pooled": pooled_rows, "per_seed": rows}, indent=2, default=float))
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
