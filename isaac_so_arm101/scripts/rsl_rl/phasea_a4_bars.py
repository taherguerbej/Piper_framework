"""A4 bars (PREREG_phaseA_cells_2026-09-13.md): student-frame cells vs the true-frame comparators. CPU only.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_a4_bars.py [--margin 0.03] [--driver circle]

bar 1  angle(dir_true_w, dir_student_w) per driving row from frame.npz, by src (0 LIVE, 1 BRIDGE, 2 PRIOR): LIVE p95 <= 6.0 deg
bar 2  median ||dop|| per driving row, student / true                                                          reported
bar 3  mean cbf_env, mean wall ratio, mean n_walls, student - true                                              reported
bar 4  paired correct-stop@300 / true-CLEAR@300, student - true, Tango 95 %, Nam NI at --margin                 lower > -M
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ap_paired_stats import nam_tango_ni_test, paired_table, tango_score_ci
from phasea_common import K1_MIXED, OUT_ROOT, SEEDS, load_cell, load_contract_frozen, md_table, outcomes
from report_ap_paired_stats import scene_fingerprint

BAR1_DEG = 6.0


def angles_by_src(d):
    f = d["frame"]
    a = np.asarray(f["dir_true_w"], dtype=np.float64); b = np.asarray(f["dir_student_w"], dtype=np.float64)
    src = np.asarray(f["src"])
    T = a.shape[0]
    amp = np.asarray(d["ap2"]["amp"])[:T]
    drive = amp > 0
    cosang = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)).clip(min=1e-12)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    out = {}
    for s, name in ((0, "LIVE"), (1, "BRIDGE"), (2, "PRIOR")):
        m = drive & (src == s)
        v = ang[m]
        out[name] = {"n": int(v.size), "p50": float(np.median(v)) if v.size else None,
                     "p95": float(np.percentile(v, 95)) if v.size else None, "max": float(v.max()) if v.size else None}
    return out


def activity(d):
    T = d["ap2"]["amp"].shape[0]
    drive = np.asarray(d["ap2"]["amp"])[:T] > 0
    dop = np.linalg.norm(np.asarray(d["ap2"]["dop"], dtype=np.float64)[:T], axis=-1)
    r = {"dop_med_mm": float(np.median(dop[drive]) * 1000), "cbf_env_mean": float(np.asarray(d["per_env"]["cbf_env"])[:T][drive].mean())}
    if "wall_exec" in d:
        w = d["wall_exec"]
        r["wall_ratio_mean"] = float(np.asarray(w["ratio"], dtype=np.float64).mean()); r["n_walls_mean"] = float(np.asarray(w["n_walls"], dtype=np.float64).mean())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=0.03); ap.add_argument("--driver", default="circle")
    ap.add_argument("--student-root", default=str(OUT_ROOT / "a4_student"))
    args = ap.parse_args()
    contract = load_contract_frozen()
    md = [f"# A4 bars — {args.driver}, student frame vs true frame (PREREG 2026-09-13)", ""]
    ang_rows, act_rows = [], []
    va, vb, ka, kb, ca, cb = [], [], [], [], [], []
    for s in SEEDS:
        ds = load_cell(f"{args.student_root}/{args.driver}_seed{s}"); dt = load_cell(K1_MIXED / f"{args.driver}_seed{s}")
        if "frame" not in ds:
            raise SystemExit(f"{ds['cell']} has no frame.npz")
        A = angles_by_src(ds)
        for name, v in A.items():
            ang_rows.append([s, name, v["n"], v["p50"], v["p95"], v["max"]])
        a_s, a_t = activity(ds), activity(dt)
        act_rows.append([s, a_s["dop_med_mm"], a_t["dop_med_mm"], a_s["cbf_env_mean"], a_t["cbf_env_mean"],
                         a_s.get("wall_ratio_mean"), a_t.get("wall_ratio_mean"), a_s.get("n_walls_mean"), a_t.get("n_walls_mean")])
        os_, ot = outcomes(ds, contract), outcomes(dt, contract)
        va.append([o.correct_stop_at_300 for o in os_]); vb.append([o.correct_stop_at_300 for o in ot])
        ca.append([o.true_clear_at_300 for o in os_]); cb.append([o.true_clear_at_300 for o in ot])
        ka.append(scene_fingerprint(ds["cell"])); kb.append(scene_fingerprint(dt["cell"]))
        ov = ds["cell"] / "obs_v1.npz"
        if ov.exists():
            o = np.load(ov); md.append(f"- seed {s}: obs_v1 rows {o['X'].shape}, stop_run_checked {bool(o['stop_run_checked'])}, mismatches {int(o['stop_run_mismatch'])}")
    md.append("\n## bar 1 — direction angle true vs student basis, driving rows, by src")
    md.append(md_table(["seed", "src", "n", "p50 deg", "p95 deg", "max deg"], ang_rows))
    live_p95 = max(r[4] for r in ang_rows if r[1] == "LIVE" and r[4] is not None)
    bar1 = live_p95 <= BAR1_DEG
    md.append(f"\nLIVE p95 (worst seed) = {live_p95:.2f} deg vs bar {BAR1_DEG} -> **{'PASS' if bar1 else 'FAIL'}**")
    md.append("\n## bars 2-3 — displacement and constraint activity (student | true)")
    md.append(md_table(["seed", "dop med mm S", "T", "cbf_env mean S", "T", "wall ratio S", "T", "n_walls S", "T"], act_rows))
    md.append("\n## bar 4 — paired outcome, student - true, 384 scenes")
    res = {}
    tab = []
    for key, A_, B_ in (("correct_stop_at_300", va, vb), ("true_clear_at_300", ca, cb)):
        t = paired_table(np.concatenate(A_).astype(bool), np.concatenate(B_).astype(bool), np.concatenate(ka), np.concatenate(kb))
        lo, hi = tango_score_ci(t.b, t.c, t.n); ni = nam_tango_ni_test(t.b, t.c, t.n, args.margin)
        assert ni["interval_agrees"]
        res[key] = {"n": t.n, "student_only": t.b, "true_only": t.c, "net": t.net_envs, "delta_pp": 100 * t.delta_hat,
                    "tango_lo_pp": 100 * lo, "tango_hi_pp": 100 * hi, "ni_p": ni["p_value"], "non_inferior": ni["non_inferior"]}
        tab.append([key, t.n, t.b, t.c, t.net_envs, 100 * t.delta_hat, 100 * lo, 100 * hi, ni["p_value"], "yes" if ni["non_inferior"] else "no"])
    md.append(md_table(["endpoint", "n", "S-only", "T-only", "net", "delta pp", "Tango lo", "Tango hi", f"NI p (M={args.margin})", "non-inferior"], tab))
    bar4 = res["correct_stop_at_300"]["tango_lo_pp"] > -100 * args.margin
    adopt = bar1 and bar4
    md.append(f"\n## Verdict: bar 1 {'PASS' if bar1 else 'FAIL'}, bar 4 {'PASS' if bar4 else 'FAIL'} -> **{'ADOPT' if adopt else 'DO NOT ADOPT'} the student frame**")
    out = OUT_ROOT / "A4"; out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps({"bar1_live_p95_deg": live_p95, "bar1_pass": bar1, "angles": ang_rows, "activity": act_rows,
                                                  "outcome": res, "bar4_pass": bar4, "adopt": adopt, "margin": args.margin}, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
