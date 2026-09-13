"""AP-1 aggregate: one row per amplitude A, spans over the 3 seeds, against the D1r2n128 comparator.

Non-overlap rule (STEP38's): a metric DEGRADES only if the 3-seed [min, max] span does not overlap
the comparator's own 3-seed span. Comparator = D1r2n128 STATIC (aggregate_phase1a.COMPARATOR).
"""
import json, sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CMP = {"in_view": (1.000, 1.000), "tight": (0.892, 0.909)}     # D1r2n128 static, STEP36 B.5
OUT = ROOT / "p3_results/ap1"
AS = ["0", "0.10", "0.15", "0.20", "0.30"]
SEEDS = [12345, 12346, 12347]


def span(v):
    return (min(v), max(v)) if v else (float("nan"),) * 2


def nonoverlap(a, b):
    return "DEGRADED" if (max(a) < min(b) or min(a) > max(b)) else "overlaps"


rows = []
for A in AS:
    rs = []
    for s in SEEDS:
        p = OUT / f"A{A}_seed{s}" / "ap1_orbit.json"
        if p.exists():
            rs.append(json.loads(p.read_text()))
    if not rs:
        continue
    g = lambda k: [r[k] for r in rs]
    # camera-speed decomposition, computed the SAME way for every A (the in-run logger only
    # records it when the residual is on): radial = |dR|/dt from the stored range series,
    # tangential = sqrt(speed^2 - radial^2) from the stored optical origin.
    sp, vr_, vt_ = [], [], []
    for s_ in SEEDS:
        f = OUT / f"A{A}_seed{s_}" / "per_env.npz"
        if not f.exists():
            continue
        z = np.load(f)
        S0 = int(z["settle_steps"]); dtz = float(z["dt"])
        op = z["opt_pos"][S0:]; rgz = z["range_m"][S0:]
        speed = np.linalg.norm(np.diff(op, axis=0), axis=-1) / dtz
        rad = np.abs(np.diff(rgz, axis=0)) / dtz
        tan = np.sqrt(np.maximum(speed ** 2 - rad ** 2, 0.0))
        sp.append(float(np.median(speed))); vr_.append(float(np.median(rad))); vt_.append(float(np.median(tan)))
    iv, tg = span(g("in_view_frac")), span(g("tight_lt15_frac"))
    rows.append({
        "A": A, "n_seeds": len(rs), "v_cmd": rs[0]["v_cmd_mps"],
        "in_view": iv, "in_view_vs_cmp": nonoverlap(iv, CMP["in_view"]),
        "tight": tg, "tight_vs_cmp": nonoverlap(tg, CMP["tight"]),
        "drift_p90": span(g("range_drift_rel_p90")),
        "v_tan_real": span(vt_), "v_radial": span(vr_), "speed": span(sp),
        "v_ratio": span([v / rs[0]["v_cmd_mps"] for v in vt_]) if rs[0]["v_cmd_mps"] > 0 else (float("nan"),) * 2,
        "inter_arm": span(g("inter_arm_min_m")),
        "clip": span(g("frac_action_clipped_any")),
        "rate_sat": span(g("frac_rate_saturated_max_joint")),
        "margin": span(g("joint_limit_min_margin_rad")),
        "a_v5s": span(g("a_v5s_rms")),
        "a_res": span(g("a_res_absmax")),
        "vf_mean": span(g("vf_mean")),
        "dvf_partial": span(g("dvf_dt_abs_med_partial")),
        "dvf_partial_p90": span(g("dvf_dt_abs_p90_partial")),
        "part0": span(g("frac_partial_start")),
        "recover": span(g("frac_partial_start_reaching_CLEAR_in_1rev")),
        "wall": sum(g("wall_clock_s")),
    })

f2 = lambda s: f"{s[0]:.3f}-{s[1]:.3f}"
f4 = lambda s: f"{s[0]:.4f}-{s[1]:.4f}"
L = []
L.append(f"comparator D1r2n128 static: in_view {CMP['in_view']}, tight<15 {CMP['tight']}")
L.append("")
L.append("| A | \\|v_tan\\| cmd m/s | in_view (span) | vs cmp | tight<15 (span) | vs cmp | range drift p90 | camera speed m/s | v_tan m/s | v_tan/cmd | v_radial m/s | inter-arm min m | action clipped | rate saturated | joint margin rad | v5-S rms a | max \\|a_res\\| |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    L.append(f"| {r['A']} | {r['v_cmd']:.5f} | {f4(r['in_view'])} | {r['in_view_vs_cmp']} | {f4(r['tight'])} | {r['tight_vs_cmp']} | "
             f"{f4(r['drift_p90'])} | {f4(r['speed'])} | {f4(r['v_tan_real'])} | {f2(r['v_ratio'])} | {f4(r['v_radial'])} | {f2(r['inter_arm'])} | "
             f"{f4(r['clip'])} | {f4(r['rate_sat'])} | {f2(r['margin'])} | {f2(r['a_v5s'])} | {f2(r['a_res'])} |")
L.append("")
L.append("| A | vf mean | PARTIAL-start frac | d(vf)/dt on PARTIAL med /s | p90 /s | reach CLEAR in 1 rev | wall s |")
L.append("|---|---|---|---|---|---|---|")
for r in rows:
    L.append(f"| {r['A']} | {f2(r['vf_mean'])} | {f2(r['part0'])} | {f4(r['dvf_partial'])} | {f4(r['dvf_partial_p90'])} | {f2(r['recover'])} | {r['wall']:.0f} |")
txt = "\n".join(L)
(OUT / "aggregate.md").write_text(txt + "\n")
(OUT / "aggregate.json").write_text(json.dumps(rows, indent=2, default=list))
print(txt)
