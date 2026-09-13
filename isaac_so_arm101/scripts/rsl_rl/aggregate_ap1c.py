"""AP-1c part B aggregate (STEP49): the K = 3 sweep with the RANGE-TAIL columns, the J6 free/locked
control at A = 0.30, the A = 0 recovery comparator, and B4's two latch rows (controller the only axis).

Range tail. `min_range_over_r0` in ap1_osc.json is the global min over envs of r / r[first control
step]. The barrier's own r0 is the range BEFORE the first OSC step (the state the OSC saw at
take-over), i.e. `range_m[ctrl_start - 1]` in per_env.npz; the per-env tail is recomputed here against
that r0 so the count of envs below 0.95 r0 is the barrier's own bound, exactly as pre-registered.
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "p3_results/ap1c"
CMP = {"in_view": (1.000, 1.000), "tight": (0.892, 0.909)}       # D1r2n128 static
SEEDS = [12345, 12346, 12347]
CELLS = [("free", "0"), ("free", "0.20"), ("free", "0.30"), ("free", "0.45"), ("locked", "0.30")]
R0_BAR, TIGHT_BAR, A_TIGHT = 0.95, 0.90, 0.30
PRE_REC = (0.48, 0.61)          # STEP46's K = 6 band at A = 0.30 -- NOT comparable at K = 3 (reported, not applied)


def span(v):
    return (min(v), max(v)) if v else (float("nan"),) * 2


def nonoverlap(a, b):
    return "DEGRADED" if (max(a) < min(b) or min(a) > max(b)) else "overlaps"


def cell_dir(j6, A, s):
    return OUT / f"j6{j6}_A{A}_seed{s}"


def range_tail(j6, A, s):
    f = cell_dir(j6, A, s) / "per_env.npz"
    if not f.exists():
        return None
    z = np.load(f); i0 = int(z["ctrl_start"]); RG = z["range_m"]
    r0 = RG[i0 - 1]                                   # the barrier's own r0 (state at take-over)
    rel = RG[i0:] / np.maximum(r0[None, :], 1e-9)
    per_env_min = rel.min(0); per_env_max = rel.max(0)
    return {"n_env_below_0.95": int((per_env_min < R0_BAR).sum()), "n_env_above_1.05": int((per_env_max > 1.05).sum()),
            "min_rel": float(per_env_min.min()), "max_rel": float(per_env_max.max()),
            "min_rel_p05": float(np.percentile(per_env_min, 5)),
            "worst_undershoot_mm": float(((R0_BAR - per_env_min).clip(min=0) * r0).max() * 1000),
            "r0_med_m": float(np.median(r0)), "min_range_m": float(RG[i0:].min()), "max_range_m": float(RG[i0:].max())}


rows, per_seed = [], {}
for j6, A in CELLS:
    rs, tails = [], []
    for s in SEEDS:
        p = cell_dir(j6, A, s) / "ap1_osc.json"
        if p.exists():
            r = json.loads(p.read_text()); rs.append(r); t = range_tail(j6, A, s); tails.append(t)
            per_seed[f"j6{j6}_A{A}_seed{s}"] = {k: r.get(k) for k in ("tight_lt15_frac", "in_view_frac", "range_drift_rel_p90",
                                                                     "min_range_over_r0", "frac_barrier_active",
                                                                     "frac_partial_start_reaching_CLEAR_in_1rev", "vf_window_max_px",
                                                                     "target_z_min_m", "wall_clock_s")} | {"tail": t}
    if not rs:
        continue
    g = lambda k: [r[k] for r in rs if k in r]
    iv, tg = span(g("in_view_frac")), span(g("tight_lt15_frac"))
    tails = [t for t in tails if t]
    rows.append({"j6": j6, "A": A, "n": len(rs), "v_cmd": rs[0]["v_cmd_mps"],
                 "in_view": iv, "tight": tg, "tight_vs_cmp": nonoverlap(tg, CMP["tight"]),
                 "drift_p90": span(g("range_drift_rel_p90")),
                 "vtan_ratio": span(g("v_tan_realised_over_cmd")) if A != "0" else (float("nan"),) * 2,
                 "radial_share": span(g("radial_share_p50")),
                 "cbf": span(g("frac_cbf_steps")), "barrier": span(g("frac_barrier_active")),
                 "min_r_over_r0_json": span(g("min_range_over_r0")),
                 "min_rel_barrier_r0": span([t["min_rel"] for t in tails]), "max_rel_barrier_r0": span([t["max_rel"] for t in tails]),
                 "n_env_below": [t["n_env_below_0.95"] for t in tails], "n_env_above": [t["n_env_above_1.05"] for t in tails],
                 "worst_undershoot_mm": max(t["worst_undershoot_mm"] for t in tails),
                 "min_range_m": min(t["min_range_m"] for t in tails), "max_range_m": max(t["max_range_m"] for t in tails),
                 "win_px": max(g("vf_window_max_px")), "z_min": min(g("target_z_min_m")),
                 "inter_arm": span(g("inter_arm_min_m")),
                 "j6_range": span(g("j6_range_per_env_med")), "j6_at_limit": span(g("j6_frac_at_limit")),
                 "vf_mean": span(g("vf_mean")), "part0": span(g("frac_partial_start")), "n_part0": g("n_partial_start"),
                 "recover": span(g("frac_partial_start_reaching_CLEAR_in_1rev")),
                 "dvf_partial": span(g("dvf_dt_abs_med_partial")), "wall": sum(g("wall_clock_s"))})

# ---- latch rows
latch = {}
for c in ("v5s", "osc"):
    rs = [json.loads((OUT / f"latch_{c}_seed{s}" / "ap1_osc.json").read_text()) for s in SEEDS if (OUT / f"latch_{c}_seed{s}" / "ap1_osc.json").exists()]
    if not rs:
        continue
    L = [r["latch"] for r in rs]
    g = lambda k: [l[k] for l in L]
    latch[c] = {"n": len(rs), "spec": L[0]["student_spec"], "converge": L[0]["converge_steps"], "window": L[0]["window"],
                "latched": g("n_latched"), "n_envs": L[0]["n_envs"], "within40": span(g("frac_latched_within_40")),
                "step_med": span(g("latch_step_med")), "step_p90": span(g("latch_step_p90")), "step_max": span(g("latch_step_max")),
                "err_med": span(g("latch_err_mm_med")), "err_p95": span(g("latch_err_mm_p95")), "err_max": span(g("latch_err_mm_max")),
                "claim_frac": span(g("claim_frac")), "c_hat_med": span(g("c_hat_med")),
                "theta_takeover": span(g("theta_med_deg_at_takeover")),
                "tight_hold": span([r["tight_lt15_frac"] for r in rs]), "in_view_hold": span([r["in_view_frac"] for r in rs]),
                "drift_p90_hold": span([r["range_drift_rel_p90"] for r in rs])}

# ---- verdicts
by = {(r["j6"], r["A"]): r for r in rows}
v = {}
tight_cells = [by[k] for k in by if k[0] == "free" and float(k[1]) <= A_TIGHT]
v["tight>=0.90 at A<=0.30 (free, every seed)"] = bool(tight_cells) and all(r["tight"][0] >= TIGHT_BAR for r in tight_cells)
v["no env below 0.95 r0 (every cell, every seed, barrier r0)"] = bool(rows) and all(sum(r["n_env_below"]) == 0 for r in rows)
v["no env below 0.95 r0 (ap1_osc.json global min)"] = bool(rows) and all(r["min_r_over_r0_json"][0] >= R0_BAR for r in rows)
if ("free", "0.30") in by:
    rec = by[("free", "0.30")]["recover"]
    v["recovery at A=0.30 inside/over STEP46 K=6 band 0.48-0.61 (NOT comparable, reported only)"] = bool(rec[1] >= PRE_REC[0])
    if ("free", "0") in by:
        v["recovery A=0.30 free vs A=0 (non-overlap, higher)"] = nonoverlap(rec, by[("free", "0")]["recover"]) == "DEGRADED" and rec[0] > by[("free", "0")]["recover"][1]
    if ("locked", "0.30") in by:
        lk = by[("locked", "0.30")]["recover"]
        v["J6 free vs locked at A=0.30 on recovery"] = "J6 MATTERS (free higher)" if (nonoverlap(rec, lk) == "DEGRADED" and rec[0] > lk[1]) else ("J6 MATTERS (locked higher)" if nonoverlap(rec, lk) == "DEGRADED" else "overlaps")
        v["J6 free vs locked at A=0.30 on tight"] = nonoverlap(by[("free", "0.30")]["tight"], by[("locked", "0.30")]["tight"])
if len(latch) == 2:
    a, b = latch["v5s"], latch["osc"]
    v["latch v5s 128/128 within 40 steps, every seed"] = all(n == a["n_envs"] for n in a["latched"]) and a["within40"][0] >= 1.0
    v["latch osc 128/128 within 40 steps, every seed"] = all(n == b["n_envs"] for n in b["latched"]) and b["within40"][0] >= 1.0
    v["latch error median < 2 mm, both rows"] = a["err_med"][1] < 2.0 and b["err_med"][1] < 2.0
    v["osc row overlaps v5s row (latch step med)"] = nonoverlap(a["step_med"], b["step_med"]) == "overlaps"
    v["osc row overlaps v5s row (latch err med)"] = nonoverlap(a["err_med"], b["err_med"]) == "overlaps"

f2 = lambda s: f"{s[0]:.3f}-{s[1]:.3f}"
f4 = lambda s: f"{s[0]:.4f}-{s[1]:.4f}"
L = ["comparator D1r2n128 static: in_view (1.000, 1.000), tight<15 (0.892, 0.909). K = 3 leaves, full 0.9 envelope, range barrier 5 %, x4 raster on every cell, 128 envs, 3 seeds.", "",
     "| J6 | A | \\|v_tan\\| cmd | in_view | tight<15 | vs cmp | drift p90 | v_tan real/cmd | radial share | CBF active | **barrier active** | **min r/r0 (barrier r0)** | **max r/r0** | **envs < 0.95 r0 (per seed)** | worst undershoot mm | min / max range m | raster win px | inter-arm min | J6 range/env |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['j6']} | {r['A']} | {r['v_cmd']:.5f} | {f4(r['in_view'])} | {f4(r['tight'])} | {r['tight_vs_cmp']} | {f4(r['drift_p90'])} | {f2(r['vtan_ratio'])} | "
             f"{f2(r['radial_share'])} | {f2(r['cbf'])} | {f2(r['barrier'])} | {f4(r['min_rel_barrier_r0'])} | {f4(r['max_rel_barrier_r0'])} | {'/'.join(map(str, r['n_env_below']))} | "
             f"{r['worst_undershoot_mm']:.2f} | {r['min_range_m']:.3f} / {r['max_range_m']:.3f} | {r['win_px']} | {f2(r['inter_arm'])} | {f2(r['j6_range'])} |")
L += ["", "| J6 | A | vf mean | PARTIAL-start (n/seed) | d(vf)/dt PARTIAL med /s | **CLEAR within 1 rev** | wall s |", "|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['j6']} | {r['A']} | {f2(r['vf_mean'])} | {f2(r['part0'])} ({'/'.join(map(str, r['n_part0']))}) | {f4(r['dvf_partial'])} | {f2(r['recover'])} | {r['wall']:.0f} |")
L += ["", "### B4 — latch rows (student = retrained + D1d in BOTH; controller is the only axis)", "",
      "| controller | latched (per seed) | within 40 steps | latch step med | p90 | max | latch err med mm | p95 | max | claim frac | c_hat med | theta at take-over | hold tight<15 | hold in_view | hold drift p90 |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for c, l in latch.items():
    L.append(f"| {c} | {'/'.join(map(str, l['latched']))} of {l['n_envs']} | {f4(l['within40'])} | {f2(l['step_med'])} | {f2(l['step_p90'])} | {f2(l['step_max'])} | "
             f"{f2(l['err_med'])} | {f2(l['err_p95'])} | {f2(l['err_max'])} | {f2(l['claim_frac'])} | {f2(l['c_hat_med'])} | {f2(l['theta_takeover'])} | {f2(l['tight_hold'])} | {f2(l['in_view_hold'])} | {f4(l['drift_p90_hold'])} |")
L += ["", "### pre-registered verdicts", "", "| test | result |", "|---|---|"] + [f"| {k} | **{val}** |" for k, val in v.items()]
txt = "\n".join(L)
(OUT / "aggregate.md").write_text(txt + "\n")
(OUT / "aggregate.json").write_text(json.dumps({"rows": rows, "latch": latch, "verdicts": v, "per_seed": per_seed}, indent=2, default=list))
print(txt)
