"""AP-1 B aggregate: the OSC sweep in both J6 configurations, plus cross-checks (b) and (d).

(b) ORTHOGONALITY, paired. The A = 0 run of the same seed and configuration is the control: no
pixel is consumed anywhere in this loop, so the two runs are bit-reproducible up to the residual,
and `op(A) - op(0)` after the controller takes over IS the primitive's own displacement with the
plant's drift and the controller's own pointing motion differenced out. Its radial share is the
check STEP46 failed at 0.23-0.33.

(d) was not specified in this session's task text; it is read here as the two properties an OSC
with a CBF has to have and a joint-space residual does not:
  (d1) BOX CONTAINMENT -- the commanded joint vector never leaves the limit box (guaranteed by the
       active-set clamp; verified on the realised joint state, where the plant's own overshoot is
       reported separately because it is not the controller's);
  (d2) RANGE CONSTRAINT -- the closed-loop range term actually holds the range it was given.
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "p3_results/ap1_osc"
CMP = {"in_view": (1.000, 1.000), "tight": (0.892, 0.909)}       # D1r2n128 static
AS = ["0", "0.10", "0.20", "0.30", "0.45"]
SEEDS = [12345, 12346, 12347]
J6 = ["free", "locked"]


def span(v):
    return (min(v), max(v)) if v else (float("nan"),) * 2


def nonoverlap(a, b):
    return "DEGRADED" if (max(a) < min(b) or min(a) > max(b)) else "overlaps"


def paired_radial(j6, A, s, pre=""):
    """(b): radial share of op(A) - op(0), from the controller's start."""
    fa = OUT / f"{pre}j6{j6}_A{A}_seed{s}" / "per_env.npz"
    fb = OUT / f"{pre}j6{j6}_A0_seed{s}" / "per_env.npz"
    if not (fa.exists() and fb.exists()) or A == "0":
        return None
    za, zb = np.load(fa), np.load(fb)
    i0 = int(za["ctrl_start"])
    if int(zb["ctrl_start"]) != i0:
        return None
    # index i0 already carries the controller's FIRST action; the last state the two runs share is
    # i0-1, the final v5-S step, which is bit-identical (no pixel feeds back into this loop).
    j0 = i0 - 1
    r0 = za["opt_pos"][j0]; r1 = zb["opt_pos"][j0]
    assert np.allclose(r0, r1, atol=1e-9), "the two runs did not share the last pre-control state"
    op = za["opt_pos"][j0:] - zb["opt_pos"][j0:]                      # the primitive's displacement
    d = op[1:]
    dR = (za["range_m"][j0:] - zb["range_m"][j0:])[1:]                # its own range change = the radial part
    mag = np.linalg.norm(d, axis=-1)
    share = np.abs(dR) / np.maximum(mag, 1e-12)
    k = [1, 5, 10, 30, 100]
    return {f"step{i}": {"disp_mm_med": float(np.median(mag[i - 1]) * 1000),
                         "radial_share_med": float(np.median(share[i - 1])),
                         "radial_share_p90": float(np.percentile(share[i - 1], 90))}
            for i in k if i - 1 < len(d)}


rows, bcheck = [], {}
for pre, box, alist in (("", "realised", AS), ("fullbox_", "full 0.9", ["0", "0.20", "0.45"])):
 for j6 in J6:
    for A in alist:
        rs = []
        for s in SEEDS:
            p = OUT / f"{pre}j6{j6}_A{A}_seed{s}" / "ap1_osc.json"
            if p.exists():
                rs.append(json.loads(p.read_text()))
        if not rs:
            continue
        g = lambda k: [r[k] for r in rs if k in r]
        iv, tg = span(g("in_view_frac")), span(g("tight_lt15_frac"))
        # (d1) box containment on the REALISED joint state
        over, over_j, over_late = [], [], []
        for s in SEEDS:
            f = OUT / f"{pre}j6{j6}_A{A}_seed{s}" / "per_env.npz"
            if not f.exists():
                continue
            z = np.load(f); i0 = int(z["ctrl_start"]); q = z["q_left"][i0:]
            lo, hi = z["limits_lo"], z["limits_hi"]
            ex = np.maximum(np.maximum(lo[None, None, :] - q, q - hi[None, None, :]), 0)
            over.append(float(ex.max())); over_j.append(ex.max(axis=(0, 1)))
            over_late.append(float(ex[100:].max()))          # after 100 control steps: is it a transient?
        rows.append({"j6": j6, "A": A, "box": box, "n": len(rs), "v_cmd": rs[0]["v_cmd_mps"],
                     "box_overshoot_per_joint": np.stack(over_j).max(0).tolist() if over_j else [],
                     "box_overshoot_late_rad": max(over_late) if over_late else float("nan"),
                     "in_view": iv, "in_view_vs_cmp": nonoverlap(iv, CMP["in_view"]),
                     "tight": tg, "tight_vs_cmp": nonoverlap(tg, CMP["tight"]),
                     "drift_p90": span(g("range_drift_rel_p90")),
                     "vtan_ratio": span(g("v_tan_realised_over_cmd")) if A != "0" else (float("nan"),) * 2,
                     "radial_share": span(g("radial_share_p50")),
                     "cbf": span(g("frac_cbf_steps")), "cbf_per_joint": np.array([r["cbf_per_joint"] for r in rs]).mean(0).tolist(),
                     "inter_arm": span(g("inter_arm_min_m")),
                     "j6_rms": span(g("j6_rms_rad")), "j6_range": span(g("j6_range_per_env_med")),
                     "j6_at_limit": span(g("j6_frac_at_limit")),
                     "vf_mean": span(g("vf_mean")), "part0": span(g("frac_partial_start")),
                     "recover": span(g("frac_partial_start_reaching_CLEAR_in_1rev")),
                     "dvf_partial": span(g("dvf_dt_abs_med_partial")),
                     "box_overshoot_max_rad": max(over) if over else float("nan"),
                     "wall": sum(g("wall_clock_s"))})
        if A != "0":
            pr = [paired_radial(j6, A, s, pre) for s in SEEDS]
            pr = [x for x in pr if x]
            if pr:
                bcheck[f"{box}_{j6}_A{A}"] = {k: {kk: float(np.mean([p[k][kk] for p in pr])) for kk in pr[0][k]} for k in pr[0]}

f2 = lambda s: f"{s[0]:.3f}-{s[1]:.3f}"
f4 = lambda s: f"{s[0]:.4f}-{s[1]:.4f}"
L = [f"comparator D1r2n128 static: in_view {CMP['in_view']}, tight<15 {CMP['tight']}", "",
     "| box | J6 | A | cmd \\|v_tan\\| | in_view | tight<15 | vs cmp | range drift p90 | v_tan real/cmd | radial share | CBF active | inter-arm min | J6 range/env | J6 at limit |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['box']} | {r['j6']} | {r['A']} | {r['v_cmd']:.5f} | {f4(r['in_view'])} | {f4(r['tight'])} | {r['tight_vs_cmp']} | "
             f"{f4(r['drift_p90'])} | {f2(r['vtan_ratio'])} | {f2(r['radial_share'])} | {f2(r['cbf'])} | {f2(r['inter_arm'])} | "
             f"{f2(r['j6_range'])} | {f4(r['j6_at_limit'])} |")
L += ["", "| box | J6 | A | vf mean | PARTIAL-start | d(vf)/dt PARTIAL med /s | CLEAR within 1 rev | box excess max / after 100 steps (rad) | wall s |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['box']} | {r['j6']} | {r['A']} | {f2(r['vf_mean'])} | {f2(r['part0'])} | {f4(r['dvf_partial'])} | {f2(r['recover'])} | "
             f"{r['box_overshoot_max_rad']:.3f} / {r['box_overshoot_late_rad']:.3f} | {r['wall']:.0f} |")
# J6 free vs locked on the recovery column
L += ["", "### J6 FREE vs LOCKED on CLEAR-within-one-revolution (non-overlap rule)", "",
      "| box, A | free | locked | verdict |", "|---|---|---|---|"]
for box in ("realised", "full 0.9"):
 for A in AS:
    fr = [r for r in rows if r["j6"] == "free" and r["A"] == A and r["box"] == box]
    lo_ = [r for r in rows if r["j6"] == "locked" and r["A"] == A and r["box"] == box]
    if fr and lo_:
        L.append(f"| {box} A={A} | {f2(fr[0]['recover'])} | {f2(lo_[0]['recover'])} | "
                 f"{'J6 MATTERS' if nonoverlap(fr[0]['recover'], lo_[0]['recover']) == 'DEGRADED' else 'overlaps -- J6 does not matter'} |")
L += ["", "### cross-check (b): radial share of the PRIMITIVE's own displacement (paired against A = 0)", "",
      "| config | after 1 step | 5 | 10 | 30 | 100 |", "|---|---|---|---|---|---|"]
for k, v in bcheck.items():
    L.append(f"| {k} | " + " | ".join(f"{v[f'step{i}']['radial_share_med']:.4f}" for i in (1, 5, 10, 30, 100) if f"step{i}" in v) + " |")
txt = "\n".join(L)
(OUT / "aggregate.md").write_text(txt + "\n")
(OUT / "aggregate.json").write_text(json.dumps({"rows": rows, "xcheck_b_paired": bcheck}, indent=2, default=list))
print(txt)
