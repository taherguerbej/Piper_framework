"""STEP38 / Phase 1a aggregation. Pure reads of v5s_gate.json + per_env_*.npz (with adapter_* arrays).

    env -u PYTHONPATH .venv/bin/python scripts/rsl_rl/aggregate_phase1a.py --root p3_results/v5s_noise --out p3_results/v5s_noise/phase1a_step38
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FRUSTUM = 52.640
BINS = [(0.0, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 0.70), (0.70, 10.0)]     # metres, true range
COMPARATOR = {"static": {"in_view": (1.000, 1.000), "tight": (0.892, 0.909)},
              "moving": {"in_view": (0.952, 0.958), "tight": (0.547, 0.567)}}     # D1r2n128, STEP36 §B.5


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def nonoverlap(span, ref):
    lo, hi = min(span), max(span)
    return "BELOW" if hi < ref[0] else ("ABOVE" if lo > ref[1] else "overlap")


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--root", default="p3_results/v5s_noise")
    P.add_argument("--out", required=True)
    P.add_argument("--seeds", nargs="+", type=int, default=[12345, 12346, 12347])
    P.add_argument("--variants", nargs="+", default=["P1a_student", "P1a_injector", "P1a_unfed"])
    P.add_argument("--student-variant", default="P1a_student")
    P.add_argument("--gap-variants", nargs="+", default=["P1a_gap_bridge", "P1a_gap_prior", "P1a_student"])
    a = P.parse_args()
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R, L = {}, []
    say = lambda s: (print(s, flush=True), L.append(s))

    # ---------------- P1a-student and P1a-injector: per condition spans vs D1r2n128
    say("\n[1] PHASE 1a -- per condition, 3 seeds, vs D1r2n128 (non-overlap only)")
    say("| variant | cond | in_view (3 seeds) | vs cmp | tight<15 (3 seeds) | vs cmp | never-acq | LIVE / BRIDGE / PRIOR occupancy (mean) |")
    say("|---|---|---|---|---|---|---|---|")
    for v in a.variants:
        R[v] = {}
        for c in ("static", "moving"):
            rows = []
            for s in a.seeds:
                d = root / f"{v}_seed{s}"
                if not (d / "v5s_gate.json").exists():
                    continue
                g = json.load(open(d / "v5s_gate.json"))
                z = np.load(d / f"per_env_{c}.npz")
                th = z["theta_deg"]; settle = int(z["settle_steps"])
                in_fr = th <= FRUSTUM
                first = np.where(in_fr[29:].any(0), in_fr[29:].argmax(0) + 29, -1)
                r = {"seed": s, "in_view": g[c]["in_view_frac"], "tight": g["roll_distribution"][c]["tracking_tight_theta_lt_15"]["frac_of_samples"],
                     "never": float((first < 0).mean())}
                if "adapter_src" in z.files:
                    src = z["adapter_src"][settle:]
                    r["occ"] = [float((src == k).mean()) for k in (0, 1, 2)]
                elif g.get("injection_diagnostics_by_condition"):
                    dg = g["injection_diagnostics_by_condition"][c]
                    r["occ"] = [dg["available_frac"], dg["held_frac"], 1 - dg["available_frac"] - dg["held_frac"]]
                else:
                    r["occ"] = None
                rows.append(r)
            if not rows:
                continue
            iv = [r["in_view"] for r in rows]; tg = [r["tight"] for r in rows]
            occ = np.mean([r["occ"] for r in rows], 0).tolist() if rows[0]["occ"] is not None else None
            R[v][c] = {"rows": rows, "in_view_span": [min(iv), max(iv)], "tight_span": [min(tg), max(tg)],
                       "in_view_vs_cmp": nonoverlap(iv, COMPARATOR[c]["in_view"]), "tight_vs_cmp": nonoverlap(tg, COMPARATOR[c]["tight"]), "occupancy": occ}
            say(f"| {v} | {c} | " + " / ".join(f"{x:.4f}" for x in iv) + f" | {R[v][c]['in_view_vs_cmp']} | " + " / ".join(f"{x:.4f}" for x in tg)
                + f" | {R[v][c]['tight_vs_cmp']} | " + " / ".join(f"{r['never']:.4f}" for r in rows) + " | "
                + (" / ".join(f"{x:.3f}" for x in occ) if occ else "—") + " |")
    say(f"comparator D1r2n128: static in_view {COMPARATOR['static']['in_view']}, tight {COMPARATOR['static']['tight']}; moving in_view {COMPARATOR['moving']['in_view']}, tight {COMPARATOR['moving']['tight']}")

    # ---------------- student error by range bin (P1a_student, post-settle, both conditions pooled per seed)
    say("\n[2] STUDENT on live frames (P1a_student), by TRUE range bin, post-settle, in-frustum steps; 3 seeds pooled")
    say("| cond | bin (m) | n steps | bearing err deg q50 / q95 | range err mm q50 / q95 (claimed) | claim frac | claim precision @10 mm | claimed & >10 mm (count) |")
    say("|---|---|---|---|---|---|---|---|")
    R["student_by_bin"] = {}
    for c in ("static", "moving"):
        acc = {k: [] for k in ("b", "r", "rt", "claim", "pt", "infr")}
        for s in a.seeds:
            d = root / f"{a.student_variant}_seed{s}"
            if not (d / f"per_env_{c}.npz").exists():
                continue
            z = np.load(d / f"per_env_{c}.npz"); settle = int(z["settle_steps"])
            acc["b"].append(z["adapter_b_err_student_deg"][settle:].ravel()); acc["r"].append(np.abs(z["adapter_r_hat"][settle:] - z["adapter_r_true"][settle:]).ravel())
            acc["rt"].append(z["adapter_r_true"][settle:].ravel()); acc["claim"].append(z["adapter_claim"][settle:].ravel() > 0.5)
            acc["pt"].append(z["adapter_point_err_mm"][settle:].ravel()); acc["infr"].append(z["adapter_in_frustum"][settle:].ravel() > 0.5)
        if not acc["b"]:
            continue
        B, Rr, RT, CL, PT, IF = (np.concatenate(acc[k]) for k in ("b", "r", "rt", "claim", "pt", "infr"))
        R["student_by_bin"][c] = []
        for lo, hi in BINS:
            m = IF & (RT >= lo) & (RT < hi)
            if m.sum() == 0:
                continue
            cl = CL & m
            row = {"bin": [lo, hi], "n": int(m.sum()), "bearing_q50_q95": [q(B[m], 50), q(B[m], 95)],
                   "range_err_mm_claimed_q50_q95": [1000 * q(Rr[cl], 50), 1000 * q(Rr[cl], 95)] if cl.any() else None,
                   "claim_frac": float(cl.sum() / m.sum()), "claim_precision_10mm": float((PT[cl] <= 10.0).mean()) if cl.any() else None,
                   "claimed_gt10mm_count": int((PT[cl] > 10.0).sum())}
            R["student_by_bin"][c].append(row)
            say(f"| {c} | {lo:.2f}-{hi:.2f} | {row['n']} | {row['bearing_q50_q95'][0]:.2f} / {row['bearing_q50_q95'][1]:.2f} | "
                + (f"{row['range_err_mm_claimed_q50_q95'][0]:.1f} / {row['range_err_mm_claimed_q50_q95'][1]:.1f}" if row['range_err_mm_claimed_q50_q95'] else "—")
                + f" | {row['claim_frac']:.3f} | " + (f"{row['claim_precision_10mm']:.4f}" if row['claim_precision_10mm'] is not None else "—") + f" | {row['claimed_gt10mm_count']} |")
        m = IF
        say(f"  {c} ALL in-frustum: n={int(m.sum())} bearing q50/q95 {q(B[m],50):.2f}/{q(B[m],95):.2f} deg; out-of-frustum steps {int((~IF).sum())}; "
            f"claim frac out-of-frustum {float(CL[~IF].mean()) if (~IF).any() else float('nan'):.3f}")

    # ---------------- gap table
    say("\n[3] P1a-gap (STATIC, blank 60 steps from dump step 300): (a) BRIDGE on vs (b) PRIOR-only, per seed (median over envs [p90])")
    say("| variant | seed | theta at gap start | max theta during gap | theta 30 steps after gap end | steps to theta<15 after reacq (never = n) | src during gap LIVE/BRIDGE/PRIOR | |Δθ| during gap vs start q50/q95 | RISE over gap |")
    say("|---|---|---|---|---|---|---|---|---|")
    R["gap"] = {}
    say("  'rise' = max over the gap of (theta - theta at gap start): the DRIFT-AWAY component; convergence toward the target is a negative")
    say("  'P1a_student (no gap, control)' = the same seed, same targets, same steps 300-360 with the image intact")
    for v in a.gap_variants:
        R["gap"][v] = []
        for s in a.seeds:
            d = root / f"{v}_seed{s}"
            if not (d / "per_env_static.npz").exists():
                continue
            z = np.load(d / "per_env_static.npz")
            th = z["theta_deg"]; src = z["adapter_src"]
            if "adapter_gap" in z.files and (z["adapter_gap"] > 0.5).any():
                gap = z["adapter_gap"] > 0.5
                t0 = int(np.where(gap.any(1))[0][0]); t1 = int(np.where(gap.any(1))[0][-1]) + 1
            else:
                t0, t1 = 300, 360          # the control window
            th0 = th[t0]; thg = th[t0:t1]; th_after = th[min(t1 + 30, th.shape[0] - 1)]
            dev = np.abs(thg - th0[None]).max(0)
            re = []
            for n in range(th.shape[1]):
                w = np.where(th[t1:, n] < 15.0)[0]; re.append(int(w[0]) if len(w) else -1)
            re = np.array(re); nev = int((re < 0).sum())
            occ = [float((src[t0:t1] == k).mean()) for k in (0, 1, 2)]
            rise = (thg - th0[None]).max(0)
            row = {"seed": s, "gap": [t0, t1], "theta_start_med_p90": [float(np.median(th0)), q(th0, 90)],
                   "rise_deg_q50_q95": [q(rise, 50), q(rise, 95)], "frac_rise_le_5deg": float((rise <= 5.0).mean()),
                   "theta_max_in_gap_med_p90": [float(np.median(thg.max(0))), q(thg.max(0), 90)],
                   "theta_after30_med_p90": [float(np.median(th_after)), q(th_after, 90)],
                   "steps_to_15_after_med_p90": [float(np.median(re[re >= 0])) if (re >= 0).any() else float("nan"), q(re[re >= 0], 90)], "never": nev,
                   "occupancy_in_gap": occ, "abs_dev_in_gap_q50_q95": [q(dev, 50), q(dev, 95)], "frac_dev_le_5deg": float((dev <= 5.0).mean())}
            R["gap"][v].append(row)
            say(f"| {v} | {s} | {row['theta_start_med_p90'][0]:.1f} [{row['theta_start_med_p90'][1]:.1f}] | {row['theta_max_in_gap_med_p90'][0]:.1f} [{row['theta_max_in_gap_med_p90'][1]:.1f}] | "
                f"{row['theta_after30_med_p90'][0]:.1f} [{row['theta_after30_med_p90'][1]:.1f}] | {row['steps_to_15_after_med_p90'][0]:.0f} [{row['steps_to_15_after_med_p90'][1]:.0f}] (never={nev}) | "
                + " / ".join(f"{x:.2f}" for x in occ) + f" | {row['abs_dev_in_gap_q50_q95'][0]:.1f} / {row['abs_dev_in_gap_q50_q95'][1]:.1f} (≤5°: {100*row['frac_dev_le_5deg']:.0f}%) | "
                f"rise q50/q95 {row['rise_deg_q50_q95'][0]:+.1f} / {row['rise_deg_q50_q95'][1]:+.1f} (≤5°: {100*row['frac_rise_le_5deg']:.0f}%) |")
    (out / "phase1a_summary.json").write_text(json.dumps(R, indent=2, default=float))
    (out / "tables.md").write_text("\n".join(L) + "\n")
    say(f"wrote {out}")


if __name__ == "__main__":
    main()
