#!/usr/bin/env python3
"""AP-3.1 item 4: the radial/tangential split -- does any w_r make a3 execute, with the (o) co-primaries intact?

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap31_radial.py

The executed/commanded radial ratio is measured on the APPROACH ONLY (|r - r*| > 0.01 r0): at the sustained
band edge the barrier itself opposes outward motion and the ratio collapses for any weight. Per-step rates
come from `radial.npz` (dumped by the item-4 edit); a cross-check reconstructs rdot_exec from range_m
differences. Co-primaries as STEP52 (e) scored them: LIVE-zone (ap1c_livezone), in_view, band, inter-arm.
Bit-identity: `bitid_default_seed12345` (w_r = w_t = 1, no setpoint) vs the STEP50 reference.
"""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap1_common as C                      # noqa: E402
from ap1c_livezone import livezone           # noqa: E402

OUT = ROOT / "p3_results/ap31/radial"
APPROACH_FRAC, RATIO_BAR = 0.01, 0.5
BARS = {"livezone": 0.95, "in_view": 0.99, "inter_arm_m": 0.20}


def cell(d: Path, chain, dev):
    j = json.loads((d / "ap1_osc.json").read_text()); z = np.load(d / "per_env.npz")
    i0 = int(z["ctrl_start"]); r = z["range_m"][i0:].astype(np.float64); dt = float(z["dt"])
    rel = r / np.maximum(r[0:1], 1e-9)
    out = {"cell": d.name, "w_r": j.get("w_radial", 1.0), "in_view": j["in_view_frac"], "inter_arm": j["inter_arm_min_m"],
           "tight": j["tight_lt15_frac"], "band_e": int(((rel >= 0.90) & (rel <= 1.10)).all(0).sum()), "n_env": r.shape[1],
           "r_over_r0_med_end": float(np.median(rel[-1])), "cbf": j["frac_cbf_steps"],
           "rdot_exec_over_cmd_med_json": j.get("range_setpoint", {}).get("rdot_exec_over_cmd_med")}
    lz = livezone(d, chain, dev); out["livezone"] = lz["live"]; out["check_px"] = lz["check_max_dtheta_deg"] * np.pi / 180 * float(C.CAM1[0])
    if (d / "radial.npz").exists():
        R = np.load(d / "radial.npz"); rc, re_, rs = R["rdot_cmd"], R["rdot_exec"], R["r_star"]
        T = min(rc.shape[0], r.shape[0]); rc, re_, rs, rr = rc[:T], re_[:T], rs[:T], r[:T]
        appr = np.abs(rr - rs) > APPROACH_FRAC * r[0:1]                      # (T,N) approach mask
        m = appr & (np.abs(rc) > 1e-6)
        out["n_approach"] = int(m.sum()); out["frac_approach"] = float(m.mean())
        out["ratio_approach_med"] = float(np.median(re_[m] / rc[m])) if m.any() else float("nan")
        out["ratio_approach_p25"] = float(np.percentile(re_[m] / rc[m], 25)) if m.any() else float("nan")
        out["ratio_all_med"] = float(np.median(re_[np.abs(rc) > 1e-6] / rc[np.abs(rc) > 1e-6]))
        # cross-check: executed dR/dt from the recorded range
        dr = np.diff(rr, axis=0) / dt; mm = m[:-1]
        out["ratio_approach_from_range_med"] = float(np.median(dr[mm] / rc[:-1][mm])) if mm.any() else float("nan")
    return out


def main() -> int:
    dev = torch.device("cpu"); chain = C.LeftChain(dev); assert chain.check(n=50, verbose=False)["pass"]
    L = ["### AP-3.1 item 4 — radial/tangential split, sustained a3 = +1 (r* = 1.10 r0), A = 0.30 orbit, seed 12345", ""]
    b = OUT / "bitid_default_seed12345"
    if b.exists():
        r = subprocess.run([sys.executable, str(ROOT / "scripts/rsl_rl/ap3_bitid.py"), str(ROOT / "p3_results/ap1c/wall_j6free_A0.30_seed12345"), str(b)],
                           capture_output=True, text=True); L += ["**Bit-identity (w_r = w_t = 1, both item-3 and item-4 edits in):** " + r.stdout.strip().splitlines()[0], ""]
    L += ["| w_r | approach frames | exec/cmd radial, approach (bar >= 0.5) | p25 | all-frames med | from range_m | LIVE-zone (>= 0.95) | in_view | band(e) | inter-arm (>= 0.20) | tight<15 | CBF | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for W in (1, 2, 5, 10):
        d = OUT / f"wr{W}_a3out_seed12345"
        if not (d / "ap1_osc.json").exists():
            L.append(f"| {W} | — not run — | | | | | | | | | | | |"); continue
        c = cell(d, chain, dev); c["w_r"] = W; rows.append(c)          # the weight is the cell's, not a JSON key
        cop = c["livezone"] >= BARS["livezone"] and c["in_view"] >= BARS["in_view"] and c["inter_arm"] >= BARS["inter_arm_m"] and c["band_e"] == c["n_env"]
        ok = cop and c.get("ratio_approach_med", float("nan")) >= RATIO_BAR
        c["co_primaries_ok"] = bool(cop); c["pass"] = bool(ok)
        L.append(f"| {W} | {c.get('n_approach','–')} ({c.get('frac_approach',float('nan')):.3f}) | **{c.get('ratio_approach_med',float('nan')):+.3f}** | "
                 f"{c.get('ratio_approach_p25',float('nan')):+.3f} | {c.get('ratio_all_med',float('nan')):+.3f} | {c.get('ratio_approach_from_range_med',float('nan')):+.3f} | "
                 f"{c['livezone']:.4f} | {c['in_view']:.4f} | {c['band_e']}/{c['n_env']} | {c['inter_arm']:.3f} | {c['tight']:.3f} | {c['cbf']:.3f} | "
                 f"{'**PASS**' if ok else ('ratio short' if cop else 'co-primaries broken')} |")
    win = [c for c in rows if c["pass"]]
    L += ["", "Comparator, STEP53 §1: executed/commanded radial −0.08 median (all frames, sustained), the range task buried in the one-block solve.",
          "", (f"**Pre-registered: winner = smallest w_r reaching 0.5 on the approach with co-primaries intact → w_r = {min(c['w_r'] for c in win):g}**; run at 3 seeds."
               if win else "**Pre-registered: NO w_r reaches 0.5 with co-primaries intact → item 4 STOPS. a3's trainability returns to the operator; the ceiling ratio per w_r is the table above.**")]
    (OUT.parent / "radial.md").write_text("\n".join(L) + "\n"); (OUT.parent / "radial.json").write_text(json.dumps(rows, indent=2, default=float))
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
