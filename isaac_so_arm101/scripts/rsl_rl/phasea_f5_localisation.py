"""F5 — localisation error vs view quality (design §2.3). CPU only.

e_p = adapter point_err_mm (== ||p_est_root - target_root|| to 0.03 mm; re-checked per cell, abort > 0.05 mm).
Bands on vf_hat (LIVE rows) and on true vf (all rows). Populations:
  P_all     LIVE rows with finite vf_hat
  P_stable  P_all AND win_stable
  P_fired   the 10 adapter rows k-10..k-1 before each FIRST (p) stop (frozen outcome), split correct/false
Per band: n, median, p90, p95, P(e_p <= 20 mm), P(e_p <= 30 mm). 20/30 mm are CANDIDATE bars
(v5-R funnel std 0.02 m, dual_piper_v5r_env_cfg.py:284; success_at_3cm, dual_piper_v5r_obs.py:266).

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_f5_localisation.py
"""
from __future__ import annotations

import json

import numpy as np

from phasea_common import (OUT_ROOT, STOP_HOLD, STOP_VF_HI, T_NONE, T_RANGE, cell_seed, k1_mixed_cells, load_cell,
                           load_contract_frozen, md_table, outcomes, write_csv)

# the top gate band is CLOSED at 1.036 to match the (p) predicate (vf_hat <= 1.036): the edge is the next float above
EDGES = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, float(np.nextafter(STOP_VF_HI, 2.0)), np.inf]
BAND_NAMES = ["[0,0.3)", "[0.3,0.4)", "[0.4,0.5)", "[0.5,0.6)", "[0.6,0.7)", "[0.7,0.8)", "[0.8,0.9)", "[0.9,1.036]", "(1.036,inf)"]
BARS_MM = (20.0, 30.0)


def band_of(x):
    return np.clip(np.searchsorted(EDGES, x, side="right") - 1, 0, len(BAND_NAMES) - 1)


def summarise(e):
    e = np.asarray(e, dtype=np.float64)
    if e.size == 0:
        return {"n": 0, "median": None, "p90": None, "p95": None, "P_le_20mm": None, "P_le_30mm": None}
    return {"n": int(e.size), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
            "p95": float(np.percentile(e, 95)), "P_le_20mm": float((e <= 20).mean()), "P_le_30mm": float((e <= 30).mean())}


def main():
    contract = load_contract_frozen()
    out = OUT_ROOT / "F5"
    pools = {}   # (driver|pooled, quality, population, band) -> list of e_p
    fail = {}    # (driver|pooled, quality, band) -> counts of failures + n
    checks = []
    for cell in k1_mixed_cells():
        d = load_cell(cell)
        drv = cell.name.split("_seed")[0]
        a, z = d["adapter"], d["ap2"]
        ep = np.asarray(a["point_err_mm"], dtype=np.float64)
        # re-check e_p == ||p_est_root - target_root|| on LIVE rows
        pr = np.asarray(a["p_est_root"], dtype=np.float64); tw = np.asarray(z["target_root"], dtype=np.float64)[None]
        live = np.asarray(a["src"]) == 0
        delta = np.abs(np.linalg.norm(pr - tw, axis=-1) * 1000.0 - ep)[live]
        checks.append((cell.name, float(delta.max())))
        if delta.max() > 0.05:
            raise SystemExit(f"ABORT: e_p check failed on {cell.name}: max |delta| {delta.max():.4f} mm")
        vfh = np.asarray(a["vf_hat"], dtype=np.float64)
        vft = np.asarray(z["vf"], dtype=np.float64)
        claim = np.asarray(a["claim"], dtype=bool); chat = np.asarray(a["c_hat"], dtype=np.float64)
        stable = np.asarray(a["win_stable"], dtype=bool)
        p_all = live & np.isfinite(vfh)
        p_stable = p_all & stable
        # P_fired
        fired = np.zeros_like(live); fired_correct = np.zeros_like(live)
        for e, o in enumerate(outcomes(d, contract)):
            if o.first_stop_step is not None and o.first_stop_step >= 1:
                # the hold window is decisions k-9..k reading adapter rows k-10..k-1; a stop at k = 9 read s_0 (not archived)
                k = o.first_stop_step
                fired[max(k - STOP_HOLD, 0):k, e] = True
                if o.termination_reason == "CORRECT_STOP":
                    fired_correct[max(k - STOP_HOLD, 0):k, e] = True
        for quality, q, base in (("vf_hat", vfh, p_all), ("true_vf", vft, np.ones_like(live))):
            b = band_of(np.nan_to_num(q, nan=-1.0))
            for pop_name, pop in (("P_all", p_all if quality == "vf_hat" else np.ones_like(live)),
                                  ("P_stable", p_stable if quality == "vf_hat" else stable),
                                  ("P_fired", fired), ("P_fired_correct", fired_correct), ("P_fired_false", fired & ~fired_correct)):
                m = pop & base if quality == "vf_hat" else pop
                for bi, name in enumerate(BAND_NAMES):
                    sel = m & (b == bi)
                    for key in (drv, "pooled"):
                        pools.setdefault((key, quality, pop_name, name), []).append(ep[sel])
            # failure rates per band on ALL rows of that quality
            for bi, name in enumerate(BAND_NAMES):
                sel = (b == bi) & (np.isfinite(q) if quality == "vf_hat" else np.ones_like(live))
                for key in (drv, "pooled"):
                    f = fail.setdefault((key, quality, name), {"n": 0, "non_live": 0, "non_claim": 0, "c_hat_lt_0.10": 0})
                    f["n"] += int(sel.sum()); f["non_live"] += int((sel & ~live).sum())
                    f["non_claim"] += int((sel & ~claim).sum()); f["c_hat_lt_0.10"] += int((sel & (chat < T_NONE)).sum())
    rows = []
    for (key, quality, pop, band), lst in pools.items():
        s = summarise(np.concatenate(lst) if lst else np.zeros(0))
        rows.append({"driver": key, "quality": quality, "population": pop, "band": band, **s})
    frows = [{"driver": k[0], "quality": k[1], "band": k[2], **v,
              "rate_non_live": v["non_live"] / max(v["n"], 1), "rate_non_claim": v["non_claim"] / max(v["n"], 1),
              "rate_c_hat_lt_0.10": v["c_hat_lt_0.10"] / max(v["n"], 1)} for k, v in fail.items()]
    write_csv(out / "calibration.csv", rows, ["driver", "quality", "population", "band", "n", "median", "p90", "p95", "P_le_20mm", "P_le_30mm"])
    write_csv(out / "failure_rates.csv", frows, ["driver", "quality", "band", "n", "non_live", "non_claim", "c_hat_lt_0.10", "rate_non_live", "rate_non_claim", "rate_c_hat_lt_0.10"])
    (out / "bands.json").write_text(json.dumps({"edges": [e if np.isfinite(e) else "inf" for e in EDGES], "names": BAND_NAMES,
                                                "bars_mm": BARS_MM, "e_p_check_max_mm": checks}, indent=1))
    md = ["# F5 — localisation error e_p (mm) by view-quality band, k1_mixed pooled (3 drivers x 3 seeds)", "",
          f"e_p re-check max |point_err_mm - ||p_est_root - target_root||| per cell (mm): {checks}", "",
          "20 mm and 30 mm are CANDIDATE bars (v5-R funnel std 0.02 m; success_at_3cm)."]
    for quality in ("vf_hat", "true_vf"):
        for pop in ("P_all", "P_stable", "P_fired", "P_fired_correct", "P_fired_false"):
            md.append(f"\n## quality = {quality}, population = {pop}, pooled")
            tab = []
            for band in BAND_NAMES:
                r = next((r for r in rows if r["driver"] == "pooled" and r["quality"] == quality and r["population"] == pop and r["band"] == band), None)
                if r and r["n"]:
                    tab.append([band, r["n"], r["median"], r["p90"], r["p95"], r["P_le_20mm"], r["P_le_30mm"]])
            md.append(md_table(["band", "n", "median", "p90", "p95", "P(e<=20mm)", "P(e<=30mm)"], tab))
    md.append("\n## failure rates per band (pooled)")
    for quality in ("vf_hat", "true_vf"):
        md.append(f"\n### {quality}")
        tab = [[r["band"], r["n"], r["rate_non_live"], r["rate_non_claim"], r["rate_c_hat_lt_0.10"]]
               for r in frows if r["driver"] == "pooled" and r["quality"] == quality and r["n"]]
        md.append(md_table(["band", "n", "non-LIVE", "non-claim", "c_hat<0.10"], tab))
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
