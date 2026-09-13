"""B4 latch rows read on the CLEAR-only population: STEP41's 128/128 bar was set on an unoccluded
scene; this harness places K = 3 leaves. An env is CLEAR if the analytic vf >= 0.90 at EVERY step of
the latch window (take-over onward); everything else is OCCLUDED. Both rows, same seeds, same leaves."""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "p3_results/ap1c"
res = {}
for c in ("v5s", "osc"):
    for s in (12345, 12346, 12347):
        d = OUT / f"latch_{c}_seed{s}"
        if not (d / "latch.npz").exists():
            continue
        L = np.load(d / "latch.npz"); P = np.load(d / "per_env.npz")
        i0 = int(P["ctrl_start"]); vf = P["vf"][i0:]; ok = L["latch_step"] >= 0; st = L["latch_step"]; err = L["err_mm"]
        clear = vf.min(0) >= 0.90; occ = ~clear
        r = {"n_clear": int(clear.sum()), "clear_latched": int((ok & clear).sum()), "clear_within40": int((ok & clear & (st < 40)).sum()),
             "clear_step_med": float(np.median(st[ok & clear])), "clear_step_p90": float(np.percentile(st[ok & clear], 90)), "clear_step_max": int(st[ok & clear].max()),
             "clear_err_med": float(np.median(err[ok & clear])), "clear_err_p95": float(np.percentile(err[ok & clear], 95)), "clear_err_max": float(err[ok & clear].max()),
             "n_occ": int(occ.sum()), "occ_latched": int((ok & occ).sum()), "occ_err_med": float(np.median(err[ok & occ])) if (ok & occ).any() else float("nan"),
             "occ_err_max": float(err[ok & occ].max()) if (ok & occ).any() else float("nan"),
             "false_latch_10mm": int((err[ok] > 10).sum()), "false_latch_20mm": int((err[ok] > 20).sum()),
             "nonlatched_all_occluded": bool(occ[~ok].all()),
             "vf_mean_nonlatched_max": float(vf[:, ~ok].mean(0).max()) if (~ok).any() else float("nan")}
        res[f"{c}_{s}"] = r
        print(f"{c} {s}: CLEAR {r['n_clear']}: latched {r['clear_latched']}, within 40 {r['clear_within40']}, step med/p90/max {r['clear_step_med']:.1f}/{r['clear_step_p90']:.1f}/{r['clear_step_max']}, "
              f"err med/p95/max {r['clear_err_med']:.2f}/{r['clear_err_p95']:.2f}/{r['clear_err_max']:.2f} mm | OCCLUDED {r['n_occ']}: latched {r['occ_latched']} (err med {r['occ_err_med']:.2f} max {r['occ_err_max']:.2f}) | "
              f"false >10/>20 mm {r['false_latch_10mm']}/{r['false_latch_20mm']} | non-latched all occluded {r['nonlatched_all_occluded']}")
(OUT / "latch_clear.json").write_text(json.dumps(res, indent=2))
