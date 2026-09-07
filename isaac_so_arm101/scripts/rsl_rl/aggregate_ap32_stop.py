#!/usr/bin/env python3
"""AP-3.2 (STEP56): the 3-arm stop table. Definitions imported from aggregate_ap3_b / aggregate_ap31_stop.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap32_stop.py

Per arm: false stops (true_vf row, counterfactual, SPLIT by trusted-claim-at-take-over reconstructed as
latched[0] | claim[0] for every arm), recall after true exit, stops-at-truly-CLEAR / latch / never (vf_hat row),
Table 1's CLEAR bin, and corr(n_fp, n_red) on CLEAR frames with >= 2 % range excursion. The stop's gate
(live/claim) is read from each cell's JSON and applied to the counterfactual so the true_vf row measures
the SAME rule the vf_hat row deployed.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_b import load                                   # noqa: E402
from aggregate_ap31_stop import rollout, table1                    # noqa: E402

SEEDS = (12345, 12346, 12347); OUT = ROOT / "p3_results/ap32"
STOP_VF_HAT, STOP_HOLD, FALSE_STOP_VF, QUANTUM = 0.90, 10, 0.85, 0.036


def false_stops_gated(cells):
    tot = fs = fired = 0; by = {"trusted": [0, 0], "not": [0, 0]}; rec = []; delay = []
    for c in cells:
        a, z = load(c); gate = json.loads((c / "ap1_osc.json").read_text()).get("ap2", {}).get("stop_gate", "live")
        vh, vt, drv = a["vf_hat"], z["vf_aligned"], z["amp"] > 0.0; T, N = vh.shape
        g = a["claim"] if gate == "claim" else np.ones_like(a["claim"], bool)
        hot = np.isfinite(vh) & (vh >= STOP_VF_HAT) & drv & g
        run = np.zeros(N, int); fd = np.full(N, -1)
        for t in range(T):
            run = np.where(hot[t], run + 1, 0); new = (fd < 0) & (run >= STOP_HOLD); fd[new] = t
        sv = z["start_vf"]; part = (sv > 0.10) & (sv < 0.90)
        vf_at = np.array([vt[fd[i], i] if fd[i] >= 0 else 1.0 for i in range(N)])
        bad = part & (fd >= 0) & (vf_at < FALSE_STOP_VF)
        tot += int(part.sum()); fs += int(bad.sum()); fired += int((part & (fd >= 0)).sum())
        src = np.where(a["latched"][0] | a["claim"][0], "trusted", "not")
        for i in np.nonzero(part)[0]:
            by[src[i]][0] += 1; by[src[i]][1] += int(bad[i])
        hot_all = np.isfinite(vh) & (vh >= STOP_VF_HAT) & g; tex = z["true_exit_step"]
        for i in np.nonzero(part)[0]:
            if tex[i] >= 0:
                w = hot_all[int(tex[i]):, i]
                r_ = np.convolve(w.astype(int), np.ones(STOP_HOLD, int), "valid") >= STOP_HOLD if w.size >= STOP_HOLD else np.array([False])
                rec.append(bool(r_.any()))
                if r_.any(): delay.append(int(np.argmax(r_)) + STOP_HOLD)
    return {"n": tot, "n_false": fs, "rate": fs / max(tot, 1), "fired": fired,
            "trusted": {"n": by["trusted"][0], "n_false": by["trusted"][1], "rate": by["trusted"][1] / max(by["trusted"][0], 1)},
            "not": {"n": by["not"][0], "n_false": by["not"][1], "rate": by["not"][1] / max(by["not"][0], 1)},
            "recall": float(np.mean(rec)) if rec else float("nan"), "delay_med": float(np.median(delay)) if delay else float("nan"), "gate": gate}


def corr_excursion(cells):
    out = []
    for c in cells:
        a, z = load(c); vh = a["vf_hat"]; i0 = int(z["ctrl_start"]); T = vh.shape[0]
        r = np.load(c / "per_env.npz")["range_m"][i0:i0 + T].astype(float); rel = r / r[0:1]
        nfp = a["n_fp_tracked"].astype(float) if "n_fp_tracked" in a else a["n_fp_hat"].astype(float)
        nred = a["n_red"].astype(float); vt = z["vf_aligned"]
        m = np.isfinite(vh) & (vt >= 0.90) & (np.abs(rel - 1.0) > 0.02) & (z["start_vf"] >= 0.90)[None, :]
        if m.sum() > 10:
            out.append(np.corrcoef(np.log(np.maximum(nfp, 1) / np.maximum(nfp[0:1], 1))[m], np.log(np.maximum(nred, 1) / np.maximum(nred[0:1], 1))[m])[0, 1])
    return float(np.mean(out)) if out else float("nan")


def main() -> int:
    arms = {
        "arm 1  LIVE, stop on LIVE frames (incumbent)": ("arm1_live_livegate", ROOT / "p3_results/ap31/hold", "jointhold"),
        "arm 2  LIVE, stop on CLAIM frames (the gate)": ("arm2_live_claimgate", None, None),
        "arm 3  (b) per-frame law + CLAIM gate": ("arm3_perenv_claimgate", None, None),
    }
    L = ["### AP-3.2 (STEP56) — the stop fix, 3 arms × 3 seeds, joint hold + hysteresis, REST, A = 0.30, K = 3", "",
         "| arm | false stops (< 0.05) | trusted | NOT trusted (< 0.10) | fired | recall after true exit (≥ 0.90) | stops-at-truly-CLEAR (≥ 0.75) | latch med / p90 (≤ 5) | > 20 mm | never | CLEAR vf_hat med (±0.036 of 1) | % ≥ 0.90 | corr(n_fp, n_red) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for name, (tag, alt_root, alt_tag) in arms.items():
        ref = [OUT / "stop" / f"{tag}_true_vf_seed{s}" for s in SEEDS]
        roll = [(alt_root / f"{alt_tag}_seed{s}") if alt_root else OUT / "stop" / f"{tag}_vf_hat_seed{s}" for s in SEEDS]
        ref = [c for c in ref if (c / "adapter.npz").exists()]; roll = [c for c in roll if (c / "adapter.npz").exists()]
        if not ref or not roll:
            L.append(f"| {name} | — incomplete ({len(ref)} ref / {len(roll)} roll) — | | | | | | | | | | | |"); continue
        f = false_stops_gated(ref); r = rollout(roll); t1 = [x for x in table1(ref) if x["bin"] == "[0.9, 1.01)"][0]; cr = corr_excursion(ref)
        res[name] = {"false_stops": f, "rollout": r, "clear_bin": t1, "corr": cr}
        L.append(f"| {name} | **{f['rate']:.3f}** ({f['n_false']}/{f['n']}) | {f['trusted']['rate']:.3f} | **{f['not']['rate']:.3f}** ({f['not']['n_false']}/{f['not']['n']}) | {f['fired']} | "
                 f"**{f['recall']:.3f}** ({f['delay_med']:.0f}) | **{r['stops_at_truly_clear']:.3f}** ({r['n_stopped']}) | {r['latch_med']:.2f} / **{r['latch_p90']:.2f}** | {r['latch_gt20']:.3f} | {r['n_never']} | "
                 f"**{t1['vfhat_med']:.3f}** | {t1['frac_ge_0.90']:.3f} | {cr:.3f} |")
    def verdict(k, arm3=False):
        f, r, t1 = res[k]["false_stops"], res[k]["rollout"], res[k]["clear_bin"]
        bars = {"false<0.05": f["rate"] < 0.05, "not<0.10": f["not"]["rate"] < 0.10, "recall>=0.90": f["recall"] >= 0.90,
                "latch_p90<=5": r["latch_p90"] <= 5.0, "gt20==0": r["latch_gt20"] == 0.0, "truly_clear>=0.75": r["stops_at_truly_clear"] >= 0.75}
        if arm3: bars["clear_med_within_quantum"] = abs(t1["vfhat_med"] - 1.0) <= QUANTUM
        return bars
    L += ["", "Pre-registered predictions for arm 2 (STEP56 §2): false stops 0.056 (A/A ±0.028), not-trusted 0.062, recall 0.929.", ""]
    for k in res:
        if k.startswith("arm 1"): continue
        b = verdict(k, arm3=k.startswith("arm 3")); fails = [n for n, ok in b.items() if not ok]
        L.append(f"**{k}: {'ALL BARS PASS' if not fails else 'FAIL on ' + ', '.join(fails)}**")
    (OUT / "stop.md").write_text("\n".join(L) + "\n"); (OUT / "stop.json").write_text(json.dumps(res, indent=2, default=float))
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
