#!/usr/bin/env python3
"""AP-3.3 (STEP57): arm 2 + the upper gate (vf_hat <= 1 + quantum) against arm 2 alone.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap33_stop.py

False stops / split / recall: OFFLINE on arm 2's EXISTING true_vf-row cells (driving frames only, so the
counterfactual is exact regardless of when a hold would fire), with the extra filter. Deployable columns:
the NEW vf_hat-row cells run with --stop-vf-hat-max 1.036. Definitions imported, not re-derived.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_b import load                    # noqa: E402
from aggregate_ap31_stop import rollout             # noqa: E402
SEEDS = (12345, 12346, 12347); UP = 1.036; OUT = ROOT / "p3_results/ap33"
BARS = {"false": 0.05, "not": 0.10, "recall": 0.70, "clear": 0.75, "p90": 5.0}


def false_stops(cells, upper):
    tot = fs = fired = 0; by = {"trusted": [0, 0], "not": [0, 0]}; rec = []; delay = []
    for c in cells:
        a, z = load(c); vh, vt, drv = a["vf_hat"], z["vf_aligned"], z["amp"] > 0.0; T, N = vh.shape
        hot = np.isfinite(vh) & (vh >= 0.90) & drv & a["claim"]
        if upper: hot &= vh <= UP
        run = np.zeros(N, int); fd = np.full(N, -1)
        for t in range(T):
            run = np.where(hot[t], run + 1, 0); new = (fd < 0) & (run >= 10); fd[new] = t
        sv = z["start_vf"]; part = (sv > 0.10) & (sv < 0.90)
        vf_at = np.array([vt[fd[i], i] if fd[i] >= 0 else 1.0 for i in range(N)])
        bad = part & (fd >= 0) & (vf_at < 0.85); tot += int(part.sum()); fs += int(bad.sum()); fired += int((part & (fd >= 0)).sum())
        src = np.where(a["latched"][0] | a["claim"][0], "trusted", "not")
        for i in np.nonzero(part)[0]: by[src[i]][0] += 1; by[src[i]][1] += int(bad[i])
        ha = np.isfinite(vh) & (vh >= 0.90) & a["claim"]
        if upper: ha &= vh <= UP
        tex = z["true_exit_step"]
        for i in np.nonzero(part)[0]:
            if tex[i] >= 0:
                w = ha[int(tex[i]):, i]; r_ = np.convolve(w.astype(int), np.ones(10, int), "valid") >= 10 if w.size >= 10 else np.array([False])
                rec.append(bool(r_.any()))
                if r_.any(): delay.append(int(np.argmax(r_)) + 10)
    return {"n": tot, "n_false": fs, "rate": fs / max(tot, 1), "fired": fired,
            "trusted": by["trusted"][1] / max(by["trusted"][0], 1), "not": by["not"][1] / max(by["not"][0], 1), "not_n": by["not"],
            "recall": float(np.mean(rec)) if rec else float("nan"), "delay": float(np.median(delay)) if delay else float("nan")}


def main() -> int:
    ref = [ROOT / f"p3_results/ap32/stop/arm2_live_claimgate_true_vf_seed{s}" for s in SEEDS]
    arms = {"arm 2  claim gate (STEP56)": (False, [ROOT / f"p3_results/ap32/stop/arm2_live_claimgate_vf_hat_seed{s}" for s in SEEDS]),
            "arm 2 + upper gate vf_hat <= 1.036 (AP-3.3)": (True, [OUT / "stop" / f"upper_vf_hat_seed{s}" for s in SEEDS])}
    L = ["### AP-3.3 (STEP57) — arm 2 + the upper gate, against arm 2. Joint hold, REST, A = 0.30, K = 3, 3 seeds", "",
         "| arm | false stops (< 0.05) | trusted | NOT trusted (< 0.10) | fired | recall (≥ 0.70) | truly-CLEAR (≥ 0.75) | latch med / p90 (≤ 5) | > 20 mm (= 0) | never | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for name, (upper, roll) in arms.items():
        f = false_stops(ref, upper); have = [c for c in roll if (c / "adapter.npz").exists()]
        r = rollout(have) if have else None; res[name] = {"false_stops": f, "rollout": r, "n_roll": len(have)}
        if r is None:
            L.append(f"| {name} | {f['rate']:.3f} ({f['n_false']}/{f['n']}) | {f['trusted']:.3f} | {f['not']:.3f} | {f['fired']} | {f['recall']:.3f} | — no vf_hat cells yet — | | | | |"); continue
        ok = {"false": f["rate"] < BARS["false"], "not": f["not"] < BARS["not"], "recall": f["recall"] >= BARS["recall"],
              "clear": r["stops_at_truly_clear"] >= BARS["clear"], "p90": r["latch_p90"] <= BARS["p90"], "gt20": r["latch_gt20"] == 0.0}
        fails = [k for k, v in ok.items() if not v]; res[name]["fails"] = fails
        L.append(f"| {name} | **{f['rate']:.3f}** ({f['n_false']}/{f['n']}) | {f['trusted']:.3f} | **{f['not']:.3f}** ({f['not_n'][1]}/{f['not_n'][0]}) | {f['fired']} | "
                 f"**{f['recall']:.3f}** ({f['delay']:.0f}) | **{r['stops_at_truly_clear']:.3f}** ({r['n_stopped']}) | {r['latch_med']:.2f} / **{r['latch_p90']:.2f}** | "
                 f"**{r['latch_gt20']:.3f}** | {r['n_never']} | {'**ALL PASS**' if not fails else 'FAIL: ' + ', '.join(fails)} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stop.md").write_text("\n".join(L) + "\n"); (OUT / "stop.json").write_text(json.dumps(res, indent=2, default=float))
    print("\n".join(L)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
