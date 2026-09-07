#!/usr/bin/env python3
"""AP-3.1 item 2: the range-tracked vf_hat denominator against the live one.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap31_stop.py

Definitions are IMPORTED from `aggregate_ap3_b` (load, latch_from, best_window_latch), not re-derived,
so every column means what STEP53 §4 meant by it.

TWO ROWS PER ARM, because they measure different things:
  * `true_vf` row  -- the FALSE-STOP rate, counterfactually: the drive is not perturbed by the rule under
    test, which is what makes it comparable to STEP53's 0.181 (aggregate_ap3_b.py:122 does the same).
  * `vf_hat` row   -- the deployable rollout: stops-at-truly-CLEAR, the latch after the stop, success.

NOT BIT-IDENTICAL, BY NATURE. ap2 cells carry a rendered student in the loop and are not reproducible
run-to-run: two runs of identical code and seed differ (q_left max |d| 2.05 rad). The A/A floor measured
on three same-config runs is EXACT on the stop columns (stop rate, false exits, stops-at-truly-CLEAR)
and loose on timing (t_exit p90 50-70, path med 21.9-24.8 mm). Timing columns are quoted, not compared.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_b import load, latch_from, best_window_latch, VF_BINS  # noqa: E402

SEEDS = (12345, 12346, 12347)
STOP_VF_HAT, STOP_HOLD, FALSE_STOP_VF = 0.90, 10, 0.85


def false_stops(cells, split_by_entry=False):
    """aggregate_ap3_b's rule: vf_hat >= 0.90 held 10 while DRIVING, true vf at the fire step < 0.85,
    over PARTIAL-start envs. Optionally split by the frozen entry's provenance (0/1 trusted, 2 PRIOR)."""
    tot = fs = 0; by = {"trusted": [0, 0], "prior": [0, 0]}
    for c in cells:
        a, z = load(c)
        vh, vt, drv = a["vf_hat"], z["vf_aligned"], z["amp"] > 0.0
        T, N = vh.shape
        hot = np.isfinite(vh) & (vh >= STOP_VF_HAT) & drv
        run = np.zeros(N, int); fired = np.full(N, -1)
        for t in range(T):
            run = np.where(hot[t], run + 1, 0)
            new = (fired < 0) & (run >= STOP_HOLD); fired[new] = t
        sv = z["start_vf"]; part = (sv > 0.10) & (sv < 0.90)
        vf_at = np.array([vt[fired[i], i] if fired[i] >= 0 else 1.0 for i in range(N)])
        bad = part & (fired >= 0) & (vf_at < FALSE_STOP_VF)
        tot += int(part.sum()); fs += int(bad.sum())
        if split_by_entry:
            if "entry_src" in a:
                es = a["entry_src"]; src = np.array([es[max(fired[i], 0), i] for i in range(N)])
            else:
                # RECONSTRUCTED, exactly: the adapter arms at index 0 (the step after take-over) from the
                # same `self.latched` / `claim` tensors that are pushed as latched[0] / claim[0] on that
                # step (v5s_student_adapter.py, the arm block runs after the latch bookkeeping and the
                # pushes). On the true_vf row a would-be firing is restricted to DRIVING frames, which end
                # at the true exit -- so the take-over entry is the one in force at every counted firing.
                src = np.where(a["latched"][0], 0, np.where(a["claim"][0], 1, 2))
            for i in range(N):
                if not part[i]:
                    continue
                k = "prior" if src[i] == 2 else "trusted"
                by[k][0] += 1; by[k][1] += int(bad[i])
    out = {"n_partial": tot, "n_false": fs, "rate": fs / max(tot, 1)}
    if split_by_entry:
        out["by_entry"] = {k: {"n": v[0], "n_false": v[1], "rate": v[1] / max(v[0], 1)} for k, v in by.items()}
    return out


def table1(cells):
    """vf_hat against the truth, per TRUE-vf bin: the STEP53 §4 Table-1 layout."""
    rows = []
    for lo, hi in VF_BINS:
        d = []
        for c in cells:
            a, z = load(c)
            vh, vt = a["vf_hat"], z["vf_aligned"]
            m = np.isfinite(vh) & (vt >= lo) & (vt < hi)
            if m.any():
                d.append(np.stack([vt[m], vh[m]]))
        if not d:
            rows.append({"bin": f"[{lo}, {hi})", "n": 0}); continue
        D = np.concatenate(d, axis=1)
        rows.append({"bin": f"[{lo}, {hi})", "n": int(D.shape[1]), "true_med": float(np.median(D[0])),
                     "vfhat_med": float(np.median(D[1])), "mae": float(np.mean(np.abs(D[1] - D[0]))),
                     "frac_ge_0.90": float((D[1] >= 0.90).mean())})
    return rows


def rollout(cells):
    """The deployable columns off the vf_hat row."""
    sc, la, nev, hz = [], [], 0, []
    n_part = 0
    for c in cells:
        a, z = load(c)
        ex = z["exit_step"]; sv = z["start_vf"]; part = (sv > 0.10) & (sv < 0.90)
        vt = z["vf_aligned"]; n_part += int(part.sum())
        for i in np.nonzero(part)[0]:
            if ex[i] >= 0:
                sc.append(bool(vt[min(int(ex[i]), vt.shape[0] - 1), i] >= 0.90))
            else:
                nev += 1
        ls, err = latch_from(a, z, np.where(part, ex, -1))
        la += [e for e in err[part] if np.isfinite(e)]
        he, _ = best_window_latch(a, z, int(z["drive_steps"]))
        hz += [e for i, e in enumerate(he) if part[i] and ex[i] < 0 and np.isfinite(e)]
    la = np.array(la); hz = np.array(hz)
    return {"n_partial": n_part, "stops_at_truly_clear": float(np.mean(sc)) if sc else float("nan"),
            "n_stopped": len(sc), "n_never": nev,
            "latch_med": float(np.median(la)) if la.size else float("nan"),
            "latch_p90": float(np.percentile(la, 90)) if la.size else float("nan"),
            "latch_gt20": float((la > 20).mean()) if la.size else float("nan"), "n_latch": int(la.size),
            "horizon_med": float(np.median(hz)) if hz.size else float("nan"),
            "horizon_p90": float(np.percentile(hz, 90)) if hz.size else float("nan"), "n_horizon": int(hz.size)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out", type=Path, default=ROOT / "p3_results/ap31")
    args = ap.parse_args()
    S = args.seeds
    arms = {
        "live (STEP53 (b))": {"ref": [ROOT / f"p3_results/ap3/stop/true_vf_seed{s}" for s in S],
                              "roll": [ROOT / f"p3_results/ap3/stop/vf_hat_seed{s}" for s in S], "split": False},
        "TRACKED (item 2)": {"ref": [ROOT / f"p3_results/ap31/stop/tracked_ref_seed{s}" for s in S],
                             "roll": [ROOT / f"p3_results/ap31/stop/tracked_seed{s}" for s in S], "split": True},
    }
    out = {}
    L = ["### AP-3.1 item 2 — range-tracked vf_hat denominator vs the live one", "",
         "One axis = the denominator. D4 (memory), A = 0.30 (item 1: A_max unchanged), K = 3, 128 envs, "
         f"3 seeds {S}, 300-step drive, REST anchor. Bias b = 0.9899, fitted out-of-sample on the STEP53 (b) "
         "CLEAR population (337,316 frames).", "",
         "**Not bit-identical, by nature**: ap2 cells render a student in the loop and are not reproducible "
         "run-to-run (two runs of identical code differ). The measured A/A floor is EXACT on the stop columns "
         "and loose on timing; timing is quoted, never compared.", ""]
    for name, cfg in arms.items():
        have_ref = [c for c in cfg["ref"] if (c / "adapter.npz").exists()]
        have_roll = [c for c in cfg["roll"] if (c / "adapter.npz").exists()]
        out[name] = {"n_ref_cells": len(have_ref), "n_roll_cells": len(have_roll)}
        if have_ref:
            out[name]["false_stops"] = false_stops(have_ref, cfg["split"])
            out[name]["table1"] = table1(have_ref)
        if have_roll:
            out[name]["rollout"] = rollout(have_roll)
    L += ["| arm | false stops (bar < 0.05) | stops-at-truly-CLEAR (bar >= 0.75) | latch med / p90 mm (p90 bar <= 5) | latch > 20 mm (bar 0) | never stopped |",
          "|---|---|---|---|---|---|"]
    for name, o in out.items():
        f = o.get("false_stops"); r = o.get("rollout")
        if not f or not r:
            L.append(f"| {name} | — incomplete ({o['n_ref_cells']} ref, {o['n_roll_cells']} roll cells) — | | | | |"); continue
        L.append(f"| {name} | **{f['rate']:.3f}** ({f['n_false']}/{f['n_partial']}) | "
                 f"**{r['stops_at_truly_clear']:.3f}** ({r['n_stopped']} stops) | "
                 f"{r['latch_med']:.2f} / **{r['latch_p90']:.2f}** (n {r['n_latch']}) | "
                 f"**{r['latch_gt20']:.3f}** | {r['n_never']} (horizon med {r['horizon_med']:.2f} / p90 {r['horizon_p90']:.2f} mm, n {r['n_horizon']}) |")
    t = out.get("TRACKED (item 2)", {}).get("false_stops", {}).get("by_entry")
    if t:
        L += ["", "**False stops split by the frozen entry's provenance** (the PRIOR fallback is the STEP38 "
                  "15 mm–1.5 m regime and must not hide in the aggregate):", "",
              "| entry | n PARTIAL | false stops | rate |", "|---|---|---|---|"]
        for k, v in t.items():
            L.append(f"| {k} | {v['n']} | {v['n_false']} | {v['rate']:.3f} |")
    for name, o in out.items():
        if "table1" in o:
            L += ["", f"**Table 1 — vf_hat against the truth, {name}** (true-vf bins, LIVE frames):", "",
                  "| true vf bin | n | true med | vf_hat med | MAE | frac vf_hat >= 0.90 |", "|---|---|---|---|---|---|"]
            for r in o["table1"]:
                if r["n"] == 0:
                    L.append(f"| {r['bin']} | 0 | — | — | — | — |"); continue
                L.append(f"| {r['bin']} | {r['n']} | {r['true_med']:.3f} | {r['vfhat_med']:.3f} | {r['mae']:.4f} | {r['frac_ge_0.90']:.3f} |")
    L += ["", "Comparator, STEP53 §4: false stops **0.181** (bar 0.02 then, 0.05 now), stops-at-truly-CLEAR "
              "**0.63**, latch 2.22 / 4.79 mm, 0 of 1039 latches > 20 mm."]
    txt = "\n".join(L)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stop.md").write_text(txt + "\n")
    (args.out / "stop.json").write_text(json.dumps(out, indent=2, default=float))
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
