#!/usr/bin/env python3
"""AP-3.7 (STEP61) — the four rows at K = 6, on the K=6 PARTIAL pool.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap37_k6.py

Success is `aggregate_ap3_f.pooled` VERBATIM (PARTIAL starts, TRUE exit). "Of reachable" divides by
1 - the K=6 (c) residual read from this step's own map, never K=3's. One student spec across all four
rows, so the only axes are {driver} x {stop}.

A/A BAND, stated before any gap is read: STEP51 2.4 measured +-2 envs on the 72-env K=3 pool (A/A over
five drivers, success reproduced to 0-2 envs). Scaling by sqrt(N/72) for the larger K=6 pool.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_f import pooled            # noqa: E402
from aggregate_ap31_stop import rollout       # noqa: E402
from aggregate_ap3_b import load              # noqa: E402

SEEDS = (12345, 12346, 12347); K6 = ROOT / "p3_results/ap37/k6"; OUT = ROOT / "p3_results/ap37"
DRIVE, EXIT_VF, HOLD = 300, 0.90, 10
ROWS = [("planner privileged", "planner_priv", "privileged"), ("planner deployable", "planner_deploy", "(p)"),
        ("D4 memory privileged", "memory_priv", "privileged"), ("D4 memory deployable", "memory_deploy", "(p)")]


def extra(cells):
    """truncating-early stops, stops-at-truly-CLEAR, and the N1/N2/N3 split of the never-stopped.

    ALIGNMENT (STEP61): the stop fires on `vf_prev`, the state at step k-1 (`ap1_osc.py:832`), so the
    frame the rule READ is `vf_aligned[k-1]`, not `[k]`. Validated by the privileged control: with [k-1]
    the `true_vf` rows show EXACTLY 0 truncating-early, as they must (that rule fires only at vf >= 0.90);
    with [k] they spuriously show 10 and 7. STEP59's K=3 counts used [k] and are restated on [k-1] here.
    """
    tr = n1 = n2 = n3 = 0; sc = []
    for c in cells:
        a, z = load(c)
        vt = z["vf_aligned"]; sv = z["start_vf"]; ex = z["exit_step"]
        part = (sv > 0.10) & (sv < 0.90)
        for i in np.nonzero(part)[0]:
            e = int(ex[i])
            if e >= 0:
                at = vt[max(e - 1, 0), i]                       # the frame the stop rule read
                sc.append(bool(at >= EXIT_VF))
                if e < DRIVE and at < EXIT_VF:
                    tr += 1
                continue
            cl = vt[:DRIVE, i] >= EXIT_VF
            if not cl.any(): n1 += 1; continue
            best = cur = 0
            for m in cl:
                cur = cur + 1 if m else 0; best = max(best, cur)
            if best >= HOLD: n2 += 1
            else: n3 += 1
    return {"trunc_early": tr, "N1": n1, "N2": n2, "N3": n3, "n_stopped": len(sc),
            "stops_at_truly_clear": float(np.mean(sc)) if sc else float("nan")}


def main() -> int:
    mp = OUT / "map_k6" / "c_map.json"
    if not mp.exists():
        print(f"MISSING {mp} — run the K=6 map first"); return 2
    resid = 1.0 - json.loads(mp.read_text())["summary"]["ii_prime"]["exist_14cm"]

    res = {}
    for name, pat, stop in ROWS:
        cells = [K6 / f"{pat}_seed{s}" for s in SEEDS]
        p = pooled(cells)
        if p is None: continue
        res[name] = {"stop": stop, "pooled": p, "rollout": rollout([c for c in cells if (c / "adapter.npz").exists()]),
                     "extra": extra([c for c in cells if (c / "ap2.npz").exists()]),
                     "of_reachable_300": p["success_300"] / max(1.0 - resid, 1e-9)}
    if not res: print("no cells"); return 2
    N = int(np.median([r["pooled"]["n_partial"] for r in res.values()]))
    band = max(1, int(round(2.0 * np.sqrt(N / 72.0))))

    L = [f"### AP-3.7 (STEP61) — the four rows at K = 6", "",
         f"128 envs x 3 seeds, 300 steps, A_max 0.30, REST, one spec (`student-gate-base-rd1d-diag`) on all "
         f"four rows. Of reachable divides by 1 − {resid:.3f}, the **K=6** (c) residual.", "",
         f"**A/A band, stated before any gap is read:** STEP51 §2.4 measured ±2 envs on the 72-env K=3 pool. "
         f"The K=6 pool is **{N}** envs, so the band scales to **±{band} envs** (±{band / N:.3f} raw).", "",
         "| row | stop | PARTIAL | succ@150 | **succ@300** | **of reach** | stops@trulyCLEAR | never | trunc-early | N1/N2/N3 | exec/cmd | blocked | inter-arm |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, _, _ in ROWS:
        if name not in res: L.append(f"| {name} | | — not run — | | | | | | | | | | |"); continue
        d = res[name]; p, r, e = d["pooled"], d["rollout"], d["extra"]
        L.append(f"| {name} | {d['stop']} | {p['n_partial']} | {p['success_150']:.3f} ({p['n_success_150']}) | "
                 f"**{p['success_300']:.3f}** ({p['n_success_300']}) | **{d['of_reachable_300']:.3f}** | "
                 f"{e['stops_at_truly_clear']:.3f} ({e['n_stopped']}) | {r['n_never']} | {e['trunc_early']} | "
                 f"{e['N1']}/{e['N2']}/{e['N3']} | {p.get('exec_over_cmd_mean', float('nan')):.3f} | "
                 f"{p.get('frac_fully_blocked', float('nan')):.3f} | {p['inter_arm_min']:.3f} |")

    def gap(a, b, lab):
        if a not in res or b not in res: return []
        na, nb = res[a]["pooled"]["n_success_300"], res[b]["pooled"]["n_success_300"]
        d = na - nb
        v = "OUTSIDE the band" if abs(d) > band else "inside the band"
        return [f"* **{lab}**: {res[a]['pooled']['success_300']:.3f} ({na}) − {res[b]['pooled']['success_300']:.3f} "
                f"({nb}) = **{d:+d} envs** ({(na - nb) / N:+.3f} raw) → **{v}** (±{band})"]
    L += ["", "### The two gaps, against the band", ""]
    L += gap("planner privileged", "D4 memory privileged", "privileged: planner − D4")
    L += gap("planner deployable", "D4 memory deployable", "deployable: planner − D4")
    L += ["", "At K = 3 these were +3 envs (+0.041, outside) and −2 envs (−0.028, on the edge)."]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "k6.md").write_text("\n".join(L) + "\n")
    (OUT / "k6.json").write_text(json.dumps({"rows": res, "residual_14cm": resid, "N": N, "band_envs": band},
                                            indent=2, default=float))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
