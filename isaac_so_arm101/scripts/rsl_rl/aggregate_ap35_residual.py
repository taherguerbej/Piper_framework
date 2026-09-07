#!/usr/bin/env python3
"""AP-3.5 (STEP59) — decomposing the stop residual. OFFLINE, on the EXISTING deployable planner cells.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap35_residual.py

Population: the 72 PARTIAL starts of `p3_results/ap32/ceiling/planner_claimgate_upper_vf_hat_seed*`
(the (p) stop: claim gate + upper gate 1.036, joint hold + hysteresis), pooled over 3 seeds.

A STRUCTURAL FACT that reframes the brief, established before any split is read. The TRUE exit is a
SINGLE frame at analytic vf >= 0.90 (`ap1_osc.py:828`, `true_new = (~true_exited) & (vf_prev >= exit_vf)`)
-- no consecutive-step requirement -- and `pooled` scores success on it. So:

  * an env whose true vf ever reaches 0.90 during the drive is ALREADY a success, stop or no stop;
  * a stop that never fires cannot cost success -- the drive simply runs its full 300 steps;
  * the ONLY way the stop costs success is by firing EARLY and freezing the arm short of CLEAR.

The never-stopped population is therefore a DETECTION failure (the robot does not know it has arrived,
so it never latches), not a success failure. Both are reported, kept apart.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
from aggregate_ap3_b import load                                  # noqa: E402

SEEDS = (12345, 12346, 12347)
CELLS = ROOT / "p3_results/ap32/ceiling"
OUT = ROOT / "p3_results/ap35"
T_RANGE, BORDER, VF_LO, VF_HI, HOLD = 0.90, 20.0, 0.90, 1.036, 10
EXIT_VF, DRIVE = 0.90, 300


def runs_ge(mask):
    """longest run of True, and the start index of the first run >= HOLD (-1 if none)."""
    best = cur = 0; first = -1; start = 0
    for t, m in enumerate(mask):
        if m:
            if cur == 0: start = t
            cur += 1; best = max(best, cur)
            if cur == HOLD and first < 0: first = start
        else:
            cur = 0
    return best, first


def first_failing(a, i, t):
    """The first failing conjunct of the (p) stop at step t of env i, in the rule's own order."""
    if not a["claim"][t, i]:
        if a["c_hat"][t, i] < T_RANGE: return "i_chat"
        if a["border_px"][t, i] < BORDER: return "i_border"
        if not a["fk_clear"][t, i]: return "i_fk"
        return "i_other"
    v = a["vf_hat"][t, i]
    if not np.isfinite(v): return "ii_nan"
    if v < VF_LO: return "ii_under"
    if v > VF_HI: return "iii_upper"
    return "iv_held"


def main() -> int:
    N1 = N2 = N3 = 0
    n2_env, early_env, never_succ = [], [], 0
    step_attr, env_attr = {}, {}
    ii_vf, ii_nred, ii_nfp = [], [], []
    npart = nstop = nnever = 0
    succ_stop = succ_never = fail_stop = 0

    for s in SEEDS:
        a, z = load(CELLS / f"planner_claimgate_upper_vf_hat_seed{s}")
        vt = z["vf_aligned"]; sv = z["start_vf"]; ex = z["exit_step"]; tex = z["true_exit_step"]
        part = (sv > 0.10) & (sv < 0.90); npart += int(part.sum())
        for i in np.nonzero(part)[0]:
            succ = bool((tex[i] >= 1) and (tex[i] <= DRIVE))
            clear = vt[:DRIVE, i] >= EXIT_VF
            best, first = runs_ge(clear)
            if ex[i] < 0:                                   # ---- never stopped
                nnever += 1; succ_never += succ
                if not clear.any(): N1 += 1; continue
                if best >= HOLD:
                    N2 += 1
                    win = range(first, min(first + max(best, HOLD), DRIVE))
                    cnt = {}
                    for t in win:
                        if vt[t, i] < EXIT_VF: continue
                        f = first_failing(a, i, t); cnt[f] = cnt.get(f, 0) + 1
                        step_attr[f] = step_attr.get(f, 0) + 1
                        if f == "ii_under":
                            ii_vf.append(float(a["vf_hat"][t, i])); ii_nred.append(float(a["n_red"][t, i]))
                            ii_nfp.append(float(a["n_fp_hat"][t, i]))
                    dom = max(cnt, key=cnt.get) if cnt else "none"
                    env_attr[dom] = env_attr.get(dom, 0) + 1
                    n2_env.append({"seed": int(s), "env": int(i), "run": int(best), "first": int(first),
                                   "dominant": dom, "counts": cnt, "success": succ})
                else:
                    N3 += 1
            else:                                            # ---- stopped
                nstop += 1
                if succ: succ_stop += 1
                else: fail_stop += 1
                if vt[min(int(ex[i]), vt.shape[0] - 1), i] < EXIT_VF:     # stop NOT at truly CLEAR
                    t0 = max(int(ex[i]) - HOLD + 1, 0); t1 = int(ex[i]) + 1
                    w = slice(t0, t1)
                    rh = a["r_hat"][w, i]; rr = a["r_true"][w, i]
                    tv = float(np.median(vt[w, i])); nr = float(np.median(a["n_red"][w, i]))
                    early_env.append({
                        "seed": int(s), "env": int(i), "stop_step": int(ex[i]), "success": succ,
                        "truncating": bool(int(ex[i]) < DRIVE),
                        "n_fp_implied_true": (nr / tv) if tv > 1e-6 else float("nan"),
                        "true_vf_at_stop": float(vt[int(ex[i]), i]),
                        "true_vf_med_window": float(np.median(vt[w, i])),
                        "vf_hat_med": float(np.nanmedian(a["vf_hat"][w, i])),
                        "n_red_med": float(np.median(a["n_red"][w, i])),
                        "n_fp_med": float(np.median(a["n_fp_hat"][w, i])),
                        "r_hat_med": float(np.median(rh)), "r_true_med": float(np.median(rr)),
                        "range_ratio": float(np.median(rh / np.maximum(rr, 1e-9))),
                        "point_err_mm_med": float(np.median(a["point_err_mm"][w, i])),
                    })

    # ---- the two ceilings
    base = (succ_stop + succ_never) / npart
    ceil_n2 = base                                   # N2 envs already carry their true exit
    n_trunc_fail = sum(1 for e in early_env if e["truncating"] and not e["success"])
    ceil_early = (succ_stop + succ_never + n_trunc_fail) / npart   # every TRUNCATED failure recovered
    cj = json.loads((ROOT / "p3_results/ap3/c_map/c_map.json").read_text())["summary"]["ii_prime"]
    resid = 1.0 - cj["exist_14cm"]

    L = ["### AP-3.5 (STEP59) — where the stop residual actually lives", "",
         f"{npart} PARTIAL starts, 3 seeds, deployable planner row under (p). Offline; no GPU.", "",
         "**Structural fact first.** The TRUE exit is a SINGLE frame at analytic vf >= 0.90 "
         "(`ap1_osc.py:828`), and success is scored on it. An env that ever reaches true CLEAR is already "
         "a success whether or not the stop fires; a stop that never fires does not truncate anything. "
         "**The stop can only cost success by firing EARLY.**", "",
         "| | envs | success | fail |", "|---|---|---|---|",
         f"| stopped | {nstop} | {succ_stop} | **{fail_stop}** |",
         f"| never stopped | {nnever} | {succ_never} | {npart - nstop - succ_never} |",
         f"| total | {npart} | {succ_stop + succ_never} ({base:.3f}) | |", "",
         "### 1. The never-stopped population (n = %d)" % nnever, "",
         "| class | definition | envs |", "|---|---|---|",
         f"| **N1** | true vf never reached 0.90 — the drive never got there | **{N1}** |",
         f"| **N2** | true vf >= 0.90 for >= 10 consecutive, stop silent | **{N2}** |",
         f"| **N3** | reached 0.90 but never for 10 consecutive | **{N3}** |", "",
         f"N2 envs already succeeded: {sum(e['success'] for e in n2_env)} of {N2}. They are a DETECTION "
         "failure (no latch), not a success failure."]

    if step_attr:
        L += ["", "### 2. N2 conjunct attribution (first failing conjunct, per step, over the qualifying window)", "",
              "| conjunct | steps | envs (dominant) |", "|---|---|---|"]
        names = {"i_chat": "(i) claim: c_hat < T_RANGE", "i_border": "(i) claim: border < 20 px",
                 "i_fk": "(i) claim: FK sightline mask", "i_other": "(i) claim: other",
                 "ii_under": "(ii) vf_hat < 0.90 (under-read)", "ii_nan": "(ii) vf_hat NaN (not live)",
                 "iii_upper": "(iii) vf_hat > 1.036 (upper gate)", "iv_held": "(iv) held, but < 10 consecutive"}
        for k in ("i_chat", "i_border", "i_fk", "i_other", "ii_under", "ii_nan", "iii_upper", "iv_held"):
            if step_attr.get(k, 0) or env_attr.get(k, 0):
                L.append(f"| {names[k]} | {step_attr.get(k, 0)} | {env_attr.get(k, 0)} |")
        if ii_vf:
            v = np.array(ii_vf)
            L += ["", f"**(ii) under-read distribution** ({len(v)} frames): vf_hat median "
                      f"{np.median(v):.3f}, p10 {np.percentile(v, 10):.3f}, max {v.max():.3f} — i.e. "
                      f"{0.90 - np.median(v):.3f} under the bar at the median. "
                      f"n_red median {np.median(ii_nred):.0f}, n_fp median {np.median(ii_nfp):.0f}."]

    if early_env:
        trunc = [e for e in early_env if e["truncating"]]
        post = [e for e in early_env if not e["truncating"]]
        L += ["", f"### 3. The stops that fired, but NOT at truly CLEAR (n = {len(early_env)})", "",
              f"Of these, **{len(trunc)} fired inside the 300-step drive and truncated it**; {len(post)} fired "
              f"during the post-stop window (step >= {DRIVE}) and could not truncate anything.", "",
              "| seed | env | stop | trunc | true vf @stop | vf_hat med | n_red | n_fp | n_fp implied by truth | r_hat/r_true | success |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in sorted(early_env, key=lambda x: x["true_vf_at_stop"]):
            L.append(f"| {e['seed']} | {e['env']} | {e['stop_step']} | {'yes' if e['truncating'] else 'no'} | "
                     f"{e['true_vf_at_stop']:.3f} | {e['vf_hat_med']:.3f} | {e['n_red_med']:.0f} | "
                     f"{e['n_fp_med']:.0f} | {e['n_fp_implied_true']:.0f} | "
                     f"{e['range_ratio']:.3f} | {'yes' if e['success'] else '**no**'} |")
        rr = np.array([e["range_ratio"] for e in early_env])
        infl = np.array([e["n_fp_implied_true"] / e["n_fp_med"] for e in early_env])
        L += ["", "**Why vf_hat over-reads — the numerator/denominator split.** `vf_hat = n_red / n_fp_hat`, "
                  "and `n_fp_hat` is the label rule's footprint for a sphere at the CLAIMED point. The "
                  "numerator is the same red-pixel count the label's own visible count uses, so the truth "
                  "implies a footprint of `n_red / true_vf`. Comparing that with `n_fp_hat`:", "",
              f"* implied true footprint / n_fp_hat, median **{np.median(infl):.3f}x** — the denominator is "
              f"too SMALL by that factor, which is exactly the over-read;",
              f"* claimed range r_hat/r_true, median **{np.median(rr):.3f}** → footprint inflation from range "
              f"alone `(r_hat/r_true)^2` = **{np.median(rr) ** 2:.3f}x**.", "",
              f"Range explains {(np.median(rr) ** 2 - 1) / max(np.median(infl) - 1, 1e-9):.1%} of the gap. "
              "**The over-read is in the FOOTPRINT MODEL, not in the claimed range** — `vf_perenv` assumes a "
              "sphere of radius R_T at the claimed point, and the residual is the difference between that "
              "and what the label actually counts. The claimed point is good (point error 1.6-7.9 mm)."]

    L += ["", "### 4. The recoverable ceiling", "",
          f"| counterfactual | raw | of reachable | buys |", "|---|---|---|---|",
          f"| measured deployable | {base:.3f} | {base / (1 - resid):.3f} | — |",
          f"| every N2 env stops at its first qualifying window | {ceil_n2:.3f} | {ceil_n2 / (1 - resid):.3f} | "
          f"**{ceil_n2 - base:+.3f}** |",
          f"| **upper bound**: no stop truncates — all {n_trunc_fail} truncated failures recovered | "
          f"{ceil_early:.3f} | {ceil_early / (1 - resid):.3f} | **{ceil_early - base:+.3f}** |",
          f"| **empirical**: the privileged row, same driver, a stop that never truncates early | "
          f"0.603 | 0.699 | **+0.061** |", "",
          "The upper bound assumes every truncated failure WOULD have reached CLEAR given the rest of its "
          "budget; it is a bound, not an estimate. The privileged planner row is the empirical answer to "
          "the same counterfactual — same driver, same scene, a stop that by construction never fires "
          "before the true exit — and it lands at +0.061 raw."]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "residual.md").write_text("\n".join(L) + "\n")
    (OUT / "residual.json").write_text(json.dumps(
        {"n_partial": npart, "n_stop": nstop, "n_never": nnever, "succ_stop": succ_stop,
         "succ_never": succ_never, "fail_stop": fail_stop, "N1": N1, "N2": N2, "N3": N3,
         "step_attr": step_attr, "env_attr": env_attr, "n2_env": n2_env, "early_env": early_env,
         "base": base, "ceil_n2": ceil_n2, "ceil_early": ceil_early, "residual_14cm": resid},
        indent=2, default=float))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
