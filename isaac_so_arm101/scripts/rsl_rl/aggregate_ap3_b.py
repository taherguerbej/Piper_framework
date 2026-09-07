#!/usr/bin/env python3
"""STEP52 (b): the STOP signal — `vf_hat` against the truth, its false-stop rate, and the two stop
rows with the horizon rule.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/aggregate_ap3_b.py --root p3_results/ap3

Reads, CPU only:
  * `<root>/bg/<driver>_A0.30_seed<S>/` — the (b)+(g) re-run (stop = true_vf, the STEP51 protocol,
    with `vf_hat_diag` logging): Table 1 and the false-stop rate;
  * `<root>/stop/<rule>_seed<S>/` — the rollout rows (one axis = `--stop-rule`): the latch after the
    stop, and the horizon rule for envs that never stopped.

`vf_hat = n_red / n_fp(r_hat)`: the D1d red-mask pixel count over the footprint the LABEL rule would
count for a target at the claimed point. It is defined on LIVE frames only (the (j′) border rule), so
LIVE is exactly `isfinite(vf_hat)`. Its quantum is one pixel of the footprint — 1/n_fp — and a bin whose
quantum exceeds the bar is REPORTED, not failed.

The latch here is reconstructed offline by the adapter's own rule: the first step after the stop where
`claim_run >= latch_n` and the window's base-frame diameter is under `latch_dr_mm`, latched point = the
mean of that window of `p_est_root`. The HORIZON RULE, for an env that never stopped: the 10-claim
window with the SMALLEST base-frame diameter seen during the drive, same mean.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (12345, 12346, 12347)
VF_BINS = ((0.1, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))
LATCH_N, LATCH_DR_MM = 10, 10.0
#: STEP49 B4 (CLEAR-view latch) and STEP51 §3 (the claim stop's would-be latch), the two comparators.
COMPARATORS = {"STEP49 B4, CLEAR view": (1.60, 2.06, 0.0), "STEP51 §3, claim stop (would-be)": (6.0, 11.4, 0.05)}


def load(cell, border_px=20.0):
    a = dict(np.load(cell / "adapter.npz"))
    z = dict(np.load(cell / "ap2.npz"))
    i0 = int(z["ctrl_start"]); Tc = a["claim"].shape[0]
    z["vf_aligned"] = z["vf"][i0:i0 + Tc]                     # adapter index j <-> the state after step i0 + j
    if "vf_hat" not in a and "n_red" in a:
        # the cells run before the key was added to the dump: the SAME quantity, recomputed from its
        # two counts and the (j') LIVE mask the adapter applies
        with np.errstate(divide="ignore", invalid="ignore"):
            v = a["n_red"] / np.maximum(a["n_fp_hat"], 1.0)
        live = (a["c_hat"] >= 0.10) & (a["border_px"] >= border_px)        # the adapter's LIVE, T_NONE + (j')
        a["vf_hat"] = np.where(live & (a["n_fp_hat"] > 0), v, np.nan)
    return a, z


def windows_diam(p, n=LATCH_N):
    """(T,3) -> (T,) max pairwise distance inside each trailing n-window (NaN before the window fills)."""
    T = p.shape[0]
    out = np.full(T, np.nan)
    for t in range(n - 1, T):
        w = p[t - n + 1:t + 1]
        out[t] = np.linalg.norm(w[:, None, :] - w[None, :, :], axis=-1).max()
    return out


def latch_from(a, z, start_step, n=LATCH_N, dr_mm=LATCH_DR_MM):
    """The adapter's latch rule, replayed per env from `start_step` (an (N,) array; -1 = never).
    Returns (latch_step, err_mm) with NaN where no latch fires."""
    claim = a["claim"]; p = a["p_est_root"]; tgt = z["target_root"]
    T, N = claim.shape
    ls = np.full(N, np.nan); err = np.full(N, np.nan)
    for i in range(N):
        s = int(start_step[i])
        if s < 0 or s >= T:
            continue
        run = 0
        for t in range(s, T):
            run = run + 1 if claim[t, i] else 0
            if run >= n:
                w = p[t - n + 1:t + 1, i]
                if np.linalg.norm(w[:, None, :] - w[None, :, :], axis=-1).max() * 1000.0 < dr_mm:
                    ls[i] = t - s
                    err[i] = np.linalg.norm(w.mean(0) - tgt[i]) * 1000.0
                    break
    return ls, err


def best_window_latch(a, z, drive_steps, n=LATCH_N):
    """THE HORIZON RULE: over the drive, the n-claim window with the smallest base-frame diameter."""
    claim = a["claim"]; p = a["p_est_root"]; tgt = z["target_root"]
    T, N = claim.shape
    T = min(T, int(drive_steps))
    err = np.full(N, np.nan); diam = np.full(N, np.nan)
    for i in range(N):
        run = 0; best = (np.inf, None)
        for t in range(T):
            run = run + 1 if claim[t, i] else 0
            if run >= n:
                w = p[t - n + 1:t + 1, i]
                d = np.linalg.norm(w[:, None, :] - w[None, :, :], axis=-1).max()
                if d < best[0]:
                    best = (d, w.mean(0))
        if best[1] is not None:
            diam[i] = best[0] * 1000.0
            err[i] = np.linalg.norm(best[1] - tgt[i]) * 1000.0
    return err, diam


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "p3_results/ap3")
    ap.add_argument("--driver", default="memory", help="the (b)+(g) re-run's driver (D4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--stop-vf-hat", type=float, default=0.90)
    ap.add_argument("--stop-hold", type=int, default=10)
    ap.add_argument("--false-stop-vf", type=float, default=0.85, help="a stop is FALSE if the true vf is under this")
    args = ap.parse_args()
    out = args.root; out.mkdir(parents=True, exist_ok=True)
    L, summary = [], {}

    # ------------------------------------------------------------------ Table 1: vf_hat vs vf
    # Table 1 and the false-stop rate are read off the REFERENCE row (stop = true_vf, the STEP51
    # protocol): the stop rule cannot bias a frame-level comparison it does not steer.
    cells = [args.root / "stop" / f"true_vf_seed{s}" for s in args.seeds]
    cells = [c for c in cells if (c / "adapter.npz").exists()]
    if cells:
        VH, VT, NFP, DRIVE, DR = [], [], [], [], []
        for c in cells:
            a, z = load(c)
            if "vf_hat" not in a:
                raise SystemExit(f"{c} has no vf_hat — re-run it with --student-spec student-gate-base-rd1d-diag")
            VH.append(a["vf_hat"]); VT.append(z["vf_aligned"]); NFP.append(a["n_fp_hat"])
            DRIVE.append(z["amp"] > 0.0); DR.append(np.abs(a["r_hat"] - a["r_true"]) * 1000.0)
        vh = np.concatenate([x.ravel() for x in VH]); vt = np.concatenate([x.ravel() for x in VT])
        nfp = np.concatenate([x.ravel() for x in NFP]); dv = np.concatenate([x.ravel() for x in DRIVE])
        dr = np.concatenate([x.ravel() for x in DR])
        # ALL LIVE frames, not only the driving ones: a stop rule that halts the drive at CLEAR removes
        # exactly the frames the top bin needs, so scoring the SENSOR on driving frames alone starves it.
        live = np.isfinite(vh)
        L += [f"### (b) Table 1 — `vf_hat` against the true `vf`, by vf bin ({args.driver}, {len(cells)} seeds)", "",
              f"All LIVE frames of the reference row ({live.sum()} of {vh.size}, {live.sum() / vh.size:.3f}); the driving "
              f"subset is reported beside each bin, because a true_vf stop ends the drive at CLEAR and would leave the "
              f"top bin empty. The quantum is one footprint pixel, 1/n_fp — a bin whose quantum exceeds the 0.05 bar is "
              f"reported, not failed.", "",
              "| true vf bin | n frames (driving) | footprint px med | quantum (1 px) | \\|vf_hat − vf\\| med | p90 | vf_hat > 1 | range err med (mm) | bar 0.05 |",
              "|---|---|---|---|---|---|---|---|---|"]
        t1 = {}
        for lo, hi in VF_BINS:
            m = live & (vt >= lo) & (vt < hi)
            if not m.any():
                continue
            d = np.abs(vh[m] - vt[m]); q = 1.0 / max(np.median(nfp[m]), 1.0)
            t1[f"[{lo},{hi})"] = {"n": int(m.sum()), "n_driving": int((m & dv).sum()),
                                  "n_fp_med": float(np.median(nfp[m])), "quantum": float(q),
                                  "abs_err_med": float(np.median(d)), "abs_err_p90": float(np.percentile(d, 90)),
                                  "frac_over_1": float((vh[m] > 1.0).mean()), "range_err_mm_med": float(np.median(dr[m])),
                                  "pass": bool(np.median(d) < 0.05), "quantum_exceeds_bar": bool(q > 0.05)}
            e = t1[f"[{lo},{hi})"]
            L.append(f"| [{lo}, {hi}) | {e['n']} ({e['n_driving']}) | {e['n_fp_med']:.0f} | {q:.3f} | {e['abs_err_med']:.3f} | "
                     f"{e['abs_err_p90']:.3f} | {e['frac_over_1']:.3f} | {e['range_err_mm_med']:.1f} | "
                     f"{'PASS' if e['pass'] else ('REPORTED (quantum > bar)' if e['quantum_exceeds_bar'] else 'FAIL')} |")
        summary["table1"] = t1
        # where vf_hat goes wrong, is it the RANGE it is evaluated at? (n_fp is computed at r_hat)
        mm = live & (vt > 0.10) & (vt < 0.90)
        if mm.any():
            hi_err = np.abs(vh[mm] - vt[mm]) > 0.10
            summary["vf_hat_vs_range_err"] = {"range_err_mm_med_when_vfhat_ok": float(np.median(dr[mm][~hi_err])),
                                              "range_err_mm_med_when_vfhat_off": float(np.median(dr[mm][hi_err])),
                                              "frac_off": float(hi_err.mean())}
            v_ = summary["vf_hat_vs_range_err"]
            L += ["", f"On PARTIAL frames, `vf_hat` is off by more than 0.10 on {v_['frac_off']:.3f} of them; the "
                      f"student's range error there is {v_['range_err_mm_med_when_vfhat_off']:.1f} mm against "
                      f"{v_['range_err_mm_med_when_vfhat_ok']:.1f} mm where `vf_hat` is good — the denominator `n_fp(r_hat)` "
                      f"inherits the range error exactly where the signal is needed."]

        # ---------------------------------------------------------- the false-stop rate and the recall
        fs, tot, rec, delay = 0, 0, [], []
        for c in cells:
            a, z = load(c)
            vh_ = a["vf_hat"]; vt_ = z["vf_aligned"]; drv = z["amp"] > 0.0
            T, N = vh_.shape
            hot = np.isfinite(vh_) & (vh_ >= args.stop_vf_hat) & drv
            run = np.zeros(N, int); fired = np.full(N, -1)
            for t in range(T):
                run = np.where(hot[t], run + 1, 0)
                new = (fired < 0) & (run >= args.stop_hold)
                fired[new] = t
            sv = z["start_vf"]; part = (sv > 0.10) & (sv < 0.90)
            tot += int(part.sum())
            fs += int((part & (fired >= 0) & (np.array([vt_[fired[i], i] if fired[i] >= 0 else 1.0
                                                        for i in range(N)]) < args.false_stop_vf)).sum())
            # recall on true CLEAR windows: whether the rule EVER fires after the env truly reaches CLEAR.
            # Not restricted to driving frames -- a stop rule is judged on the CLEAR state, and the drive
            # has already ended on the reference row by the time the env is CLEAR.
            hot_all = np.isfinite(vh_) & (vh_ >= args.stop_vf_hat)
            tex = z["true_exit_step"] if "true_exit_step" in z else z["exit_step"]
            for i in range(N):
                if part[i] and tex[i] >= 0:
                    w = hot_all[int(tex[i]):, i]
                    r_ = np.convolve(w.astype(int), np.ones(args.stop_hold, int), "valid") >= args.stop_hold if w.size >= args.stop_hold else np.array([False])
                    rec.append(bool(r_.any()))
                    if r_.any():
                        delay.append(int(np.argmax(r_)) + args.stop_hold)
        summary["false_stop"] = {"n_partial": tot, "n_false": fs, "rate": fs / max(tot, 1), "bar": 0.02,
                                 "pass": bool(fs / max(tot, 1) < 0.02),
                                 "recall_after_true_clear": float(np.mean(rec)) if rec else float("nan"),
                                 "recall_delay_steps_med": float(np.median(delay)) if delay else float("nan")}
        s_ = summary["false_stop"]
        L += ["", f"**False stops** (`vf_hat >= {args.stop_vf_hat}` held {args.stop_hold} while the true vf is under "
                  f"{args.false_stop_vf}): {s_['n_false']} of {s_['n_partial']} PARTIAL-start envs = **{s_['rate']:.3f}** "
                  f"(bar < 0.02 → {'PASS' if s_['pass'] else 'FAIL'}). Recall after a true exit "
                  f"{s_['recall_after_true_clear']:.3f}, delay med {s_['recall_delay_steps_med']:.0f} steps."]
    else:
        L += ["### (b) Table 1 — no `<root>/bg` cells found; run the (b)+(g) re-run first.", ""]

    # ------------------------------------------------------------------ the two stop rows
    rows = {}
    checks = []
    for rule in ("vf_hat", "claim", "true_vf"):
        cs = [args.root / "stop" / f"{rule}_seed{s}" for s in args.seeds]
        cs = [c for c in cs if (c / "adapter.npz").exists()]
        if not cs:
            continue
        E, ERR, LS, HERR, HD, NP_, NST = [], [], [], [], [], 0, 0
        J = []
        for c in cs:
            a, z = load(c)
            J.append(json.loads((c / "ap1_osc.json").read_text())["ap2"])
            sv = z["start_vf"]; part = (sv > 0.10) & (sv < 0.90)
            ex = z["exit_step"]
            ls, err = latch_from(a, z, ex)
            # SELF-CHECK: the offline replay must reproduce the adapter's ONLINE latch, step for step,
            # measured from the stop (the online `latched` also records pre-stop latches, which the
            # stop's own reset cleared).
            lat = a["latched"]; on = np.full(lat.shape[1], -1)
            for i in range(lat.shape[1]):
                if ex[i] >= 0:
                    w = lat[int(ex[i]):, i]
                    if w.any():
                        on[i] = int(w.argmax())
            m = (ex >= 0) & (on >= 0) & np.isfinite(ls)
            nbad = int((np.abs(ls[m] - on[m]) > 0).sum()) + int((np.isfinite(ls) != (on >= 0)).sum())
            checks.append((c.name, int(m.sum()), nbad))
            herr, hd = best_window_latch(a, z, int(z["drive_steps"]))
            never = part & (ex < 0)
            NP_ += int(part.sum()); NST += int((part & (ex >= 0)).sum())
            E.append(ex[part]); ERR.append(err[part & (ex >= 0)]); LS.append(ls[part & (ex >= 0)])
            HERR.append(herr[never]); HD.append(hd[never])
        err = np.concatenate(ERR); ls = np.concatenate(LS); herr = np.concatenate(HERR); hd = np.concatenate(HD)
        rows[rule] = {"n_partial": NP_, "n_stopped": NST, "stop_frac": NST / max(NP_, 1),
                      "true_success": float(np.mean([j["success_true_within_horizon"] for j in J])),
                      "stop_at_true_clear": float(np.mean([j["stop_at_true_clear_frac"] for j in J])),
                      "vf_at_stop_med": float(np.mean([j["vf_at_stop_med"] for j in J])),
                      "latch_frac_of_stops": float(np.isfinite(err).mean()) if err.size else float("nan"),
                      "latch_err_mm_med": float(np.nanmedian(err)) if np.isfinite(err).any() else float("nan"),
                      "latch_err_mm_p90": float(np.nanpercentile(err, 90)) if np.isfinite(err).any() else float("nan"),
                      "latch_gt20mm_frac": float(np.nanmean(err > 20.0)) if np.isfinite(err).any() else float("nan"),
                      "latch_delay_med": float(np.nanmedian(ls)) if np.isfinite(ls).any() else float("nan"),
                      "horizon_n": int(np.isfinite(herr).sum()), "horizon_n_never": int(herr.size),
                      "horizon_err_mm_med": float(np.nanmedian(herr)) if np.isfinite(herr).any() else float("nan"),
                      "horizon_err_mm_p90": float(np.nanpercentile(herr, 90)) if np.isfinite(herr).any() else float("nan"),
                      "horizon_gt20mm_frac": float(np.nanmean(herr > 20.0)) if np.isfinite(herr).any() else float("nan"),
                      "horizon_diam_mm_med": float(np.nanmedian(hd)) if np.isfinite(hd).any() else float("nan")}
    if rows:
        L += ["", "### (b) the rollout — one axis, the stop", "",
              "| stop rule | PARTIAL starts | stopped | of stops, truly CLEAR | vf at the stop med | TRUE success | latch of stops | latch err med / p90 (mm) | > 20 mm | latch delay med | never stopped | horizon latch err med / p90 (mm) | > 20 mm |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rule, r in rows.items():
            L.append(f"| {rule} | {r['n_partial']} | {r['stop_frac']:.3f} | {r['stop_at_true_clear']:.3f} | "
                     f"{r['vf_at_stop_med']:.2f} | {r['true_success']:.3f} | {r['latch_frac_of_stops']:.3f} | "
                     f"{r['latch_err_mm_med']:.2f} / {r['latch_err_mm_p90']:.2f} | {r['latch_gt20mm_frac']:.3f} | "
                     f"{r['latch_delay_med']:.0f} | {r['horizon_n_never']} | "
                     f"{r['horizon_err_mm_med']:.2f} / {r['horizon_err_mm_p90']:.2f} | {r['horizon_gt20mm_frac']:.3f} |")
        L += ["", "Comparators: " + "; ".join(f"{k} {v[0]:.2f} / {v[1]:.2f} mm, > 20 mm {v[2]:.2f}" for k, v in COMPARATORS.items()) + ".",
              "", f"Self-check — the offline latch replay against the adapter's own online latch, measured from the stop: "
                  f"{sum(n for _, n, _ in checks)} envs over {len(checks)} cells, "
                  f"{sum(b for _, _, b in checks)} disagreements "
                  f"({'PASS' if sum(b for _, _, b in checks) == 0 else 'FAIL'})."]
        summary["latch_replay_check"] = [{"cell": c, "n": n, "bad": b} for c, n, b in checks]
        # (p): the row that meets both bars
        ok = [k for k, r in rows.items() if r["latch_err_mm_p90"] <= 20.0]
        summary["rows"] = rows
        summary["p_candidate"] = ok
        L += ["", f"**(p)**: rows meeting the ≤ 20 mm p90 latch bar: {', '.join(ok) if ok else 'none'}. "
                  f"The false-stop bar is Table 1's, above."]
    else:
        L += ["", "### (b) the rollout — no `<root>/stop` cells found yet."]

    txt = "\n".join(L)
    (out / "b_stop.md").write_text(txt + "\n")
    (out / "b_stop.json").write_text(json.dumps(summary, indent=2, default=float))
    print(txt)
    print(f"\n  wrote {out}/b_stop.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
