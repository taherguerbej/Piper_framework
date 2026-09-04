"""STEP39 / A — the release gate on LIVE MOVING frames: attribution, FK self-occlusion MASK, T_range
re-sweep, offline latch/abort simulation. Pure numpy on the A_student_seed* dumps (per-step: c_hat,
claim, estimated point, camera pose, true camera-frame target, both arms' q).

MASK (V3.1 (j)): a claim is withheld when any link SEGMENT of either arm (links 3-6 + gripper,
consecutive non-degenerate origins from the FK of the joint readings) passes within r = 0.04 m of the
ray optical-origin -> ESTIMATED point. "true-CLEAR" (the recall denominator) = target in the frustum
AND the ray to the TRUE target is clear of every segment by the same test -- the FK analogue of LD-1.

    env -u PYTHONPATH .venv/bin/python scripts/analysis/release_gate_mask.py --runs p3_results/v5s_noise/A_student_seed{12345,12346,12347} --out p3_results/v5s_noise/gate_step39
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_argv = sys.argv; sys.argv = [_argv[0]]
import find_reachability as fr  # noqa: E402
import rest_pose_a as ra  # noqa: E402
sys.argv = _argv

R_MASK = 0.04
ERR_BAR_MM = 10.0
BINS = [(0.0, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 0.70), (0.70, 1.00)]
T_SWEEP = [0.7, 0.8, 0.9, 0.95, 0.99]
T_RANGE = 0.90
LATCH_N, LATCH_EPS_MM, LATCH_DR_MM = 10, 20.0, 10.0


def qapply(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2 * np.cross(xyz, v); return v + w * t + np.cross(xyz, t)


def segments_both_arms(qL, qR):
    """(M,6),(M,6) -> segments (M,K,2,3) in the ROOT frame: links 3-6 + gripper tip of BOTH arms,
    zero-length segments (shared origins) dropped."""
    segs, names = [], []
    for q, arm in ((qL, "left"), (qR, "right")):
        org, tip, _ = ra.chain_points(q, arm)
        pts = [org[:, 3], org[:, 4], org[:, 5], org[:, 6], tip]
        lab = ["l3", "l4", "l5", "l6", "tip"]
        for i in range(len(pts) - 1):
            if np.linalg.norm(pts[i + 1][0] - pts[i][0]) > 1e-6:
                segs.append(np.stack([pts[i], pts[i + 1]], 1)); names.append(f"{arm}:{lab[i]}-{lab[i+1]}")
    return np.stack(segs, 1), names


def ray_min_dist(o, p, segs):
    """min distance from ray-segment [o,p] (M,3 each) to each of K link segments (M,K,2,3) -> (M,K)."""
    return ra.seg_seg_dist(o[:, None, :], p[:, None, :], segs[:, :, 0], segs[:, :, 1])


def load(run, cond):
    z = np.load(Path(run) / f"per_env_{cond}.npz")
    settle = int(z["settle_steps"])
    T, N = z["theta_deg"].shape
    root = z["root_pos_w"]                                            # (N,3)
    d = {"settle": settle, "T": T, "N": N,
         "c": z["adapter_c_hat"], "claim": z["adapter_claim"] > 0.5, "err": z["adapter_point_err_mm"],
         "p_est": z["adapter_point_cam"], "p_true": z["adapter_p_cam_true"], "infr": z["adapter_in_frustum"] > 0.5,
         "opt_pos": z["adapter_opt_pos_w"] - root[None], "opt_quat": z["adapter_opt_quat_w"],   # root frame
         "qL": z["q_left"], "qR": z["q_right"], "r_true": z["adapter_r_true"], "r_hat": z["adapter_r_hat"],
         "target_b": z["cmd_b"][0]}
    # the adapter's arrays are (T+1, N, ...) -- the reset call is index 0; align to the dump's T steps
    for k in ("c", "claim", "err", "p_est", "p_true", "infr", "opt_pos", "opt_quat", "r_true", "r_hat"):
        if d[k].shape[0] == T + 1:
            d[k] = d[k][1:]
    return d


def mask_arrays(d):
    """Per (t,n): min link distance to the ray -> ESTIMATED point and -> TRUE point, both arms, by arm."""
    T, N = d["T"], d["N"]
    qL = d["qL"].reshape(-1, 6).astype(float); qR = d["qR"].reshape(-1, 6).astype(float)
    segs, names = segments_both_arms(qL, qR)
    o = d["opt_pos"].reshape(-1, 3).astype(float); q = d["opt_quat"].reshape(-1, 4).astype(float)
    p_est_w = o + qapply(q, d["p_est"].reshape(-1, 3).astype(float))
    p_true_w = o + qapply(q, d["p_true"].reshape(-1, 3).astype(float))
    out = {}
    for label, pw in (("est", p_est_w), ("true", p_true_w)):
        D = ray_min_dist(o, pw, segs)                                   # (M,K)
        isR = np.array([n.startswith("right") for n in names])
        out[f"dmin_{label}_right"] = D[:, isR].min(1).reshape(T, N)
        out[f"dmin_{label}_left"] = D[:, ~isR].min(1).reshape(T, N)
        out[f"dmin_{label}"] = D.min(1).reshape(T, N)
    return out, names


def pr_by_bin(claimed, err, r_true, infr, clear_true, S):
    rows = []
    for lo, hi in BINS:
        m = infr[S:] & (r_true[S:] >= lo) & (r_true[S:] < hi)
        cl = claimed[S:] & m
        tc = m & clear_true[S:]
        rows.append({"bin": [lo, hi], "n": int(m.sum()), "n_true_clear": int(tc.sum()), "claims": int(cl.sum()),
                     "precision": float((err[S:][cl] <= ERR_BAR_MM).mean()) if cl.any() else None,
                     "false": int((err[S:][cl] > ERR_BAR_MM).sum()),
                     "recall_true_clear": float((claimed[S:] & tc).sum() / tc.sum()) if tc.any() else None})
    return rows


def latch_sim(d, mk, use_mask, n_win=LATCH_N, eps_mm=LATCH_EPS_MM, dr_mm=LATCH_DR_MM, N_sust=LATCH_N):
    """Offline latch/abort on one rollout. Returns per-env records."""
    T, N, S = d["T"], d["N"], d["settle"]
    claim = d["claim"] & (mk["dmin_est"] >= R_MASK if use_mask else True)
    o, q = d["opt_pos"], d["opt_quat"]
    p_est_b = o + qapply(q, d["p_est"].astype(float))                  # (T,N,3) root frame
    tgt = d["target_b"]                                                  # (N,3)
    recs = []
    for n in range(N):
        latch_t = None; latched = None
        for t in range(S + n_win - 1, T):
            w = slice(t - n_win + 1, t + 1)
            if claim[w, n].all() and (d["r_hat"][w, n].max() - d["r_hat"][w, n].min()) * 1000 < dr_mm:
                latch_t = t; latched = p_est_b[w, n].mean(0); break
        rec = {"env": n, "latch_t": latch_t}
        if latch_t is None:
            rec.update(false_latch=None, abort_old=None, abort_masked=None); recs.append(rec); continue
        rec["latch_err_mm"] = float(np.linalg.norm(latched - tgt[n]) * 1000)
        rec["false_latch"] = bool(rec["latch_err_mm"] > ERR_BAR_MM)
        dis = np.linalg.norm(p_est_b[:, n] - latched[None], axis=1) * 1000 > eps_mm      # (T,)
        # OLD rule: first post-latch frame that is confident (unmasked) AND disagrees
        old = np.where((d["claim"][latch_t + 1:, n]) & dis[latch_t + 1:])[0]
        rec["abort_old"] = int(latch_t + 1 + old[0]) if len(old) else None
        # MASKED rule: confident AND mask-clear AND sustained N consecutive frames disagreeing
        ok = (d["claim"][:, n] & (mk["dmin_est"][:, n] >= R_MASK) & dis)
        run = 0; ab = None
        for t in range(latch_t + 1, T):
            run = run + 1 if ok[t] else 0
            if run >= N_sust:
                ab = t; break
        rec["abort_masked"] = ab
        recs.append(rec)
    return recs


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--runs", nargs="+", required=True)
    P.add_argument("--out", required=True)
    a = P.parse_args(_argv[1:])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R, L = {}, []
    say = lambda s: (print(s, flush=True), L.append(s))
    pooled = {c: {"claim": [], "err": [], "r": [], "infr": [], "c": [], "dmin_est": [], "dmin_true": [], "dmin_est_right": [], "dmin_est_left": []} for c in ("moving", "static")}
    latch = {c: {"masked": [], "unmasked": []} for c in ("moving", "static")}
    for run in a.runs:
        for cond in ("moving", "static"):
            d = load(run, cond); mk, names = mask_arrays(d); S = d["settle"]
            for k in ("claim", "err", "infr", "c"):
                pooled[cond][k].append(d[k][S:].ravel())
            pooled[cond]["r"].append(d["r_true"][S:].ravel())
            for k in ("dmin_est", "dmin_true", "dmin_est_right", "dmin_est_left"):
                pooled[cond][k].append(mk[k][S:].ravel())
            for um, tag in ((True, "masked"), (False, "unmasked")):
                latch[cond][tag].append((Path(run).name, latch_sim(d, mk, um)))
            say(f"  loaded {Path(run).name}/{cond}: T={d['T']} N={d['N']} segments {len(names)}")
    R["segments"] = names
    for cond in ("moving", "static"):
        Pd = {k: np.concatenate(v) for k, v in pooled[cond].items()}
        claim, err, r, infr, c = Pd["claim"], Pd["err"], Pd["r"], Pd["infr"], Pd["c"]
        clear_est = Pd["dmin_est"] >= R_MASK; clear_true = Pd["dmin_true"] >= R_MASK
        S = 0
        # ---- 1. attribution (moving is the question; static reported too)
        bad = claim & infr & (err > ERR_BAR_MM)
        att = {"n_bad_claims": int(bad.sum()),
               "explained_any_arm": float((~clear_est[bad]).mean()) if bad.any() else None,
               "explained_right_only": float((Pd["dmin_est_right"][bad] < R_MASK).mean()) if bad.any() else None,
               "explained_left_only": float((Pd["dmin_est_left"][bad] < R_MASK).mean()) if bad.any() else None,
               "residual_by_bin": []}
        for lo, hi in BINS:
            m = bad & (r >= lo) & (r < hi)
            att["residual_by_bin"].append({"bin": [lo, hi], "bad_claims": int(m.sum()), "unexplained": int((m & clear_est).sum()),
                                           "unexplained_err_mm_q50_q95": [float(np.percentile(err[m & clear_est], 50)), float(np.percentile(err[m & clear_est], 95))] if (m & clear_est).any() else None})
        R[f"{cond}_attribution"] = att
        say(f"\n[1] {cond.upper()} attribution: claimed & >10 mm in-frustum frames = {att['n_bad_claims']}; explained by a link within {R_MASK} m of the sightline: "
            f"any arm {att['explained_any_arm']}, right {att['explained_right_only']}, left {att['explained_left_only']}")
        for b in att["residual_by_bin"]:
            say(f"      bin {b['bin'][0]:.2f}-{b['bin'][1]:.2f}: bad {b['bad_claims']:6d}  unexplained {b['unexplained']:5d}" + (f"  err q50/q95 {b['unexplained_err_mm_q50_q95'][0]:.0f}/{b['unexplained_err_mm_q50_q95'][1]:.0f} mm" if b['unexplained_err_mm_q50_q95'] else ""))
        # ---- 2. mask on vs off at T_range
        R[f"{cond}_pr"] = {"unmasked": pr_by_bin(claim, err, r, infr, clear_true, S), "masked": pr_by_bin(claim & clear_est, err, r, infr, clear_true, S)}
        say(f"\n[2] {cond.upper()} precision @10 mm / recall of true-CLEAR, T_range {T_RANGE}, per bin (n in-frustum steps; true-CLEAR n)")
        say("| bin | n | n true-CLEAR | UNMASKED precision (false) | recall | MASKED precision (false) | recall |")
        say("|---|---|---|---|---|---|---|")
        worst = 1.0
        for u, m in zip(R[f"{cond}_pr"]["unmasked"], R[f"{cond}_pr"]["masked"]):
            if u["n"] == 0:
                continue
            say(f"| {u['bin'][0]:.2f}-{u['bin'][1]:.2f} | {u['n']} | {u['n_true_clear']} | {u['precision']:.4f} ({u['false']}) | {u['recall_true_clear'] if u['recall_true_clear'] is None else round(u['recall_true_clear'],4)} | "
                f"**{m['precision'] if m['precision'] is None else round(m['precision'],4)}** ({m['false']}) | {m['recall_true_clear'] if m['recall_true_clear'] is None else round(m['recall_true_clear'],4)} |")
            if m["precision"] is not None:
                worst = min(worst, m["precision"])
        R[f"{cond}_masked_precision_min"] = worst
        say(f"  {cond}: worst masked precision below 1.0 m = {worst:.4f}  -> {'PASS' if worst >= 0.98 else 'FAIL'} (bar 0.98)")
        # ---- 3. T_range sweep
        R[f"{cond}_sweep"] = {}
        say(f"\n[3] {cond.upper()} T_range sweep, precision / recall per bin (masked | unmasked)")
        say("| T | " + " | ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in BINS) + " |")
        for Tq in T_SWEEP:
            cl = c >= Tq
            um = pr_by_bin(cl, err, r, infr, clear_true, S); mm = pr_by_bin(cl & clear_est, err, r, infr, clear_true, S)
            R[f"{cond}_sweep"][str(Tq)] = {"unmasked": um, "masked": mm}
            cells = []
            for u, m in zip(um, mm):
                f = lambda x: "—" if x is None else f"{x:.3f}"
                cells.append(f"{f(m['precision'])}/{f(m['recall_true_clear'])} \\| {f(u['precision'])}/{f(u['recall_true_clear'])}")
            say(f"| {Tq} | " + " | ".join(cells) + " |")
        # ---- 4. latch / abort
        R[f"{cond}_latch"] = {}
        for tag in ("masked", "unmasked"):
            recs = [r_ for _, rs in latch[cond][tag] for r_ in rs]
            lat = [r_ for r_ in recs if r_["latch_t"] is not None]
            fl = sum(1 for r_ in lat if r_["false_latch"])
            ao = sum(1 for r_ in lat if r_["abort_old"] is not None); am = sum(1 for r_ in lat if r_["abort_masked"] is not None)
            tl = np.array([r_["latch_t"] for r_ in lat]); le = np.array([r_["latch_err_mm"] for r_ in lat])
            R[f"{cond}_latch"][tag] = {"n_envs": len(recs), "n_latched": len(lat), "false_latches": fl,
                                        "time_to_latch_med_p90": [float(np.median(tl)), float(np.percentile(tl, 90))] if len(tl) else None,
                                        "latch_err_mm_med_p95": [float(np.median(le)), float(np.percentile(le, 95))] if len(le) else None,
                                        "aborts_old_rule": ao, "aborts_masked_rule": am}
            x = R[f"{cond}_latch"][tag]
            say(f"\n[4] {cond.upper()} latch ({tag} claims, N={LATCH_N}, |dR|<{LATCH_DR_MM} mm): latched {x['n_latched']}/{x['n_envs']} envs, "
                f"time-to-latch med/p90 {x['time_to_latch_med_p90']}, latched-point err med/p95 {x['latch_err_mm_med_p95']} mm, "
                f"FALSE latches {fl}/{x['n_latched']}; post-latch aborts (target fixed -> all false): OLD rule {ao}/{x['n_latched']}, MASKED rule (eps {LATCH_EPS_MM} mm, sustained {LATCH_N}) {am}/{x['n_latched']}")
    (out / "gate_summary.json").write_text(json.dumps(R, indent=2, default=float))
    (out / "tables.md").write_text("\n".join(L) + "\n")
    say(f"\nwrote {out}")


if __name__ == "__main__":
    main()
