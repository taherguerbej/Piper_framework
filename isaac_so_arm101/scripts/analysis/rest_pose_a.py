"""STEP35 / A -- the right arm's REST pose. Pure kinematics, read-only on the policy.

  stage search  (1) candidate numbers: right FK through the repo chain (`find_reachability.fk_arm`,
                    base placement parsed from the URDF the cfg spawns), EE = right link6 origin,
                    distance to the box centre, min link-origin clearance from left HOME;
                (2) OCCLUSION metric: 4,096 uniform box targets, the ray from the HOME optical
                    origin to each target, blocked if it passes within `--radius` (0.04 m) of any
                    right-arm link SEGMENT (consecutive non-degenerate link origins, plus the
                    link6 -> finger-tip segment reported separately); by box octant;
                (3) ALTERNATIVE: envelope draws, constraints clearance >= 0.20 m (links 3-6 vs
                    left HOME links 3-6), EE within 0.25 m of the box centre, ground-clear
                    (origins 1-6 >= ANCHOR_MIN_LINK_Z, tip >= 0.02), right link6 y <= the box's
                    upper edge (the R-deploy filter), minimising the blocked fraction.
  stage xcheck  FK of the realised right arm vs the sim's realised right link6 pose on 50 states
                drawn from the D1r rollouts, to STEP33 §3's floor; realised rest numbers.

    env -u PYTHONPATH .venv/bin/python scripts/analysis/rest_pose_a.py search --out p3_results/v5s_noise/rest_step35
    env -u PYTHONPATH .venv/bin/python scripts/analysis/rest_pose_a.py xcheck --runs ... --out ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rsl_rl"))
_argv = sys.argv; sys.argv = [_argv[0]]
import find_reachability as fr  # noqa: E402  (module-level: URDF chain, envelope, constants)
sys.argv = _argv
from perception_fk_rest import HOME_POSE_K1  # noqa: E402  (tiny shim, see below)

T0 = time.time()
BOX_C = 0.5 * (fr.BOX_LO + fr.BOX_HI)
RIGHT_LO, RIGHT_HI = fr.LO, fr.HI          # identical chain, identical limits (asserted below)

#: gripper: link6 -> gripper_base is a pure z-rotation, link7/link8 sit at z = +0.1358 of it,
#: so the finger-tip point is link6's origin + 0.1358 * link6 z-axis (dual_piper.urdf).
TIP_Z = 0.1358


def chain_points(q, arm):
    """(link origins base..link6 (S,7,3), finger tip (S,3), T6)."""
    T6, org = fr.fk_arm(np.atleast_2d(q), arm)
    tip = T6[:, :3, 3] + TIP_Z * T6[:, :3, 2]
    return org, tip, T6


def segments(org, tip, with_tip=True, min_len=1e-6):
    """Non-degenerate consecutive-origin segments (S,K,2,3). link1/link2 and link4/link5 share
    an origin in this URDF, so those two collapse and are dropped."""
    pts = [org[:, i] for i in range(org.shape[1])]
    if with_tip:
        pts.append(tip)
    segs, names = [], []
    labels = ["base", "l1", "l2", "l3", "l4", "l5", "l6", "tip"]
    for i in range(len(pts) - 1):
        if np.linalg.norm(pts[i + 1][0] - pts[i][0]) > min_len:
            segs.append(np.stack([pts[i], pts[i + 1]], 1)); names.append(f"{labels[i]}-{labels[i+1]}")
    return np.stack(segs, 1), names


def seg_seg_dist(p0, p1, q0, q1, eps=1e-12):
    """Closest distance between segments [p0,p1] and [q0,q1], broadcasting over leading dims
    (Ericson, Real-Time Collision Detection 5.1.9). Both segments must be non-degenerate."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1)
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0.0, np.clip(-c / a, 0.0, 1.0), np.where(t > 1.0, np.clip((b - c) / a, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm((p0 + s[..., None] * d1) - (q0 + t[..., None] * d2), axis=-1)


def blocked_frac(segs, origin, targets, radius, chunk=256):
    """segs (S,K,2,3); rays origin->targets (R,3). Returns blocked fraction per config (S,)
    and, for S == 1, the per-target blocked mask."""
    S, K = segs.shape[:2]
    out = np.zeros(S); mask1 = None
    for a in range(0, S, chunk):
        sg = segs[a:a + chunk]                                     # (s,K,2,3)
        p0 = np.broadcast_to(origin, (1, 1, 1, 3))
        p1 = targets[None, None, :, :]                             # (1,1,R,3)
        q0 = sg[:, :, 0][:, :, None, :]; q1 = sg[:, :, 1][:, :, None, :]   # (s,K,1,3)
        d = seg_seg_dist(p0, p1, q0, q1)                           # (s,K,R)
        blk = (d < radius).any(1)                                  # (s,R)
        out[a:a + chunk] = blk.mean(1)
        if S == 1:
            mask1 = blk[0]
    return out, mask1


def clearance(orgR, orgL, links=(3, 4, 5, 6)):
    """min link-origin distance, right links x left links; (S,)."""
    R_ = orgR[:, list(links)]; L_ = orgL[:, list(links)]
    return np.linalg.norm(R_[:, :, None, :] - L_[:, None, :, :], axis=-1).reshape(orgR.shape[0], -1).min(1)


def octant_table(targets, blocked):
    u = targets - BOX_C
    key = (u[:, 0] > 0).astype(int) * 4 + (u[:, 1] > 0).astype(int) * 2 + (u[:, 2] > 0).astype(int)
    rows = {}
    for k in range(8):
        m = key == k
        name = ("x+" if k & 4 else "x-") + ("y+" if k & 2 else "y-") + ("z+" if k & 1 else "z-")
        rows[name] = {"n": int(m.sum()), "blocked_frac": float(blocked[m].mean()) if m.any() else float("nan")}
    return rows


def describe(q, orgL, targets, radius, label):
    org, tip, T6 = chain_points(q, "right")
    ee = T6[0, :3, 3]
    segs, names = segments(org, tip, with_tip=True)
    segs_nt, _ = segments(org, tip, with_tip=False)
    origin_home = fr.fk_optical(np.atleast_2d(HOME_POSE_K1))[0][0]
    bf, mask = blocked_frac(segs, origin_home, targets, radius)
    bf_nt, mask_nt = blocked_frac(segs_nt, origin_home, targets, radius)
    d = {"label": label, "q": [float(x) for x in q],
         "ee_link6_root": ee.round(5).tolist(), "tip_root": tip[0].round(5).tolist(),
         "dist_to_box_centre_m": float(np.linalg.norm(ee - BOX_C)),
         "tip_dist_to_box_centre_m": float(np.linalg.norm(tip[0] - BOX_C)),
         "clearance_links3-6_vs_home_m": float(clearance(org, orgL)[0]),
         "clearance_all_links1-6_vs_home_m": float(clearance(org, orgL, links=(1, 2, 3, 4, 5, 6))[0]),
         "min_link_origin_z_m": float(org[0, 1:, 2].min()), "tip_z_m": float(tip[0, 2]),
         "right_link6_y_root": float(ee[1]),
         "inside_envelope": bool(np.all((q >= RIGHT_LO) & (q <= RIGHT_HI))),
         "blocked_frac_with_gripper": float(bf[0]), "blocked_frac_links_only": float(bf_nt[0]),
         "blocked_by_octant_with_gripper": octant_table(targets, mask),
         "blocked_by_octant_links_only": octant_table(targets, mask_nt),
         "segments": names, "home_optical_origin": origin_home.round(5).tolist()}
    return d, mask


def stage_search(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    # the same chain for both arms: assert limits identical (bridge reads them per prefix)
    from isaac_so_arm101.bridge import training_envelope
    er = training_envelope("right")
    assert np.allclose(er.soft_lo, fr.LO) and np.allclose(er.soft_hi, fr.HI)
    targets = fr.BOX_LO + rng.uniform(size=(a.n_targets, 3)) * (fr.BOX_HI - fr.BOX_LO)
    orgL, tipL, _ = chain_points(np.array(HOME_POSE_K1), "left")
    cand = np.array(a.candidate)
    res = {"config": {"candidate": a.candidate, "home": list(HOME_POSE_K1), "box_lo": fr.BOX_LO.tolist(),
                      "box_hi": fr.BOX_HI.tolist(), "box_centre": BOX_C.tolist(), "n_targets": a.n_targets,
                      "radius_m": a.radius, "seed": a.seed, "left_base": fr.LEFT_BASE.tolist(),
                      "right_base": fr.RIGHT_BASE.tolist(), "proposal": {"ee": [0.315, -0.172, 0.352],
                      "dist": 0.011, "clearance": 0.300}, "bar_blocked_frac": 0.05}}
    d, _ = describe(cand, orgL, targets, a.radius, "candidate")
    res["candidate"] = d
    pe = np.array(res["config"]["proposal"]["ee"]); ee = np.array(d["ee_link6_root"])
    res["candidate"]["vs_proposal"] = {
        "ee_diff_m": float(np.linalg.norm(ee - pe)), "ee_diff_gt_1cm": bool(np.linalg.norm(ee - pe) > 0.01),
        "dist_diff_m": float(abs(d["dist_to_box_centre_m"] - 0.011)),
        "clearance_diff_m_links3-6": float(abs(d["clearance_links3-6_vs_home_m"] - 0.300)),
        "clearance_diff_m_all_links": float(abs(d["clearance_all_links1-6_vs_home_m"] - 0.300))}
    print(f"[1] candidate q={cand.tolist()}")
    print(f"    EE (right link6, root) {ee.round(4).tolist()}  tip {np.array(d['tip_root']).round(4).tolist()}  "
          f"dist to box centre {d['dist_to_box_centre_m']:.4f} m (tip {d['tip_dist_to_box_centre_m']:.4f})")
    print(f"    clearance vs left HOME: links 3-6 {d['clearance_links3-6_vs_home_m']:.4f} m, all links {d['clearance_all_links1-6_vs_home_m']:.4f} m; "
          f"min link z {d['min_link_origin_z_m']:.3f}, tip z {d['tip_z_m']:.3f}; link6 y {d['right_link6_y_root']:+.4f}; in envelope {d['inside_envelope']}")
    print(f"    vs proposal: EE diff {res['candidate']['vs_proposal']['ee_diff_m']*1000:.1f} mm, dist diff {res['candidate']['vs_proposal']['dist_diff_m']*1000:.1f} mm, "
          f"clearance diff {res['candidate']['vs_proposal']['clearance_diff_m_links3-6']*1000:.1f} mm (3-6) / {res['candidate']['vs_proposal']['clearance_diff_m_all_links']*1000:.1f} mm (all)")
    print(f"[2] occlusion (radius {a.radius} m, {a.n_targets} targets, home optical origin {d['home_optical_origin']}): "
          f"blocked WITH gripper {d['blocked_frac_with_gripper']:.4f}, links only {d['blocked_frac_links_only']:.4f}  bar < 0.05")
    for k, v in d["blocked_by_octant_with_gripper"].items():
        print(f"      {k}: n={v['n']:4d} blocked {v['blocked_frac']:.4f}   (links only {d['blocked_by_octant_links_only'][k]['blocked_frac']:.4f})")

    # ---- (3) alternative
    print(f"[3] alternative search: {a.n_samples} envelope draws ...  t={time.time()-T0:.0f}s")
    Q = RIGHT_LO + rng.uniform(size=(a.n_samples, 6)) * (RIGHT_HI - RIGHT_LO)
    org, tip, T6 = chain_points(Q, "right")
    ee = T6[:, :3, 3]
    cl = clearance(org, np.repeat(orgL, 1, 0)[None].repeat(1, 0)[0][None].repeat(len(Q), 0)) if False else None
    # clearance vectorised against ONE left pose:
    L36 = orgL[0, 3:7]
    cl = np.linalg.norm(org[:, 3:7, None, :] - L36[None, None, :, :], axis=-1).reshape(len(Q), -1).min(1)
    feas = ((cl >= a.min_clearance) & (np.linalg.norm(ee - BOX_C, axis=1) <= a.max_ee_dist)
            & (org[:, 1:, 2].min(1) >= fr.ANCHOR_MIN_LINK_Z) & (tip[:, 2] >= 0.02) & (ee[:, 1] <= fr.BOX_HI[1]))
    idx = np.where(feas)[0]
    print(f"    feasible: {len(idx)} / {a.n_samples} ({feas.mean():.4f})  [clearance>={a.min_clearance}, |EE-centre|<={a.max_ee_dist}, "
          f"z>={fr.ANCHOR_MIN_LINK_Z}, tip z>=0.02, link6 y<={fr.BOX_HI[1]}]")
    origin_home = np.array(d["home_optical_origin"])
    screen_t = targets[:a.n_screen]
    segs_f, _ = segments(org[idx], tip[idx], with_tip=True)
    bf_s, _ = blocked_frac(segs_f, origin_home, screen_t, a.radius)
    top = idx[np.argsort(bf_s)[:a.n_top]]
    # every feasible pose that is zero-blocked on the screen is scored on the full target set
    zero_screen = idx[bf_s == 0.0]
    top = np.unique(np.concatenate([top, zero_screen]))
    segs_t, _ = segments(org[top], tip[top], with_tip=True)
    bf_t, _ = blocked_frac(segs_t, origin_home, targets, a.radius)
    order = np.argsort(bf_t)
    best_raw = top[order[0]]
    # TIE-BREAK, stated: many poses tie at exactly zero. STEP35 (`--tiebreak margin`): prefer
    # the one FARTHEST from the envelope walls, then clearance. STEP36 / A2
    # (`--tiebreak clearance`): margin >= `--min-margin` is a CONSTRAINT (a wall pose is still
    # a bad rest), then maximise clearance, then margin.
    margin = np.minimum(Q[top] - RIGHT_LO, RIGHT_HI - Q[top]) / ((RIGHT_HI - RIGHT_LO) / 2)
    mmin = margin.min(1)
    zero = bf_t == 0.0
    if a.tiebreak == "clearance":
        zero = zero & (mmin >= a.min_margin)
    if zero.any():
        cand_i = np.where(zero)[0]
        keys = ((-cl[top][cand_i], -mmin[cand_i]) if a.tiebreak == "margin"
                else (-mmin[cand_i], -cl[top][cand_i]))
        ranked = cand_i[np.lexsort(keys)]
        best = top[ranked[0]]
        top3 = [top[i] for i in ranked[:3]]
    else:
        best = best_raw; top3 = [best_raw]
    print(f"    screen on {a.n_screen} targets -> {len(top)} poses on all {a.n_targets}: best blocked {bf_t[order[0]]:.4f}; "
          f"n with blocked == 0: {int(zero.sum())} / {len(top)}; raw argmin q={Q[best_raw].round(3).tolist()} (min margin {mmin[order[0]]:.3f}); "
          f"tie-broken pick min margin {mmin[top == best][0]:.3f}, clearance {cl[best]:.3f}  t={time.time()-T0:.0f}s")
    n_zero_total = int(zero.sum())
    # local refinement of the best under the same constraints, maximising clearance among zero-blocked
    qb = Q[best].copy(); fb = bf_t[order[0]]; cb = cl[best]
    half = (RIGHT_HI - RIGHT_LO) / 2
    for it in range(a.refine_iters):
        s = 0.15 * (0.01 / 0.15) ** (it / max(a.refine_iters - 1, 1))
        candq = np.clip(qb[None] + s * rng.standard_normal((16, 6)) * half, RIGHT_LO, RIGHT_HI)
        o, tp, T = chain_points(candq, "right"); e_ = T[:, :3, 3]
        c_ = np.linalg.norm(o[:, 3:7, None, :] - L36[None, None, :, :], axis=-1).reshape(16, -1).min(1)
        ok = ((c_ >= a.min_clearance) & (np.linalg.norm(e_ - BOX_C, axis=1) <= a.max_ee_dist)
              & (o[:, 1:, 2].min(1) >= fr.ANCHOR_MIN_LINK_Z) & (tp[:, 2] >= 0.02) & (e_[:, 1] <= fr.BOX_HI[1]))
        if not ok.any():
            continue
        sg, _ = segments(o[ok], tp[ok], with_tip=True)
        f_, _ = blocked_frac(sg, origin_home, targets, a.radius)
        m_ = (np.minimum(candq[ok] - RIGHT_LO, RIGHT_HI - candq[ok]) / half).min(1)
        mb = (np.minimum(qb - RIGHT_LO, RIGHT_HI - qb) / half).min()
        if a.tiebreak == "margin":
            j = np.lexsort((-c_[ok], -m_, f_))[0]        # blocked, then margin, then clearance
            better = (f_[j], -m_[j], -c_[ok][j]) < (fb, -mb, -cb)
        else:                                            # blocked, then clearance (margin floor)
            keep = m_ >= a.min_margin
            if not keep.any():
                continue
            jj = np.where(keep)[0]
            j = jj[np.lexsort((-m_[jj], -c_[ok][jj], f_[jj]))[0]]
            better = (f_[j], -c_[ok][j], -m_[j]) < (fb, -cb, -mb)
        if better:
            qb, fb, cb = candq[ok][j], f_[j], c_[ok][j]
    dalt, _ = describe(qb, orgL, targets, a.radius, "alternative")
    dalt["min_envelope_margin_normalised"] = float((np.minimum(qb - RIGHT_LO, RIGHT_HI - qb) / half).min())
    dalt["raw_argmin_q"] = Q[best_raw].round(4).tolist()
    dalt["n_zero_blocked_feasible_scored"] = n_zero_total
    dalt["tiebreak"] = a.tiebreak
    dalt["top3_before_refine"] = [
        {"q": Q[i].round(4).tolist(), "clearance_links3-6": float(cl[i]),
         "ee_link6_root": T6[i, :3, 3].round(4).tolist(),
         "dist_to_box_centre_m": float(np.linalg.norm(T6[i, :3, 3] - BOX_C)),
         "min_envelope_margin_normalised": float((np.minimum(Q[i] - RIGHT_LO, RIGHT_HI - Q[i]) / half).min()),
         "blocked_frac": float(bf_t[top == i][0])} for i in top3]
    for k, t in enumerate(dalt["top3_before_refine"]):
        print(f"    top{k+1} (pre-refine): q={t['q']} clearance {t['clearance_links3-6']:.4f} EE {t['ee_link6_root']} dist {t['dist_to_box_centre_m']:.3f} margin {t['min_envelope_margin_normalised']:.3f} blocked {t['blocked_frac']:.4f}")
    res["alternative"] = dalt
    res["alternative"]["search"] = {"n_samples": a.n_samples, "n_feasible": int(len(idx)), "n_screen_targets": a.n_screen,
                                    "n_top": a.n_top, "refine_iters": a.refine_iters,
                                    "constraints": {"min_clearance_links3-6": a.min_clearance, "max_ee_dist_to_centre": a.max_ee_dist,
                                                    "min_link_z": fr.ANCHOR_MIN_LINK_Z, "min_tip_z": 0.02, "max_link6_y": float(fr.BOX_HI[1])},
                                    "top_blocked_fracs": np.sort(bf_t)[:10].round(5).tolist()}
    print(f"    ALTERNATIVE q={np.array(dalt['q']).round(4).tolist()}  EE {np.array(dalt['ee_link6_root']).round(4).tolist()}  dist {dalt['dist_to_box_centre_m']:.4f}  "
          f"clearance 3-6 {dalt['clearance_links3-6_vs_home_m']:.4f} (all {dalt['clearance_all_links1-6_vs_home_m']:.4f})  blocked {dalt['blocked_frac_with_gripper']:.4f} "
          f"(links only {dalt['blocked_frac_links_only']:.4f})  link6 y {dalt['right_link6_y_root']:+.3f}")
    for k, v in dalt["blocked_by_octant_with_gripper"].items():
        print(f"      {k}: blocked {v['blocked_frac']:.4f}")
    res["decision"] = {"candidate_passes_bar": bool(d["blocked_frac_with_gripper"] < 0.05),
                       "run_d1r_on": "candidate" if d["blocked_frac_with_gripper"] < 0.05 else "alternative"}
    res["wall_s"] = time.time() - T0
    (out / "rest_search.json").write_text(json.dumps(res, indent=2, default=float))
    np.save(out / "targets.npy", targets)
    print(f"DECISION: candidate {'PASSES' if res['decision']['candidate_passes_bar'] else 'FAILS'} the <5% bar -> D1r on {res['decision']['run_d1r_on']}   wall {res['wall_s']:.0f}s")


def stage_xcheck(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    xs = []
    for r in a.runs:
        for c in ("static", "moving"):
            z = np.load(Path(r) / f"per_env_{c}.npz")
            S_, N = z["q_right_sub"].shape[:2]
            xs.append((z["q_right_sub"].reshape(-1, 6).astype(float),
                       np.repeat(z["root_pos_w"][None], S_, 0).reshape(-1, 3).astype(float),
                       z["right_link6_pos_w_sub"].reshape(-1, 3).astype(float),
                       z["right_link6_quat_w_sub"].reshape(-1, 4).astype(float),
                       np.full(S_ * N, c == "moving")))
    q, ro, lp, lq, mov = (np.concatenate(x) for x in zip(*xs))
    T6, _ = fr.fk_arm(q, "right")
    d_pos = np.linalg.norm(T6[:, :3, 3] - (lp - ro), axis=1)
    # stable small-angle residual (STEP33 §3 lesson)
    qa = fr.R_to_quat(T6[:, :3, :3]); qb = lq / np.linalg.norm(lq, axis=1, keepdims=True)
    w1, x1, y1, z1 = qa[:, 0], -qa[:, 1], -qa[:, 2], -qa[:, 3]; w2, x2, y2, z2 = qb.T
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2; y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2; zz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    d_rot = 2 * np.arctan2(np.sqrt(x * x + y * y + zz * zz), np.abs(w))
    ulp = np.spacing(np.abs(lp).max(1).astype(np.float32)).astype(float)
    pick = rng.choice(len(q), size=a.n_xcheck, replace=False)
    near = np.linalg.norm(ro, axis=1) < 3.0
    xc = {"n_states_total": int(len(q)), "n_drawn": a.n_xcheck, "n_drawn_moving": int(mov[pick].sum()),
          "drawn": {"pos_max_m": float(d_pos[pick].max()), "pos_max_in_float32_ulps": float((d_pos[pick] / ulp[pick]).max()),
                    "rot_max_rad": float(d_rot[pick].max())},
          "all": {"pos_max_m": float(d_pos.max()), "rot_max_rad": float(d_rot.max())},
          "near_origin": {"n": int(near.sum()), "pos_max_m": float(d_pos[near].max()), "rot_max_rad": float(d_rot[near].max())},
          "float32_joint_ulp_x6_rad": float(6 * np.spacing(np.float32(2.0)))}
    print(f"[xcheck] {len(q)} states, drawn {a.n_xcheck} ({xc['n_drawn_moving']} moving): pos max {xc['drawn']['pos_max_m']:.3e} m "
          f"({xc['drawn']['pos_max_in_float32_ulps']:.2f} ulps), rot max {xc['drawn']['rot_max_rad']:.3e} rad; all: pos {xc['all']['pos_max_m']:.3e}, "
          f"rot {xc['all']['rot_max_rad']:.3e}; near-origin (n={near.sum()}): pos {xc['near_origin']['pos_max_m']:.3e} m, rot {xc['near_origin']['rot_max_rad']:.3e} rad")
    # realised rest numbers, STATIC: commanded vs realised right joints, link6 pos, clearance
    rest = {}
    orgL, _, _ = chain_points(np.array(HOME_POSE_K1), "left")
    for r in a.runs:
        z = np.load(Path(r) / "per_env_static.npz")
        qr = z["q_right_sub"].reshape(-1, 6).astype(float); cmd = z["right_anchor_q"][0].astype(float)
        dq = qr - cmd[None]
        T6r, orgR = fr.fk_arm(qr, "right")
        cl = clearance(orgR, np.repeat(orgL, len(qr), 0))
        lp_ = (z["right_link6_pos_w_sub"] - z["root_pos_w"][None]).reshape(-1, 3)
        rest[str(r)] = {"commanded_q": cmd.round(4).tolist(),
                        "realised_q_minus_commanded_rad_median": np.median(dq, 0).round(4).tolist(),
                        "realised_q_minus_commanded_rad_maxabs": np.abs(dq).max(0).round(4).tolist(),
                        "realised_link6_root_median": np.median(lp_, 0).round(4).tolist(),
                        "realised_link6_shift_m_median": float(np.median(np.linalg.norm(lp_ - T6r[0, :3, 3] * 0 - fr.fk_arm(cmd[None], "right")[0][0, :3, 3], axis=1))),
                        "realised_link6_shift_m_max": float(np.linalg.norm(lp_ - fr.fk_arm(cmd[None], "right")[0][0, :3, 3], axis=1).max()),
                        "realised_clearance_links3-6_vs_left_HOME_q10_50_90": [float(np.percentile(cl, p)) for p in (10, 50, 90)],
                        "sim_inter_arm_min_per_env_q10_50_90": [float(np.percentile(z["inter_arm_min_per_env"], p)) for p in (10, 50, 90)],
                        "sim_inter_arm_min_global": float(z["inter_arm_min_per_env"].min())}
        print(f"  {r}: dq median {rest[str(r)]['realised_q_minus_commanded_rad_median']} maxabs {rest[str(r)]['realised_q_minus_commanded_rad_maxabs']}  "
              f"link6 shift med/max {rest[str(r)]['realised_link6_shift_m_median']*1000:.1f}/{rest[str(r)]['realised_link6_shift_m_max']*1000:.1f} mm  "
              f"sim inter-arm min per env q10/50/90 {[round(v,3) for v in rest[str(r)]['sim_inter_arm_min_per_env_q10_50_90']]} global {rest[str(r)]['sim_inter_arm_min_global']:.3f}")
    (out / "rest_xcheck.json").write_text(json.dumps({"fk_cross_check": xc, "realised_rest": rest}, indent=2, default=float))


def main():
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument("stage", choices=["search", "xcheck"])
    P.add_argument("--out", required=True)
    P.add_argument("--candidate", type=float, nargs=6, default=[0.0, 1.3630, -1.0151, 1.1162, -0.2749, 0.0])
    P.add_argument("--n-targets", type=int, default=4096)
    P.add_argument("--radius", type=float, default=0.04)
    P.add_argument("--seed", type=int, default=0)
    P.add_argument("--n-samples", type=int, default=200_000)
    P.add_argument("--n-screen", type=int, default=1024)
    P.add_argument("--n-top", type=int, default=400)
    P.add_argument("--refine-iters", type=int, default=60)
    P.add_argument("--min-clearance", type=float, default=0.20)
    P.add_argument("--max-ee-dist", type=float, default=0.25)
    P.add_argument("--runs", nargs="*", default=[])
    P.add_argument("--n-xcheck", type=int, default=50)
    P.add_argument("--tiebreak", choices=["margin", "clearance"], default="margin")
    P.add_argument("--min-margin", type=float, default=0.3, help="clearance tie-break: envelope-margin floor")
    a = P.parse_args(_argv[1:])
    stage_search(a) if a.stage == "search" else stage_xcheck(a)


if __name__ == "__main__":
    main()
