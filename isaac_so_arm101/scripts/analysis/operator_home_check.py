"""STEP38 / A — the operator home poses through the task-pair criteria, and the transition plan.

RIGHT operator home through the REST criteria (rest_pose_a: occlusion from the searcher HOME
optical origin, clearance links 3-6 vs left HOME, ground-clear, envelope margin), beside REST.
LEFT operator home through the HOME criterion (theta to the 8 box corners and 4,096 uniform box
samples, fraction inside the 52.64 deg frustum), beside HOME. Then `v5s_transition.plan` from
(operator home, operator home) to (HOME, REST) with the FK clearance profile.

    env -u PYTHONPATH .venv/bin/python scripts/analysis/operator_home_check.py --out p3_results/v5s_noise/operator_home_step38
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / "rsl_rl"))
_argv = sys.argv; sys.argv = [_argv[0]]
import rest_pose_a as ra  # noqa: E402
import find_reachability as fr  # noqa: E402
import v5s_transition as tr  # noqa: E402
from perception_fk_rest import HOME_POSE_K1  # noqa: E402
sys.argv = _argv

REST = [-0.7249, 2.4940, -2.3962, 1.0888, 0.7642, -0.2077]          # V3.1 (g)


def read_operator_homes():
    """The vectors the operator 'go home' commands SEND, read from the source by AST, file:line."""
    import ast
    src = Path("/mnt/data/oscbf-piper-fork/oscbf/robot_ops/homing.py")
    tree = ast.parse(src.read_text())
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("HOME_POSE_OPEN", "REST_POSE_COMPACT"):
            call = node.value                                    # np.array([...])
            vals = ast.literal_eval(call.args[0])
            out[node.targets[0].id] = {"q": [float(v) for v in vals], "file": str(src), "line": node.lineno}
    return out


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--out", required=True)
    P.add_argument("--seed", type=int, default=0)
    a = P.parse_args(_argv[1:])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    homes = read_operator_homes()
    hq = np.array(homes["HOME_POSE_OPEN"]["q"])
    print(f"[A.1] HOME_POSE_OPEN = {hq.tolist()}  ({homes['HOME_POSE_OPEN']['file']}:{homes['HOME_POSE_OPEN']['line']}) -- sent to BOTH arms by "
          f"dual_home.py:231 `concat(HOME_POSE_OPEN, HOME_POSE_OPEN)` and by robot_ops `home` (__main__.py:109-117)")
    print(f"      REST_POSE_COMPACT = {homes['REST_POSE_COMPACT']['q']}  (homing.py:{homes['REST_POSE_COMPACT']['line']}) -- the `off` PARKING target, not a home")
    rng = np.random.default_rng(a.seed)
    targets = fr.BOX_LO + rng.uniform(size=(4096, 3)) * (fr.BOX_HI - fr.BOX_LO)
    half = (fr.HI - fr.LO) / 2

    # ---- A.2 right operator home through the REST criteria
    orgL, _, _ = ra.chain_points(np.array(HOME_POSE_K1), "left")
    rows = {}
    for name, q in (("right_operator_home", hq), ("REST", np.array(REST))):
        d, _ = ra.describe(q, orgL, targets, 0.04, name)
        d["min_envelope_margin_normalised"] = float((np.minimum(q - fr.LO, fr.HI - q) / half).min())
        d["ground_clear_0.08"] = bool(d["min_link_origin_z_m"] >= fr.ANCHOR_MIN_LINK_Z and d["tip_z_m"] >= 0.02)
        rows[name] = d
        print(f"[A.2] {name:20s} link6 {np.array(d['ee_link6_root']).round(3).tolist()} dist-to-centre {d['dist_to_box_centre_m']:.3f}  "
              f"clearance3-6 {d['clearance_links3-6_vs_home_m']:.4f} m  blocked {d['blocked_frac_with_gripper']:.4f} (links only {d['blocked_frac_links_only']:.4f})  "
              f"ground-clear {d['ground_clear_0.08']} (min z {d['min_link_origin_z_m']:.3f})  margin {d['min_envelope_margin_normalised']:.3f}  link6 y {d['right_link6_y_root']:+.3f}")
        print("       octants: " + ", ".join(f"{k} {v['blocked_frac']:.3f}" for k, v in d["blocked_by_octant_with_gripper"].items()))

    # ---- A.3 left operator home through the HOME criterion
    corners = np.array([[x, y, z] for x in (fr.BOX_LO[0], fr.BOX_HI[0]) for y in (fr.BOX_LO[1], fr.BOX_HI[1]) for z in (fr.BOX_LO[2], fr.BOX_HI[2])])
    left = {}
    for name, q in (("left_operator_home", hq), ("HOME_K1", np.array(HOME_POSE_K1))):
        pos, R, org = fr.fk_optical(np.atleast_2d(q))
        thc = fr.theta_deg(np.repeat(pos, 8, 0), np.repeat(R, 8, 0), corners)
        ths = fr.theta_deg(np.repeat(pos, len(targets), 0), np.repeat(R, len(targets), 0), targets)
        left[name] = {"q": [float(v) for v in q], "optical_origin": pos[0].round(4).tolist(), "optical_axis": R[0, :, 2].round(4).tolist(),
                      "theta_corners_deg": thc.round(2).tolist(), "corners_inside_frustum": int((thc <= fr.FRUSTUM_DEG).sum()),
                      "samples_inside_frustum_frac": float((ths <= fr.FRUSTUM_DEG).mean()), "theta_samples_max_deg": float(ths.max()),
                      "theta_samples_median_deg": float(np.median(ths))}
        L = left[name]
        print(f"[A.3] {name:20s} optical origin {L['optical_origin']} axis {L['optical_axis']}  corners inside {L['corners_inside_frustum']}/8 "
              f"(theta {min(L['theta_corners_deg']):.1f}..{max(L['theta_corners_deg']):.1f})  samples inside {100*L['samples_inside_frustum_frac']:.1f}%  max theta {L['theta_samples_max_deg']:.1f} deg")

    # ---- A.4 verdicts
    r = rows["right_operator_home"]
    occ, cl = r["blocked_frac_with_gripper"], r["clearance_links3-6_vs_home_m"]
    if occ < 0.05 and cl >= 0.40:
        right_verdict = "CANDIDATE REST (confirm with D1r-style static eval)"
    elif occ < 0.05 and cl >= 0.20:
        right_verdict = "USABLE (tight per the STEP35 curve) -- operator decides"
    else:
        right_verdict = "PARKING ONLY"
    left_verdict = "CAN START THE TASK" if left["left_operator_home"]["samples_inside_frustum_frac"] >= 1.0 else "PARKING ONLY"
    print(f"[A.4] RIGHT operator home: occlusion {100*occ:.1f}% (bar 5%), clearance {cl:.3f} m -> {right_verdict}")
    print(f"      LEFT  operator home: {100*left['left_operator_home']['samples_inside_frustum_frac']:.1f}% of the box inside the frustum -> {left_verdict}")

    # ---- transition plan (the amendment-(i) script step)
    tp = tr.plan(hq, hq, np.array(HOME_POSE_K1), np.array(REST))
    print(f"[A.4] transition operator home -> (HOME, REST): order {tp['order']}, {tp['steps']} steps = {tp['duration_s']:.1f} s at {tp['rate_rad_s']} rad/s, "
          f"min FK clearance {tp['min_clearance_m']:.3f} m (bar {tp['bar_m']}) -> {'CLEARS' if tp['clears_bar'] else 'VIOLATES'}; "
          f"all orders: " + ", ".join(f"{k} {v:.3f}" for k, v in tp["all_orders_min_clearance_m"].items()))
    prof = tp["clearance_m"]
    print(f"      clearance profile q05/q50/min at step {int(np.argmin(prof))}: {np.percentile(prof,5):.3f} / {np.median(prof):.3f} / {prof.min():.3f}")
    res = {"operator_homes": homes, "right_through_REST_criteria": rows, "left_through_HOME_criterion": left,
           "verdict": {"right": right_verdict, "left": left_verdict},
           "transition": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in tp.items() if k not in ("q_left", "q_right")}}
    (out / "operator_home_check.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(out / "transition_path.npz", q_left=tp["q_left"], q_right=tp["q_right"], clearance=tp["clearance_m"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
