"""V3.1 (i) — the deployment SEQUENCE step: operator home -> task pair (HOME / REST), as a script,
not a policy. Pure kinematics (numpy); the live demo and the deploy runner call `plan()`.

    plan(q_left0, q_right0, q_left1, q_right1, rate_rad_s=0.15, dt=1/30, bar_m=0.12)

Both arms move on straight joint-space lines, per-joint |dq| <= rate*dt (the 0.15 rad/s
deployment clamp), so each arm's move takes max|dq|/rate. The FK inter-arm clearance (right
links 3-6 vs left links 3-6, the collision penalty's links) is evaluated at EVERY step of the
path. Order "auto" = simultaneous if its minimum clears `bar_m`, else right-then-left, else
left-then-right; the chosen order and the clearance profile are returned and must be printed
by the caller. At deployment the same monitor runs on the joint READINGS and holds the move
if the bar is crossed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
_argv = sys.argv; sys.argv = [_argv[0]]
import find_reachability as fr  # noqa: E402  (URDF chain, base placements from the cfg)
sys.argv = _argv

RATE_RAD_S = 0.15          # DEPLOY_RATE_LIMIT, the bridge's qdot_max
POLICY_DT = 1.0 / 30.0
CLEAR_BAR_M = 0.12         # inter_arm_collision_penalty threshold, link origins 3-6


def _line(q0, q1, n):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return q0[None] * (1 - s) + q1[None] * s


def clearance_profile(QL, QR):
    """(T,) min link-origin distance, right links 3-6 vs left links 3-6, along paired paths."""
    _, oL = fr.fk_arm(QL, "left"); _, oR = fr.fk_arm(QR, "right")
    return np.linalg.norm(oL[:, 3:7, None, :] - oR[:, None, 3:7, :], axis=-1).reshape(len(QL), -1).min(1)


def plan(q_left0, q_right0, q_left1, q_right1, rate_rad_s=RATE_RAD_S, dt=POLICY_DT, bar_m=CLEAR_BAR_M, order="auto"):
    q_left0, q_right0, q_left1, q_right1 = (np.asarray(v, float) for v in (q_left0, q_right0, q_left1, q_right1))
    nL = int(np.ceil(np.abs(q_left1 - q_left0).max() / (rate_rad_s * dt))) + 1
    nR = int(np.ceil(np.abs(q_right1 - q_right0).max() / (rate_rad_s * dt))) + 1
    cands = {}
    n = max(nL, nR)
    cands["simultaneous"] = (np.vstack([_line(q_left0, q_left1, nL), np.repeat(q_left1[None], n - nL, 0)]),
                             np.vstack([_line(q_right0, q_right1, nR), np.repeat(q_right1[None], n - nR, 0)]))
    cands["right_then_left"] = (np.vstack([np.repeat(q_left0[None], nR, 0), _line(q_left0, q_left1, nL)]),
                                np.vstack([_line(q_right0, q_right1, nR), np.repeat(q_right1[None], nL, 0)]))
    cands["left_then_right"] = (np.vstack([_line(q_left0, q_left1, nL), np.repeat(q_left1[None], nR, 0)]),
                                np.vstack([np.repeat(q_right0[None], nL, 0), _line(q_right0, q_right1, nR)]))
    prof = {k: clearance_profile(*v) for k, v in cands.items()}
    if order == "auto":
        for k in ("simultaneous", "right_then_left", "left_then_right"):
            if prof[k].min() >= bar_m:
                order = k; break
        else:
            order = max(prof, key=lambda k: prof[k].min())
    QL, QR = cands[order]
    return {"order": order, "q_left": QL, "q_right": QR, "clearance_m": prof[order],
            "min_clearance_m": float(prof[order].min()), "steps": int(len(QL)), "duration_s": float(len(QL) * dt),
            "all_orders_min_clearance_m": {k: float(v.min()) for k, v in prof.items()},
            "rate_rad_s": rate_rad_s, "bar_m": bar_m, "clears_bar": bool(prof[order].min() >= bar_m)}
