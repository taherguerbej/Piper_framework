"""0a — reachability of the v3 target box under a BOUNDED delta-position action.

Question this answers: if the policy can move each joint by at most `scale` rad
per step at 30 Hz, how long does it take to cross the workspace? That is what
decides `scale` vs `episode_length_s`, and it has to be answered before the
action space is changed, not after a failed training run.

METHOD, and its honesty caveat:
  time_to_target = max_j |q_target_j - q_default_j| / scale / 30 Hz
This is a LOWER BOUND. It assumes every joint drives at full saturation, in the
right direction, from step 0, along a straight line in joint space. A policy
does none of those things. Treat the numbers as "no faster than", and read the
episode-budget rule of thumb against that.

Kinematics are parsed from the URDF the training env actually loads, so this
cannot drift from the trained robot. FK is validated against Isaac Sim
separately (v4a_preflight_0a_fkcheck.py) — do not trust these numbers until
that check has passed.

No Isaac Sim, no GPU, no training. Pure numpy/scipy.
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URDF = (Path(__file__).resolve().parents[2] / "src" / "isaac_so_arm101" /
        "robots" / "dual_piper" / "dual_piper.urdf")

# Defaults from DUAL_PIPER_CFG.init_state, with the joint-pos env override
# left_joint1 = -1.0 already applied (dual_piper_teacher_joint_pos_env_cfg).
Q_DEFAULT = {
    "left":  np.array([-1.0, 0.8, -1.2, 0.0, -0.6, 0.0]),
    "right": np.array([0.0, 0.8, -1.2, 0.0, -0.6, 0.0]),
}

# CommandsCfg.right_ee_pose.ranges — ROBOT ROOT frame (UniformPoseCommand
# samples in the base frame of the articulation, verified in IsaacLab source:
# pose_command.py:32-34 "generated in the base frame of the robot").
TARGET_BOX = {"x": (0.25, 0.40), "y": (-0.30, -0.05), "z": (0.25, 0.45)}

POLICY_HZ = 30.0
EPISODE_S = 20.0

# The v3 command term resamples the target every 4 s inside a 20 s episode
# (dual_piper_teacher_env_cfg.py:99 and :314). The spec's budget rule is written
# against the episode, but the resample period is the tighter of the two.
V3_RESAMPLE_S = 4.0
# What the v4a env cfg settled on, printed at the end so the cfg and this report
# can be checked against each other.
V4A_RESAMPLE_S = 9.0
V4A_EPISODE_S = 27.0


# --------------------------------------------------------------- URDF chain
@dataclass
class Jnt:
    name: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    fixed: bool


def _rpy(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p),
                              np.sin(p), np.cos(y), np.sin(y))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


def _axis_rot(axis: np.ndarray, q: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)


def load_chain(urdf: Path, tip: str) -> list[Jnt]:
    """Ordered joint list from the URDF root down to `tip`."""
    root = ET.parse(urdf).getroot()
    joints = {}
    parent_of = {}
    for j in root.findall("joint"):
        child = j.find("child").get("link")
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0")).split()]) if o is not None else np.zeros(3)
        rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0")).split()]) if o is not None else np.zeros(3)
        ax = j.find("axis")
        axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([0., 0., 1.])
        lim = j.find("limit")
        lo = float(lim.get("lower")) if lim is not None and lim.get("lower") else -np.pi
        up = float(lim.get("upper")) if lim is not None and lim.get("upper") else np.pi
        joints[child] = Jnt(j.get("name"), xyz, rpy, axis, lo, up,
                            j.get("type") == "fixed")
        parent_of[child] = j.find("parent").get("link")

    chain, link = [], tip
    while link in parent_of:
        chain.append(joints[link])
        link = parent_of[link]
    return list(reversed(chain))


def fk(chain: list[Jnt], q: np.ndarray) -> np.ndarray:
    """4x4 pose of the chain tip. `q` covers the non-fixed joints in order."""
    T = np.eye(4)
    qi = 0
    for j in chain:
        R = _rpy(*j.rpy)
        if not j.fixed:
            R = R @ _axis_rot(j.axis, q[qi])
            qi += 1
        step = np.eye(4)
        step[:3, :3] = R
        step[:3, 3] = j.xyz
        T = T @ step
    return T


def jacobian_pos(chain, q, eps=1e-6) -> np.ndarray:
    p0 = fk(chain, q)[:3, 3]
    J = np.zeros((3, len(q)))
    for i in range(len(q)):
        dq = q.copy()
        dq[i] += eps
        J[:, i] = (fk(chain, dq)[:3, 3] - p0) / eps
    return J


def ik_position(chain, target, q0, limits, iters=400, tol=1e-4):
    """Damped least squares, position only, clamped to joint limits.

    Position-only is correct here: the env has NO orientation tracking (all
    three reward terms are position_command_error_tanh), so an orientation
    constraint would invent a requirement the policy never faces.
    """
    q = q0.copy()
    lo, up = limits
    for _ in range(iters):
        p = fk(chain, q)[:3, 3]
        err = target - p
        if np.linalg.norm(err) < tol:
            return q, np.linalg.norm(err), True
        J = jacobian_pos(chain, q)
        lam = 0.05
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(3), err)
        q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, up)
    p = fk(chain, q)[:3, 3]
    return q, float(np.linalg.norm(target - p)), False


# ------------------------------------------------------------------- report
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scales", type=float, nargs="+",
                    default=[0.005, 0.0075, 0.01])
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    chain = load_chain(URDF, "right_link6")
    movable = [j for j in chain if not j.fixed]
    limits = (np.array([j.lower for j in movable]),
              np.array([j.upper for j in movable]))

    print(f"URDF          : {URDF}")
    print(f"right chain   : {[j.name for j in movable]}")
    print(f"joint limits  : lower {np.round(limits[0], 3)}")
    print(f"                upper {np.round(limits[1], 3)}")
    q_def = Q_DEFAULT["right"]
    print(f"q_default     : {q_def}")
    print(f"FK(q_default) : {np.round(fk(chain, q_def)[:3, 3], 4)}  (root frame)")
    print(f"target box    : x{TARGET_BOX['x']} y{TARGET_BOX['y']} z{TARGET_BOX['z']}")
    print()

    targets = np.stack([
        rng.uniform(*TARGET_BOX["x"], args.samples),
        rng.uniform(*TARGET_BOX["y"], args.samples),
        rng.uniform(*TARGET_BOX["z"], args.samples),
    ], axis=1)

    disp, solved, resid = [], 0, []
    for t in targets:
        q, e, ok = ik_position(chain, t, q_def, limits)
        resid.append(e)
        if ok:
            solved += 1
            disp.append(np.abs(q - q_def).max())     # binding joint sets the time
    disp = np.array(disp)

    print(f"IK converged  : {solved}/{args.samples} "
          f"({100 * solved / args.samples:.1f}%), median residual "
          f"{np.median(resid) * 1000:.2f} mm")
    if solved == 0:
        print("!! no IK solutions — the box is unreachable under this chain; "
              "check the frame convention before trusting anything downstream")
        return 1
    print(f"max-joint displacement from default: median "
          f"{np.median(disp):.3f} rad, p95 {np.percentile(disp, 95):.3f}, "
          f"worst {disp.max():.3f}")
    print()

    print(f"{'scale':>8} {'rad/s':>7} | {'median s':>9} {'p95 s':>7} "
          f"{'worst s':>8} | {'worst % of ' + str(EPISODE_S) + 's':>16}  verdict")
    print("-" * 78)
    for s in args.scales:
        steps = disp / s
        secs = steps / POLICY_HZ
        worst_frac = secs.max() / EPISODE_S
        # Rule of thumb from the task: worst case must leave >=40% of the
        # episode for settling, i.e. travel consumes <=60%.
        ok = worst_frac <= 0.60
        print(f"{s:>8.4f} {s * POLICY_HZ:>7.3f} | {np.median(secs):>9.2f} "
              f"{np.percentile(secs, 95):>7.2f} {secs.max():>8.2f} | "
              f"{100 * worst_frac:>15.1f}%  "
              f"{'PASS' if ok else 'FAIL — travel eats the episode'}")

    print()
    print("Reading: times are LOWER BOUNDS (all joints saturated toward the "
          "solution from step 0). A real policy is slower, so a marginal PASS "
          "here is a FAIL in training.")

    # ---------------------------------------------------------------------
    # Target-to-target hops. The table above measures Q_DEFAULT -> target, and
    # against a 20 s episode every scale passes. But the episode is NOT the
    # binding constraint: the command term resamples the target every
    # RESAMPLE_S, and after the first target the arm starts from wherever the
    # previous one left it, not from Q_DEFAULT. The hop between two targets is
    # what has to fit in the resample period. This is the number the v4a env cfg
    # cites to justify raising resampling_time_range 4 -> 9 s; it is computed
    # here so that justification is reproducible rather than asserted.
    # ---------------------------------------------------------------------
    print()
    print(f"=== target-to-target hops (the binding constraint: the v3 command "
          f"term resamples every {V3_RESAMPLE_S}s) ===")
    q_solutions = []
    for t in targets:
        q, _e, ok = ik_position(chain, t, q_def, limits)
        if ok:
            q_solutions.append(q)
    q_solutions = np.array(q_solutions)
    # Pair consecutive solutions: target i -> target i+1, both sampled from the
    # same box, so this is the distribution of hops the policy actually faces.
    hop = np.abs(q_solutions[1:] - q_solutions[:-1]).max(axis=1)
    print(f"max-joint hop between consecutive targets: median "
          f"{np.median(hop):.3f} rad, p95 {np.percentile(hop, 95):.3f}, "
          f"worst {hop.max():.3f}  (n={len(hop)})")
    print()
    print(f"{'scale':>8} {'rad/s':>7} | {'median s':>9} {'p95 s':>7} "
          f"{'worst s':>8} | {'fits in ' + str(V3_RESAMPLE_S) + 's?':>16}")
    print("-" * 78)
    for s in args.scales:
        secs = (hop / s) / POLICY_HZ
        # Same rule of thumb, applied to the resample period: the hop must leave
        # >=40% of the period for settling.
        ok = secs.max() <= 0.60 * V3_RESAMPLE_S
        print(f"{s:>8.4f} {s * POLICY_HZ:>7.3f} | {np.median(secs):>9.2f} "
              f"{np.percentile(secs, 95):>7.2f} {secs.max():>8.2f} | "
              f"{'PASS' if ok else 'FAIL — hop exceeds the resample budget':>16}")

    print()
    print(f"The FAIL column is against v3's {V3_RESAMPLE_S}s period — that is the "
          f"finding, not a v4a defect. v4a's own period is checked below.")
    print()
    s0 = args.scales[0]
    worst_hop_s = ((hop / s0) / POLICY_HZ).max()
    needed = worst_hop_s / 0.60
    print(f"At scale {s0} rad/step the worst hop takes {worst_hop_s:.2f}s, "
          f"against a {V3_RESAMPLE_S}s v3 resample period.")
    print(f"Leaving 40% of the period to settle needs a resample period of "
          f"{needed:.1f}s; the v4a cfg uses {V4A_RESAMPLE_S}s with "
          f"episode_length_s {V4A_EPISODE_S}s "
          f"({V4A_EPISODE_S / V4A_RESAMPLE_S:.0f} targets per episode).")
    if needed > V4A_RESAMPLE_S:
        print(f"!! {V4A_RESAMPLE_S}s does NOT cover the worst hop under the 40% "
              f"rule — the cfg and this report disagree; fix one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
