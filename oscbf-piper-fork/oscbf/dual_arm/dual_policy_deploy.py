"""dual_policy_deploy.py — dual_piper_reach_est_v3 on the real dual-arm rig,
OSCBF-protected. Reality ladder: dry -> hold -> live (see --mode below).

    obs builder ──► policy.pt ──► q_des(12) ──► velocity bridge ──► CBF QP ──► DualPiperRealEnv
     (30 Hz)         (frozen)                  qdot_des=k(q*-q)   safety_filter    apply_control
                                                                   (alpha=15,       (2x PiperRealEnv,
                                                                    289 inter-arm    setpoint-leashed)
                                                                    constraints)

POLICY CONTRACT (dual_piper_teacher_env_cfg.py / dual_piper_teacher_joint_pos_env_cfg.py,
cross-checked against the exported checkpoint's actor.0.weight shape (256, 51)):
    obs (51,): left[joint_pos_rel(6) joint_vel_rel(6) last_action(6)]
             | right[joint_pos_rel(6) joint_vel_rel(6) last_action(6)]
             | estimated_target_position(3) | est_ee_to_target(3) | estimate_staleness(1)
             | inter_arm_min_distance(1) | left_camera_frame_pose(7)
    act (12,): a[0:6] left arm  -> q_des = Q_DEFAULT_LEFT  + 0.5  * a[0:6]
               a[6:12] right arm -> q_des = Q_DEFAULT_RIGHT + 0.25 * a[6:12]
    rate: policy 30 Hz (sim dt 1/60 x decimation 2)

WORLD / RIG FRAME: everything below is expressed in the TRAINING frame
(dual_piper.urdf) - left base at (0,+0.15,0), right base at (0,-0.15,0), both
+x-facing. NOTE this is the OPPOSITE sign of dual_config.py's legacy
OFFSET_LEFT/OFFSET_RIGHT, and NOT the "left arm base = origin" convention that
perception/estimator.py uses. --target-pos is interpreted in this frame (the
trained command box: x 0.25..0.40, y -0.30..-0.05, z 0.25..0.45). If/when a
live TargetEstimator feed is wired in (see TargetSource below), its point_base
output must be translated into this frame: target_world = point_base +
OFFSET_LEFT.

CAMERA / PERCEPTION CAVEAT (flagged, not silently assumed):
    No live camera/TargetEstimator integration exists yet on this workstation
    (ROS/rclpy availability was never confirmed here - see scripts/hw/camera_source.py's
    own docstring, "run on the Jetson"). ManualTargetSource below is an explicit
    STAND-IN: it reports whatever --target-pos you pass as an always-fresh
    detection (staleness=0). This is NOT the trained perception distribution
    (real TargetEstimator staleness/noise/hold semantics) - it exists only to
    exercise the obs/policy/bridge/CBF pipeline shape and sanity-check policy
    output before camera integration is built. Swap in a real TargetSource
    (same .update() -> (point_world(3,), staleness(int)) interface) when ready.

JOINT-VELOCITY CAVEAT: real Piper velocity readout is unreliable (flagged
independently in piper_deploy_reach.py). left/right_joint_vel_rel below uses
PiperRealEnv.estimated_velocity() (finite-difference), a best-effort proxy,
not a validated measurement.

REALITY LADDER (run in this order, e-stop in hand):
    --mode dry    no enable, no commands. Prints obs/action/qdot_safe + timings.
    --mode hold   both arms enabled, but commands hold current position (tests
                  the enable sequence + command path under zero intent).
    --mode live   the real thing. Starts at a conservative --qdot-max.

Run:
    conda activate oscbf
    python -m oscbf.dual_arm.dual_policy_deploy --mode dry --target-pos 0.33 0.15 0.35
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
import torch
from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_config import DualPiperFullConfig, N_DOF
from oscbf.dual_arm.dual_env import make_dual_env
from oscbf.robot_ops.safety import SafeSession, check_health, gated_enable
from oscbf.dual_arm.can_ports import (
    CAN_HELP_LEFT, CAN_HELP_RIGHT, apply_to_args,
)
from oscbf.robot_ops import config as ops_config
from oscbf.dual_arm.filter_diag import FilterDiagnostics, GROUP_CODE, GROUP_NAMES
from oscbf.dual_arm.abort_gate import StallAbortGate, add_abort_gate_args
from oscbf.dual_arm.run_log import RunLogger

ALPHA_GAIN = 15.0  # default restored 2026-07-27; see dual_policy_record_replay

# Base offsets in the TRAINING frame (dual_piper.urdf:13,383): left arm at
# +0.15 y, right arm at -0.15 y, both facing +x. NOTE: dual_config.py's
# OFFSET_LEFT/OFFSET_RIGHT are the OPPOSITE sign (legacy of the Genesis demo);
# using those here put every world-frame obs term 0.30 m off in y and made the
# policy output garbage — caught in --mode dry, confirmed fixed by closed-loop
# PyBullet convergence. The obs MUST use these training values. The CBF's
# inter-arm barrier must use the PHYSICAL layout — set to match training here,
# verify against the real rig before trusting the clearance numbers.
OFFSET_LEFT = (0.0, +0.15, 0.0)
OFFSET_RIGHT = (0.0, -0.15, 0.0)

# isaac_so_arm101 is a sibling repo (not pip-installed here); needed for the
# authoritative left-arm FK chain + T_link6_optical (perception/fk.py,
# perception/geometry.py). Inserted once at import time, not per-call.
_ISAAC_SO_ARM101_SRC = "/mnt/data/isaac_so_arm101/src"
if _ISAAC_SO_ARM101_SRC not in sys.path:
    sys.path.insert(0, _ISAAC_SO_ARM101_SRC)
from isaac_so_arm101.perception import fk as _fk  # noqa: E402
from isaac_so_arm101.perception import geometry as _geometry  # noqa: E402

DEFAULT_CHECKPOINT = (
    "/mnt/data/isaac_so_arm101/logs/rsl_rl/dual_piper_reach_est_v3/"
    "2026-07-03_12-42-50/exported/policy.pt"
)

# ════════════════════════════════════════════════════════════════════════════
# CONTRACT CONSTANTS - single source of truth: dual_piper.py (DUAL_PIPER_CFG
# init_state.joint_pos) + dual_piper_teacher_joint_pos_env_cfg.py action scales.
# Re-check after ANY retrain.
# ════════════════════════════════════════════════════════════════════════════

Q_DEFAULT_LEFT = np.array([-1.0, 0.8, -1.2, 0.0, -0.6, 0.0], dtype=np.float64)
Q_DEFAULT_RIGHT = np.array([0.0, 0.8, -1.2, 0.0, -0.6, 0.0], dtype=np.float64)

ACTION_SCALE_LEFT = 0.5
ACTION_SCALE_RIGHT = 0.25

POLICY_DT = 1.0 / 30.0       # 30 Hz, matches training (sim dt 1/60 x decimation 2)
CONTROL_DT = 0.01            # 100 Hz filter+command loop (matches single-arm pattern)
K_BRIDGE = 5.0                # validated single-arm gain, reused unchanged

OBS_DIM = 51
ACT_DIM = 12


# ════════════════════════════════════════════════════════════════════════════
# Target source seam - swap ManualTargetSource for a live TargetEstimator-
# backed one once camera integration is built. Interface: .update() ->
# (point_world (3,), staleness (int)).
# ════════════════════════════════════════════════════════════════════════════


class ManualTargetSource:
    """STAND-IN target source: reports a fixed operator-supplied point as an
    always-fresh detection. See module docstring's CAMERA / PERCEPTION CAVEAT."""

    def __init__(self, point_world: np.ndarray):
        self.point_world = np.asarray(point_world, dtype=np.float64)

    def update(self) -> tuple[np.ndarray, int]:
        return self.point_world, 0


# ════════════════════════════════════════════════════════════════════════════
# 51D observation builder
# ════════════════════════════════════════════════════════════════════════════


class DualPolicyObsBuilder:
    """Assembles the 51D obs vector, matching
    dual_piper_teacher_env_cfg.py:ObservationsCfg.PolicyCfg term order exactly."""

    def __init__(self, left_robot, right_robot,
                 offset_left=OFFSET_LEFT, offset_right=OFFSET_RIGHT):
        self.left_robot = left_robot
        self.right_robot = right_robot
        self.offset_left = np.asarray(offset_left, dtype=np.float64)
        self.offset_right = np.asarray(offset_right, dtype=np.float64)
        self.last_action = np.zeros(ACT_DIM, dtype=np.float32)

    def _left_camera_pose_world(self, q_left: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(pos(3), quat_wxyz(4)) of the left optical frame, in the rig/world frame.

        Uses perception.fk's authoritative left_base_link6 chain (same chain
        geometry.T_link6_optical() is defined against), then shifts by
        OFFSET_LEFT into the CBF's rig frame (arms share orientation, offset
        translation only - see dual_env.py's basePosition-only placement).
        """
        T_base_link6 = _fk.left_base_to_link6(q_left)
        T_base_optical = T_base_link6 @ _geometry.T_link6_optical()
        pos_local, quat_local = _geometry.matrix_to_pose(T_base_optical)
        pos_world = pos_local + self.offset_left
        return pos_world, quat_local

    def _right_ee_world(self, q_right: np.ndarray) -> np.ndarray:
        """right_link6 ORIGIN position, in the rig/world frame.

        Deliberately NOT Manipulator.ee_position(), which adds a 20 cm
        gripper-TCP ee_offset past link6 (see load_piper() in
        core/manipulator.py) - training's "right_link6" obs term is the raw
        link origin, no TCP offset. Using ee_position() here silently biased
        est_ee_to_target by ~20 cm; caught via an offline sanity check before
        any hardware run (see dual_deploy's --mode dry).
        """
        link6_local = np.asarray(
            self.right_robot.joint_to_world_transforms(jnp.asarray(q_right))[-1][:3, 3]
        )
        return link6_local + self.offset_right

    def inter_arm_min_distance(self, q_left: np.ndarray, q_right: np.ndarray) -> float:
        """Approximation, not bit-identical to training: training measures min
        distance between left_link[3-6]/right_link[3-6] URDF origins; this
        measures min distance between the same dense collision-sphere centers
        the CBF's h_inter term already uses (no radius subtraction here, unlike
        h_inter). Geometrically the same "how close are the arms" quantity,
        reusing the exact model already loaded for the safety filter."""
        colL = np.asarray(self.left_robot.link_collision_data(jnp.asarray(q_left)))
        colR = np.asarray(self.right_robot.link_collision_data(jnp.asarray(q_right)))
        pL = colL[:, :3] + self.offset_left
        pR = colR[:, :3] + self.offset_right
        d = np.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
        return float(d.min())

    def build(
        self,
        q_left: np.ndarray, q_right: np.ndarray,
        qdot_left: np.ndarray, qdot_right: np.ndarray,
        target_source: "ManualTargetSource",
    ) -> np.ndarray:
        target_world, staleness = target_source.update()
        staleness_norm = min(float(staleness), 30.0) / 30.0

        ee_right_world = self._right_ee_world(q_right)
        est_ee_to_target = target_world - ee_right_world

        inter_dist = self.inter_arm_min_distance(q_left, q_right)

        cam_pos, cam_quat = self._left_camera_pose_world(q_left)

        obs = np.concatenate([
            np.asarray(q_left, np.float32) - Q_DEFAULT_LEFT.astype(np.float32),
            np.asarray(qdot_left, np.float32),
            self.last_action[:6],
            np.asarray(q_right, np.float32) - Q_DEFAULT_RIGHT.astype(np.float32),
            np.asarray(qdot_right, np.float32),
            self.last_action[6:],
            np.asarray(target_world, np.float32),
            np.asarray(est_ee_to_target, np.float32),
            np.array([staleness_norm], np.float32),
            np.array([inter_dist], np.float32),
            np.asarray(cam_pos, np.float32),
            np.asarray(cam_quat, np.float32),
        ]).astype(np.float32)
        assert obs.shape == (OBS_DIM,), f"obs shape {obs.shape} != ({OBS_DIM},)"
        return obs


# ════════════════════════════════════════════════════════════════════════════
# Policy wrapper
# ════════════════════════════════════════════════════════════════════════════


class DualReachPolicy:
    def __init__(self, policy_path: str):
        self.net = torch.jit.load(policy_path, map_location="cpu")
        self.net.eval()

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a = self.net(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy().astype(np.float32)
        return a

    @staticmethod
    def to_q_des(a: np.ndarray) -> np.ndarray:
        a_left, a_right = a[:6], a[6:]
        q_des_left = Q_DEFAULT_LEFT + ACTION_SCALE_LEFT * a_left
        q_des_right = Q_DEFAULT_RIGHT + ACTION_SCALE_RIGHT * a_right
        return np.concatenate([q_des_left, q_des_right])


def dual_check_health(env) -> list[str]:
    """check_health for both arms, arm-labeled."""
    problems = [f"LEFT: {p}" for p in check_health(env.left)]
    problems += [f"RIGHT: {p}" for p in check_health(env.right)]
    return problems


# ════════════════════════════════════════════════════════════════════════════
# Main: reality ladder
# ════════════════════════════════════════════════════════════════════════════


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--mode", choices=["dry", "hold", "live"], default="dry")
    ap.add_argument("--target-pos", type=float, nargs=3, required=True,
                    help="MANUAL target position [m], rig/world frame (see module "
                         "docstring's WORLD/RIG FRAME note) - stand-in for the camera, "
                         "not the trained perception distribution")
    ap.add_argument("--can-left", default=None, help=CAN_HELP_LEFT)
    ap.add_argument("--can-right", default=None, help=CAN_HELP_RIGHT)
    ap.add_argument("--qdot-max", type=float, default=0.15,
                    help="hardware velocity clamp [rad/s], all 12 joints - "
                         "conservative default for first dual-arm motion")
    ap.add_argument("--base-sep", type=float, default=0.32,
                    help="MEASURED center-to-center base separation [m] of the "
                         "physical rig (default 0.32, measured 2026-07-16; "
                         "training used 0.30). Sets both the CBF inter-arm "
                         "geometry and the obs-builder world frame: left base "
                         "at +sep/2 y, right at -sep/2 y.")
    ap.add_argument("--duration", type=float, default=10.0, help="run time [s]")
    ap.add_argument("--yes", action="store_true", help="skip the gated_enable prompt")
    ap.add_argument("--policy-hz", type=float, default=1.0 / POLICY_DT,
                    help="policy inference rate [Hz] (default 30 = training "
                         "rate). Slows the POLICY only; the CBF+CAN loop stays "
                         "at 100 Hz. Lower rates damp the saturating-target "
                         "limit cycle.")
    ap.add_argument("--log", default=None, metavar="FILE.npz",
                    help="per-step trace (EE dist, sat, barrier_defl, limiting "
                         "group, loop ms) for oscillation analysis")
    ap.add_argument("--backend", choices=["real", "sim"], default="real",
                    help="'sim' runs the SAME closed loop against PyBullet "
                         "instead of CAN — for comparing closed-loop against "
                         "the open-loop replay without touching hardware. "
                         "Default 'real' (unchanged behaviour).")
    ap.add_argument("--q-init", choices=["default", "home", "sim", "real"],
                    default="default",
                    help="--backend sim only: start pose. 'default' = the "
                         "policy's Q_DEFAULT anchor (what it was trained from), "
                         "'home' = the operator home pose, 'sim' = PyBullet's "
                         "default. This choice dominates the result.")
    ap.add_argument("--no-gui", action="store_true",
                    help="--backend sim, or the --shadow-sim twin window")
    ap.add_argument("--shadow-sim", action="store_true",
                    help="--backend real only: run a PyBullet twin IN PARALLEL, "
                         "seeded at the real start pose and fed the identical "
                         "qdot_safe every tick. Passive (never generates "
                         "commands). Writes <log>_shadow.npz in the same "
                         "schema, so real-vs-twin divergence — pure plant "
                         "difference — drops straight into compare_runs.py.")
    add_abort_gate_args(ap)
    args = ap.parse_args()
    if args.backend == "real":
        apply_to_args(args)   # --backend sim never touches CAN

    print(f"[dual_deploy] mode={args.mode}  target_world={args.target_pos}")
    print("[dual_deploy] CAMERA CAVEAT: target is a MANUAL stand-in, not a live "
          "camera detection - see module docstring.")
    print("[dual_deploy] VELOCITY CAVEAT: joint_vel_rel is finite-difference, "
          "not a validated hardware measurement.")

    target_source = ManualTargetSource(np.asarray(args.target_pos))
    policy = DualReachPolicy(args.policy)

    offset_left = (0.0, +args.base_sep / 2.0, 0.0)
    offset_right = (0.0, -args.base_sep / 2.0, 0.0)
    print(f"[dual_deploy] base separation {args.base_sep:.3f} m -> "
          f"left {offset_left}, right {offset_right}")

    left_robot = load_piper(with_collision=True)
    # Right arm's camera bracket is bolted 180° opposite the left's (physical
    # rig fact, confirmed 2026-07-21) — use the mirrored collision spheres.
    right_robot = load_piper(with_collision=True, zed_mirrored=True)
    obs_builder = DualPolicyObsBuilder(left_robot, right_robot,
                                       offset_left=offset_left,
                                       offset_right=offset_right)

    _cfg = DualPiperFullConfig(
        left_robot, right_robot,
        base_offset_left=offset_left, base_offset_right=offset_right,
        alpha_gain=ALPHA_GAIN, qdot_max=args.qdot_max,
        # mirror training's soft_joint_pos_limit_factor: stop at 90% of range
        # so the policy can't grind a joint against its hard stop (right j6
        # motor fault, first live run)
        joint_limit_factor=0.9,
        # (B5) per-arm physical clamp (LEFT j6 vs the ZED cable)
        joint_limits_left=ops_config.arm_joint_limits(left_robot, "left",
                                                      verbose=True),
        joint_limits_right=ops_config.arm_joint_limits(right_robot, "right"),
    )
    cbf = CBF.from_config(_cfg)
    safety_filter = jax.jit(cbf.safety_filter)
    diag = FilterDiagnostics(cbf, _cfg, args.qdot_max)
    stall_gate = (StallAbortGate(CONTROL_DT, window_s=args.abort_window)
                  if args.abort_track_err > 0 else None)

    is_sim = args.backend == "sim"
    if is_sim:
        # Sim backend exists so the CLOSED loop can be compared against
        # `record_replay replay --mode sim` (open loop) without touching
        # hardware. Same policy, same bridge, same CBF — only the plant differs.
        # --q-init picks the start pose, which is the variable that matters
        # most here: the policy's action space is anchored at Q_DEFAULT.
        if args.q_init == "real":
            # READ-ONLY settled read; no enable, no motion. This is what makes
            # a sim-vs-live comparison valid — both legs start at the same pose.
            from oscbf.dual_arm.can_ports import resolve_can_ports
            from oscbf.robot_ops.telemetry import read_joint_positions_settled
            from piper_control import piper_interface

            cl, cr = resolve_can_ports(args.can_left, args.can_right)
            q_init = tuple(
                read_joint_positions_settled(
                    piper_interface.PiperInterface(can_port=p), port=p)
                for p in (cl, cr))
            print(f"[dual_deploy] sim seeded from REAL poses (read-only): "
                  f"L={np.round(q_init[0], 4)} R={np.round(q_init[1], 4)}")
        else:
            q_init = {
                "default": (Q_DEFAULT_LEFT, Q_DEFAULT_RIGHT),  # training anchor
                "home": (np.array([0.0, 0.4999, -0.503, 0.0, 0.0982, -0.7277]),
                         np.array([-0.0003, 0.5006, -0.5005, 0.0, 0.0998, -0.6984])),
                "sim": (None, None),                           # PyBullet default
            }[args.q_init]
        kw = {} if q_init[0] is None else dict(q_init_left=tuple(q_init[0]),
                                               q_init_right=tuple(q_init[1]))
        env = make_dual_env("sim", dt=CONTROL_DT, qdot_max=args.qdot_max,
                            gui=not args.no_gui,
                            offset_left=offset_left, offset_right=offset_right,
                            **kw)
        vis = env.p.createVisualShape(shapeType=env.p.GEOM_SPHERE, radius=0.02,
                                      rgbaColor=[0.1, 0.8, 0.1, 0.8])
        env.p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                              basePosition=list(args.target_pos))
    else:
        env = make_dual_env(
            backend="real", can_port_left=args.can_left,
            can_port_right=args.can_right,
            qdot_max=args.qdot_max, dt=CONTROL_DT,
        )

    session = _NullCtx(env) if (is_sim or args.mode == "dry") else SafeSession(env)
    with session:
        q0 = env.get_joint_state()

        # The joint-limit barrier is shrunk to 90% of range (see CBF config).
        # Starting OUTSIDE that envelope makes the QP infeasible (recovery
        # velocity alpha*h exceeds qdot_max), so refuse hold/live from there.
        lo = np.asarray(left_robot.joint_lower_limits)
        hi = np.asarray(left_robot.joint_upper_limits)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * 0.9
        lo90 = np.concatenate([mid - half, mid - half])
        hi90 = np.concatenate([mid + half, mid + half])
        outside = (q0 < lo90) | (q0 > hi90)
        if outside.any():
            bad = [f"{'L' if j < 6 else 'R'}j{j % 6 + 1}={q0[j]:+.3f} "
                   f"(90% range {lo90[j]:+.3f}..{hi90[j]:+.3f})"
                   for j in np.flatnonzero(outside)]
            print(f"[dual_deploy] joints OUTSIDE the 90% envelope: {', '.join(bad)}")
            if args.mode != "dry":
                print("[dual_deploy] refusing to enable from here - move the "
                      "arms back inside first (robot_ops home, or by hand "
                      "with the arm disabled).")
                return 1
            print("[dual_deploy] (dry mode: continuing, but the printed "
                  "qdot_safe near these joints is not meaningful)")

        t0 = time.perf_counter()
        _ = np.asarray(safety_filter(jnp.asarray(q0), jnp.zeros(2 * N_DOF)))
        print(f"[dual_deploy] CBF JIT warmup: {time.perf_counter()-t0:.2f} s")

        if args.mode in ("hold", "live") and not is_sim:
            if not gated_enable(env, auto_yes=args.yes):
                print("[dual_deploy] enable aborted; exiting.")
                return 1

        n_steps = int(args.duration / CONTROL_DT)
        # CONTROL_DT is deliberately NOT touched by --policy-hz: alpha*dt must
        # stay << 1 (15 * 0.01 = 0.15) and the setpoint bridge staircases at low
        # command rates. Only the POLICY rate is slowed.
        policy_dt = 1.0 / float(args.policy_hz)
        policy_every = max(1, int(round(policy_dt / CONTROL_DT)))
        q_des = q0.copy()

        print(f"[rates] policy {args.policy_hz:.1f} Hz (every {policy_every} "
              f"control ticks) | control {1/CONTROL_DT:.0f} Hz | "
              f"qdot_max {args.qdot_max}")
        print(f"[dual_deploy] starting {args.mode} loop: {n_steps} steps")

        runlog = RunLogger(bool(args.log))
        q_prev_obs = q0.copy()      # finite-difference velocity seed (sim path)
        # JITTED FK for the logged EE distance. Measured 2026-07-27: the bare
        # `joint_to_world_transforms` call costs ~10 ms (jax.lax.associative_scan
        # re-traces every call); jitted it is ~0.004 ms. This loop has a 10 ms
        # budget at 100 Hz, so an un-jitted FK here would break real time on
        # hardware the moment --log was passed.
        _ee_right_fk = jax.jit(
            lambda qr: right_robot.joint_to_world_transforms(qr)[-1][:3, 3])
        if runlog:
            _ee_right_fk(jnp.asarray(q0[N_DOF:]))   # warm the trace before timing

        # ---- shadow twin: a PyBullet plant running IN THE SAME TICK -------
        # Seeded at the real arms' start pose and fed the IDENTICAL qdot_safe
        # every step. The policy/bridge/CBF chain is shared, so any divergence
        # between real q and twin q is purely the PLANT (actuator lag, CAN
        # latency, velocity tracking) — the isolation a sequential sim-vs-live
        # comparison cannot give, because there each loop compounds its own
        # policy reactions. Passive: reads commands, never generates them.
        shadow_env = None
        shadow_log = RunLogger(False)
        if getattr(args, "shadow_sim", False) and not is_sim:
            shadow_env = make_dual_env(
                "sim", dt=CONTROL_DT, qdot_max=args.qdot_max,
                gui=not args.no_gui,
                offset_left=offset_left, offset_right=offset_right,
                q_init_left=tuple(q0[:N_DOF]), q_init_right=tuple(q0[N_DOF:]))
            svis = shadow_env.p.createVisualShape(
                shapeType=shadow_env.p.GEOM_SPHERE, radius=0.02,
                rgbaColor=[0.1, 0.8, 0.1, 0.8])
            shadow_env.p.createMultiBody(baseMass=0, baseVisualShapeIndex=svis,
                                         basePosition=list(args.target_pos))
            shadow_log = RunLogger(bool(args.log))
            print(f"[dual_deploy] shadow twin up, seeded at the real start pose "
                  f"(same commands, sim plant)")

        aborted = False
        interrupted = False
        # try/except around the WHOLE loop: Ctrl-C is the expected way an
        # operator ends an oscillating run, and it must not cost the trace —
        # the 2026-07-27 first live closed-loop attempt was interrupted at
        # 8.5 s and every sample was lost because saving only happened on
        # clean completion. Hold, then fall through to the save.
        try:
          for i in range(n_steps):
            t_loop = time.perf_counter()
            q = env.get_joint_state()
            if hasattr(env, "estimated_velocity"):
                qdot = env.estimated_velocity()
            else:
                # SIM: DualSimPiperEnv has no estimated_velocity, and the old
                # zeros fallback fed the policy a joint_vel_rel of 0 for all 12
                # joints. That silently made any sim-vs-real comparison
                # meaningless — velocity is exactly the obs channel where the
                # two plants differ. Use the same finite difference the record
                # loop uses so the observation is constructed identically.
                qdot = (q - q_prev_obs) / CONTROL_DT
            q_prev_obs = q.copy()

            if i % policy_every == 0:
                obs = obs_builder.build(
                    q[:N_DOF], q[N_DOF:], qdot[:N_DOF], qdot[N_DOF:], target_source,
                )
                a = policy(obs)
                obs_builder.last_action = a.copy()
                q_des = policy.to_q_des(a)

            qdot_des = K_BRIDGE * (q_des - q)
            qdot_safe = np.asarray(
                safety_filter(jnp.asarray(q), jnp.asarray(qdot_des))
            )

            # (B3) stall check BEFORE commanding — only meaningful when the
            # arms are actually being driven.
            if stall_gate is not None and args.mode == "live" and not is_sim:
                info = stall_gate.update(qdot_safe, q)
                if info is not None:
                    info.barrier_state = diag.state_at_abort(q, qdot_des, qdot_safe)
                    env.hold()
                    print(info.report())
                    if shadow_env is not None:
                        dq = q - shadow_env.get_joint_state()
                        j = int(np.abs(dq).argmax())
                        print(f"[abort]   real-vs-twin divergence at abort: "
                              f"max {np.abs(dq).max():.4f} rad on joint {j} "
                              f"({'L' if j < 6 else 'R'} j{j % 6 + 1})")
                    aborted = True
                    break   # fall through so the logs are SAVED — the abort
                            # trace is exactly the data worth keeping

            if args.mode == "live" or is_sim:
                env.apply_control(qdot_safe)
            elif args.mode == "hold":
                env.apply_control(np.zeros(2 * N_DOF))
            # dry: no apply_control call at all
            if is_sim:
                env.step()

            d = diag.step(q, qdot_des, qdot_safe)

            if shadow_env is not None:
                # IDENTICAL command into the twin plant (~0.15 ms, measured —
                # no threat to the 10 ms budget). In hold/dry the twin gets the
                # same zeros/nothing the real arms get.
                if args.mode == "live":
                    shadow_env.apply_control(qdot_safe)
                elif args.mode == "hold":
                    shadow_env.apply_control(np.zeros(2 * N_DOF))
                shadow_env.step()
                if shadow_log:
                    q_tw = shadow_env.get_joint_state()
                    ee_tw = np.asarray(_ee_right_fk(jnp.asarray(q_tw[N_DOF:]))) \
                        + np.asarray(offset_right)
                    tgt_tw, _ = target_source.update()
                    shadow_log.add(i * CONTROL_DT, q_tw, q_des, qdot_des,
                                   qdot_safe, d,
                                   float(np.linalg.norm(np.asarray(tgt_tw) - ee_tw)),
                                   0.0, action=obs_builder.last_action)
            loop_ms = (time.perf_counter() - t_loop) * 1e3
            if i % 50 == 0:
                print(f"[{i*CONTROL_DT:6.2f}s] |qdot_des|={np.linalg.norm(qdot_des):.3f} "
                      f"|qdot_safe|={np.linalg.norm(qdot_safe):.3f} "
                      f"sat={d.sat_norm:.3f} barrier={d.barrier_norm:.3f}"
                      + (f" [{', '.join(d.active_groups)}]" if d.active_groups else "")
                      + f" loop={loop_ms:.1f}ms")

            if runlog:
                ee = np.asarray(_ee_right_fk(jnp.asarray(q[N_DOF:]))) \
                    + np.asarray(offset_right)
                tgt, _ = target_source.update()
                runlog.add(i * CONTROL_DT, q, q_des, qdot_des, qdot_safe, d,
                           float(np.linalg.norm(np.asarray(tgt) - ee)), loop_ms,
                           action=obs_builder.last_action)

            if args.mode != "dry" and not is_sim and i % 200 == 0:
                for p in dual_check_health(env):
                    print(f"[dual_deploy] health: {p}")

            sleep = CONTROL_DT - (time.perf_counter() - t_loop)
            if sleep > 0:
                time.sleep(sleep)
        except KeyboardInterrupt:
            interrupted = True
            env.hold()
            print(f"\n[dual_deploy] Ctrl-C at step {i} ({i*CONTROL_DT:.1f} s) — "
                  "arms HOLDING (powered). Saving the trace: an interrupted "
                  "oscillation run is the data, not a failure.")
            if shadow_env is not None:
                dq = env.get_joint_state() - shadow_env.get_joint_state()
                j = int(np.abs(dq).argmax())
                print(f"[dual_deploy] real-vs-twin divergence at interrupt: "
                      f"max {np.abs(dq).max():.4f} rad on "
                      f"{'L' if j < 6 else 'R'} j{j % 6 + 1}")

        print(f"[dual_deploy] done ({args.mode})."
              if not (aborted or interrupted)
              else "[dual_deploy] stopped early — saving logs.")
        print(diag.summary())

        meta = dict(policy_hz=float(args.policy_hz), ema=np.nan,
                    control_hz=float(1.0 / CONTROL_DT),
                    qdot_max=float(args.qdot_max),
                    target_pos=np.asarray(args.target_pos, float),
                    alpha_gain=float(ALPHA_GAIN), joint_limit_factor=0.9)
        if runlog:
            runlog.save(args.log, mode=f"deploy-{args.backend}-{args.mode}",
                        loop="closed", **meta)
        if shadow_log:
            spath = args.log.replace(".npz", "_shadow.npz")
            shadow_log.save(spath, mode="deploy-shadow-twin", loop="closed",
                            **meta)
            print(f"[dual_deploy] compare real vs twin:\n"
                  f"    python tools/compare_runs.py --a {args.log} "
                  f"--b {spath} --save shadow_compare.png")
    return 1 if (aborted or interrupted) else 0


class _NullCtx:
    """dry mode: connect (read-only construction) but skip SafeSession's
    enable-adjacent context management - there is nothing to hold, since
    nothing was ever enabled or commanded."""

    def __init__(self, env):
        self.env = env

    def __enter__(self):
        return self.env

    def __exit__(self, exc_type, exc, tb):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
