"""Dual-arm homing: BOTH Pipers to HOME_POSE_OPEN together, one 12-DOF filter.

The documented practice (DUAL_ARM_COMMANDS.md step 4) is two independent
`robot_ops home --can-port ...` processes in separate terminals. Each only
sees its own arm - the relaxed single-arm homing filter (limits+table, the
H6 fix in robot_ops/homing.py) has no idea the other arm exists, so nothing
stops a transient during simultaneous homing from bringing the arms into
each other.

This module runs ONE process, ONE 12-DOF QP, driving z = concat(qL, qR)
toward concat(HOME_POSE_OPEN, HOME_POSE_OPEN). The filter is the same
per-arm relaxation as single-arm homing (limits + table only - the full
self-collision/base barriers are conservative enough to block homing, see
barriers.HomingVelocityConfig's docstring) PLUS the inter-arm mutual
collision term from dual_config.DualPiperFullConfig. That inter-arm term is
the ONE thing two independent single-arm homes cannot provide.

    python -m oscbf.dual_arm.dual_home --mode dry
    python -m oscbf.dual_arm.dual_home --mode hold
    python -m oscbf.dual_arm.dual_home --mode live

Reality ladder, same convention as run_dual_filtered.py / dual_policy_deploy.py:
    dry   no enable, no commands - prints filtered qdot + inter-arm clearance
    hold  both arms enabled, commands hold current position
    live  the real thing
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import jax.numpy as jnp
from cbfpy import CBF, CBFConfig

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_env import make_dual_env, N_DOF
from oscbf.robot_ops import config
from oscbf.robot_ops.homing import HOME_POSE_OPEN, HOMING_KP, HOMING_MAX_STEPS, HOMING_TOL
from oscbf.robot_ops.preflight import run_preflight
from oscbf.robot_ops.safety import SafeSession, gated_enable
from oscbf.sim_to_real.control_loop import joint_space_p_controller
from oscbf.dual_arm.can_ports import (
    CAN_HELP_LEFT, CAN_HELP_RIGHT, apply_to_args,
)

# Matches dual_config.INTER_ARM_SAFETY_MARGIN.
INTER_ARM_SAFETY_MARGIN = 0.03


class DualHomingConfig(CBFConfig):
    """Relaxed per-arm homing barriers (limits + table, x2) + inter-arm
    mutual collision. Deliberately drops self-collision/base (H6: too
    conservative for homing) - same tradeoff as HomingVelocityConfig, just
    stacked for two arms with one shared inter-arm term added."""

    def __init__(self, left_robot, right_robot, base_offset_left, base_offset_right,
                 qdot_max: float, table_z: float = 0.0, table_margin: float = 0.05,
                 inter_arm_margin: float = INTER_ARM_SAFETY_MARGIN,
                 alpha_gain: float = 10.0):
        self.left = left_robot
        self.right = right_robot
        self.bL = np.asarray(base_offset_left, dtype=np.float64)
        self.bR = np.asarray(base_offset_right, dtype=np.float64)
        self.table_z = float(table_z) + float(table_margin)
        self.inter_margin = float(inter_arm_margin)
        self.alpha_gain = float(alpha_gain)
        u_max = qdot_max * np.ones(2 * N_DOF)
        super().__init__(n=2 * N_DOF, m=2 * N_DOF, u_min=-u_max, u_max=u_max)

    def f(self, z, *a, **k):
        return jnp.zeros(self.n)

    def g(self, z, *a, **k):
        return jnp.eye(self.n)

    def P(self, z, u_des, *a, **k):
        return jnp.eye(self.n)

    def q(self, z, u_des, *a, **k):
        return -jnp.asarray(u_des)

    def _relaxed_h(self, q, robot):
        lo = jnp.asarray(robot.joint_lower_limits)
        hi = jnp.asarray(robot.joint_upper_limits)
        h_joint = jnp.concatenate([hi - q, q - lo])
        dense = robot.link_collision_data(q)
        h_table = dense[:, 2] - dense[:, 3] - self.table_z
        return jnp.concatenate([h_joint, h_table])

    def h_1(self, z, **kwargs):
        qL, qR = z[:N_DOF], z[N_DOF:]
        hL = self._relaxed_h(qL, self.left)
        hR = self._relaxed_h(qR, self.right)

        colL = self.left.link_collision_data(qL)
        colR = self.right.link_collision_data(qR)
        pL = colL[:, :3] + jnp.asarray(self.bL)
        pR = colR[:, :3] + jnp.asarray(self.bR)
        rL = colL[:, 3]
        rR = colR[:, 3]
        d = jnp.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
        h_inter = (d - (rL[:, None] + rR[None, :]) - self.inter_margin).reshape(-1)

        return jnp.concatenate([hL, hR, h_inter])

    def alpha(self, h):
        return self.alpha_gain * h


def dual_go_home(env, cbf, dt: float, qdot_max: float, home: np.ndarray,
                  mode: str = "live", kp: float = HOMING_KP,
                  max_steps: int = HOMING_MAX_STEPS, tol: float = HOMING_TOL) -> bool:
    """12-DOF analogue of robot_ops.homing.go_home, filtered by DualHomingConfig."""
    print(f"[dual_home] easing BOTH arms to {np.round(home, 3).tolist()} under "
          f"relaxed filter (limits+table x2 + inter-arm), kp={kp}, "
          f"cap {max_steps} steps, mode={mode}...")
    if mode != "dry" and hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    brain = joint_space_p_controller(home, kp=kp, qdot_clip=qdot_max)

    step = 0
    err = float("inf")
    while step < max_steps:
        q = np.asarray(env.get_joint_state(), float)
        err = float(np.max(np.abs(home - q)))
        if mode != "dry" and err < tol:
            break

        qdot_des = np.asarray(brain(q), float)
        qdot_safe = np.asarray(cbf.safety_filter(q, qdot_des), float)

        if mode == "live":
            env.apply_control(qdot_safe)
        elif mode == "hold":
            env.apply_control(np.zeros(2 * N_DOF))
        # dry: read-only, no apply_control call at all

        if step % 100 == 0:
            defl = float(np.linalg.norm(qdot_safe - qdot_des))
            print(f"  step {step:4d}  max_err={err:.3f} rad  "
                  f"|qdot_safe|={np.linalg.norm(qdot_safe):.3f}  deflection={defl:.3f}")

        if mode != "dry":
            time.sleep(dt)
        step += 1
        if mode == "dry" and step >= 20:
            break  # dry: enough steps to confirm sign/shape, not a full 12 s wait

    if mode != "dry" and hasattr(env, "reset_setpoint"):
        env.reset_setpoint()

    if mode == "dry":
        print(f"[dual_home] dry run complete ({step} steps printed, no motion sent).")
        return True

    residual = home - np.asarray(env.get_joint_state(), float)
    err = float(np.max(np.abs(residual)))
    if err < tol:
        print(f"[dual_home] BOTH arms reached home (max err {err:.3f} rad) in {step} steps.")
        return True

    stalled = int(np.argmax(np.abs(residual)))
    arm = "L" if stalled < N_DOF else "R"
    print(f"[dual_home] WARNING: stopped {err:.3f} rad short after {step} steps.")
    print(f"[dual_home]   per-joint residual (home - actual): "
          f"{np.round(residual, 3).tolist()} rad")
    print(f"[dual_home]   most-stalled joint: {arm}j{stalled % N_DOF + 1} "
          f"(residual {residual[stalled]:+.3f} rad)")
    return False


class _NullCtx:
    """dry mode: nothing was ever enabled or commanded, so there is nothing
    for SafeSession to hold on exit."""

    def __init__(self, env):
        self.env = env

    def __enter__(self):
        return self.env

    def __exit__(self, exc_type, exc, tb):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--can-left", default=None, help=CAN_HELP_LEFT)
    ap.add_argument("--can-right", default=None, help=CAN_HELP_RIGHT)
    ap.add_argument("--base-sep", type=float, default=0.32,
                    help="center-to-center base separation [m]. Default 0.32 = "
                         "the MEASURED physical rig (2026-07-16), same convention "
                         "as run_dual_filtered.py: left at +sep/2 y, right at -sep/2 y.")
    ap.add_argument("--dt", type=float, default=config.SMOOTH_DT)
    ap.add_argument("--qdot_max", type=float, default=0.2,
                    help="rad/s, all 12 joints (matches robot_ops home's default)")
    ap.add_argument("--alpha_gain", type=float, default=10.0)
    ap.add_argument("--mode", choices=["dry", "hold", "live"], default="dry",
                    help="reality ladder: dry = no enable/no motion; "
                         "hold = enabled, commands hold; live = the real thing")
    ap.add_argument("--yes", action="store_true",
                    help="scripted use: skip the gated_enable prompt")
    args = ap.parse_args()
    apply_to_args(args)

    print(f"[dual_home] preflight: LEFT={args.can_left}  RIGHT={args.can_right}")
    for label, port in (("LEFT", args.can_left), ("RIGHT", args.can_right)):
        report = run_preflight(port)
        print(f"  {label} ({port}): {report.summary()}")
        if not report.ok:
            print(f"[dual_home] preflight FAILED on {label} ({port}); aborting.")
            return 1

    offset_left = (0.0, +args.base_sep / 2.0, 0.0)
    offset_right = (0.0, -args.base_sep / 2.0, 0.0)
    print(f"[dual_home] base separation {args.base_sep:.3f} m -> "
          f"left {offset_left}, right {offset_right}")

    print("[dual_home] building relaxed dual-homing filter "
          "(limits+table x2 + inter-arm), JIT...")
    left = load_piper(with_collision=True)
    # Right arm's camera bracket is bolted 180° opposite the left's (physical
    # rig fact, confirmed at home pose 2026-07-21) — use the mirrored spheres.
    right = load_piper(with_collision=True, zed_mirrored=True)
    cfg = DualHomingConfig(left, right, offset_left, offset_right,
                           qdot_max=args.qdot_max, alpha_gain=args.alpha_gain)
    cbf = CBF.from_config(cfg)
    home = np.concatenate([HOME_POSE_OPEN, HOME_POSE_OPEN])
    _ = np.asarray(cbf.safety_filter(jnp.asarray(home), jnp.zeros(2 * N_DOF)))  # JIT warmup

    env = make_dual_env("real", can_port_left=args.can_left, can_port_right=args.can_right,
                        dt=args.dt, qdot_max=args.qdot_max)

    session = SafeSession(env) if args.mode != "dry" else _NullCtx(env)
    ok = False
    with session:
        if args.mode in ("hold", "live"):
            if not gated_enable(env, auto_yes=args.yes):
                print("[dual_home] enable aborted; exiting.")
                return 1
        if args.mode == "live":
            try:
                input("\n*** BOTH arms will MOVE to the open HOME pose TOGETHER. "
                      "Enter to proceed (Ctrl-C aborts)... ")
            except (KeyboardInterrupt, EOFError):
                print("\n[dual_home] aborted; holding.")
                return 1

        ok = dual_go_home(env, cbf, dt=args.dt, qdot_max=args.qdot_max,
                          home=home, mode=args.mode)

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
