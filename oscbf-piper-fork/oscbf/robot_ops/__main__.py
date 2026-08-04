"""The one CLI for operating the real Piper:  python -m oscbf.robot_ops <cmd>

Commands (motion classification):
  connect  READ-ONLY*   bring the CAN bus up (*runs sudo `ip link` via
                        piper_connect; no arm interaction beyond the bus)
  status   READ-ONLY    preflight report; exit code 0 = ready
  mirror   READ-ONLY    live digital twin in PyBullet
  enable   MOTION-RISK  gated reset+enable, leaves arm holding
  home     MOTION       gated enable, then filtered move to HOME_POSE_OPEN
  jog      MOTION       gated enable, then filtered move of ONE joint
  off      MOTION       park compact, confirm, then POWER OFF (arm relaxes)
  run      MOTION(real) demo loops; --backend sim (default) is SIM-ONLY

Every real-motion path: preflight -> safety.gated_enable (the ONLY enable
call site) -> SafeSession (hold on any exit).
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np

from oscbf.robot_ops import config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # Third-party import noise (jax backend probing) stays out of operator
    # output unless --verbose is given.
    if not verbose:
        logging.getLogger("jax").setLevel(logging.WARNING)


# ------------------------------------------------------------------ commands
def cmd_connect(args) -> int:
    """Find + activate CAN adapters (the sudo `ip link` step). Idempotent."""
    from piper_control import piper_connect

    ports = piper_connect.find_ports()
    print(f"[connect] found ports: {ports or 'NONE'}")
    if not ports:
        print("[connect] no USB-CAN adapter detected. Plug it in and check "
              "`ip -br link show type can`.")
        return 1
    piper_connect.activate(ports)  # skips already-configured interfaces
    active = piper_connect.active_ports()
    print(f"[connect] active ports: {active}")
    return 0 if active else 1


def cmd_status(args) -> int:
    """READ-ONLY preflight; exit code usable in scripts (0 = ready)."""
    from oscbf.robot_ops.preflight import run_preflight

    report = run_preflight(args.can_port)
    print(report.summary())
    if args.verbose and report.status_text:
        print("\n" + report.status_text)
    return 0 if report.ok else 1


def cmd_mirror(args) -> int:
    from oscbf.robot_ops.mirror import run_mirror

    return run_mirror(args.can_port, rate_hz=args.rate)


def _make_real_env(args):
    from oscbf.sim_to_real.env_factory import make_env

    return make_env("real", can_port=args.can_port, qdot_max=args.qdot_max, dt=args.dt)


def _preflight_or_die(args) -> bool:
    from oscbf.robot_ops.preflight import run_preflight

    report = run_preflight(args.can_port)
    print(report.summary())
    return report.ok


def cmd_enable(args) -> int:
    """Preflight -> gated enable -> hold -> exit (leaves arm ready)."""
    from oscbf.robot_ops.safety import gated_enable

    if not _preflight_or_die(args):
        return 1
    env = _make_real_env(args)
    if not gated_enable(env, auto_yes=args.yes):
        return 1
    env.hold()
    print("[enable] arm enabled and holding. Subsequent commands will see "
          "is_ready()=True and skip the reset (no drop).")
    print("[enable] NOTE: if the firmware watchdog disables the arm after "
          "this process exits (handoff H8), just run `enable` again.")
    return 0


def cmd_home(args) -> int:
    """Preflight -> gated enable -> filtered homing to HOME_POSE_OPEN -> hold."""
    from oscbf.core.manipulator import load_piper
    from oscbf.robot_ops.barriers import build_homing_cbf
    from oscbf.robot_ops.homing import HOME_POSE_OPEN, go_home
    from oscbf.robot_ops.safety import SafeSession, gated_enable

    if not _preflight_or_die(args):
        return 1

    print("[home] building relaxed homing filter (JIT)...")
    robot = load_piper(with_collision=True)
    cbf_home = build_homing_cbf(robot, args.qdot_max, warmup_q=HOME_POSE_OPEN)

    env = _make_real_env(args)
    if not gated_enable(env, auto_yes=args.yes):
        return 1
    try:
        input("\n*** arm will MOVE to the open HOME pose. Enter to proceed "
              "(Ctrl-C aborts)... ")
    except (KeyboardInterrupt, EOFError):
        print("\n[home] aborted; holding.")
        env.hold()
        return 1
    with SafeSession(env):
        go_home(env, cbf_home, dt=args.dt, qdot_max=args.qdot_max,
                is_real=True)
    return 0


def cmd_jog(args) -> int:
    """Preflight -> gated enable -> filtered move of ONE joint -> hold.

    Reuses the same relaxed homing filter + go_home loop as `home`, just with
    a target that only differs from the CURRENT pose in one joint - the other
    five stay wherever they are (target[j] = q[j] for j != args.joint).
    """
    from oscbf.core.manipulator import load_piper
    from oscbf.robot_ops.barriers import build_homing_cbf
    from oscbf.robot_ops.homing import HOMING_KP, HOMING_MAX_STEPS, HOMING_TOL, go_home
    from oscbf.robot_ops.safety import SafeSession, gated_enable

    if args.to is None and args.to_deg is None:
        print("[jog] must pass --to (rad) or --to-deg (deg)")
        return 1

    if not _preflight_or_die(args):
        return 1

    print("[jog] building relaxed homing filter (JIT)...")
    robot = load_piper(with_collision=True)
    cbf_home = build_homing_cbf(robot, args.qdot_max)

    env = _make_real_env(args)
    if not gated_enable(env, auto_yes=args.yes):
        return 1

    q0 = np.asarray(env.get_joint_state(), float)
    joint_idx = args.joint - 1
    to_rad = np.radians(args.to_deg) if args.to_deg is not None else args.to
    lo, hi = robot.joint_lower_limits[joint_idx], robot.joint_upper_limits[joint_idx]
    # (B5) consumer #3: per-arm soft clamp, resolved from this port's ADAPTER
    # SERIAL so it follows the arm across canN reshuffles. Tighter than the URDF
    # where a physical obstruction was measured (LEFT j6 vs the ZED cable).
    overrides = config.joint_limit_override_for_port(getattr(args, "can_port", None))
    lo_arr, hi_arr = config.apply_limit_override(
        robot.joint_lower_limits, robot.joint_upper_limits, overrides,
        label=f"({args.can_port})", verbose=bool(overrides))
    lo_c, hi_c = float(lo_arr[joint_idx]), float(hi_arr[joint_idx])
    if not (lo_c <= to_rad <= hi_c):
        clamped = (lo_c, hi_c) != (float(lo), float(hi))
        why = ("soft clamp for THIS arm (physical resistance measured inside "
               "the firmware window)" if clamped else "URDF limit")
        print(f"[jog] REFUSING: j{args.joint} target {to_rad:+.3f} rad is outside "
              f"the {why} [{lo_c:+.3f}, {hi_c:+.3f}] rad.")
        if clamped:
            print(f"[jog]   (URDF alone would allow [{lo:+.3f}, {hi:+.3f}])")
        env.hold()
        return 1

    target = q0.copy()
    target[joint_idx] = to_rad
    print(f"[jog] current q = {np.round(q0, 3).tolist()}")
    print(f"[jog] target: j{args.joint} {q0[joint_idx]:+.3f} -> {to_rad:+.3f} rad "
          f"(other 5 joints held at their current values)")

    try:
        input(f"\n*** arm will MOVE joint {args.joint} only. Enter to proceed "
              "(Ctrl-C aborts)... ")
    except (KeyboardInterrupt, EOFError):
        print("\n[jog] aborted; holding.")
        env.hold()
        return 1

    with SafeSession(env):
        go_home(env, cbf_home, dt=args.dt, qdot_max=args.qdot_max, home=target,
                kp=HOMING_KP, max_steps=HOMING_MAX_STEPS, tol=HOMING_TOL,
                is_real=True)
    return 0


def cmd_off(args) -> int:
    """Park near the compact rest pose (relaxed filter), confirm, POWER OFF.

    The ONLY sanctioned depower path. The arm relaxes onto its rest from a
    compact, low pose instead of dropping from wherever it happened to be.
    """
    from oscbf.core.manipulator import load_piper
    from oscbf.robot_ops.barriers import build_homing_cbf
    from oscbf.robot_ops.homing import REST_POSE_COMPACT, go_home
    from oscbf.robot_ops.safety import SafeSession, gated_enable

    if not _preflight_or_die(args):
        return 1

    print("[off] building relaxed parking filter (JIT)...")
    robot = load_piper(with_collision=True)
    cbf_home = build_homing_cbf(robot, args.qdot_max,
                                warmup_q=REST_POSE_COMPACT)

    env = _make_real_env(args)
    if not gated_enable(env, auto_yes=args.yes):
        # Not enabled and operator declined the reset: nothing to park.
        print("[off] arm not enabled; nothing to power off safely. If it is "
              "already limp, it is already 'off'.")
        return 1
    try:
        input("\n*** arm will MOVE to the compact rest pose. Enter to "
              "proceed (Ctrl-C aborts)... ")
    except (KeyboardInterrupt, EOFError):
        print("\n[off] aborted; holding.")
        env.hold()
        return 1
    with SafeSession(env):
        go_home(env, cbf_home, dt=args.dt, qdot_max=args.qdot_max,
                home=REST_POSE_COMPACT, tol=0.05, is_real=True)

    print("\n" + "#" * 64)
    print("# POWER OFF: the arm will depower and settle under gravity from")
    print("# the rest pose. Make sure that is acceptable / it is supported.")
    print("#" * 64)
    try:
        answer = input("Type 'yes' to POWER OFF (anything else keeps holding): ")
    except (KeyboardInterrupt, EOFError):
        answer = ""
    if answer.strip().lower() != "yes":
        print("[off] not confirmed; arm keeps holding.")
        return 1
    env.power_off()
    return 0


def cmd_run(args) -> int:
    from oscbf.robot_ops import runners

    if args.demo == "smooth":
        return runners.run_smooth(args)
    return runners.run_random(args)


# ------------------------------------------------------------------- parsing
def _add_common_hw_args(p: argparse.ArgumentParser, dt: float,
                        qdot_max: float) -> None:
    p.add_argument("--can-port", default=config.CAN_PORT_DEFAULT)
    p.add_argument("--dt", type=float, default=dt, help="loop period (s)")
    p.add_argument("--qdot_max", type=float, default=qdot_max,
                   help="per-joint velocity clamp AND QP bound (rad/s)")
    p.add_argument("--yes", action="store_true",
                   help="scripted use: skip the reset prompt (loud banner + "
                        "3 s countdown instead)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m oscbf.robot_ops",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--verbose", action="store_true", help="DEBUG logging")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("connect", help="bring the CAN bus up (sudo)")
    p.set_defaults(func=cmd_connect)

    p = sub.add_parser("status", help="READ-ONLY preflight report")
    p.add_argument("--can-port", default=config.CAN_PORT_DEFAULT)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("mirror", help="READ-ONLY digital twin")
    p.add_argument("--can-port", default=config.CAN_PORT_DEFAULT)
    p.add_argument("--rate", type=float, default=50.0, help="mirror Hz")
    p.set_defaults(func=cmd_mirror)

    p = sub.add_parser("enable", help="gated reset+enable, leave holding")
    _add_common_hw_args(p, dt=config.RANDOM_DT, qdot_max=config.RANDOM_QDOT_MAX)
    p.set_defaults(func=cmd_enable)

    p = sub.add_parser("home", help="gated enable + filtered move to open HOME")
    _add_common_hw_args(p, dt=config.SMOOTH_DT, qdot_max=0.2)
    p.set_defaults(func=cmd_home)

    p = sub.add_parser("jog", help="gated enable + filtered move of ONE joint")
    p.add_argument("--joint", type=int, required=True, choices=[1, 2, 3, 4, 5, 6],
                   help="1-indexed joint to move (j6 = wrist roll, nearest the gripper)")
    target_group = p.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--to", type=float, help="target position, radians")
    target_group.add_argument("--to-deg", type=float, help="target position, degrees")
    _add_common_hw_args(p, dt=config.SMOOTH_DT, qdot_max=0.15)
    p.set_defaults(func=cmd_jog)

    p = sub.add_parser("off", help="park compact, confirm, POWER OFF")
    _add_common_hw_args(p, dt=config.SMOOTH_DT, qdot_max=0.2)
    p.set_defaults(func=cmd_off)

    p = sub.add_parser("run", help="demo loops (sim default)")
    run_sub = p.add_subparsers(dest="demo", required=True)

    ps = run_sub.add_parser("smooth", help="min-jerk waypoints + accel limit")
    ps.add_argument("--backend", choices=["sim", "real"], default="sim")
    ps.add_argument("--brain", choices=["waypoint", "ou"], default="waypoint")
    ps.add_argument("--steps", type=int, default=4000)
    ps.add_argument("--accel_max", type=float, default=config.SMOOTH_ACCEL_MAX)
    ps.add_argument("--sigma", type=float, default=config.SMOOTH_SIGMA)
    ps.add_argument("--seg_time", type=float, default=config.SMOOTH_SEG_TIME)
    ps.add_argument("--seed", type=int, default=None)
    ps.add_argument("--home-first", action="store_true")
    ps.add_argument("--log", default=None, help="npz output path")
    ps.add_argument("--no-gui", action="store_true", help="headless sim")
    _add_common_hw_args(ps, dt=config.SMOOTH_DT,
                        qdot_max=config.SMOOTH_QDOT_MAX)
    ps.set_defaults(func=cmd_run)

    pr = run_sub.add_parser("random", help="OU brain, full barriers, alpha=4h")
    pr.add_argument("--backend", choices=["sim", "real"], default="sim")
    pr.add_argument("--steps", type=int, default=2000)
    pr.add_argument("--sigma", type=float, default=config.RANDOM_SIGMA)
    pr.add_argument("--objective", choices=["task", "identity"],
                    default="task")
    pr.add_argument("--seed", type=int, default=None)
    pr.add_argument("--home-first", action="store_true")
    pr.add_argument("--log", default=None, help="npz output path")
    pr.add_argument("--no-gui", action="store_true", help="headless sim")
    _add_common_hw_args(pr, dt=config.RANDOM_DT,
                        qdot_max=config.RANDOM_QDOT_MAX)
    pr.set_defaults(func=cmd_run)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
