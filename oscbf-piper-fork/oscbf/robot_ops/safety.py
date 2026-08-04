"""MOTION-ADJACENT module: the ONLY place env.enable() may be called from.

Three pieces of safety plumbing, used by every entry point:

  gated_enable(env)  - the H5 fix, structurally enforced: a reset (which
                       depowers the arm -> it SAGS) can never fire unprompted.
  SafeSession        - hold-on-exit context manager: any exit path (normal,
                       Ctrl-C, crash) ends with env.hold(), never a drop.
  check_health(env)  - periodic in-loop probe for motor errors / collision
                       status / control-mode dropout.

Static invariant (checked in CI-by-grep): `.enable(` appears in this package
ONLY inside this module.
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Any

import numpy as np

log = logging.getLogger("robot_ops.safety")


def gated_enable(env: Any, auto_yes: bool = False) -> bool:
    """Ensure the arm is enabled, gating any drop-causing reset behind an
    explicit operator confirmation.

    Returns True if the arm ended up enabled, False if the operator aborted.

    * If env.is_ready() -> the enable is a no-op (NO power-cycle, NO drop);
      it is performed immediately and announced as such.
    * Otherwise the enable WILL reset the arm: it briefly depowers and sags
      under gravity. The operator must type 'yes' (not just Enter).
    * auto_yes=True skips the prompt for scripted use, but prints an
      unmissable banner and a 3-second countdown first.
    """
    if env.is_ready():
        print("[safety] arm already enabled + CAN_COMMAND: enabling is a "
              "no-op (NO reset, NO drop).")
        env.enable()
        return True

    q = np.round(np.asarray(env.get_joint_state(), float), 4)
    # Loud raw prints on purpose - this is the one drop-causing operation.
    print("\n" + "#" * 64)
    print("# ARM IS NOT ENABLED. Enabling will RESET it:")
    print("#   the arm briefly DEPOWERS and will SAG/DROP under gravity.")
    print("#   Put it in a safe, compact, SUPPORTED pose NOW.")
    print(f"#   current q = {q.tolist()}")
    print("#" * 64)

    if auto_yes:
        print("!! auto_yes: RESET + ENABLE in 3 seconds (Ctrl-C to abort) !!")
        try:
            for i in (3, 2, 1):
                print(f"!!   {i} ...")
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("[safety] aborted during countdown; arm left untouched.")
            return False
    else:
        try:
            answer = input("Type 'yes' to RESET + enable (anything else aborts): ")
        except (KeyboardInterrupt, EOFError):
            print("\n[safety] aborted; arm left untouched (not enabled).")
            return False
        # EXACT match, deliberately (2026-08-04). The prompt above asks for
        # 'yes' in lower case; the check used to be `.strip().lower()`, which
        # silently also accepted "YES"/"Yes". For the one gate that stands
        # between a keypress and both arms depowering, the accepted input
        # should be exactly what the prompt asked for — a confirmation gate
        # that is looser than it looks is the wrong kind of surprise.
        # NOTE: __main__.py:250, dual_enable.py:120 and dual_off.py:177 still
        # use `.strip().lower()`; they were left alone to keep this change to
        # the single gate it was scoped to. See the GUI report.
        if answer.strip() != "yes":
            print("[safety] not confirmed; arm left untouched (not enabled).")
            return False

    try:
        env.enable()
    except TimeoutError:
        # Firmware 1.6.x: motors enable but a single-shot MotionCtrl_2 never
        # flips ctrl_mode to CAN_COMMAND, so piper_control's reset_arm() times
        # out (seen 2026-07-07). AgileX's own demos STREAM the mode switch
        # alongside motion frames; try that before giving up.
        print("[safety] reset_arm timed out (ctrl_mode stuck in STANDBY?).")
        if not _streamed_enable_recovery(env):
            print("[safety] streamed enable also failed. Press the PHYSICAL "
                  "mode button on the arm's base, then rerun this command.")
            return False
        print("[safety] streamed enable succeeded (ctrl_mode=CAN_COMMAND).")
    return True


def _streamed_enable_recovery(env: Any, duration_s: float = 6.0,
                              hz: float = 50.0) -> bool:
    """Firmware-1.6 fallback: the AgileX-canonical STREAMED enable.

    Streams, every cycle: mode switch (MotionCtrl_2 CAN_COMMAND/JOINT) +
    motor enable + JointCtrl at the CURRENT measured pose, until is_ready().
    Commanding measured == hold in place, and it overwrites any stale
    firmware setpoint (no snap-back). Only called from gated_enable, after
    the operator has already confirmed the reset.
    """
    from piper_control import piper_interface as pi

    robot = env.robot
    q = list(robot.get_joint_positions())
    print(f"[safety] trying STREAMED enable for up to {duration_s:.0f} s "
          f"(mode switch + enable + hold-at-measured @ {hz:.0f} Hz)...")
    try:
        robot.set_emergency_stop(pi.EmergencyStop.RESUME)
    except Exception as e:
        log.warning("resume before streamed enable failed: %s", e)

    dt = 1.0 / hz
    deadline = time.time() + duration_s
    while time.time() < deadline:
        try:
            robot.set_arm_mode(
                speed=100,
                move_mode=pi.MoveMode.JOINT,
                ctrl_mode=pi.ControlMode.CAN_COMMAND,
                arm_controller=pi.ArmController.POSITION_VELOCITY,
            )
            robot.enable_arm()
            robot.command_joint_positions(q)
        except Exception as e:
            log.warning("streamed enable frame failed: %s", e)
        if env.is_ready():
            break
        time.sleep(dt)

    if not env.is_ready():
        return False

    # Finish what PiperRealEnv.enable() would have done after reset_arm.
    try:
        robot.set_collision_protection([env.collision_protection_level] * 6)
        print(f"[safety]   collision protection level "
              f"{env.collision_protection_level} on all joints")
    except Exception as e:
        log.warning("set_collision_protection after recovery failed: %s", e)
    env._enabled = True
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    return True


def check_health(env: Any) -> list[str]:
    """Probe the arm for trouble; returns a list of problem strings (empty =
    healthy). READ-ONLY; safe to call every ~200 loop steps."""
    problems: list[str] = []
    robot = getattr(env, "robot", None)
    if robot is None:
        return problems  # sim env: nothing to probe

    try:
        from piper_control import piper_interface

        errors = robot.get_motor_errors()
        if any(errors):
            bad = [i for i, e in enumerate(errors) if e]
            problems.append(f"motor driver errors on joints {bad}")

        status = robot.arm_status
        if status == piper_interface.ArmStatus.COLLISION:
            problems.append("firmware reports COLLISION")
        elif status != piper_interface.ArmStatus.NORMAL:
            problems.append(f"arm status {status.name}")

        if robot.control_mode != piper_interface.ControlMode.CAN_COMMAND:
            problems.append(
                f"control mode dropped to {robot.control_mode.name} "
                f"(commands are being ignored)")
    except Exception as e:  # a failed probe is itself a finding, not a crash
        problems.append(f"health probe failed: {e}")
    return problems


class SafeSession:
    """Context manager guaranteeing hold-on-exit for a real env.

    On ANY exit - normal completion, KeyboardInterrupt, or crash - it calls
    env.hold() (freeze in place, stays powered), logs the arm's health, and
    does not re-raise past cleanup: the arm ends up holding and the process
    exits cleanly. KeyboardInterrupt is treated as a normal stop; any other
    exception is logged with its traceback before being suppressed.

    Never calls enable() or power_off().
    """

    def __init__(self, env: Any):
        self.env = env
        self.interrupted = False
        self.failed = False

    def __enter__(self) -> Any:
        return self.env

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is KeyboardInterrupt:
            self.interrupted = True
            print("\n[safety] interrupted - holding position (arm stays powered).")
        elif exc_type is not None:
            self.failed = True
            print(f"\n[safety] {exc_type.__name__}: {exc} - holding position.")
            log.error("session error:\n%s",
                      "".join(traceback.format_exception(exc_type, exc, tb)))

        try:
            if hasattr(self.env, "hold"):
                self.env.hold()
        except Exception as e:
            # Hold failing is the worst case; shout, but still finish cleanup.
            print(f"[safety] *** hold-on-exit FAILED: {e} *** "
                  f"support the arm / use the e-stop.")

        for problem in check_health(self.env):
            print(f"[safety] post-run health: {problem}")

        return True  # never re-raise past cleanup; arm is holding
