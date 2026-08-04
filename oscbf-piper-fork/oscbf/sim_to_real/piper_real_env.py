"""Real-hardware backend for the AgileX Piper, OSCBF-compatible. (v2)

Mirrors the simulation env interface so the SAME control loop runs in sim
and on hardware - only the backend object changes:

    sim:   env = PiperVelocityControlEnv(...)
    real:  env = PiperRealEnv(...)

Both expose get_joint_state() and apply_control(), so the nominal controller
and the OSCBF safety filter (Layers 1 & 2) are identical across sim and real.

================================ SAFETY ===================================
*** disable_arm() CUTS POWER. The arm DROPS under gravity if unsupported. ***

Therefore this wrapper NEVER auto-disables on exit. On normal exit, on error,
and in the context manager, it HOLDS POSITION (stays enabled, commands the
current joint angles) so a crash freezes the arm in place rather than dropping
it. Powering off is a separate, explicit, clearly-warned power_off() call.
===========================================================================

DESIGN
------
* State is POSITION ONLY (q, 6-DOF, radians). The velocity OSCBF uses z=[q];
  it never reads qdot. (Hardware qdot readout is unreliable; position is solid.)
* No direct velocity command exists. apply_control integrates velocity to a
  position target: q_cmd = clip(q + clip(qdot_safe)*dt, q_min, q_max), then
  command_joint_positions. Uses POSITION_VELOCITY arm controller + JOINT mode.
* Safety layers: NaN guard, velocity clamp, position clamp, hardware collision
  protection, plus hold-on-exit (never drop).

CORRECTED ENABLE SEQUENCE
-------------------------
enable() delegates to piper_init.reset_arm(), the library's tested path:
  disable -> enable (with MotionCtrl_2 CAN_COMMAND mode-switch) -> verify
  control_mode == CAN_COMMAND, with retries that handle teach-mode exit.
A naive enable_arm() alone MISSES the MotionCtrl_2 mode-switch, which would
leave the arm enabled but ignoring position commands.
"""

from __future__ import annotations

import time
import numpy as np

from piper_control import piper_interface
from piper_control import piper_init


class PiperRealEnv:
    def __init__(
        self,
        can_port: str = "can0",
        qdot_max=0.3,                       # rad/s - CONSERVATIVE for first motion
        dt: float = 0.01,                   # 100 Hz
        q_min=None,
        q_max=None,
        collision_protection_level: int = 3,
        installation_pos=None,              # e.g. ArmInstallationPos.UPRIGHT
        verbose: bool = True,
    ):
        self.verbose = verbose
        self._enabled = False
        self.dt = float(dt)
        self.collision_protection_level = int(collision_protection_level)
        self.qdot_max = np.broadcast_to(np.asarray(qdot_max, float), (6,)).copy()
        self._installation_pos = installation_pos

        if self.verbose:
            print(f"[PiperRealEnv] connecting on {can_port} (read-only, no motion)...")
        self.robot = piper_interface.PiperInterface(can_port=can_port)

        if installation_pos is not None:
            try:
                self.robot.set_installation_pos(installation_pos)
                if self.verbose:
                    print(f"[PiperRealEnv]   installation pos set to {installation_pos}")
            except Exception as e:
                if self.verbose:
                    print(f"[PiperRealEnv]   set_installation_pos failed: {e}")

        for _ in range(10):
            self.robot.get_joint_positions()

        if q_min is None or q_max is None:
            qmn, qmx = self._default_joint_limits()
            self.q_min = qmn if q_min is None else np.asarray(q_min, float)
            self.q_max = qmx if q_max is None else np.asarray(q_max, float)
        else:
            self.q_min = np.asarray(q_min, float)
            self.q_max = np.asarray(q_max, float)

        # Expand limits to include the ACTUAL current pose. After a sag/reset,
        # a joint can rest slightly outside the URDF limits (e.g. joint2 at
        # -0.03 vs q_min=0.0). Without this, the position clamp in
        # apply_control would "correct" it on the first command - an
        # unintended nudge. Wherever the arm physically is counts as reachable.
        q_actual = np.asarray(self.robot.get_joint_positions(), float)
        self.q_min = np.minimum(self.q_min, q_actual - 0.01)
        self.q_max = np.maximum(self.q_max, q_actual + 0.01)

        self._last_q = q_actual.copy()
        self._last_t = time.perf_counter()

        # Persistent command setpoint for apply_control (see its docstring).
        # None = anchor to measured q on first apply_control call.
        self._q_setpoint = None
        # Max distance (rad) the setpoint may lead the measured position.
        self.setpoint_leash = 0.05

        if self.verbose:
            q0 = self.get_joint_state()
            print(f"[PiperRealEnv] connected. current q = {np.round(q0, 4)}")
            print(f"[PiperRealEnv] qdot_max = {self.qdot_max}, dt = {self.dt} "
                  f"({1/self.dt:.0f} Hz)")
            print(f"[PiperRealEnv] joint limits: "
                  f"min={np.round(self.q_min,2)} max={np.round(self.q_max,2)}")
            print(f"[PiperRealEnv] arm is NOT enabled. Call .enable() before motion.")
            print(f"[PiperRealEnv] NOTE: disable cuts power (arm drops). Use hold()/")
            print(f"[PiperRealEnv]       the context manager to freeze safely instead.")

    @staticmethod
    def _default_joint_limits():
        try:
            from oscbf.core.manipulator import load_piper
            r = load_piper(with_collision=False)
            return (np.asarray(r.joint_lower_limits, float),
                    np.asarray(r.joint_upper_limits, float))
        except Exception:
            qmx = np.array([2.62, 3.14, 0.0, 1.74, 1.22, 2.09])
            qmn = np.array([-2.62, 0.0, -2.97, -1.74, -1.22, -2.09])
            return qmn, qmx

    def get_joint_state(self) -> np.ndarray:
        """Return q (6,), radians. The OSCBF velocity-CBF state z=[q]."""
        return np.asarray(self.robot.get_joint_positions(), dtype=float)

    def estimated_velocity(self) -> np.ndarray:
        """Finite-difference qdot for LOGGING ONLY (hardware qdot unreliable)."""
        q = np.asarray(self.robot.get_joint_positions(), float)
        t = time.perf_counter()
        dt = max(t - self._last_t, 1e-6)
        qdot = (q - self._last_q) / dt
        self._last_q, self._last_t = q, t
        return qdot

    def apply_control(self, qdot_safe, dt=None) -> np.ndarray:
        """Integrate safe joint velocity into a persistent SETPOINT and command it.

        IMPORTANT: integrates a setpoint state, NOT the measured position.
        Integrating from measured q (q_cmd = q_meas + qdot*dt) collapses into a
        ~10x-slow creep on real hardware: the arm tracks with lag, so each new
        command is computed from a lagging position and never gets ahead of the
        arm. The setpoint advances at the true commanded velocity; the arm
        follows it with a small constant lag.

        A leash clamps the setpoint to within setpoint_leash rad of the measured
        position, so if the arm is ever physically blocked the setpoint cannot
        run far ahead (which would cause a lunge on release).
        """
        if dt is None:
            dt = self.dt
        qdot_safe = np.asarray(qdot_safe, dtype=float).reshape(-1)

        if not np.all(np.isfinite(qdot_safe)):
            if self.verbose:
                print("[PiperRealEnv] WARNING: non-finite qdot_safe; holding.")
            qdot_safe = np.zeros(6)

        qdot_safe = np.clip(qdot_safe, -self.qdot_max, self.qdot_max)

        q_meas = np.asarray(self.robot.get_joint_positions(), float)

        # Initialize / re-anchor the setpoint on first use
        if self._q_setpoint is None:
            self._q_setpoint = q_meas.copy()

        # Integrate the setpoint at the commanded velocity
        self._q_setpoint = self._q_setpoint + qdot_safe * dt

        # Leash: never let the setpoint run more than setpoint_leash ahead of
        # the real arm (protects against lunges if the arm is blocked)
        self._q_setpoint = np.clip(
            self._q_setpoint,
            q_meas - self.setpoint_leash,
            q_meas + self.setpoint_leash,
        )

        # Joint-limit backstop
        self._q_setpoint = np.clip(self._q_setpoint, self.q_min, self.q_max)

        self.robot.command_joint_positions(self._q_setpoint.tolist())
        return self._q_setpoint.copy()

    def reset_setpoint(self):
        """Re-anchor the command setpoint to the current measured position.

        Call after any externally-caused motion (manual repositioning, e-stop,
        re-enable) so the next apply_control doesn't jump from a stale setpoint.
        """
        self._q_setpoint = np.asarray(self.robot.get_joint_positions(), float)

    def is_ready(self) -> bool:
        """True if the arm is already enabled AND in CAN_COMMAND mode.

        When this is True, enable() can skip reset_arm() entirely - which means
        NO power-cycle and NO drop. This is what makes it safe to (re-)run
        control scripts without dropping the arm each time.
        """
        try:
            return bool(
                self.robot.is_arm_enabled()
                and self.robot.control_mode
                == piper_interface.ControlMode.CAN_COMMAND
            )
        except Exception:
            return False

    def enable(self, force_reset: bool = False):
        """Ensure the arm is enabled + in CAN_COMMAND mode.

        If the arm is ALREADY enabled and in CAN_COMMAND mode, this does
        NOTHING (no reset, no drop) - so re-running control scripts is safe.
        Only when the arm is not ready (or force_reset=True) does it call
        piper_init.reset_arm(), which DOES power-cycle (brief drop/sag).

        POSITION_VELOCITY controller + JOINT move mode matches the
        velocity->position command path. reset_arm() includes the MotionCtrl_2
        mode-switch and retries that handle teach-mode exit.

        WARNING: when a reset IS performed, the arm briefly depowers and will
        sag/drop under gravity. Reset from a compact/supported pose.
        """
        if self.is_ready() and not force_reset:
            self._enabled = True
            if self.verbose:
                print("[PiperRealEnv] arm already enabled + CAN_COMMAND; "
                      "skipping reset (NO drop).")
            return

        if self.verbose:
            print("[PiperRealEnv] resetting via piper_init.reset_arm() ...")
            print("[PiperRealEnv]   *** arm briefly depowers - WILL sag/drop ***")
        piper_init.reset_arm(
            self.robot,
            arm_controller=piper_interface.ArmController.POSITION_VELOCITY,
            move_mode=piper_interface.MoveMode.JOINT,
        )

        try:
            self.robot.set_collision_protection(
                [self.collision_protection_level] * 6
            )
            if self.verbose:
                print(f"[PiperRealEnv]   collision protection level "
                      f"{self.collision_protection_level} on all joints")
        except Exception as e:
            if self.verbose:
                print(f"[PiperRealEnv]   set_collision_protection skipped: {e}")

        try:
            ok = self.robot.is_arm_enabled()
            cm = getattr(self.robot, "control_mode", "?")
            if self.verbose:
                print(f"[PiperRealEnv]   is_arm_enabled={ok}  control_mode={cm}")
        except Exception:
            pass

        self._enabled = True
        if self.verbose:
            print("[PiperRealEnv] arm ENABLED and in CAN command mode.")

    def hold(self):
        """Freeze the arm in place: stay enabled, command current position.

        SAFE resting state - the arm holds against gravity and does NOT drop.
        Use this instead of power_off() when you want to stop motion.

        A cached SDK read may be zero-filled or contain only one CAN feedback
        frame group immediately after a reset.  Never turn such a read into a
        position command: that would command a real arm toward an invented
        pose.  This transition-time read is intentionally settled; the normal
        control loop remains responsible for its high-rate reads.
        """
        if not self._enabled:
            if self.verbose:
                print("[PiperRealEnv] hold() called but arm not enabled; no-op.")
            return
        from oscbf.robot_ops.telemetry import read_joint_positions_settled

        q = read_joint_positions_settled(
            self.robot, port=getattr(self.robot, "can_port", None))
        self.robot.command_joint_positions(q.tolist())
        self._q_setpoint = q.copy()  # re-anchor so next loop starts from here
        if self.verbose:
            print(f"[PiperRealEnv] holding position at q={np.round(q,4)}")

    def emergency_stop(self):
        """Hardware emergency stop."""
        try:
            self.robot.set_emergency_stop()
            self._enabled = False
            print("[PiperRealEnv] EMERGENCY STOP triggered.")
        except Exception as e:
            print(f"[PiperRealEnv] emergency_stop error: {e}")

    def power_off(self):
        """Explicitly power down the arm. *** THE ARM WILL DROP. ***

        Only call when the arm is physically supported or safe to fall. This is
        the only path that cuts power; exit/crash paths use hold().
        """
        print("[PiperRealEnv] *** POWERING OFF - ARM WILL DROP IF UNSUPPORTED ***")
        try:
            piper_init.disable_arm(self.robot)
            self._enabled = False
            print("[PiperRealEnv] arm powered off.")
        except Exception as e:
            print(f"[PiperRealEnv] power_off error: {e}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # SAFE EXIT = HOLD, never power off (which would drop the arm)
        if exc_type is not None:
            print(f"[PiperRealEnv] exiting due to {exc_type.__name__}: {exc}")
            print("[PiperRealEnv] holding position (NOT powering off).")
        try:
            self.hold()
        except Exception as e:
            print(f"[PiperRealEnv] hold-on-exit failed: {e}")
        return False


def _readonly_selftest():
    print("=" * 60)
    print("PiperRealEnv v2 read-only self-test (NO MOTION, arm NOT enabled)")
    print("=" * 60)
    env = PiperRealEnv(verbose=True)

    print("\nReading joint state 10x (arm should be at rest)...")
    for i in range(10):
        q = env.get_joint_state()
        print(f"  [{i}] q = {np.round(q, 4)}")
        time.sleep(0.1)

    print("\nTiming 1000 get_joint_state() calls through the wrapper...")
    t0 = time.perf_counter()
    for _ in range(1000):
        env.get_joint_state()
    dt = (time.perf_counter() - t0) / 1000
    print(f"  {dt*1e3:.4f} ms per read  ->  {1/dt:.0f} Hz")

    print("\nNOTE: apply_control()/enable() NOT called. The arm did not move.")


if __name__ == "__main__":
    _readonly_selftest()
