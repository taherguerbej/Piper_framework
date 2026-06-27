"""Real-hardware backend for the AgileX Piper, OSCBF-compatible.  (v2)

Changes from v1 (all verified against piper_control source + project findings):
  * enable():        now uses piper_init.enable_arm() — retry-enable PLUS the
                     MotionCtrl_2(CAN_COMMAND, JOINT, speed, POSITION_VELOCITY)
                     mode switch. Bare PiperInterface.enable_arm() can leave
                     joints "enabled but torqueless" (the broken-init failure
                     mode found in June testing).
  * safe_shutdown(): now HOLDS position instead of disabling. piper_control's
                     own docstring: "WARNING: This powers down the arm and it
                     will drop if not supported." Power-off is only ever
                     explicit, via .disable().
  * gripper:         enable_gripper() in enable(); set_gripper(open) wraps
                     command_gripper(position [m, total opening 0..0.07],
                     effort [N·m, 0..2]).

Interface (mirrors the sim env so the control loop is backend-agnostic):
    get_joint_state() -> q (6,) rad        apply_control(qdot_safe) -> q_cmd
    set_gripper(open: bool)                enable() / disable() / emergency_stop()

SAFETY LAYERS (defense in depth):
    1. Velocity clamp   - qdot clipped to ± qdot_max before integration
    2. Position clamp   - q_cmd clipped to URDF joint limits
    3. NaN guard        - non-finite qdot => hold (zero velocity)
    4. Hardware collision protection - firmware backstop, set in enable()
    5. Crash exit       - HOLD position (powered), never silent power-off
"""

from __future__ import annotations

import time
import numpy as np

from piper_control import piper_interface
from piper_control import piper_init

# Gripper command constants (hardware units: TOTAL opening in meters)
GRIPPER_OPEN_M = 0.07    # full 70 mm stroke
GRIPPER_CLOSE_M = 0.0
GRIPPER_EFFORT = 1.0     # N·m, conservative (max 2.0)


class PiperRealEnv:
    def __init__(
        self,
        can_port: str = "can0",
        qdot_max=0.3,                 # rad/s - CONSERVATIVE for first motion
        dt: float = 0.01,             # 100 Hz
        q_min=None,
        q_max=None,
        collision_protection_level: int = 3,   # 0..8, hardware backstop
        verbose: bool = True,
    ):
        self.verbose = verbose
        self._enabled = False
        self.dt = float(dt)
        self.collision_protection_level = int(collision_protection_level)
        self.qdot_max = np.broadcast_to(np.asarray(qdot_max, dtype=float), (6,)).copy()

        if self.verbose:
            print(f"[PiperRealEnv] connecting on {can_port} (read-only, no motion)...")
        self.robot = piper_interface.PiperInterface(can_port=can_port)

        for _ in range(10):  # warm up cached reads
            self.robot.get_joint_positions()

        if q_min is None or q_max is None:
            qmn, qmx = self._default_joint_limits()
            self.q_min = qmn if q_min is None else np.asarray(q_min, float)
            self.q_max = qmx if q_max is None else np.asarray(q_max, float)
        else:
            self.q_min = np.asarray(q_min, float)
            self.q_max = np.asarray(q_max, float)

        self._last_q = np.asarray(self.robot.get_joint_positions(), float)
        self._last_t = time.perf_counter()
        self._gripper_open_state: bool | None = None

        if self.verbose:
            q0 = self.get_joint_state()
            print(f"[PiperRealEnv] connected. current q = {np.round(q0, 4)}")
            print(f"[PiperRealEnv] qdot_max = {self.qdot_max}, dt = {self.dt} "
                  f"({1/self.dt:.0f} Hz)")
            print(f"[PiperRealEnv] joint limits: "
                  f"min={np.round(self.q_min,2)} max={np.round(self.q_max,2)}")
            print("[PiperRealEnv] arm is NOT enabled. Call .enable() before motion.")

    # ----------------------------------------------------------------- limits
    @staticmethod
    def _default_joint_limits():
        """Pull URDF joint limits from the OSCBF Piper model, else fall back."""
        try:
            from oscbf.core.manipulator import load_piper
            r = load_piper(with_collision=False)
            return (np.asarray(r.joint_lower_limits, float),
                    np.asarray(r.joint_upper_limits, float))
        except Exception:
            qmx = np.array([2.6, 3.14, 0.0, 1.8, 1.2, 2.0])
            qmn = np.array([-2.6, 0.0, -2.9, -1.8, -1.2, -2.0])
            return qmn, qmx

    # ------------------------------------------------------------ sim-API: read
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

    # --------------------------------------------------------- sim-API: command
    def apply_control(self, qdot_safe, dt: float | None = None) -> np.ndarray:
        """Integrate a safe joint velocity to a position target and command it.

        q_cmd = clip(q + clip(qdot_safe) * dt, q_min, q_max)
        """
        if dt is None:
            dt = self.dt

        qdot_safe = np.asarray(qdot_safe, dtype=float).reshape(-1)

        # Layer 3: NaN guard
        if not np.all(np.isfinite(qdot_safe)):
            if self.verbose:
                print("[PiperRealEnv] WARNING: non-finite qdot_safe; holding position.")
            qdot_safe = np.zeros(6)

        # Layer 1: velocity clamp
        qdot_safe = np.clip(qdot_safe, -self.qdot_max, self.qdot_max)

        q = np.asarray(self.robot.get_joint_positions(), float)
        q_cmd = q + qdot_safe * dt

        # Layer 2: position clamp
        q_cmd = np.clip(q_cmd, self.q_min, self.q_max)

        self.robot.command_joint_positions(q_cmd.tolist())
        return q_cmd

    # --------------------------------------------------------------- gripper
    def set_gripper(self, open_: bool, effort: float = GRIPPER_EFFORT):
        """Binary gripper command. Position is TOTAL opening in meters (0..0.07).

        Cheap to call repeatedly, but the deploy loop should call it only on
        state transitions to keep CAN traffic down.
        """
        position = GRIPPER_OPEN_M if open_ else GRIPPER_CLOSE_M
        self.robot.command_gripper(position=position, effort=float(effort))
        if self.verbose and self._gripper_open_state != open_:
            print(f"[PiperRealEnv] gripper -> {'OPEN' if open_ else 'CLOSE'}")
        self._gripper_open_state = open_

    def get_gripper_state(self):
        return self.robot.get_gripper_state()

    # ----------------------------------------------------------- lifecycle
    def enable(self):
        """Enable arm + gripper using the verified piper_init sequence.

        piper_init.enable_arm() = retry-enable + MotionCtrl_2(CAN_COMMAND,
        JOINT, speed, POSITION_VELOCITY). The mode switch is the step that
        bare enable_arm() misses (joints look enabled but apply no torque).
        """
        if self.verbose:
            print("[PiperRealEnv] ENABLING arm (verified piper_init sequence)...")

        try:
            self.robot.clear_joint_errors()
        except Exception as e:
            if self.verbose:
                print(f"[PiperRealEnv]   clear_joint_errors skipped: {e}")

        # Full enable: retry loop + CAN_COMMAND mode switch (blocking, ~seconds)
        piper_init.enable_arm(
            self.robot,
            arm_controller=piper_interface.ArmController.POSITION_VELOCITY,
            move_mode=piper_interface.MoveMode.JOINT,
        )

        # Gripper
        try:
            piper_init.enable_gripper(self.robot)
            if self.verbose:
                print("[PiperRealEnv]   gripper enabled")
        except Exception as e:
            print(f"[PiperRealEnv]   enable_gripper failed: {e}")

        # Layer 4: firmware collision protection backstop
        try:
            self.robot.set_collision_protection(
                [self.collision_protection_level] * 6
            )
            if self.verbose:
                print(f"[PiperRealEnv]   collision protection level "
                      f"{self.collision_protection_level} on all joints")
        except Exception as e:
            print(f"[PiperRealEnv]   set_collision_protection skipped: {e}")

        ok = self.robot.is_arm_enabled()
        if not ok:
            raise RuntimeError(
                "[PiperRealEnv] enable sequence finished but is_arm_enabled() "
                "is False. If coming out of teach mode, a manual .disable() + "
                ".enable() cycle may be needed (SUPPORT THE ARM during disable)."
            )

        self._enabled = True
        if self.verbose:
            print("[PiperRealEnv] arm ENABLED (CAN_COMMAND mode active).")

    def disable(self):
        """EXPLICIT power-off. THE ARM WILL DROP if not supported or parked low."""
        try:
            print("[PiperRealEnv] POWERING OFF — support the arm!")
            self.robot.disable_arm()
            self._enabled = False
            print("[PiperRealEnv] arm disabled (passive).")
        except Exception as e:
            print(f"[PiperRealEnv] disable_arm error: {e}")

    def emergency_stop(self):
        try:
            self.robot.set_emergency_stop()
            self._enabled = False
            print("[PiperRealEnv] EMERGENCY STOP triggered.")
        except Exception as e:
            print(f"[PiperRealEnv] emergency_stop error: {e}")

    def safe_shutdown(self):
        """Crash-safe exit: HOLD position, keep power. NEVER silently disable —
        disable_arm() cuts motor power and the arm physically drops (verified
        on hardware AND warned in piper_control's own docstrings)."""
        try:
            if self._enabled:
                q = self.get_joint_state()
                self.robot.command_joint_positions(q.tolist())
                print("[PiperRealEnv] exit: arm HOLDING position (still powered).")
                print("[PiperRealEnv] to power off: park low / support the arm, "
                      "then call .disable() explicitly.")
            else:
                print("[PiperRealEnv] exit: arm was never enabled; nothing to do.")
        except Exception as e:
            print(f"[PiperRealEnv] safe_shutdown error: {e}")

    # ---------------------------------------------------------- context manager
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            print(f"[PiperRealEnv] exiting due to {exc_type.__name__}: {exc}")
        self.safe_shutdown()
        return False


# --------------------------------------------------------------------------- #
#  Read-only self-test: NO enable, NO motion.
# --------------------------------------------------------------------------- #
def _readonly_selftest():
    print("=" * 60)
    print("PiperRealEnv read-only self-test (NO MOTION, arm NOT enabled)")
    print("=" * 60)
    env = PiperRealEnv(verbose=True)

    print("\nReading joint state 10x (arm should be at rest)...")
    for i in range(10):
        q = env.get_joint_state()
        print(f"  [{i}] q = {np.round(q, 4)}")
        time.sleep(0.1)

    print("\nTiming 1000 get_joint_state() calls...")
    t0 = time.perf_counter()
    for _ in range(1000):
        env.get_joint_state()
    dt = (time.perf_counter() - t0) / 1000
    print(f"  {dt*1e3:.4f} ms per read  ->  {1/dt:.0f} Hz")

    print("\nGripper state (read-only):", env.get_gripper_state())
    print("\nNOTE: no motion commands were sent.")


if __name__ == "__main__":
    _readonly_selftest()
