"""Real-hardware backend for the AgileX Piper, OSCBF-compatible.

Mirrors the simulation env interface so the SAME control loop runs in sim
and on hardware - only the backend object changes:

    sim:   env = PiperVelocityControlEnv(...)
    real:  env = PiperRealEnv(...)

Both expose get_joint_state() and apply_control(), so the nominal controller
and the OSCBF safety filter (Layers 1 & 2) are byte-for-byte identical.

DESIGN NOTES
------------
* State is POSITION ONLY (q, 6-DOF, radians). The kinematic/velocity OSCBF
  uses z = [q]; it never reads qdot. This is fortunate because the hardware
  get_joint_velocities() readout was measured to be unreliable (random
  ~0.5 rad/s spikes while the arm is provably at rest). Position is rock
  solid. If you need qdot for logging, use estimated_velocity() which
  finite-differences position.

* The interface has NO direct joint-velocity command. OSCBF outputs a safe
  joint velocity qdot_safe; apply_control() integrates it to a position
  target (q_cmd = q + qdot_safe * dt) and sends command_joint_positions.
  This is the standard "velocity control on a position interface" bridge.

* SAFETY ARCHITECTURE (defense in depth):
    1. Velocity clamp   - qdot_safe clipped to +/- qdot_max before integration
    2. Position clamp   - q_cmd clipped to URDF joint limits as a backstop
    3. NaN guard        - if the QP returns NaN, command zero velocity (hold)
    4. Hardware collision protection - set in enable(), the arm's own firmware
       backstop, independent of all software safety
  Plus: construction does NOT enable the arm (no motion on object creation),
  and the context manager disables the arm on exit even if the loop crashes.

VERIFY BEFORE FIRST MOTION
--------------------------
The enable()/mode sequence below uses enable_arm(). Cross-check it against
your known-good safe_slow_move.py - if that script does extra mode setup
(set_arm_mode, clear_joint_errors, etc.) before commanding, mirror it here.
Do NOT run a closed loop until read-only testing + a tiny single-step motion
have both passed.
"""

from __future__ import annotations

import time
import numpy as np

from piper_control import piper_interface


class PiperRealEnv:
    def __init__(
        self,
        can_port: str = "can0",
        qdot_max=0.3,                 # rad/s - CONSERVATIVE for first motion
        dt: float = 0.01,             # 100 Hz; matches measured loop headroom
        q_min=None,                   # defaults to URDF limits if None
        q_max=None,
        collision_protection_level: int = 3,   # 0..8, hardware backstop
        verbose: bool = True,
    ):
        self.verbose = verbose
        self._enabled = False
        self.dt = float(dt)
        self.collision_protection_level = int(collision_protection_level)

        # Velocity clamp (per-joint or scalar)
        self.qdot_max = np.broadcast_to(np.asarray(qdot_max, dtype=float), (6,)).copy()

        if self.verbose:
            print(f"[PiperRealEnv] connecting on {can_port} (read-only, no motion)...")
        self.robot = piper_interface.PiperInterface(can_port=can_port)

        # Warm up cached reads
        for _ in range(10):
            self.robot.get_joint_positions()

        # Joint-limit backstop. Try to pull from the OSCBF manipulator's URDF
        # limits; fall back to provided / generous defaults.
        if q_min is None or q_max is None:
            qmn, qmx = self._default_joint_limits()
            self.q_min = qmn if q_min is None else np.asarray(q_min, float)
            self.q_max = qmx if q_max is None else np.asarray(q_max, float)
        else:
            self.q_min = np.asarray(q_min, float)
            self.q_max = np.asarray(q_max, float)

        # For finite-difference velocity estimate (logging only)
        self._last_q = np.asarray(self.robot.get_joint_positions(), float)
        self._last_t = time.perf_counter()

        if self.verbose:
            q0 = self.get_joint_state()
            print(f"[PiperRealEnv] connected. current q = {np.round(q0, 4)}")
            print(f"[PiperRealEnv] qdot_max = {self.qdot_max}, dt = {self.dt} "
                  f"({1/self.dt:.0f} Hz)")
            print(f"[PiperRealEnv] joint limits: "
                  f"min={np.round(self.q_min,2)} max={np.round(self.q_max,2)}")
            print(f"[PiperRealEnv] arm is NOT enabled. Call .enable() before motion.")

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
            # Generous AgileX-ish fallback (radians)
            qmx = np.array([2.6, 3.14, 0.0, 1.8, 1.2, 2.0])
            qmn = np.array([-2.6, 0.0, -2.9, -1.8, -1.2, -2.0])
            return qmn, qmx

    # ------------------------------------------------------------ sim-API: read
    def get_joint_state(self) -> np.ndarray:
        """Return q (6,), radians. This is the OSCBF velocity-CBF state z=[q]."""
        return np.asarray(self.robot.get_joint_positions(), dtype=float)

    def estimated_velocity(self) -> np.ndarray:
        """Finite-difference qdot for LOGGING ONLY (hardware qdot is unreliable)."""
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

        Returns the commanded q_cmd (useful for logging). Does nothing harmful
        if the arm is not enabled (the command simply won't move a disabled arm),
        but you should enable() first for real motion.
        """
        if dt is None:
            dt = self.dt

        qdot_safe = np.asarray(qdot_safe, dtype=float).reshape(-1)

        # Layer 3: NaN guard - a failed QP must not send garbage
        if not np.all(np.isfinite(qdot_safe)):
            if self.verbose:
                print("[PiperRealEnv] WARNING: non-finite qdot_safe; holding position.")
            qdot_safe = np.zeros(6)

        # Layer 1: velocity clamp
        qdot_safe = np.clip(qdot_safe, -self.qdot_max, self.qdot_max)

        # Integrate to position target
        q = np.asarray(self.robot.get_joint_positions(), float)
        q_cmd = q + qdot_safe * dt

        # Layer 2: position clamp (URDF limit backstop)
        q_cmd = np.clip(q_cmd, self.q_min, self.q_max)

        self.robot.command_joint_positions(q_cmd.tolist())
        return q_cmd

    # ----------------------------------------------------------- lifecycle
    def enable(self):
        """Enable the arm for motion + set hardware collision protection.

        VERIFY this sequence against your working safe_slow_move.py. If that
        script sets a mode or clears errors before commanding, mirror it here.
        """
        if self.verbose:
            print("[PiperRealEnv] ENABLING arm (it will hold position and "
                  "respond to commands)...")
        # Clear any latched motor errors first (no-op if none)
        try:
            self.robot.clear_joint_errors()
        except Exception as e:
            if self.verbose:
                print(f"[PiperRealEnv]   clear_joint_errors skipped: {e}")

        # Enable
        self.robot.enable_arm()

        # Hardware collision protection backstop
        try:
            self.robot.set_collision_protection(
                [self.collision_protection_level] * 6
            )
            if self.verbose:
                print(f"[PiperRealEnv]   collision protection set to "
                      f"level {self.collision_protection_level} on all joints")
        except Exception as e:
            if self.verbose:
                print(f"[PiperRealEnv]   set_collision_protection skipped/failed: {e}")
                print(f"[PiperRealEnv]   (check its signature; continuing without it)")

        # Confirm enabled
        try:
            ok = self.robot.is_arm_enabled()
            if self.verbose:
                print(f"[PiperRealEnv]   is_arm_enabled() = {ok}")
        except Exception:
            pass

        self._enabled = True
        if self.verbose:
            print("[PiperRealEnv] arm ENABLED.")

    def disable(self):
        """Disable the arm (joints go passive). Always safe to call."""
        try:
            self.robot.disable_arm()
            self._enabled = False
            if self.verbose:
                print("[PiperRealEnv] arm disabled.")
        except Exception as e:
            print(f"[PiperRealEnv] disable_arm error: {e}")

    def emergency_stop(self):
        """Trigger the hardware emergency stop."""
        try:
            self.robot.set_emergency_stop()
            self._enabled = False
            print("[PiperRealEnv] EMERGENCY STOP triggered.")
        except Exception as e:
            print(f"[PiperRealEnv] emergency_stop error: {e}")

    def safe_shutdown(self):
        self.disable()

    # ---------------------------------------------------------- context manager
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # Always leave the arm safe, even if the loop crashed
        if exc_type is not None:
            print(f"[PiperRealEnv] exiting due to {exc_type.__name__}: {exc}")
        self.safe_shutdown()
        return False  # don't suppress exceptions


# --------------------------------------------------------------------------- #
#  Read-only self-test: NO enable, NO motion. Confirms the wrapper reads state
#  through the same API the control loop will use, and times it.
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

    print("\nTiming 1000 get_joint_state() calls through the wrapper...")
    t0 = time.perf_counter()
    for _ in range(1000):
        env.get_joint_state()
    dt = (time.perf_counter() - t0) / 1000
    print(f"  {dt*1e3:.4f} ms per read  ->  {1/dt:.0f} Hz")

    print("\nNOTE: apply_control() was NOT called. The arm did not move.")
    print("Next step: enable() + a single tiny commanded step, e-stop ready.")


if __name__ == "__main__":
    _readonly_selftest()
