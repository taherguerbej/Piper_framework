"""Dual-arm PyBullet env - the 12-DOF plug for two Pipers.

Mirrors SimPiperEnv's contract, but for TWO arms at once:

    q = env.get_joint_state()       # (12,) = concat(q_left, q_right), radians
    env.apply_control(qdot_safe)    # (12,) joint velocity command
    env.step()                      # advance the sim
    env.hold()                      # stop both arms

Base offsets follow piper_dual_arm.py: left at (0,-0.15,0), right at (0,+0.15,0),
both +x-facing, 30 cm apart. This is sim-only for now; a DualPiperRealEnv with
two CAN buses will mirror this same 12-DOF plug for the physical arms.
"""

from __future__ import annotations

import numpy as np

# Base offsets in world frame (match the Genesis dual-arm demo)
OFFSET_LEFT  = (0.0, -0.15, 0.0)
OFFSET_RIGHT = (0.0, +0.15, 0.0)
N_DOF = 6


class DualSimPiperEnv:
    """Two Pipers in one PyBullet scene, exposing a single 12-DOF plug."""

    def __init__(
        self,
        q_init_left=(-0.1281, -0.0224, -0.0673, 0.0, 0.262, -0.5089),
        q_init_right=(0.1281, 0.0224, 0.0673, 0.0, -0.262, 0.5089),
        offset_left=OFFSET_LEFT,
        offset_right=OFFSET_RIGHT,
        dt: float = 0.01,
        qdot_max=0.3,
        gui: bool = True,
        mirror: bool = False,   # display-only digital twin (see set_mirror_q)
        verbose: bool = True,
    ):
        import pybullet as p
        import pybullet_data
        from oscbf.assets import ASSETS_DIR

        self.p = p
        self.dt = float(dt)
        self.mirror = bool(mirror)
        self.verbose = verbose
        self.offset_left = np.asarray(offset_left, float)
        self.offset_right = np.asarray(offset_right, float)
        # qdot_max broadcast over 12 joints
        self.qdot_max = np.broadcast_to(np.asarray(qdot_max, float), (2 * N_DOF,)).copy()

        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.dt)
        p.loadURDF("plane.urdf")

        urdf = str(ASSETS_DIR / "piper" / "piper.urdf")
        self.robot_left = p.loadURDF(urdf, basePosition=list(offset_left),
                                     useFixedBase=True)
        self.robot_right = p.loadURDF(urdf, basePosition=list(offset_right),
                                      useFixedBase=True)

        # Revolute joints for each arm (first 6)
        self.joints_left = self._revolute_joints(self.robot_left)
        self.joints_right = self._revolute_joints(self.robot_right)

        # Joint limits (same URDF, identical for both) - (6,)
        infos = [p.getJointInfo(self.robot_left, j) for j in self.joints_left]
        self.q_min = np.array([i[8] for i in infos], float)
        self.q_max = np.array([i[9] for i in infos], float)

        # Initialize poses
        for j, q in zip(self.joints_left, np.asarray(q_init_left, float)):
            p.resetJointState(self.robot_left, j, float(q))
        for j, q in zip(self.joints_right, np.asarray(q_init_right, float)):
            p.resetJointState(self.robot_right, j, float(q))

        # Wrist-mounted ZED cameras — one per arm, both using the LEFT optical
        # frame (single monocular per arm, not stereo).
        from oscbf.dual_arm.zed_render import ZedCamera
        self.cam_left = ZedCamera(p, self.robot_left,
                                  frame="zed_left_camera_frame_optical")
        self.cam_right = ZedCamera(p, self.robot_right,
                                   frame="zed_left_camera_frame_optical")

        if self.mirror:
            # Display only: kill dynamics influence; states are set externally
            # (same pattern as SimPiperEnv's mirror mode).
            for body, joints in ((self.robot_left, self.joints_left),
                                 (self.robot_right, self.joints_right)):
                for j in joints:
                    p.setJointMotorControl2(body, j, p.VELOCITY_CONTROL,
                                            targetVelocity=0, force=0)

        if self.verbose:
            mode = "MIRROR (display-only twin)" if self.mirror else "velocity control"
            print(f"[DualSimPiperEnv] PyBullet up | {mode} | "
                  f"dt={self.dt} ({1/self.dt:.0f} Hz) | qdot_max={self.qdot_max[0]}")
            print(f"[DualSimPiperEnv] left base {tuple(self.offset_left)}, "
                  f"right base {tuple(self.offset_right)}")
            print(f"[DualSimPiperEnv] joint limits: min={np.round(self.q_min,2)} "
                  f"max={np.round(self.q_max,2)}")

    def _revolute_joints(self, body):
        ids = []
        for j in range(self.p.getNumJoints(body)):
            if self.p.getJointInfo(body, j)[2] == self.p.JOINT_REVOLUTE:
                ids.append(j)
        assert len(ids) >= N_DOF, f"expected >={N_DOF} revolute joints, found {len(ids)}"
        return ids[:N_DOF]

    # ------------------------------------------------------------- the plug
    def get_joint_state(self) -> np.ndarray:
        """(12,) = concat(q_left, q_right), radians."""
        sL = self.p.getJointStates(self.robot_left, self.joints_left)
        sR = self.p.getJointStates(self.robot_right, self.joints_right)
        qL = np.array([s[0] for s in sL], float)
        qR = np.array([s[0] for s in sR], float)
        return np.concatenate([qL, qR])

    def apply_control(self, qdot_safe, dt=None) -> np.ndarray:
        """(12,) joint velocity command -> both arms."""
        if self.mirror:
            return np.zeros(2 * N_DOF)  # twin ignores commands
        qdot = np.asarray(qdot_safe, float).reshape(-1)
        if qdot.shape[0] != 2 * N_DOF:
            raise ValueError(f"expected (12,) command, got {qdot.shape}")
        if not np.all(np.isfinite(qdot)):
            qdot = np.zeros(2 * N_DOF)
        qdot = np.clip(qdot, -self.qdot_max, self.qdot_max)
        self.p.setJointMotorControlArray(
            self.robot_left, self.joints_left, self.p.VELOCITY_CONTROL,
            targetVelocities=qdot[:N_DOF].tolist(), forces=[50.0] * N_DOF)
        self.p.setJointMotorControlArray(
            self.robot_right, self.joints_right, self.p.VELOCITY_CONTROL,
            targetVelocities=qdot[N_DOF:].tolist(), forces=[50.0] * N_DOF)
        return qdot

    def step(self):
        self.p.stepSimulation()

    def hold(self):
        self.apply_control(np.zeros(2 * N_DOF))

    def get_camera_obs(self):
        rgb_l, depth_l = self.cam_left.grab()
        rgb_r, depth_r = self.cam_right.grab()
        return {"left": (rgb_l, depth_l), "right": (rgb_r, depth_r)}

    # ----------------------------------------------------- digital twin hook
    def set_mirror_q(self, q):
        """Push externally-read joint states (12,) into the display (mirror mode)."""
        q = np.asarray(q, float).reshape(-1)
        for j, qi in zip(self.joints_left, q[:N_DOF]):
            self.p.resetJointState(self.robot_left, j, float(qi))
        for j, qi in zip(self.joints_right, q[N_DOF:]):
            self.p.resetJointState(self.robot_right, j, float(qi))


class DualPiperRealEnv:
    """Two PiperRealEnv backends (one per CAN bus), exposing the same 12-DOF
    plug as DualSimPiperEnv:

        q = env.get_joint_state()       # (12,) = concat(q_left, q_right), radians
        env.apply_control(qdot_safe)    # (12,) joint velocity command
        env.hold()                      # freeze both arms in place

    Left/right CAN ports default to None, meaning "resolve from the adapters'
    USB serials" (oscbf/dual_arm/can_ports.py). canN names are assigned by USB
    enumeration order and are NOT stable across reboots/replugs, so there is no
    safe hardcoded default - a wrong guess drives the wrong arm. Pass both
    explicitly to override. Also exposes the gated-enable interface
    (is_ready/enable) so oscbf.robot_ops.safety.gated_enable / SafeSession work
    on this env unmodified, treating "ready"/"enabled" as BOTH arms ready.

    NOTE: nothing here knows about the other arm's geometry - each PiperRealEnv
    only clamps its own joint limits. Inter-arm collision safety comes ONLY
    from running DualPiperFullConfig's safety_filter upstream of apply_control
    (see dual_arm/dual_config.py); this class does not add its own.
    """

    def __init__(
        self,
        can_port_left: str | None = None,
        can_port_right: str | None = None,
        qdot_max=0.3,
        dt: float = 0.01,
        collision_protection_level: int = 3,
        verbose: bool = True,
    ):
        from oscbf.sim_to_real.piper_real_env import PiperRealEnv
        from oscbf.dual_arm.can_ports import resolve_can_ports

        can_port_left, can_port_right = resolve_can_ports(
            can_port_left, can_port_right, verbose=verbose)

        self.dt = float(dt)
        self.verbose = verbose
        self.qdot_max = np.broadcast_to(np.asarray(qdot_max, float), (2 * N_DOF,)).copy()

        if self.verbose:
            print(f"[DualPiperRealEnv] connecting LEFT on {can_port_left} ...")
        self.left = PiperRealEnv(
            can_port=can_port_left, qdot_max=qdot_max, dt=dt,
            collision_protection_level=collision_protection_level, verbose=verbose,
        )
        if self.verbose:
            print(f"[DualPiperRealEnv] connecting RIGHT on {can_port_right} ...")
        self.right = PiperRealEnv(
            can_port=can_port_right, qdot_max=qdot_max, dt=dt,
            collision_protection_level=collision_protection_level, verbose=verbose,
        )

        # (B5) Per-arm soft joint-limit override, applied at the WRAPPER
        # boundary: PiperRealEnv lives in the sim_to_real archive, so its
        # instance limits are tightened here rather than editing that file.
        # This is consumer #1 of three (setpoint clip); the CBF barrier and
        # jog refusal are the others. Keyed by adapter serial, never canN.
        from oscbf.robot_ops.config import (
            joint_limit_override_for_port, apply_limit_override,
        )

        for arm_env, port, label in ((self.left, can_port_left, "LEFT"),
                                     (self.right, can_port_right, "RIGHT")):
            ov = joint_limit_override_for_port(port)
            if ov:
                arm_env.q_min, arm_env.q_max = apply_limit_override(
                    arm_env.q_min, arm_env.q_max, ov,
                    label=f"{label} ({port})", verbose=verbose)

        # Telemetry gate: refuse to hand out a pose until BOTH arms have
        # actually settled. PiperRealEnv lives in the sim_to_real archive and
        # does its own ineffective warm-up loop, so the guard goes here at the
        # wrapper boundary (VERIFICATION_findings.md, A1).
        from oscbf.robot_ops.telemetry import read_dual_positions_settled

        qL, qR = read_dual_positions_settled(
            self.left.robot, self.right.robot,
            port_left=can_port_left, port_right=can_port_right)
        if self.verbose:
            print(f"[DualPiperRealEnv] telemetry settled — "
                  f"LEFT q = {np.round(qL, 4)}")
            print(f"[DualPiperRealEnv] telemetry settled — "
                  f"RIGHT q = {np.round(qR, 4)}")

        self._enabled = False

    # ------------------------------------------------------------- the plug
    def get_joint_state(self) -> np.ndarray:
        """(12,) = concat(q_left, q_right), radians."""
        return np.concatenate([self.left.get_joint_state(), self.right.get_joint_state()])

    def estimated_velocity(self) -> np.ndarray:
        """(12,) finite-difference qdot for LOGGING/OBS ONLY - hardware qdot
        readout is unreliable (see piper_real_env.py); this is a best-effort
        proxy, not a validated measurement."""
        return np.concatenate([self.left.estimated_velocity(), self.right.estimated_velocity()])

    def apply_control(self, qdot_safe, dt=None) -> np.ndarray:
        """(12,) joint velocity command -> both arms, each through its own
        setpoint-leash integrator."""
        qdot = np.asarray(qdot_safe, float).reshape(-1)
        if qdot.shape[0] != 2 * N_DOF:
            raise ValueError(f"expected (12,) command, got {qdot.shape}")
        qL = self.left.apply_control(qdot[:N_DOF], dt=dt)
        qR = self.right.apply_control(qdot[N_DOF:], dt=dt)
        return np.concatenate([qL, qR])

    # ------------------------------------------------------- gated-enable glue
    def is_ready(self) -> bool:
        return self.left.is_ready() and self.right.is_ready()

    def enable(self, force_reset: bool = False):
        self.left.enable(force_reset=force_reset)
        self.right.enable(force_reset=force_reset)
        self._enabled = self.left._enabled and self.right._enabled

    def hold(self):
        self.left.hold()
        self.right.hold()

    def reset_setpoint(self):
        self.left.reset_setpoint()
        self.right.reset_setpoint()

    def emergency_stop(self):
        self.left.emergency_stop()
        self.right.emergency_stop()

    def power_off(self):
        self.left.power_off()
        self.right.power_off()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            print(f"[DualPiperRealEnv] exiting due to {exc_type.__name__}: {exc}")
            print("[DualPiperRealEnv] holding both arms (NOT powering off).")
        try:
            self.hold()
        except Exception as e:
            print(f"[DualPiperRealEnv] hold-on-exit failed: {e}")
        return False


def make_dual_env(backend="sim", **kwargs):
    """Factory mirroring make_env. 'real' -> DualPiperRealEnv (two CAN buses)."""
    if backend == "sim":
        return DualSimPiperEnv(**kwargs)
    elif backend == "real":
        return DualPiperRealEnv(**kwargs)
    raise ValueError(f"unknown backend '{backend}'")
