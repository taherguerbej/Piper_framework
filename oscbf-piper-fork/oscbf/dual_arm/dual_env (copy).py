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
        verbose: bool = True,
    ):
        import pybullet as p
        import pybullet_data
        from oscbf.assets import ASSETS_DIR

        self.p = p
        self.dt = float(dt)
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

        if self.verbose:
            print(f"[DualSimPiperEnv] PyBullet up | velocity control | "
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


def make_dual_env(backend="sim", **kwargs):
    """Factory mirroring make_env. 'real' will load DualPiperRealEnv later."""
    if backend == "sim":
        return DualSimPiperEnv(**kwargs)
    elif backend == "real":
        raise NotImplementedError(
            "DualPiperRealEnv (two CAN buses) not built yet - sim first.")
    raise ValueError(f"unknown backend '{backend}'")
