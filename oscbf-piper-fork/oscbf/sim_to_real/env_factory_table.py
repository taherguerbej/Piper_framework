"""The sim/real plug: one factory, two interchangeable backends.

    env = make_env("sim")    -> SimPiperEnv   (PyBullet, true velocity control)
    env = make_env("real")   -> PiperRealEnv  (CAN, setpoint-integrated velocity)

Both expose the SAME two-function plug:
    q = env.get_joint_state()      # (6,) radians
    env.apply_control(qdot_safe)   # joint velocity command
plus step() (no-op on real) and hold().

SimPiperEnv also supports mirror mode (set_mirror_q) for the hardware->sim
digital twin: an external reader pushes real joint states in, PyBullet just
displays them - no dynamics, no commands.
"""

from __future__ import annotations

import numpy as np


def make_env(backend: str = "sim", **kwargs):
    """Create a Piper env. backend: 'sim' (PyBullet) or 'real' (CAN)."""
    if backend == "sim":
        return SimPiperEnv(**kwargs)
    elif backend == "real":
        from oscbf.sim_to_real.piper_real_env import PiperRealEnv
        return PiperRealEnv(**kwargs)
    raise ValueError(f"unknown backend '{backend}' (use 'sim' or 'real')")


class SimPiperEnv:
    """Minimal PyBullet backend with the exact plug contract.

    True velocity control: apply_control(qdot) sets motor target velocities
    directly - what the real Piper cannot do natively (its wrapper integrates
    a setpoint instead). Comparing the two through the same plug is precisely
    the sim-to-real fidelity check.
    """

    # PyBullet's table/table.urdf has its origin at the FLOOR under the legs;
    # the tabletop surface is this far above the load position (measured).
    TABLE_TOP_OFFSET = 0.626

    def __init__(
        self,
        q_init=(0.0, 0.5, -0.5, 0.0, 0.0, 0.0),
        dt: float = 0.01,
        qdot_max=0.3,            # match the real env's clamp for fair comparison
        gui: bool = True,
        mirror: bool = False,    # True = display-only digital twin
        load_table: bool = False,   # visual table
        table_z: float = 0.0,       # table SURFACE height in base frame (0 = robot on tabletop)
        verbose: bool = True,
    ):
        import pybullet as p
        import pybullet_data
        from oscbf.assets import ASSETS_DIR

        self.p = p
        self.dt = float(dt)
        self.mirror = bool(mirror)
        self.verbose = verbose
        self.table_z = float(table_z)
        self.qdot_max = np.broadcast_to(np.asarray(qdot_max, float), (6,)).copy()

        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.dt)

        # Where to load the table so its SURFACE lands at table_z:
        table_load_z = self.table_z - self.TABLE_TOP_OFFSET
        # Floor goes at the table's leg base (= its load origin) when a table
        # is shown; otherwise at z=0.
        floor_z = table_load_z if load_table else 0.0
        p.loadURDF("plane.urdf", [0, 0, floor_z])

        self.table_id = None
        if load_table:
            self.table_id = p.loadURDF("table/table.urdf", [0.5, 0, table_load_z])
            if self.verbose:
                print(f"[SimPiperEnv] table surface at z={self.table_z:.3f} "
                      f"(loaded at {table_load_z:.3f}); robot base on the surface")

        urdf = str(ASSETS_DIR / "piper" / "piper.urdf")
        self.robot_id = p.loadURDF(urdf, useFixedBase=True)

        # Find the 6 actuated (revolute) joints; fixed joints are skipped
        self.joint_ids = []
        for j in range(p.getNumJoints(self.robot_id)):
            if p.getJointInfo(self.robot_id, j)[2] == p.JOINT_REVOLUTE:
                self.joint_ids.append(j)
        assert len(self.joint_ids) >= 6, \
            f"expected >=6 revolute joints, found {len(self.joint_ids)}"
        self.joint_ids = self.joint_ids[:6]

        # Pull joint limits from the URDF (matches the real env's source)
        infos = [p.getJointInfo(self.robot_id, j) for j in self.joint_ids]
        self.q_min = np.array([i[8] for i in infos], float)
        self.q_max = np.array([i[9] for i in infos], float)

        q_init = np.asarray(q_init, float)
        for j, q in zip(self.joint_ids, q_init):
            p.resetJointState(self.robot_id, j, float(q))

        if self.mirror:
            # Display only: kill dynamics influence; states are set externally
            for j in self.joint_ids:
                p.setJointMotorControl2(self.robot_id, j, p.VELOCITY_CONTROL,
                                        targetVelocity=0, force=0)
        if self.verbose:
            mode = "MIRROR (display-only twin)" if self.mirror else "velocity control"
            print(f"[SimPiperEnv] PyBullet up | {mode} | dt={self.dt} "
                  f"({1/self.dt:.0f} Hz) | qdot_max={self.qdot_max[0]}")
            print(f"[SimPiperEnv] joint limits: min={np.round(self.q_min,2)} "
                  f"max={np.round(self.q_max,2)}")

    # ------------------------------------------------------------- the plug
    def get_joint_state(self) -> np.ndarray:
        states = self.p.getJointStates(self.robot_id, self.joint_ids)
        return np.array([s[0] for s in states], float)

    def apply_control(self, qdot_safe, dt=None) -> np.ndarray:
        if self.mirror:
            return np.zeros(6)  # twin ignores commands
        qdot = np.asarray(qdot_safe, float).reshape(-1)
        if not np.all(np.isfinite(qdot)):
            qdot = np.zeros(6)
        qdot = np.clip(qdot, -self.qdot_max, self.qdot_max)
        self.p.setJointMotorControlArray(
            self.robot_id, self.joint_ids, self.p.VELOCITY_CONTROL,
            targetVelocities=qdot.tolist(),
            forces=[50.0] * 6,
        )
        return qdot

    def step(self):
        self.p.stepSimulation()

    def hold(self):
        self.apply_control(np.zeros(6))

    # ----------------------------------------------------- digital twin hook
    def set_mirror_q(self, q):
        """Push externally-read joint states into the display (mirror mode)."""
        for j, qi in zip(self.joint_ids, np.asarray(q, float)):
            self.p.resetJointState(self.robot_id, j, float(qi))
