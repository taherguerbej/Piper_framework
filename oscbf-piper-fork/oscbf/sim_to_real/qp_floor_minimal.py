"""Minimal isolation: does the QP return qdot_des when NOTHING should bind?

Arm parked mid-range (limits far), command tiny and well inside bounds.
A correct unconstrained QP must return qdot_des EXACTLY. Any deflection here
is solver tolerance / regularization, not constraint activity.
"""
import numpy as np, jax, jax.numpy as jnp
from cbfpy import CBF
from oscbf.core.manipulator import load_piper
from oscbf.core.oscbf_configs import OSCBFVelocityConfig

robot = load_piper(with_collision=True)

@jax.tree_util.register_static
class LimitsOnly(OSCBFVelocityConfig):
    def __init__(self, identity=True, qdot_max=1.0):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        if identity:
            super().__init__(robot)
        else:
            super().__init__(robot, rot_obj_weight=0.1)
        self.u_min = -qdot_max*np.ones(self.num_joints)
        self.u_max =  qdot_max*np.ones(self.num_joints)
    def h_1(self, z, **kw):
        q = z[:self.num_joints]
        return jnp.concatenate([jnp.asarray(self.q_max)-q,
                                q-jnp.asarray(self.q_min)])
    def alpha(self, h): return 10.0*h

q = np.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0])   # mid-range, limits far

for identity in (True, False):
    cbf = CBF.from_config(LimitsOnly(identity=identity, qdot_max=1.0))
    print(f"\n=== identity_objective={identity}, bounds=+/-1.0 (loose) ===")
    for desc, qd in [
        ("zeros",            np.zeros(6)),
        ("tiny j0 +0.01",    np.array([0.01,0,0,0,0,0])),
        ("small all +0.05",  np.full(6, 0.05)),
        ("moderate +0.10",   np.full(6, 0.10)),
    ]:
        qs = np.asarray(cbf.safety_filter(q, qd), float)
        err = np.linalg.norm(qs - qd)
        print(f"  {desc:<18} |qsafe-qdes|={err:.5f}   qsafe[:3]={np.round(qs[:3],4)}")
