"""Diagnose the deflection floor: which constraints are always active?

Runs the SAME gentle random commands through several CBF configs, from the
full one down to bare joint-limits, and reports the deflection distribution
for each. Wherever the floor (pass-through %) jumps up, the constraints we
removed were the ones always intervening.

No hardware, no sim GUI - pure filter math. Fast.

    python diagnose_qp_floor.py
"""

import numpy as np
import jax, jax.numpy as jnp
from cbfpy import CBF
from oscbf.core.manipulator import load_piper
from oscbf.core.oscbf_configs import OSCBFVelocityConfig


def make_config(kind, robot, ee_min, ee_max, qdot_max=0.15,
                table_z=0.05, margin=0.02):
    """kind in: full, no_box, no_self, limits_only, limits_only_identity"""

    @jax.tree_util.register_static
    class Cfg(OSCBFVelocityConfig):
        def __init__(self):
            self.kind = kind
            self.q_min = np.asarray(robot.joint_lower_limits)
            self.q_max = np.asarray(robot.joint_upper_limits)
            self.ee_min = np.asarray(ee_min) + margin
            self.ee_max = np.asarray(ee_max) - margin
            self.table_z = table_z
            # identity objective variant skips rot_obj_weight reweighting
            if kind == "limits_only_identity":
                super().__init__(robot)
            else:
                super().__init__(robot, rot_obj_weight=0.1)
            self.u_min = -qdot_max * np.ones(self.num_joints)
            self.u_max = qdot_max * np.ones(self.num_joints)

        def h_1(self, z, **kwargs):
            q = z[: self.num_joints]
            hj = jnp.concatenate([jnp.asarray(self.q_max) - q,
                                  q - jnp.asarray(self.q_min)])
            if self.kind in ("limits_only", "limits_only_identity"):
                return hj
            ee = self.robot.ee_position(q)
            hbox = jnp.concatenate([jnp.asarray(self.ee_max) - ee,
                                    ee - jnp.asarray(self.ee_min)])
            dense = self.robot.link_collision_data(q)
            htab = dense[:, 2] - dense[:, 3] - self.table_z
            if self.kind == "no_self":
                return jnp.concatenate([hj, hbox, htab])
            sc = self.robot.link_self_collision_data(q)
            p, r = sc[:, :3], sc[:, 3]
            pr = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
            hs = (jnp.linalg.norm(p[pr[:, 1]] - p[pr[:, 0]], axis=-1)
                  - r[pr[:, 0]] - r[pr[:, 1]])
            bp = jnp.asarray(self.robot.base_self_collision_position)
            br = self.robot.base_self_collision_radius
            bi = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
            hb = jnp.linalg.norm(p[bi] - bp, axis=-1) - r[bi] - br
            if self.kind == "no_box":
                return jnp.concatenate([hj, htab, hs, hb])
            return jnp.concatenate([hj, hbox, htab, hs, hb])

        def alpha(self, h):
            return 10.0 * h

    return Cfg()


def ou(n=6, sigma=0.08, theta=0.6, dt=0.01, clip=0.15, seed=0):
    rng = np.random.default_rng(seed)
    v = np.zeros(n)
    def f(q):
        nonlocal v
        v = v - theta*v*dt + sigma*np.sqrt(dt)*rng.standard_normal(n)
        return np.clip(v, -clip, clip)
    return f


def run(kind, robot, ee_min, ee_max, steps=2000):
    cbf = CBF.from_config(make_config(kind, robot, ee_min, ee_max))
    _ = np.asarray(cbf.safety_filter(jnp.array([0.,0.5,-0.5,0.,0.1,0.]),
                                     jnp.zeros(6)))
    brain = ou(seed=0)  # SAME commands every config
    q = np.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0])  # start mid-range
    defl = []
    for _ in range(steps):
        qd = brain(q)
        qs = np.asarray(cbf.safety_filter(q, qd), float)
        defl.append(float(np.linalg.norm(qs - qd)))
        q = np.clip(q + qs*0.01, robot.joint_lower_limits,
                    robot.joint_upper_limits)
    d = np.asarray(defl)
    passthru = (d <= 0.01).mean()*100
    return d.mean(), np.median(d), passthru


def main():
    robot = load_piper(with_collision=True)
    ee_min = (0.05, -0.36, 0.05); ee_max = (0.32, 0.20, 0.5)
    print(f"{'config':<24}{'mean':>8}{'median':>8}{'passthru%':>11}")
    print("-"*51)
    for kind in ["full", "no_self", "no_box", "limits_only",
                 "limits_only_identity"]:
        m, med, pt = run(kind, robot, ee_min, ee_max)
        print(f"{kind:<24}{m:>8.4f}{med:>8.4f}{pt:>10.1f}%")
    print("-"*51)
    print("Where passthru% jumps up, the REMOVED barriers were the ones")
    print("always intervening. 'limits_only_identity' isolates the objective.")


if __name__ == "__main__":
    main()
