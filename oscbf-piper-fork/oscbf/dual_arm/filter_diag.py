"""Deflection decomposition and per-barrier attribution for the dual CBF.

WHY (VERIFICATION_findings.md, A3): the aggregate `|qdot_safe - qdot_des|`
number printed by every runner is dominated by BENIGN velocity saturation, not
by safety work. During `record` the v3 policy emits saturating position targets,
so `qdot_des = K_BRIDGE*(q_des - q)` reaches 8-25 rad/s while `qdot_safe` sits
at 0.19-0.52 — the filter strips ~97% of commanded magnitude on 100% of steps,
almost all of it the `qdot_max` box. Reporting that as one "deflection" number
makes it useless as a safety signal, and NOT comparable between record (huge
u_des) and replay (small u_des). This module fixes both halves:

1. DECOMPOSE
       sat          = qdot_des - clip(qdot_des, +/-qdot_max)   (benign)
       barrier_defl = clip(qdot_des, +/-qdot_max) - qdot_safe  (real filter work)
   Never report their sum as a single number again.

2. ATTRIBUTE — which barrier group is limiting.
   METHOD USED: **min-margin over the QP's own constraint rows** (the fallback
   the task spec sanctions), NOT solver duals and NOT an exact active set.
   Why not duals: `cbfpy.safety_filter` discards them (`cbfs/cbf.py:162-197`
   returns `x_qp[:m]` only), so they need a re-solve to recover.
   Why not an exact active set: cbfpy solves with an INTERIOR-POINT method, so
   a genuinely binding constraint converges to a strictly interior point —
   measured residuals `G u_safe - h` for the tightest rows sit around -5e-3,
   never at 0. Testing `|residual| < tiny` therefore reports nothing active,
   which is how this module's first draft produced 0% for every group while
   `barrier_defl` was plainly nonzero.
   What is done instead: `qp_data()` is public and gives the constraint set that
   was actually solved (`G u <= h`). The row with the LARGEST residual (closest
   to zero) is the tightest constraint; its group is the limiting one, and any
   row within `eps` of that maximum counts as co-limiting. This is relative, so
   it is immune to the solver's absolute slack.
   Read the percentages as "this group was the binding constraint", not "this
   group was violated".

Row layout of `DualPiperFullConfig` (derived, not hardcoded — see
`barrier_layout`): per arm [joint 2*N_DOF | table K | self M | base B], left
then right, then inter-arm K*K, then cbfpy appends 2*m control-limit rows for
the qdot_max box. The control rows are what `sat` measures, which is why the
two halves of this module agree by construction.

NOTE ON GROUPS: the task spec lists an "EE-box" group. `DualPiperFullConfig`
has none — its docstring states "NO EE workspace box (dropped for the dual
scenario)". It does have a base keep-out group the spec omits. Groups reported
here follow the config that actually exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp

N_DOF = 6

# Order matters: this is the report order.
GROUP_NAMES = ("joint_limit", "table", "self_collision", "base_keepout",
               "inter_arm", "control_limit")

# A row counts as co-limiting when its residual is within this of the tightest
# row's residual. Sized against the interior-point solver's observed slack
# (~5e-3 for genuinely binding rows), not against zero — see module docstring.
ACTIVE_EPS = 1e-2

# Integer codes for logging the limiting group into an npz (which cannot hold
# ragged strings per row). -1 = none active. Saved alongside the data so a
# reader never has to hardcode this mapping.
GROUP_CODE = {name: i for i, name in enumerate(GROUP_NAMES)}
CODE_GROUP = {i: name for name, i in GROUP_CODE.items()}


@dataclass
class BarrierLayout:
    """Index slices into the QP constraint rows, per barrier group."""
    slices: dict[str, slice]
    n_barriers: int
    n_control: int

    @property
    def n_rows(self) -> int:
        return self.n_barriers + self.n_control


def barrier_layout(cfg) -> BarrierLayout:
    """Derive the constraint-row layout from the config's own geometry.

    Deliberately computed from the robot model rather than hardcoded, so it
    cannot silently drift if the collision model changes.
    """
    q0 = jnp.zeros(N_DOF)
    K = int(np.asarray(cfg.left.link_collision_data(q0)).shape[0])   # dense spheres
    M = int(np.asarray(cfg.left.self_collision_pairs).shape[0])      # self pairs
    B = int(np.asarray(cfg.left.base_self_collision_idxs).shape[0])  # base idxs

    per_arm = 2 * N_DOF + K + M + B
    n_barriers = 2 * per_arm + K * K
    n_control = 2 * cfg.m

    def arm_block(start):
        j = slice(start, start + 2 * N_DOF)
        t = slice(j.stop, j.stop + K)
        s = slice(t.stop, t.stop + M)
        b = slice(s.stop, s.stop + B)
        return j, t, s, b

    jL, tL, sL, bL = arm_block(0)
    jR, tR, sR, bR = arm_block(per_arm)

    # Left and right share a group label; they are contiguous per arm, so each
    # group is reported as the union of its two arm blocks (see _group_active).
    slices = {
        "joint_limit":    (jL, jR),
        "table":          (tL, tR),
        "self_collision": (sL, sR),
        "base_keepout":   (bL, bR),
        "inter_arm":      (slice(2 * per_arm, n_barriers),),
        "control_limit":  (slice(n_barriers, n_barriers + n_control),),
    }
    return BarrierLayout(slices=slices, n_barriers=n_barriers, n_control=n_control)


def decompose_deflection(qdot_des, qdot_safe, qdot_max):
    """Split the filter's effect into benign saturation vs real barrier work.

    Returns (sat_norm, barrier_norm, sat_vec, barrier_vec).
    """
    qdot_des = np.asarray(qdot_des, float)
    qdot_safe = np.asarray(qdot_safe, float)
    clipped = np.clip(qdot_des, -qdot_max, qdot_max)
    sat = qdot_des - clipped
    barrier = clipped - qdot_safe
    return (float(np.linalg.norm(sat)), float(np.linalg.norm(barrier)),
            sat, barrier)


def _make_residual_fn(cbf):
    """Jitted G @ u_safe - h for the exact active set (no re-solve)."""
    def residual(z, u_des, u_safe):
        _P, _q, _A, _b, G, h = cbf.qp_data(z, u_des)
        return G @ u_safe - h
    return jax.jit(residual)


@dataclass
class StepDiag:
    sat_norm: float
    barrier_norm: float
    active: dict[str, int] = field(default_factory=dict)
    margin: float = float("nan")   # tightest constraint residual (<=0; ~0 = binding)

    @property
    def active_groups(self) -> list[str]:
        return [g for g, n in self.active.items() if n > 0]

    @property
    def dominant(self) -> str:
        """The most informative limiting group, '' if none.

        `control_limit` (the qdot_max box) is active almost always and says
        little, so a real barrier group wins when both are co-limiting.
        """
        groups = self.active_groups
        for g in groups:
            if g != "control_limit":
                return g
        return groups[0] if groups else ""


class FilterDiagnostics:
    """Per-step deflection decomposition + barrier attribution, with a summary.

    Attribution costs one jitted matvec per step; set `attribute=False` for the
    tightest live loops if that ever matters (it has not so far).
    """

    def __init__(self, cbf, cfg, qdot_max, *, attribute: bool = True,
                 eps: float = ACTIVE_EPS):
        self.layout = barrier_layout(cfg)
        self.qdot_max = qdot_max
        self.eps = float(eps)
        self.attribute = bool(attribute)
        self._residual = _make_residual_fn(cbf) if attribute else None
        self._sat: list[float] = []
        self._barrier: list[float] = []
        self._counts = {g: 0 for g in GROUP_NAMES}
        self._steps = 0

    def _compute(self, z, u_des, u_safe) -> StepDiag:
        """Pure: no accumulation. Shared by step() and state_at_abort()."""
        sat_n, bar_n, _, _ = decompose_deflection(u_des, u_safe, self.qdot_max)
        active: dict[str, int] = {}
        if self.attribute:
            resid = np.asarray(self._residual(jnp.asarray(z), jnp.asarray(u_des),
                                              jnp.asarray(u_safe)))
            # Min-margin: the tightest row is the max residual (residuals are
            # <= 0 for a feasible solve, so "closest to 0" == "most binding").
            tightest = float(resid.max())
            binding = resid >= tightest - self.eps
            for g, slcs in self.layout.slices.items():
                active[g] = int(sum(int(binding[s].sum()) for s in slcs))
        return StepDiag(sat_norm=sat_n, barrier_norm=bar_n, active=active,
                        margin=(tightest if self.attribute else float("nan")))

    def step(self, z, u_des, u_safe) -> StepDiag:
        d = self._compute(z, u_des, u_safe)
        for g, n in d.active.items():
            if n:
                self._counts[g] += 1
        self._sat.append(d.sat_norm)
        self._barrier.append(d.barrier_norm)
        self._steps += 1
        return d

    def summary(self) -> str:
        if not self._steps:
            return "[filter_diag] no steps recorded"
        bar = np.asarray(self._barrier)
        sat = np.asarray(self._sat)
        lines = [
            "[filter_diag] deflection decomposition over "
            f"{self._steps} steps:",
            f"  saturation   |sat|          median {np.median(sat):8.4f}  "
            f"max {sat.max():8.4f}   (benign: qdot_max box)",
            f"  barrier work |barrier_defl| median {np.median(bar):8.4f}  "
            f"max {bar.max():8.4f}   (real filter work)",
        ]
        if self.attribute:
            lines.append("[filter_diag] limiting constraint (% of steps it was "
                         "the tightest group):")
            for g in GROUP_NAMES:
                pct = 100.0 * self._counts[g] / self._steps
                lines.append(f"  {g:<16s} {pct:6.1f}%")
        return "\n".join(lines)

    def state_at_abort(self, z, u_des, u_safe) -> str:
        """One-line barrier state for the B3 abort report (does not accumulate)."""
        d = self._compute(z, u_des, u_safe)
        if not self.attribute:
            return (f"sat={d.sat_norm:.3f} barrier_defl={d.barrier_norm:.3f} "
                    "(attribution disabled)")
        groups = d.active_groups or ["none"]
        return (f"sat={d.sat_norm:.3f} barrier_defl={d.barrier_norm:.3f} "
                f"tightest margin={d.margin:+.4f} "
                f"limiting: {', '.join(groups)}")
