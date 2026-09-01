"""D1 — normalised joint-position action, executed through the D2 bridge.

STAGE0_MODULAR_SPEC_2026-08-24.md §2.1::

    a in [-1, +1]^n        q_des = c + s * a
    c = 0.5*(soft_lo + soft_hi)          s = 0.5*(soft_hi - soft_lo)

HOW THIS COMPOSES WITH D2 -- one term, two phases
-------------------------------------------------
D1 and D2 are two halves of one control path and are implemented as one action term,
because Isaac Lab gives each phase exactly one hook and the two halves want different
ones:

    process_actions()   once per POLICY step (30 Hz)
        clip a to [-1, +1]                       <- D1: the bound IS the action space
        q_des = c + s * a                        <- D1: the normalised map
        latch q_des for the whole decimation window

    apply_actions()     once per PHYSICS step (60 Hz)
        qdot_cmd = clip(K_BRIDGE * (q_des - q_meas), +-qdot_max)
        q_cmd    = clip(q_cmd_prev + qdot_cmd*dt, q_meas +- effort/stiffness)
        set_joint_position_target(q_cmd)         <- D2: the plant

**The action term produces `q_des`; the bridge consumes it.** That seam is literally
`self._processed_actions`: D1 writes it in `process_actions`, D2 reads it in
`apply_actions`. Nothing else passes between them.

Why the split is not arbitrary. `q_des` is a *policy decision* and must change exactly
once per policy step -- computing it per substep would let the arm's own motion feed back
into the commanded target and silently redefine the action space. The bridge is *feedback*
and must run every physics step, or it emulates a 30 Hz bridge instead of the deployed
100 Hz one (see `dual_piper_bridge_action.py` for the full argument, and for why this is
the opposite of what `LatchedRelativeJointPositionAction` needs).

WHY A SUBCLASS AND NOT A SECOND TERM
------------------------------------
Two action terms writing `set_joint_position_target` for the same joints would fight; the
action manager has no notion of one term feeding another. And D2 already computes
`q_des = raw*scale + offset` in `process_actions` -- D1 *is* that map with `scale = s` and
`offset = c`. So this subclass changes exactly one thing: where `scale` and `offset` come
from. Every line of the bridge, the anti-windup and the reset path is inherited unchanged.

c AND s ARE DERIVED FROM THE LIVE ARTICULATION
----------------------------------------------
From `asset.data.soft_joint_pos_limits`, which Isaac Lab computes at
`articulation.py:1624-1631` from the USD limits and `soft_joint_pos_limit_factor`. Not
from the URDF, not from the §2.1 table, and not from `cfg.scale`/`cfg.offset` -- those are
ignored, and passing them raises rather than being silently overridden.
`isaac_so_arm101.bridge.action_space` derives the same numbers from the URDF for the
deployment side; `bridge/tests/test_action_space.py` asserts the two agree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from isaac_so_arm101.bridge import normalised_to_q_des, q_to_normalised

from .dual_piper_bridge_action import (
    BridgeEmulatedJointPositionAction,
    BridgeEmulatedJointPositionActionCfg,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class NormalisedJointPositionAction(BridgeEmulatedJointPositionAction):
    """`q_des = c + s * clip(a, -1, 1)`, then the D2 bridge. See the module docstring."""

    cfg: "NormalisedJointPositionActionCfg"

    def __init__(self, cfg: "NormalisedJointPositionActionCfg", env: "ManagerBasedEnv"):
        if cfg.scale != 1.0 or cfg.offset != 0.0:
            raise ValueError(
                "NormalisedJointPositionActionCfg ignores scale/offset -- they ARE c and s, "
                "and they are derived from soft_joint_pos_limits. Leave them at their "
                "defaults; setting them would silently claim an action space this term "
                "does not implement."
            )
        super().__init__(cfg, env)

        # Derive c and s from the live articulation. soft_joint_pos_limits is
        # (num_instances, num_joints, 2); take env 0 -- the limits are per-articulation
        # config, identical across envs, and an env-varying box would not be an action
        # space at all. Asserted rather than assumed.
        soft = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, :]
        spread = (soft - soft[0:1]).abs().max()
        if float(spread) > 1e-6:
            raise ValueError(
                f"soft_joint_pos_limits varies across envs by {float(spread):.3e}; the "
                f"action space would differ per env. Randomising joint limits is "
                f"incompatible with a normalised action space unless c/s are recomputed."
            )
        lo, hi = soft[0, :, 0], soft[0, :, 1]
        if not bool((hi > lo).all()):
            raise ValueError("a joint has a non-positive soft range; s would be 0 or negative")

        # Kept as (1, J) so they broadcast over envs, and registered as the JointAction
        # affine transform so `processed_actions` keeps meaning "the commanded q_des".
        self._c = (0.5 * (lo + hi)).unsqueeze(0)
        self._s = (0.5 * (hi - lo)).unsqueeze(0)
        self._offset = self._c
        self._scale = self._s

    @property
    def envelope(self) -> tuple[torch.Tensor, torch.Tensor]:
        """`(c, s)`, shape `(1, J)` each -- the action box actually in force."""
        return self._c, self._s

    @property
    def soft_limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        """`(soft_lo, soft_hi)` = `c -+ s`. What `|a| = 1` maps to, by construction."""
        return self._c - self._s, self._c + self._s

    def q_norm(self, q: torch.Tensor | None = None) -> torch.Tensor:
        """`(q - c)/s`. The action that means "hold position", and reacher obs term 1.

        Defaults to the measured position, so `term.q_norm()` is the hold action right now.
        """
        if q is None:
            q = self._asset.data.joint_pos[:, self._joint_ids]
        return q_to_normalised(q, self._c, self._s)

    def process_actions(self, actions: torch.Tensor):
        # ONCE PER POLICY STEP. The clip lives here rather than only in the training
        # wrapper: the wrapper does not exist at deployment, where the exported policy is
        # driven directly, and an unclipped action there would leave the envelope --
        # which is the whole guarantee D1 buys.
        q_des, a_applied = normalised_to_q_des(
            actions, self._c, self._s, clip=self.cfg.clip_action
        )
        self._raw_actions[:] = a_applied
        self._processed_actions = q_des      # <- the seam D2's apply_actions reads


@configclass
class NormalisedJointPositionActionCfg(BridgeEmulatedJointPositionActionCfg):
    """Configuration for :class:`NormalisedJointPositionAction`.

    Inherits every D2 plant field (`k_bridge`, `qdot_max`, `integrate_from`,
    `anti_windup`, `max_lead`, ...) unchanged; only the action-space half is new.
    """

    class_type: type[ActionTerm] = NormalisedJointPositionAction

    clip_action: float | None = 1.0
    """The action bound. `1.0` is the specification: `|a| <= 1` IS envelope legality.

    `None` disables the clip and therefore the guarantee -- only for measuring what an
    unclipped policy would have done. Note `RslRlVecEnvWrapper`'s `clip_actions` is a
    second, independent bound; §2.1 asks for both, and this one is the load-bearing half
    because it survives export.
    """
