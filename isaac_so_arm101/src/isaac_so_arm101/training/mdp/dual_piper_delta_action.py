"""Latched delta-position action term for v4a.

Why this exists instead of IsaacLab's RelativeJointPositionAction
----------------------------------------------------------------
``RelativeJointPositionAction.apply_actions`` computes

    target = processed_actions + asset.data.joint_pos[joint_ids]

and ``ManagerBasedRLEnv.step`` calls ``action_manager.apply_action()`` INSIDE
the decimation loop:

    for _ in range(self.cfg.decimation):
        self.action_manager.apply_action()
        self.sim.step(render=False)

With ``decimation = 2`` that term therefore re-reads the joint position after
the first physics substep and adds ``scale * a`` a SECOND time. The commanded
increment per policy step is not ``scale * a`` but roughly ``2 * scale * a``,
depending on how far the joint actually travelled during the first substep.
Measured on this env: applied increments of 1.03x to 1.24x the nominal scale
within the first three steps, growing as tracking improves.

That silently doubles the thing v4a is built to guarantee. The whole point of
``scale = 0.005 rad/step`` at 30 Hz is that a saturated command equals the
0.15 rad/s clamp the deployment bridge applies, so a saturated command is
clamp-legal by construction. Under double integration the effective ceiling is
0.3 rad/s and the guarantee is void — the exact class of sim/deploy mismatch
that made v3 fail on hardware.

Decimation is frozen at 2 by the v4a spec (and must be: it sets the 30 Hz
policy rate), so the fix belongs in the action term. This term latches the
target ONCE per policy step, in ``process_actions``, and holds it across every
substep. That is also precisely what the deployment bridge does: it computes one
``q_des`` per control tick from the measured position and holds it until the
next tick.

    q_des = q_measured(at policy step) + scale * clamp(a, -clip, +clip)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class LatchedRelativeJointPositionAction(JointAction):
    """Delta-position action, latched once per policy step.

    ``q_des = q_measured + scale * a``, computed in ``process_actions`` and held
    for the whole decimation loop.
    """

    cfg: "LatchedRelativeJointPositionActionCfg"

    def __init__(self, cfg: "LatchedRelativeJointPositionActionCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        # Relative term: never add the articulation's default joint position.
        self._offset = 0.0
        self._joint_pos_target = torch.zeros(self.num_envs, self.action_dim, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        # Bound the action here as well as in RslRlVecEnvWrapper. The wrapper is
        # the training-time clamp, but it does not exist at deployment, where the
        # exported policy is driven directly — and an unbounded action there is
        # exactly the v3 failure. Clamping in the term makes the bound a property
        # of the action space itself rather than of the training harness.
        if self.cfg.clip_action is not None:
            actions = torch.clamp(actions, -self.cfg.clip_action, self.cfg.clip_action)
        self._raw_actions[:] = actions
        self._processed_actions = self._raw_actions * self._scale
        # Latch: read the measured position ONCE, here, not per substep.
        self._joint_pos_target = (
            self._asset.data.joint_pos[:, self._joint_ids] + self._processed_actions
        )

    def apply_actions(self):
        # Same target every substep of the decimation loop.
        self._asset.set_joint_position_target(self._joint_pos_target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._joint_pos_target[env_ids] = self._asset.data.joint_pos[env_ids][:, self._joint_ids]


@configclass
class LatchedRelativeJointPositionActionCfg(JointActionCfg):
    """Configuration for :class:`LatchedRelativeJointPositionAction`."""

    class_type: type[ActionTerm] = LatchedRelativeJointPositionAction

    clip_action: float | None = 1.0
    """Symmetric bound applied to the raw action before scaling. None disables it.

    Note this is NOT ``JointActionCfg.clip``, which takes a per-joint dict and is
    applied to the already-scaled action.
    """
