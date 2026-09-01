"""STAGE 1e — the D1 action term with ONE joint's action range narrowed. DIAGNOSTIC ONLY.

Stage 1d established that `right_joint5` saturation is not an exploration failure: the
4096-wide population samples the interior basin continuously (mean 332 envs/step inside
|a_j5| < 0.7 after iteration 50, never fewer than 166, reaching |a_j5| = 0.0000), was
interior-DOMINANT for the first ~45 iterations (68.7% of samples at iteration 30), and
then migrated out across the window in which mean reward went -79.5 -> +11.7. The policy
tried the gentle solution and abandoned it because abandoning it paid.

That leaves one question, and this term exists to answer it: **can the gentle solution do
this task at all under the real constraints** -- the 0.15 rad/s bridge, an exogenous
moving left arm, randomised resets, a fixed episode budget -- or only in the narrower
static sense D1 checked?

D1's evidence, re-read for this purpose (`STUDENT_ARCHITECTURE_DESIGN_2026-08-22.md:99`):
2048 targets, position-only damped-least-squares IK against the `right_link6` ORIGIN
(the correct point, not the 20 cm gripper TCP), FK-validated against Isaac Sim,
2048/2048 converged. The j5 solution range is **[-0.618, -0.138] rad**, i.e.
**|a_j5| in [0.126, 0.563]** under D1's normalisation (c=0, s=1.098).

**A clip at 0.7 therefore admits EVERY one of the 2048 IK solutions, with margin.** If a
policy constrained this way cannot do the task, the obstruction is dynamic, not
kinematic -- which is exactly the distinction Stage 1e is pre-registered to make.

Note also, because it has never been measured: every one of those IK solutions is
NEGATIVE in j5. All prior reporting has been of |a_j5| only, so whether the policy
saturates at -1.0 (overshooting the direction IK wants) or +1.0 (the opposite side from
all 2048 solutions) is unknown, and those are different findings. `eval_v5r.py` now
reports the signed distribution.

**Subclass, deliberately.** `NormalisedJointPositionAction` is D1 and is out of scope for
modification in every brief since Stage 0. This narrows one column and inherits
everything else -- the c/s derivation, the D2 bridge plant, the D1 clip -- unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from .dual_piper_normalised_action import (
    NormalisedJointPositionAction,
    NormalisedJointPositionActionCfg,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class J5ClippedNormalisedJointPositionAction(NormalisedJointPositionAction):
    """D1's action term, with `|a|` on one named joint additionally clipped."""

    cfg: "J5ClippedNormalisedJointPositionActionCfg"

    def __init__(self, cfg, env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        names = list(self._joint_names)
        if cfg.clipped_joint_name not in names:
            raise ValueError(
                f"{cfg.clipped_joint_name} not among action joints {names}"
            )
        # BY NAME. `find_joints` returns asset order, not necessarily joint1..joint6.
        self._clip_col = names.index(cfg.clipped_joint_name)

    def process_actions(self, actions: torch.Tensor):
        """Narrow one column, then hand off to D1 unchanged.

        Applied BEFORE `super()`, so the narrowed value is what D1 clips, converts to
        `q_des`, and stores in `_raw_actions`. Everything downstream -- the D2 bridge,
        `command_lead`'s `processed_actions`, `v4a_metrics`, the j5 probe -- therefore
        sees one consistent action, with no second definition of "the action" anywhere.
        """
        actions = actions.clone()
        actions[:, self._clip_col] = actions[:, self._clip_col].clamp(
            -self.cfg.clipped_joint_limit, self.cfg.clipped_joint_limit
        )
        super().process_actions(actions)


@configclass
class J5ClippedNormalisedJointPositionActionCfg(NormalisedJointPositionActionCfg):
    """Configuration for :class:`J5ClippedNormalisedJointPositionAction`."""

    class_type: type[ActionTerm] = J5ClippedNormalisedJointPositionAction

    clipped_joint_name: str = "right_joint5"
    clipped_joint_limit: float = 0.7
    """0.7 = metric 4's bar, and above D1's measured IK maximum of 0.563 for this joint,
    so the constraint admits every known solution to the task's kinematics."""
