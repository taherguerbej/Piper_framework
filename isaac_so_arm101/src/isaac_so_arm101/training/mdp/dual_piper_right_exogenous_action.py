"""STAGE 3 / v5-S — the RIGHT arm as an EXOGENOUS disturbance, owned by nobody.

The mirror image of `dual_piper_left_exogenous_action.py`, which STAGE 1 used to make the
left arm a disturbance the reacher had to tolerate. Here the roles swap: the searcher owns
`left_joint1..6`, and `right_joint1..6` are driven by this term.

WHY AN ACTION TERM WITH ``action_dim = 0``
------------------------------------------
Identical to the left-arm case, and for the identical reason: `ActionTerm` is the only
manager that gives both a per-POLICY-step and a per-PHYSICS-step hook, and
`ActionManager.process_actions` slices `action[:, idx : idx + term.action_dim]`, so a 0-D
term leaves `total_action_dim` equal to the searcher's 6. Declaration order in
`ActionsCfg` therefore fixes the action vector to the LEFT arm alone.

WHAT THE DISTURBANCE IS -- randomised reach targets, not a scripted sweep
-------------------------------------------------------------------------
The reacher's left arm was driven by the P0.2 source bank (sinusoidal sweeps + an OU
random search about one posture) because those were the conditions P0.2 had already
characterised. The searcher's brief asks for something different and stricter: the right
arm should behave like an arm that is *reaching*, i.e. it should pick a posture, travel to
it, and pick another. So this term:

    per episode              draw a posture ANCHOR, TELEPORT the arm to it
    every `resample_steps`   draw a NEW target posture (a "reach target")
    every policy step        slew the COMMAND toward that target, rate-limited to
                             0.005 rad/step = the 0.15 rad/s deployment clamp

`resample_steps` defaults to 360 = 12 s at 30 Hz, which is exactly v5-R's
`right_ee_pose` resampling interval, so the right arm changes its mind on the same cadence
the reacher changes its goal.

`motion=False` freezes the target at the anchor and the arm does not move. That is the
DENOMINATOR of the headline gate, and it holds the per-episode posture randomisation
fixed so the ratio isolates right-arm MOTION rather than right-arm POSTURE -- the same
distinction `eval_v5r.py::_static` draws for the reacher.

THE ANCHOR POOL IS THE LEFT ARM'S, AND THAT IS CORRECT
------------------------------------------------------
`sample_ground_clear_anchors` rejects postures that put a link origin into the floor. It
builds its chain from `left_joint1..6`. Verified against `dual_piper.urdf`: the six
`origin xyz/rpy`, `axis` and `limit` triples are **byte-identical** between the left and
right chains, and the two base joints differ only by `y = +-0.15`, i.e. the same height.
Ground clearance is therefore the same function of `q` for both arms and the pool is
reusable verbatim. Re-deriving it for the right arm would be a second copy of the same
numbers.

WHAT IT DOES *NOT* SCREEN, stated because the reacher's evaluation was bitten by it:
the pool screens ground clearance and left-arm self-collision, never clearance against
the OTHER arm. A per-episode anchor can therefore spawn the two arms overlapping, and no
policy can act on that. Metrics that care read `min_inter_arm_after_1s`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from isaac_so_arm101.teacher_compat.left_arm_sources import (
    DEPLOY_RATE_LIMIT_RAD_PER_STEP,
)

from .dual_piper_left_exogenous_action import sample_ground_clear_anchors

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

#: 12 s at 30 Hz -- v5-R's `right_ee_pose` resampling interval, reused so the disturbance
#: changes on the same cadence the reacher's goal did.
DEFAULT_RESAMPLE_STEPS = 360


class ExogenousRightArmAction(ActionTerm):
    """Drives `right_joint1..6` toward randomised reach targets. Consumes no policy action."""

    cfg: "ExogenousRightArmActionCfg"

    def __init__(self, cfg: "ExogenousRightArmActionCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        self._asset: Articulation = env.scene[cfg.asset_name]
        self._joint_ids, self._joint_names = self._asset.find_joints(cfg.joint_names)
        if len(self._joint_ids) != 6:
            raise ValueError(f"expected 6 right joints, matched {self._joint_names}")

        dev, N = self.device, self.num_envs
        soft = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, :]
        self._soft_lo, self._soft_hi = soft[0, :, 0], soft[0, :, 1]
        self._max_step = float(cfg.max_step_rad)
        self._resample_steps = int(cfg.resample_steps)
        self._motion = bool(cfg.motion)

        # Fold the RUN seed in, exactly as the left-arm term does: `train.py` sets
        # `env_cfg.seed` but nothing propagates it into an action term's cfg, so three
        # "different seeds" would otherwise share one disturbance stream.
        self._seed = int(cfg.seed) + 1_000_003 * int(getattr(env.cfg, "seed", 0) or 0)
        self._gen = torch.Generator(device=dev)
        self._gen.manual_seed(self._seed)

        self._anchor_pool = torch.as_tensor(
            sample_ground_clear_anchors(cfg.anchor_pool_size, seed=self._seed),
            dtype=torch.float32,
            device=dev,
        )

        self._q_cmd = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        self._q_target = self._q_cmd.clone()
        self._t = torch.zeros(N, dtype=torch.long, device=dev)
        self.reset()

    # -- ActionTerm interface -------------------------------------------------

    @property
    def action_dim(self) -> int:
        """Zero. The right arm is exogenous; the searcher does not command it."""
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 0, device=self.device)

    @property
    def processed_actions(self) -> torch.Tensor:
        """`q_cmd` for the six right joints -- what this term is actually commanding."""
        return self._q_cmd

    # -- evaluation seams -----------------------------------------------------

    def set_motion(self, motion: bool) -> None:
        """Switch between the moving and STATIC conditions of the headline gate."""
        self._motion = bool(motion)

    def reseed(self, seed: int) -> None:
        """Restart the anchor/target stream so two conditions draw the SAME postures.

        The headline gate is a ratio of one condition to another, and the anchor is a
        per-episode nuisance variable with a large effect on how hard the pointing task
        is. Re-seeding before each condition makes the comparison PAIRED rather than
        merely equal in distribution.
        """
        self._gen.manual_seed(int(seed))

    def _draw(self, n: int) -> torch.Tensor:
        pick = torch.randint(
            0, self._anchor_pool.shape[0], (n,), generator=self._gen, device=self.device
        )
        return self._anchor_pool[pick]

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Draw the episode's posture anchor and PLACE the arm at it.

        Teleporting rather than slewing from wherever the arm was left, for the reason
        the left-arm term records: a step change of up to ~2 rad in `q_cmd` at t=0 is
        chased at the actuator's velocity limit, ~18x what the deployment clamp allows.
        A teleport at reset is not a rate violation because no episode is running yet.

        Ordering is safe: `manager_based_rl_env._reset_idx` applies reset EVENTS before
        calling `action_manager.reset`, and the only event touching joints here is
        `reset_left_joints`, which writes different joints.
        """
        idx = slice(None) if env_ids is None else env_ids
        n = self.num_envs if isinstance(idx, slice) else len(idx)
        anchor = self._draw(n)
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if isinstance(idx, slice)
            else torch.as_tensor(env_ids, device=self.device)
        )
        self._asset.write_joint_state_to_sim(
            anchor, torch.zeros_like(anchor), joint_ids=self._joint_ids, env_ids=ids
        )
        self._q_cmd[idx] = anchor
        self._q_target[idx] = anchor
        self._t[idx] = 0

    def process_actions(self, actions: torch.Tensor) -> None:
        """Once per POLICY step. `actions` is `(N, 0)` and is ignored by construction."""
        if self._motion:
            # Per-env counter, not a global one: envs reset independently, and a global
            # step would resample mid-episode for a freshly-reset env.
            due = (self._t % self._resample_steps) == 0
            k = int(due.sum())
            if k > 0:
                self._q_target[due] = self._draw(k)

        delta = (self._q_target - self._q_cmd).clamp(-self._max_step, self._max_step)
        self._q_cmd = torch.clamp(self._q_cmd + delta, self._soft_lo, self._soft_hi)
        self._t += 1

    def apply_actions(self) -> None:
        """Once per PHYSICS step. Re-assert the latched target; no bridge on this arm.

        The command is already rate-limited to the 0.15 rad/s deployment clamp, so
        emulating the D2 bridge on top would slow it BELOW the clamp and understate the
        disturbance the searcher has to tolerate. Same argument as the left-arm term.
        """
        self._asset.set_joint_position_target(self._q_cmd, joint_ids=self._joint_ids)


@configclass
class ExogenousRightArmActionCfg(ActionTermCfg):
    """Configuration for :class:`ExogenousRightArmAction`."""

    class_type: type[ActionTerm] = ExogenousRightArmAction

    joint_names: list[str] = ["right_joint.*"]
    seed: int = 0
    anchor_pool_size: int = 16384
    resample_steps: int = DEFAULT_RESAMPLE_STEPS
    max_step_rad: float = DEPLOY_RATE_LIMIT_RAD_PER_STEP
    motion: bool = True
    """`False` = the STATIC condition: the arm holds its per-episode anchor and does not
    move. The anchor stays randomised, so the gate's ratio isolates motion from posture."""
