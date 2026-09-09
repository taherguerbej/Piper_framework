"""EVAL-SIDE regime switch for the v5-S searcher: regime R-deploy (STEP34). READ-ONLY on the
policy; default arguments are a strict no-op (no import, no cfg touch, no RNG draw).

REGIME R-deploy, pinned by the STEP34 brief (V3.1 amendment (e)):

  * ANCHOR FILTER. The exogenous right arm's anchor pool is drawn over the full 0.9
    envelope and screens ground clearance and self-collision but never the other arm
    (`dual_piper_right_exogenous_action.py`). STEP33 §6 measured that the never-acquired 10 %
    is exactly the anchors that park the right arm across the midline. The deployed
    reacher never does that: it works the command box, whose upper edge in the root frame
    is `right_ee_pose.ranges.pos_y[1] = -0.05`. So every draw from the pool -- the
    per-episode anchor AND the moving condition's reach targets, which come from the same
    `_draw` -- is REJECTED unless right link6's y at that posture is <= that edge, and
    redrawn from the SAME pool. No new pool is built; the retained fraction is reported.
  * TARGET ONCE PER EPISODE (V3 Phase 2 regime R): `resampling_time_range` is set past the
    episode length, so the reset draw is the only draw.
  * START POSE. `trained` leaves `reset_joints_by_scale` (default x U(0.5, 1.5)) alone.
    `home` puts the left arm EXACTLY at the STEP33 k = 1 look-point pose (the pose from
    which the whole command box is inside the 52.64 deg frustum), by setting the left
    joints' default to it and the reset scale range to (1, 1) -- the event still draws its
    U(1, 1) from the global stream, so the command/target stream stays paired with the
    `trained` start at the same seed.

The right-arm FK used by the filter is `perception.fk.left_base_to_link6` plus the right
base offset: the two chains are byte-identical in the URDF (the exogenous term's docstring
verifies it), and STEP33 §3 cross-checked this FK against the sim to the float32 floor.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from isaaclab.utils import configclass

from isaac_so_arm101.perception.fk import left_base_to_link6
from isaac_so_arm101.training.mdp.dual_piper_right_exogenous_action import (
    ExogenousRightArmAction,
    ExogenousRightArmActionCfg,
)

#: STEP33 §7 / `p3_results/v5s_noise/find_step33/find_summary.json`
#: `lookpoints.all_reachable_targets.poses_q[0]` -- the k = 1 pose: optical origin
#: (0.145, 0.158, 0.302) m, axis (0.724, -0.597, 0.346) in the root frame, whole box < 46 deg.
HOME_POSE_K1 = (-1.4639, 0.2013, -0.2473, -1.202, -0.7802, -0.342)

#: `right_base_joint` xyz in dual_piper.urdf (the left base is at +0.15).
RIGHT_BASE_Y = -0.15


def right_link6_y_root(pool: np.ndarray) -> np.ndarray:
    """Right link6 y in the ROOT frame for each (N, 6) right-arm posture."""
    return np.array([left_base_to_link6(q)[1, 3] for q in np.asarray(pool, np.float64)]) + RIGHT_BASE_Y


class FilteredExogenousRightArmAction(ExogenousRightArmAction):
    """`ExogenousRightArmAction` whose every pool draw is rejection-filtered on link6 y."""

    cfg: "FilteredExogenousRightArmActionCfg"

    def _draw(self, n: int) -> torch.Tensor:
        if self.cfg.max_right_link6_y is None:
            return super()._draw(n)
        # Lazily built on the first draw: the parent's __init__ calls reset() -> _draw()
        # before this subclass could run any code of its own, and the pool exists by then.
        if not hasattr(self, "_valid"):
            y = right_link6_y_root(self._anchor_pool.cpu().numpy())
            self._valid = torch.as_tensor(y <= self.cfg.max_right_link6_y, device=self.device)
            self.pool_retained_frac = float(self._valid.float().mean())
            self.pool_right_link6_y_max_retained = float(y[y <= self.cfg.max_right_link6_y].max())
            self.n_rejected_draws = 0
            if not bool(self._valid.any()):
                raise RuntimeError("anchor filter retains nothing")
        P = self._anchor_pool.shape[0]
        pick = torch.randint(0, P, (n,), generator=self._gen, device=self.device)
        bad = ~self._valid[pick]
        while bool(bad.any()):
            k = int(bad.sum())
            self.n_rejected_draws += k
            pick[bad] = torch.randint(0, P, (k,), generator=self._gen, device=self.device)
            bad = ~self._valid[pick]
        return self._anchor_pool[pick]

    def reset(self, env_ids=None) -> None:
        """STEP35: a FIXED per-episode anchor (the operator's rest pose) when `fixed_anchor` is
        set -- the STATIC condition then holds ONE posture in every env. The moving
        condition's reach targets still come from the (filtered) pool. The generator is
        NOT consumed for the anchor, so the target stream (global torch seed) is the same
        as D1's at the same seed: D1r and D1 see identical targets."""
        if self.cfg.fixed_anchor is None:
            return super().reset(env_ids)
        idx = slice(None) if env_ids is None else env_ids
        n = self.num_envs if isinstance(idx, slice) else len(idx)
        anchor = torch.as_tensor(self.cfg.fixed_anchor, dtype=torch.float32,
                                 device=self.device).unsqueeze(0).expand(n, 6).clone()
        ids = (torch.arange(self.num_envs, device=self.device) if isinstance(idx, slice)
               else torch.as_tensor(env_ids, device=self.device))
        self._asset.write_joint_state_to_sim(
            anchor, torch.zeros_like(anchor), joint_ids=self._joint_ids, env_ids=ids
        )
        self._q_cmd[idx] = anchor
        self._q_target[idx] = anchor
        if self.cfg.fixed_anchor_cmd is not None:
            # STAGE-0 item 2: the arm is TELEPORTED to `fixed_anchor` but HOLDS `fixed_anchor_cmd` -- the
            # gravity-compensated vector whose PD equilibrium IS the anchor. With cmd == anchor the arm sags
            # 0.094 rad over ~3 s after every teleport (HANDOFF_STEP63 section 9); with the compensated command
            # the teleport pose is the equilibrium and nothing moves.
            cmd = torch.as_tensor(self.cfg.fixed_anchor_cmd, dtype=torch.float32,
                                  device=self.device).unsqueeze(0).expand(n, 6).clone()
            self._q_cmd[idx] = cmd
            self._q_target[idx] = cmd
        self._t[idx] = 0


@configclass
class FilteredExogenousRightArmActionCfg(ExogenousRightArmActionCfg):
    class_type: type = FilteredExogenousRightArmAction

    max_right_link6_y: float | None = None
    """Root-frame y bound on right link6 at any drawn posture. `None` = the parent's draw."""

    fixed_anchor: tuple | None = None
    """STEP35: one right-arm posture (rad, right_joint1..6) used as EVERY episode's anchor."""

    fixed_anchor_cmd: tuple | None = None
    """STAGE-0 item 2: the joint COMMAND held while the arm sits at `fixed_anchor`. None = command the
    anchor itself (STEP35 behaviour; the arm then settles 0.094 rad off it under gravity). Set to the
    compensated vector 2*anchor - q_settled so the teleport pose is the PD equilibrium. Only meaningful
    with `fixed_anchor`; `motion` must be off for it to mean anything."""


def install(cfg, *, regime: str, start_pose: str, right_anchor_q=None, right_anchor_cmd=None) -> dict:
    """Edit the env cfg IN PLACE before `gym.make`. Returns what was pinned, for the JSON."""
    info = {"regime": regime, "start_pose": start_pose}
    if right_anchor_q is not None and regime != "R-deploy":
        raise ValueError("a fixed right anchor is a regime R-deploy option")
    if regime == "R-deploy":
        old = cfg.actions.right_arm_action
        new = FilteredExogenousRightArmActionCfg()
        for f in dataclasses.fields(old):
            if f.name != "class_type":
                setattr(new, f.name, getattr(old, f.name))
        new.max_right_link6_y = float(cfg.commands.right_ee_pose.ranges.pos_y[1])
        cfg.actions.right_arm_action = new
        T = float(cfg.episode_length_s) + 1.0
        cfg.commands.right_ee_pose.resampling_time_range = (T, T)
        info.update(max_right_link6_y=new.max_right_link6_y, resampling_time_range=(T, T),
                    episode_length_s=float(cfg.episode_length_s))
        if right_anchor_q is not None:
            qa = np.asarray(right_anchor_q, np.float64)
            assert qa.shape == (6,)
            y = float(right_link6_y_root(qa[None])[0])
            if y > new.max_right_link6_y:
                raise ValueError(f"fixed anchor has right link6 y = {y:+.4f} > {new.max_right_link6_y}")
            new.fixed_anchor = tuple(float(v) for v in qa)
            info.update(fixed_anchor=list(new.fixed_anchor), fixed_anchor_right_link6_y=y)
            if right_anchor_cmd is not None:
                qc = np.asarray(right_anchor_cmd, np.float64)
                assert qc.shape == (6,)
                new.fixed_anchor_cmd = tuple(float(v) for v in qc)
                info.update(fixed_anchor_cmd=list(new.fixed_anchor_cmd))
        elif right_anchor_cmd is not None:
            raise ValueError("right_anchor_cmd needs right_anchor_q (the pose it holds)")
    elif regime != "old":
        raise ValueError(regime)
    if start_pose == "home":
        for i, v in enumerate(HOME_POSE_K1, 1):
            cfg.scene.robot.init_state.joint_pos[f"left_joint{i}"] = float(v)
        cfg.events.reset_left_joints.params["position_range"] = (1.0, 1.0)
        info.update(home_pose=list(HOME_POSE_K1), left_reset_position_range=(1.0, 1.0))
    elif start_pose != "trained":
        raise ValueError(start_pose)
    return info
