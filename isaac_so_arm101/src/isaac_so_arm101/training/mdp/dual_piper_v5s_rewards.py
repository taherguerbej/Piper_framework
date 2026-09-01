"""STAGE 3 / v5-S — the searcher's two pointing rewards.

    camera_align_coarse = 1 - theta/pi          weight +1.0   PRIMARY
    camera_align_fine   = 1 - tanh(theta/0.15)  weight +2.0   the funnel's fine scale
    left_camera_pointing_cone  (REUSED AS-IS)   weight +1.0   the in-view ramp

Both new terms are functions of `theta` ALONE, and both read it from
`dual_piper_v5s_obs.camera_target_geometry` -- the single camera-to-target computation the
observation, the shaping rewards and the headline metric all share. Reward and gate
therefore cannot disagree about where the camera points; that is a structural property of
this file, not something a test has to keep re-establishing.

THE ONE DELIBERATE DEVIATION FROM THE BRIEF, AND IT IS LOAD-BEARING
===================================================================
The brief said to reuse v3's pointing-reward math. Read literally that is
`left_camera_pointing_cone`::

    (cos theta - cos 55 deg).clamp(min=0) / (1 - cos 55 deg)

which is **exactly zero, with exactly zero gradient, everywhere outside the cone**.
STAGE0 §6.4/§6.6 identify that as the specific reason a rate-limited searcher cannot
learn at all: undirected exploration covers `sqrt(n) * 0.005` rad, about 10 deg over a
36 s episode, against bearing corrections of up to ~180 deg. A policy that starts outside
the cone -- which is most episodes, since the left posture anchor is uniform over the 0.9
envelope -- receives an identically zero signal and never discovers the cone exists.

`align_coarse = 1 - theta/pi` has constant gradient `1/pi` EVERYWHERE, including near
`theta = pi`. That is what makes the problem learnable, and it is the only deviation.

WHY NOT `0.5 (1 + cos theta)`, the other obvious dense form: its gradient
`-sin(theta)/2` vanishes at BOTH `theta = 0` and `theta = pi`, i.e. it is near-flat
exactly where the hardest episodes start. `1 - theta/pi` has no such dead zone.

The cone term is RETAINED, unchanged, at +1.0. It is the pre-registered in-view
definition and the gate's numerator; keeping it in the reward means the thing being
measured is also being optimised, and its zero-gradient tail is now harmless because
`align_coarse` covers that region.

TOTAL TASK FUNNEL = 4.0/s, against v5-R's 4.9/s, so v5-R's regularisation weights
(`action_l2` -0.01, `action_rate_l2` -0.01, `command_lead` -1.0) transfer at a comparable
RELATIVE price without being re-derived. They are not retuned here.

EVERY OTHER TERM IS REUSED, NOT REWRITTEN
-----------------------------------------
`inter_arm_collision_penalty`, `action_l2` and `action_rate_l2` come from
`tasks/reach/mdp`; `command_lead` from `dual_piper_v5r_rewards`; the cone from
`dual_piper_teacher_obs`. This module adds two functions and nothing else.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .dual_piper_v5s_obs import camera_target_geometry

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

#: `camera_align_fine`'s angular scale. 0.15 rad = 8.6 deg, chosen to mirror the reach
#: funnel's two-scale structure (v5-R: std 0.3 coarse / 0.1 fine on a ~0.3 m box) rather
#: than tuned: the coarse term carries the approach and this one only sharpens the last
#: few degrees of centring. `tanh(1) = 0.762`, so the term has fallen to 0.238 of its
#: peak by 8.6 deg and is essentially spent well inside the 55 deg cone.
ALIGN_FINE_SCALE_RAD = 0.15


def camera_align_coarse(
    env: "ManagerBasedRLEnv",
    body_name: str = "left_link6",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    command_name: str = "right_ee_pose",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """`1 - theta/pi` in `[0, 1]`. THE PRIMARY TERM. Weight is POSITIVE.

    `theta` is the angle between the camera's optical `+Z` axis and the ray to the true
    target, from `camera_target_geometry` -- the same `theta` the fine term, the cone term
    and the in-view metric use.

    Linear in the angle, so the gradient with respect to `theta` is `-1/pi` at every
    bearing. A policy 170 deg off-target is told which way to turn just as clearly as one
    5 deg off. See the module docstring for why that is the whole point of this file.
    """
    _, _, theta = camera_target_geometry(
        env, body_name, offset_pos, offset_quat, command_name, asset_cfg
    )
    return 1.0 - theta / math.pi


def camera_align_fine(
    env: "ManagerBasedRLEnv",
    body_name: str = "left_link6",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    command_name: str = "right_ee_pose",
    std_rad: float = ALIGN_FINE_SCALE_RAD,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """`1 - tanh(theta / std_rad)` in `(0, 1]`. Weight is POSITIVE.

    The fine half of the funnel. `camera_align_coarse` alone would be satisfied by any
    monotone improvement; this makes the last few degrees worth much more than the first
    few, which is what actually centres the target rather than merely acquiring it.

    Deliberately NOT a second cone: a `tanh` shell has support everywhere, so adding it
    cannot reintroduce a zero-gradient region.
    """
    _, _, theta = camera_target_geometry(
        env, body_name, offset_pos, offset_quat, command_name, asset_cfg
    )
    return 1.0 - torch.tanh(theta / std_rad)
