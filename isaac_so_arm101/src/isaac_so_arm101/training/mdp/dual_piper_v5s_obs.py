"""STAGE 3 / v5-S — the searcher's observation, and the ONE camera/target geometry.

    ACTOR  (policy group, 23-D)         CRITIC (policy + critic groups, 29-D)
      1  left_q_norm            (6)       + right_q_norm  (6)
      2  left_qdot_norm         (6)
      3  left_last_action       (6)
      4  target_bearing_cam     (3)
      5  target_range_norm      (1)
      6  inter_arm_min_distance (1)

TERM 4/5 IS "TRUE TARGET POSITION + CAMERA POSE", ALREADY FUSED
---------------------------------------------------------------
The brief asks for the true target position (privileged, sim-only -- no perception module
exists yet) and the camera pose from FK. Those two quantities are supplied here as the
single thing the pointing task is actually a function of: **the target's direction and
distance in the optical frame**. Three reasons, all of them from §6.1 of the frozen spec:

1. `left_camera_frame_pose` (7-D) is a pure function of term 1 through FK. Seven extra
   dims for zero information.
2. The composition the policy would otherwise have to learn -- world target minus world
   camera, rotated into the camera frame -- is exact geometry available for free.
3. A camera-frame policy never composes `T_base_cam`, so a wrong hand-eye transform or
   the open 5.8% `fx` defect cannot rotate its inputs. That immunity is free.

Term 4 is **privileged today**: it is computed from the true commanded target, not from a
perception estimate, because no perception module exists. That is the same
parametric-contract stand-in v5-R used, at its simplest setting -- and it is the seam the
real adapter replaces, since `point_cam` is already exactly the wire format §7.1
specifies. What is NOT modelled here, deliberately, is detection dropout and the
track-after-loss memory feature (§6.2): both need the detection contract to mean something,
and adding a partially-observed target without the memory feature would make the problem
harder than the spec says it should be, for no gain against this stage's one gate.

WHY `staleness` / `confidence` ARE ABSENT: with no dropout there is nothing for them to
report. They would be constants.

ONE GEOMETRY, USED BY EVERYTHING
--------------------------------
`camera_target_geometry` below is the only place the camera-to-target vector is computed.
The observation, all three shaping rewards and the in-view metric read it, so the reward
and the gate cannot disagree about where the camera is pointing. It is also *provably* the
same geometry as the existing `left_camera_pointing_cone` / visibility definition:

    p_cam    = R_optical^T (p_target_w - p_optical_w)
    p_cam[2] = e_z . R^T d = (R e_z) . d = forward_w . d

so `p_cam[2] / ||p_cam||` is identical to that function's `cos_angle`, computed once
instead of twice.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

from .dual_piper_teacher_obs import POINTING_CONE_HALF_FOV_DEG, _optical_frame_world_pose
from .dual_piper_v5r_obs import _q_norm, right_qdot_norm

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

#: RENAMED 2026-09-01, VALUE UNCHANGED. This was `HALF_FOV_DEG`, a name it shared with the
#: CAMERA's optical half-field in `perception/labels.py` and the P0.5 sweep. Those moved to
#: 52.640 deg; this did not. `dual_piper_teacher_obs.POINTING_CONE_HALF_FOV_DEG` is now the one
#: definition site and carries the reasoning; it is re-exported here because this module is
#: where the headline gate lives: a step is trackable iff
#: `cos_angle > cos(POINTING_CONE_HALF_FOV_DEG)`.

#: Range normaliser, §6.1 term 5: `clip(||p_cam|| / 2.0, 0, 1)`.
RANGE_NORM_M = 2.0

#: THE REAL ZED's RECTANGLE, for logging beside the circular cone -- never for reward and
#: never for the gate. From the published `camera_info` at 480x270 (fx = fy = 183.23):
#: `atan(cx/fx)` and `atan(cy/fy)`. The training cone above is CIRCULAR at 55 deg; the
#: sensor is 16:9, so **only 75% of the solid angle inside the 55 deg cone is actually
#: inside the real image** (Monte Carlo, 200k samples), and the shortfall is almost
#: entirely VERTICAL -- a target 45 deg off-axis vertically counts as tracked by the
#: pre-registered definition and is off the bottom of the frame.
#:
#: This is a shape mismatch between a circle and a rectangle, NOT a mount error and NOT
#: the open 5.8% `fx` defect (which is a RANGE error and cannot rotate a bearing).
#:
#: DECISION (2026-08-26): the 55 deg cone stays the headline gate -- it is pre-registered,
#: `POINTING_CONE_HALF_FOV_DEG` is pinned by `contract/tests/test_stage0_contract.py`, and both reward
#: terms are functions of `theta` alone, so they drive the target to the image CENTRE,
#: which is inside every candidate image shape. The rectangle is logged as ONE extra
#: number. It is a discontinuous indicator and STAGE0 §6.4 ties it to the P0.6 labeller,
#: so making it a reward would be a second unforced deviation.
ZED_HALF_FOV_H_DEG = 52.7
ZED_HALF_FOV_V_DEG = 37.3


def camera_target_geometry(
    env: "ManagerBasedRLEnv",
    body_name: str = "left_link6",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    command_name: str = "right_ee_pose",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(p_cam (N,3), cos_angle (N,), theta (N,))` -- the target in the optical frame.

    `theta` is the angle between the optical `+Z` axis and the ray to the TRUE target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    optical_pos_w, optical_quat_w = _optical_frame_world_pose(
        env, body_name, offset_pos, offset_quat, asset_name=asset_cfg.name
    )
    target_pos_w, _ = combine_frame_transforms(
        asset.data.root_pos_w,
        asset.data.root_quat_w,
        env.command_manager.get_command(command_name)[:, :3],
    )
    p_cam = subtract_frame_transforms(optical_pos_w, optical_quat_w, target_pos_w)[0]
    norm = p_cam.norm(dim=-1).clamp(min=1e-6)
    cos_angle = (p_cam[:, 2] / norm).clamp(-1.0, 1.0)
    return p_cam, cos_angle, torch.acos(cos_angle)


# ------------------------------------------------------------------ actor terms


def left_q_norm(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Term 1 (6). `(q - c)/s` over the 0.9 envelope -- the coordinates the action lives in.

    Same `_q_norm` the reacher uses, so `a = q_norm` means "hold" here too.
    """
    return _q_norm(env.scene[asset_cfg.name], asset_cfg.joint_ids)


def left_qdot_norm(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Term 2 (6). `q̇ / 0.15`. Delegates to the reacher's term, which is arm-agnostic --
    it reads whatever joints `asset_cfg` selects and divides by the deployment clamp."""
    return right_qdot_norm(env, asset_cfg)


def target_bearing_cam(
    env: "ManagerBasedRLEnv",
    body_name: str = "left_link6",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    command_name: str = "right_ee_pose",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Term 4 (3). Unit vector from the optical frame to the target, in the optical frame."""
    p_cam, _, _ = camera_target_geometry(
        env, body_name, offset_pos, offset_quat, command_name, asset_cfg
    )
    return p_cam / p_cam.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def target_range_norm(
    env: "ManagerBasedRLEnv",
    body_name: str = "left_link6",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    command_name: str = "right_ee_pose",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Term 5 (1). `clip(||p_cam|| / 2.0, 0, 1)` -- range, separated from bearing."""
    p_cam, _, _ = camera_target_geometry(
        env, body_name, offset_pos, offset_quat, command_name, asset_cfg
    )
    return (p_cam.norm(dim=-1, keepdim=True) / RANGE_NORM_M).clamp(0.0, 1.0)


# ------------------------------------------------------------------ diagnostics


def v5s_diagnostics(
    env: "ManagerBasedRLEnv",
    body_name: str = "left_link6",
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    command_name: str = "right_ee_pose",
    left_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    right_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    action_name: str = "left_arm_action",
) -> torch.Tensor:
    """Logging only; returns a zero scalar. Same obs-term hook `v5r_diagnostics` uses.

    `in_view_frac` is THE HEADLINE QUANTITY, logged every iteration so the training curve
    of the gate's numerator and denominator is visible without a separate rollout.
    """
    p_cam, cos_angle, theta = camera_target_geometry(
        env, body_name, offset_pos, offset_quat, command_name, left_asset_cfg
    )
    asset: Articulation = env.scene[left_asset_cfg.name]
    left_pos = asset.data.body_pos_w[:, left_asset_cfg.body_ids, :]
    right_pos = asset.data.body_pos_w[:, right_asset_cfg.body_ids, :]
    d_min = (left_pos.unsqueeze(2) - right_pos.unsqueeze(1)).norm(dim=-1).flatten(1).min(1).values

    term = env.action_manager.get_term(action_name)
    a = term.raw_actions

    # THE RECTANGLE, beside the cone. Two lines on `p_cam` in the OPTICAL frame, so this
    # makes no assumption about mount roll: the horizontal and vertical half-angles are
    # read off the same vector the cone test uses. See ZED_HALF_FOV_*_DEG above for why
    # this is logged and not rewarded.
    z = p_cam[:, 2].clamp(min=1e-6)
    in_rect = (
        (torch.atan2(p_cam[:, 0].abs(), z) <= math.radians(ZED_HALF_FOV_H_DEG))
        & (torch.atan2(p_cam[:, 1].abs(), z) <= math.radians(ZED_HALF_FOV_V_DEG))
        & (p_cam[:, 2] > 0.0)
    )

    # THE 0.9-ENVELOPE MARGIN on the trained arm, same definition
    # `tools/check_traj_margin.py` uses for the deployed stack: distance to the nearer
    # wall, PINNED below 0.01 rad. v3's hardware failure had 78% of steps pinned, so this
    # stays visible from iteration 1 rather than being discovered at evaluation.
    lo, hi = term.soft_limits
    q = env.scene[left_asset_cfg.name].data.joint_pos[:, term._joint_ids]
    margin = torch.minimum(q - lo, hi - q).min(dim=-1).values

    # `left_joint6` is a measured NULL DOF (§6.3: 0.02 deg of bearing authority per rad),
    # i.e. a zero-cost attractor for any action magnitude the policy has no other use for.
    # Logged BY NAME, never by a fixed column.
    j6 = list(term._joint_names).index("left_joint6")

    log = env.extras.setdefault("log", {})
    log["Metrics/v5s/in_view_frac"] = (
        cos_angle > math.cos(math.radians(POINTING_CONE_HALF_FOV_DEG))
    ).float().mean()
    log["Metrics/v5s/in_rect_frac"] = in_rect.float().mean()
    log["Metrics/v5s/bearing_deg_mean"] = torch.rad2deg(theta).mean()
    log["Metrics/v5s/bearing_deg_p50"] = torch.rad2deg(theta).median()
    log["Metrics/v5s/cam_target_dist_min"] = p_cam.norm(dim=-1).min()
    log["Metrics/v5s/inter_arm_min_dist"] = d_min.min()
    log["Metrics/v5s/mean_abs_action"] = a.abs().mean()
    log["Metrics/v5s/max_abs_action"] = a.abs().max()
    log["Metrics/v5s/abs_a_j6"] = a[:, j6].abs().mean()
    log["Metrics/v5s/envelope_margin_min_rad"] = margin.min()
    log["Metrics/v5s/frac_pinned_on_envelope"] = (margin < 0.01).float().mean()
    return torch.zeros(env.num_envs, 1, device=env.device)
