"""Task-specific reward functions for dual-Piper visual reach.

- inter_arm_collision_penalty: soft penalty on the minimum pairwise distance
  between selected left-arm and right-arm links. Distance-based instead of
  contact-sensor based because dual_piper.py sets activate_contact_sensors=False
  (capsule-mesh contact reporting still flaky in this Isaac Lab build).

- target_visible_bonus: small positive reward when enough orange pixels are
  detected in the camera image — encourages the camera arm to keep the target
  in view.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def inter_arm_collision_penalty(
    env: ManagerBasedRLEnv,
    left_asset_cfg: SceneEntityCfg,
    right_asset_cfg: SceneEntityCfg,
    threshold: float = 0.05,
    sharpness: float = 50.0,
) -> torch.Tensor:
    """Return a soft penalty (≥0) that grows as the closest left/right link pair
    falls below `threshold` metres.

    Reward weight should be negative — this function returns the magnitude.

    penalty = sigmoid(sharpness * (threshold - min_dist)) ∈ [0, 1]
    so it saturates to 1 at hard collision and decays smoothly past threshold.
    """
    asset: Articulation = env.scene[left_asset_cfg.name]  # same articulation
    body_pos_w = asset.data.body_pos_w  # (N, B, 3)

    left_pos = body_pos_w[:, left_asset_cfg.body_ids, :]   # (N, L, 3)
    right_pos = body_pos_w[:, right_asset_cfg.body_ids, :] # (N, R, 3)

    # pairwise distances per env: (N, L, R)
    diff = left_pos.unsqueeze(2) - right_pos.unsqueeze(1)
    dists = torch.linalg.norm(diff, dim=-1)
    min_dist = dists.flatten(1).min(dim=1).values  # (N,)

    return torch.sigmoid(sharpness * (threshold - min_dist))


def target_visible_bonus(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    pixel_threshold: int = 25,
) -> torch.Tensor:
    """Return 1.0 per env when the camera sees more than `pixel_threshold` orange
    pixels, 0.0 otherwise. Same orange-detection rule as visual_obs.target_in_camera.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    rgb = sensor.data.output["rgb"]  # (N, H, W, 4) uint8

    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    mask = (r > 150) & (g > 60) & (g < 170) & (b < 60) & (r > g)
    count = mask.flatten(1).sum(dim=1)  # (N,) int

    return (count > pixel_threshold).float()
