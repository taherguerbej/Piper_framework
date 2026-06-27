from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def target_in_camera(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("zed_cam"),
    command_name: str = "ee_pose",
) -> torch.Tensor:
    """Detect the orange target sphere in the ZED camera image.

    Returns (pixel_x_error, pixel_y_error, depth_to_target) normalized to [-1, 1].
    When no orange is detected, returns (0, 0, 0).
    """
    sensor = env.scene.sensors[sensor_cfg.name]

    rgb = sensor.data.output["rgb"]  # (N, H, W, 4) uint8 RGBA
    depth = sensor.data.output["distance_to_camera"]  # (N, H, W, 1) float

    N, H, W = rgb.shape[0], rgb.shape[1], rgb.shape[2]
    device = rgb.device

    # --- orange detection in RGB space ---
    # target sphere uses PreviewSurface diffuse_color=(1.0, 0.5, 0.0)
    # under dome lighting this renders roughly R>150, G∈[60,170], B<60
    r = rgb[..., 0]  # uint8
    g = rgb[..., 1]
    b = rgb[..., 2]
    mask = (r > 150) & (g > 60) & (g < 170) & (b < 60) & (r > g)
    mask_f = mask.float()  # (N, H, W)

    # --- centroid of detected pixels ---
    ys = torch.arange(H, device=device, dtype=torch.float32)
    xs = torch.arange(W, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    count = mask_f.sum(dim=(1, 2)).clamp(min=1.0)  # (N,)
    cx = (mask_f * grid_x).sum(dim=(1, 2)) / count
    cy = (mask_f * grid_y).sum(dim=(1, 2)) / count

    # pixel error normalised to [-1, 1] relative to image centre
    px_err = (cx - W / 2.0) / (W / 2.0)
    py_err = (cy - H / 2.0) / (H / 2.0)

    # --- depth at detected region ---
    # `distance_to_camera` writes inf/nan for pixels with no hit; scrub before
    # the masked mean or a single bad pixel turns the whole result into NaN.
    depth_sq = depth.squeeze(-1)  # (N, H, W)
    depth_sq = torch.nan_to_num(depth_sq, nan=0.0, posinf=0.0, neginf=0.0)
    depth_at_target = (depth_sq * mask_f).sum(dim=(1, 2)) / count
    # normalise [0, 5m] → [-1, 1]
    depth_norm = (depth_at_target / 2.5) - 1.0
    depth_norm = depth_norm.clamp(-1.0, 1.0)

    # --- zero out when nothing detected ---
    no_det = mask_f.sum(dim=(1, 2)) < 1.0
    px_err = torch.where(no_det, torch.zeros_like(px_err), px_err)
    py_err = torch.where(no_det, torch.zeros_like(py_err), py_err)
    depth_norm = torch.where(no_det, torch.zeros_like(depth_norm), depth_norm)

    return torch.stack([px_err, py_err, depth_norm], dim=-1)  # (N, 3)
