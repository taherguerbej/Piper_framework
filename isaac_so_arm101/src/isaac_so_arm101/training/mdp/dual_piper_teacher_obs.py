"""Observations and rewards for the dual-Piper teacher / reach-est stack.

v2 teacher: ground-truth target position + analytic optical-frame pose.
v3 reach-est: the policy no longer sees the true target — it sees a simulated
perception estimate (per-episode bias + per-step noise + 1-step delay +
FOV-conditional dropout) plus a staleness scalar. Rewards remain privileged
(true target); observations must not be.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply

from isaac_so_arm101.teacher_compat.dropout import BurstDropout

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg


#: THE POLICY VISIBILITY CONE -- a circular threshold on the angle between the optical +Z
#: axis and the ray to the target. **This is NOT the camera's optical field.**
#:
#: SPLIT FROM `HALF_FOV_DEG` ON 2026-09-01, VALUE DELIBERATELY UNCHANGED. Until then, one
#: name carried two different quantities: this cone, and the camera's actual horizontal
#: half-field. They were equal at 55.0 by coincidence of history, and a test pinned them to
#: each other. When the camera field was corrected to 52.640 deg (derived from the real
#: ZED's `fx = 183.23` -- see `HANDOFF_STEP10`), moving both together would have silently
#: redefined the reward `v5-S` was trained with. So they were split and only the camera moved.
#:
#: DO NOT CHANGE THIS VALUE without re-deriving `v5-S`'s gate. `model_399` was trained with
#: this cone in `left_camera_pointing_cone`, and its adopted standard -- static in-view
#: 0.7786, overall 1.0379 (`HANDOFF_stage3h_v5s_standard_2026-08-29.md`) -- is DEFINED
#: against 55.0. Changing it does not merely re-measure the checkpoint, it makes the
#: published gate numbers incomparable.
#:
#: It also would not fix the thing it looks like it should fix: the cone is CIRCULAR and the
#: sensor is 16:9, so only ~75% of the cone's solid angle is inside the real image and the
#: shortfall is almost entirely VERTICAL (`dual_piper_v5s_obs`). Matching this angle to the
#: horizontal half-field narrows the circle slightly and leaves the vertical gap untouched.
POINTING_CONE_HALF_FOV_DEG: float = 55.0


# ---------------------------------------------------------------------------
# Shared helper — compute optical-frame world pose from a wrist link + offset.
# ---------------------------------------------------------------------------


def _optical_frame_world_pose(
    env: "ManagerBasedRLEnv",
    body_name: str,
    offset_pos: tuple[float, float, float],
    offset_quat: tuple[float, float, float, float],
    asset_name: str = "robot",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (pos_w [N,3], quat_w [N,4]) of the optical frame."""
    asset: Articulation = env.scene[asset_name]
    body_id = asset.body_names.index(body_name)
    link_pos_w = asset.data.body_pos_w[:, body_id, :]     # (N, 3)
    link_quat_w = asset.data.body_quat_w[:, body_id, :]   # (N, 4) wxyz

    device = link_pos_w.device
    N = link_pos_w.shape[0]
    off_pos = torch.tensor(offset_pos, device=device, dtype=link_pos_w.dtype).expand(N, 3)
    off_quat = torch.tensor(offset_quat, device=device, dtype=link_pos_w.dtype).expand(N, 4)

    pos_w, quat_w = combine_frame_transforms(link_pos_w, link_quat_w, off_pos, off_quat)
    return pos_w, quat_w


# ---------------------------------------------------------------------------
# Observation terms.
# ---------------------------------------------------------------------------


def target_position_world(
    env: "ManagerBasedRLEnv",
    command_name: str = "right_ee_pose",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Target xyz in world frame, extracted from the ee_pose command."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        asset.data.root_pos_w, asset.data.root_quat_w, des_pos_b
    )
    return des_pos_w  # (N, 3)


def right_ee_to_target(
    env: "ManagerBasedRLEnv",
    command_name: str = "right_ee_pose",
    ee_body_name: str = "right_link6",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """3D vector from right EE to target, world frame. Privileged."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    target_pos_w, _ = combine_frame_transforms(
        asset.data.root_pos_w, asset.data.root_quat_w, des_pos_b
    )
    body_id = asset.body_names.index(ee_body_name)
    ee_pos_w = asset.data.body_pos_w[:, body_id, :]
    return target_pos_w - ee_pos_w  # (N, 3)


def inter_arm_min_distance(
    env: "ManagerBasedRLEnv",
    left_asset_cfg: SceneEntityCfg,
    right_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Return (N, 1) minimum distance between any left-arm link and right-arm link."""
    asset: Articulation = env.scene[left_asset_cfg.name]
    body_pos_w = asset.data.body_pos_w  # (N, B, 3)
    left_pos = body_pos_w[:, left_asset_cfg.body_ids, :]
    right_pos = body_pos_w[:, right_asset_cfg.body_ids, :]
    diff = left_pos.unsqueeze(2) - right_pos.unsqueeze(1)
    dists = torch.linalg.norm(diff, dim=-1)
    return dists.flatten(1).min(dim=1).values.unsqueeze(-1)


def left_camera_frame_pose(
    env: "ManagerBasedRLEnv",
    body_name: str,
    offset_pos: tuple[float, float, float],
    offset_quat: tuple[float, float, float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return (N, 7) — world pos (3) + quaternion wxyz (4) of the optical frame."""
    pos_w, quat_w = _optical_frame_world_pose(
        env, body_name, offset_pos, offset_quat, asset_name=asset_cfg.name
    )
    return torch.cat([pos_w, quat_w], dim=-1)


# ---------------------------------------------------------------------------
# v3: simulated perception estimate of the target.
# ---------------------------------------------------------------------------


class estimated_target_position(ManagerTermBase):
    """Simulated perception estimate of the target position (3D, world frame).

    Models a perception pipeline running on the left camera arm:

    - per-episode constant bias: sampled at reset ~ U(-0.01, 0.01) m per axis
    - per-step Gaussian noise: N(0, 0.01 m) per axis, only while visible
    - FOV-conditional dropout: the target is VISIBLE iff the angle between the
      optical +Z axis and the ray to the true target is < ``half_fov_deg``
      (same cone math as the ``left_camera_pointing_cone`` reward). While not
      visible the estimate freezes at the last valid value and staleness grows.
    - acquisition: before the FIRST detection of an episode the policy has no
      information (real perception has no estimate before first detection) —
      the term outputs the constant CENTER of the command sampling box (world
      frame, per env) with staleness pinned at the 30-step cap. Once the
      target has been seen (``acquired``), dropout freezes the last valid
      estimate as above.
    - 1-step delay: the term outputs the estimate computed on the previous
      env step (staleness is delayed alongside it so both stay consistent).
    - OPTIONAL ``force_visible``: evaluation-only override that bypasses the
      cone test so the estimate never goes stale. Default False.
    - OPTIONAL correlated dropout: ``extra_dropout_prob`` above is an i.i.d.
      per-step coin flip, so its occlusions last one step and staleness never
      climbs. Setting ``burst_mean_visible_steps`` / ``burst_mean_occluded_steps``
      additionally runs a two-state Markov chain per env, which produces the
      sustained-staleness regime real search generates (STRATEGY_V2 §7.2).
      Both default to None = OFF, and when off this term draws no extra random
      numbers and behaves exactly as it did for v3 training.

    The instance registers itself as ``env.dp_target_estimator`` so that the
    ``estimated_ee_to_target`` / ``estimate_staleness`` terms (declared AFTER
    this term in the obs group) can read the same delayed estimate.

    It also writes step-mean diagnostics into ``env.extras["log"]`` under
    ``Metrics/reach_est/...`` (rsl-rl averages these per iteration).
    """

    STALENESS_CAP = 30.0

    def __init__(self, cfg: "ObservationTermCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        N, dev = self.num_envs, self.device
        # Pre-acquisition output: center of the command sampling box, world frame.
        command_name = cfg.params.get("command_name", "right_ee_pose")
        ranges = getattr(env.cfg.commands, command_name).ranges
        center_b = torch.tensor(
            [
                0.5 * (ranges.pos_x[0] + ranges.pos_x[1]),
                0.5 * (ranges.pos_y[0] + ranges.pos_y[1]),
                0.5 * (ranges.pos_z[0] + ranges.pos_z[1]),
            ],
            device=dev,
        )
        self.box_center_w = env.scene.env_origins + center_b  # (N, 3)

        self._bias = torch.zeros(N, 3, device=dev)
        self._acquired = torch.zeros(N, dtype=torch.bool, device=dev)
        self._last_estimate = self.box_center_w.clone()
        self._staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
        # 1-step delay buffer: estimate/staleness computed on the previous step.
        self._delayed_estimate = self.box_center_w.clone()
        self._delayed_staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
        # Delayed outputs of the current step, read by dependent obs terms.
        self.output_estimate = self.box_center_w.clone()
        self.output_staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
        env.dp_target_estimator = self

    def _burst_chain(
        self,
        mean_visible_steps: float | None,
        mean_occluded_steps: float | None,
        seed: int,
    ) -> BurstDropout | None:
        """Lazily build the correlated-dropout chain; ``None`` when it is not configured."""
        if mean_visible_steps is None or mean_occluded_steps is None:
            return None
        chain = getattr(self, "_burst", None)
        if chain is None:
            chain = BurstDropout(
                self.num_envs,
                self.device,
                mean_visible_steps=mean_visible_steps,
                mean_occluded_steps=mean_occluded_steps,
                seed=seed,
            )
            self._burst = chain
        return chain

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        burst = getattr(self, "_burst", None)
        if burst is not None:
            burst.reset(env_ids)
        n = self._bias[env_ids].shape[0]
        bias_mag = self.cfg.params.get("bias_mag", 0.01)
        self._bias[env_ids] = (torch.rand(n, 3, device=self.device) * 2.0 - 1.0) * bias_mag
        self._acquired[env_ids] = False
        self._last_estimate[env_ids] = self.box_center_w[env_ids]
        self._staleness[env_ids] = self.STALENESS_CAP
        self._delayed_estimate[env_ids] = self.box_center_w[env_ids]
        self._delayed_staleness[env_ids] = self.STALENESS_CAP
        return {}

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        command_name: str = "right_ee_pose",
        body_name: str = "left_link6",
        offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        half_fov_deg: float = POINTING_CONE_HALF_FOV_DEG,
        noise_std: float = 0.01,
        bias_mag: float = 0.01,
        extra_dropout_prob: float = 0.0,
        ee_body_name: str = "right_link6",
        burst_mean_visible_steps: float | None = None,
        burst_mean_occluded_steps: float | None = None,
        burst_seed: int = 0,
        force_visible: bool = False,
    ) -> torch.Tensor:
        asset: Articulation = env.scene["robot"]

        # 1. True target world position (same source as target_position_world).
        command = env.command_manager.get_command(command_name)
        true_pos_w, _ = combine_frame_transforms(
            asset.data.root_pos_w, asset.data.root_quat_w, command[:, :3]
        )

        # 2. Visibility: pointing-cone geometry of the left optical frame, ANDed
        # with a per-step "detection succeeded" roll so extra_dropout_prob can
        # simulate missed detections even while geometrically in the FOV cone.
        optical_pos_w, optical_quat_w = _optical_frame_world_pose(
            env, body_name, offset_pos, offset_quat
        )
        z_local = torch.zeros_like(optical_pos_w)
        z_local[:, 2] = 1.0
        forward_w = quat_apply(optical_quat_w, z_local)
        forward_w = forward_w / forward_w.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        to_target = true_pos_w - optical_pos_w
        to_target = to_target / to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cos_angle = (forward_w * to_target).sum(dim=-1)
        visible = cos_angle > math.cos(math.radians(half_fov_deg))
        # force_visible: bypasses the geometric cone so the estimate stays fresh no
        # matter where the camera points, which is what lets an experiment vary the left
        # arm while holding estimate quality fixed. Noise, bias and the 1-step delay all
        # still apply — this makes the estimate always-available, not perfect.
        #
        # Default OFF. It was introduced as an evaluation-only control for P0.2, but
        # STAGE 1 / v5-R sets it in TRAINING on purpose (§5.7 / D4): paired with the
        # burst chain below it makes estimate availability a function of an independent
        # process instead of where the scripted left arm happens to point. Without that,
        # the reaching reward is non-stationary in left-arm behaviour and the coupling
        # the modular split exists to remove is rebuilt inside the objective.
        if force_visible:
            visible = torch.ones_like(visible)
        if extra_dropout_prob > 0.0:
            detected = torch.rand(self.num_envs, device=self.device) >= extra_dropout_prob
            visible = visible & detected
        # Correlated dropout, OFF unless both dwell times are set. Composes with (never
        # replaces) the geometric cone test and the i.i.d. roll: a detection survives
        # only if all of them pass. Draws from its own generator, so enabling it does
        # not shift the sim's RNG stream for anything else.
        burst = self._burst_chain(burst_mean_visible_steps, burst_mean_occluded_steps, burst_seed)
        if burst is not None:
            visible = visible & ~burst.step()

        # 3./4. Output the delayed estimate, then compute this step's estimate
        # into the delay buffer for the next step. Three regimes:
        #   visible               -> fresh estimate, staleness 0, acquired
        #   not visible, acquired -> freeze last valid estimate, staleness += 1
        #   never acquired        -> box center, staleness pinned at the cap
        out = self._delayed_estimate.clone()
        out_staleness = self._delayed_staleness.clone()

        self._acquired = self._acquired | visible
        noise = torch.randn(self.num_envs, 3, device=self.device) * noise_std
        fresh = true_pos_w + self._bias + noise
        vis3 = visible.unsqueeze(-1)
        acq3 = self._acquired.unsqueeze(-1)
        estimate = torch.where(
            vis3, fresh, torch.where(acq3, self._last_estimate, self.box_center_w)
        )
        self._staleness = torch.where(
            visible,
            torch.zeros_like(self._staleness),
            torch.where(
                self._acquired,
                self._staleness + 1.0,
                torch.full_like(self._staleness, self.STALENESS_CAP),
            ),
        )
        self._last_estimate = estimate
        self._delayed_estimate = estimate
        self._delayed_staleness = self._staleness.clone()

        self.output_estimate = out
        self.output_staleness = out_staleness

        # Diagnostics (per-iteration means in rsl-rl / tensorboard).
        ee_id = asset.body_names.index(ee_body_name)
        ee_pos_w = asset.data.body_pos_w[:, ee_id, :]
        log = env.extras.setdefault("log", {})
        log["Metrics/reach_est/ee_error_to_estimate"] = (ee_pos_w - out).norm(dim=-1).mean()
        log["Metrics/reach_est/estimate_error"] = (out - true_pos_w).norm(dim=-1).mean()
        log["Metrics/reach_est/mean_staleness_steps"] = out_staleness.mean()
        log["Metrics/reach_est/stale_fraction"] = (out_staleness > 0).float().mean()

        return out


def estimated_ee_to_target(
    env: "ManagerBasedRLEnv",
    ee_body_name: str = "right_link6",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Vector from right EE to the ESTIMATED target (world frame, N x 3).

    Derived from the same delayed estimate output by ``estimated_target_position``
    (which must appear earlier in the obs group) — never from the true target.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    body_id = asset.body_names.index(ee_body_name)
    ee_pos_w = asset.data.body_pos_w[:, body_id, :]
    return env.dp_target_estimator.output_estimate - ee_pos_w


def estimate_staleness(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Normalized staleness of the target estimate: min(staleness, 30) / 30, (N, 1)."""
    s = env.dp_target_estimator.output_staleness
    return (s.clamp(max=30.0) / 30.0).unsqueeze(-1)


# ---------------------------------------------------------------------------
# Reward terms.
# ---------------------------------------------------------------------------


def left_camera_pointing_cone(
    env: "ManagerBasedRLEnv",
    body_name: str,
    offset_pos: tuple[float, float, float],
    offset_quat: tuple[float, float, float, float],
    command_name: str = "right_ee_pose",
    half_fov_deg: float = POINTING_CONE_HALF_FOV_DEG,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Soft-cone reward for camera-arm pointing at the target.

    reward = max(0, cos_angle - cos_half_fov) / (1 - cos_half_fov) ∈ [0, 1]
    """
    asset: Articulation = env.scene[asset_cfg.name]
    optical_pos_w, optical_quat_w = _optical_frame_world_pose(
        env, body_name, offset_pos, offset_quat, asset_name=asset_cfg.name
    )

    # Target position in world frame.
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    target_pos_w, _ = combine_frame_transforms(
        asset.data.root_pos_w, asset.data.root_quat_w, des_pos_b
    )

    # Optical-frame +Z axis in world (ROS optical convention: +Z is forward).
    z_local = torch.zeros_like(optical_pos_w)
    z_local[:, 2] = 1.0
    forward_w = quat_apply(optical_quat_w, z_local)
    forward_w = forward_w / forward_w.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    to_target = target_pos_w - optical_pos_w
    to_target = to_target / to_target.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    cos_angle = (forward_w * to_target).sum(dim=-1)
    cos_half_fov = math.cos(math.radians(half_fov_deg))
    denom = max(1.0 - cos_half_fov, 1e-6)
    reward = (cos_angle - cos_half_fov).clamp(min=0.0) / denom
    return reward
