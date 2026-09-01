"""Dual-Piper reach env with a RENDERED wrist camera and a visible target sphere.

Prerequisite for the perception student (RGB-D -> 3D target position). This is
NOT an action-distillation variant: the observation group is byte-identical to
v3 (51D), the rewards are identical, and the estimator is identical. The only
additions are

  1. ``target_marker`` — a physics-free sphere placed exactly at the
     ``right_ee_pose`` command's world pose so the camera has something to see,
     and
  2. ``wrist_cam`` — a ``TiledCamera`` on ``left_link6`` at the ZED's PHYSICAL
     left-lens frame, composed from the dual_piper.urdf mount chain.

     Since the 2026-08-14 mount fix this is the SAME frame as the analytic
     ``ZED_OPTICAL_OFFSET_*`` that the v3 policy's pointing reward, visibility
     flag and ``left_camera_frame_pose`` observation all use — the chain and the
     constant agree to 0.0026 mm and 0.00035 deg. The rendered field and the
     reward cone therefore coincide, which is what makes image-to-flag pairing
     for the perception student sound. See the ``URDF_OPTICAL_OFFSET_*`` block
     below.

     CORRECTED 2026-08-14: this docstring used to say the constant "omits the
     optical axis-swap and points 90 deg away, into the arm". That was wrong and
     backwards — the missing ``-1.5708`` pitch was in ``left_zed_mount_joint``,
     not in the constant. The constant's rotation is a pure Rz(-45 deg), so its
     +Z IS link6 +Z, the gripper approach axis, which is where an eye-in-hand
     lens belongs; the pre-fix URDF chain was the one pointing 90.0000 deg off.
     Do NOT "fix" the reward to match the old chain. See the HISTORY block below.

and one render-only correction, ``hide_zed_housing``: the ZED's own housing box
is made invisible, because the lens frame sits INSIDE it. See the
``hide_zed_housing`` block below.

Neither enters the observation space. A frozen v3 checkpoint runs here
unchanged; the camera is a data-collection sensor only.

Why a kinematic rigid body and not ``VisualizationMarkers``
-----------------------------------------------------------
The v3 goal marker is a ``VisualizationMarkers`` PointInstancer driven by the
command term's ``debug_vis`` hook, which is updated from an app post-update
event subscription — i.e. outside the env's step ordering, with no guarantee it
is written before the RTX sensor renders in the same step. We need the sphere's
pose to be exactly the commanded pose in every rendered frame, and we need to
be able to ASSERT that. So the marker here is a real scene asset whose pose is
written through the physics/fabric path (``write_root_pose_to_sim``) by
``DualPiperVisionEnv``, immediately before the render loop.

The v3 debug marker is disabled in this variant (``debug_vis = False``): it is
a 0.03 m sphere at the same location and would occlude the 0.025 m target.

Physics neutrality
------------------
``target_marker`` is spawned with ``collision_props=None`` — no
``UsdPhysics.CollisionAPI`` is applied at all, so it has no collider to
interact with — and with ``kinematic_enabled=True`` + ``disable_gravity=True``,
so PhysX never integrates it. The dynamics the frozen v3 policy experiences are
therefore unchanged from the v3 task.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms

from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaac_so_arm101.training.dual_piper_teacher_joint_pos_env_cfg import (
    DualPiperTeacherJointPosEnvCfg,
)


##
# Camera geometry constants.
#
# Resolution must be divisible by 14 in both dimensions (DINOv2 patch size).
# 154 = 14*11, 112 = 14*8.
#
# P4 TEST 1 (`P4_VALIDATION_RESULTS_2026-08-31.md`) raised this from 98x70 to the value
# `labels.IMAGE_WIDTH/IMAGE_HEIGHT` has been FROZEN at all along, closing a live split.
# At 98x70 the camera this cfg spawns produced a K that disagreed with
# `labels.default_intrinsics()` by 28.0 -- 560x over `p3_isaac_replication.py:485`'s own
# `dK > 0.05 -> ABORT` gate, i.e. the training env would have aborted the contract test
# the P3.5 replication passes. After the change the disagreement is 8.51e-07: 0.223 of
# one float32 ULP at 53.916, exact equality once both are cast to float32.
#
# Blast radius MEASURED, not argued. The fully instantiated config trees for
# `DualPiperV5SEnvCfg` (764 leaves) and `DualPiperV5REnvCfg` (852 leaves) diff to ZERO
# differing paths across the change, so `model_399` and its bit-determinism cannot be
# affected; this cfg diffs at exactly `scene.wrist_cam.{width,height}` and nothing else.
# `focal_length` stays SOLVED from the half-FOV (`_focal_length_for_half_fov(52.640, ...)`
# = 7.336424481592235) -- it must never be hand-set to compensate for a resolution.
##

CAMERA_WIDTH: int = 224
CAMERA_HEIGHT: int = 126

#: The CAMERA's horizontal half-field, and the ONLY thing `focal_length` is solved from.
#: Must equal `perception.labels.HALF_FOV_DEG`; `test_labels.py` reads both from source.
#: Until 2026-09-01 the focal length was solved from the pointing-cone REWARD parameter
#: (see `__post_init__`), which tied the rendered field to a policy threshold. Those are now
#: separate quantities and the link is deliberately cut -- see the note at the solve site.
CAMERA_HALF_FOV_DEG: float = 52.640

# Horizontal aperture of a 35 mm spherical projector — Isaac Sim's default, and
# what the existing repo camera cfgs use. Kept fixed; focal length is the free
# parameter solved for the required FOV (see `_focal_length_for_half_fov`).
CAMERA_HORIZONTAL_APERTURE: float = 20.955

##
# Where the rendering camera is mounted.
#
# These values are the composition of the dual_piper.urdf fixed-joint chain
#   left_link6 -> left_zed_mount_joint -> left_zed_camera_center_joint
#              -> left_zed_left_camera_joint -> left_zed_left_camera_joint_optical
# i.e. where the ZED's left lens physically is.
#
# As of 2026-08-14 they are also `ZED_OPTICAL_OFFSET_POS/QUAT` — the URDF chain
# and the analytic training constant agree to 0.0026 mm and 0.00035 deg (pure
# rounding residue: the URDF writes 0.7854 for pi/4, the constant is stored to
# 5 dp). The rendered field and the pointing reward / visibility flag / 51D
# observation therefore describe the SAME cone. Image-to-flag pairing for
# perception-student training is now sound.
#
# HISTORY, so the earlier comment here is not re-derived from scratch: until
# 2026-08-14 `left_zed_mount_joint` was `rpy="0 0 0.7854"` — a pure yaw with no
# pitch. The trailing ROS body->optical joint maps the ZED body's +X (not +Z) to
# the view direction, so that forced the lens axis into link6's XY plane, aimed
# 90.00 deg off the gripper approach axis. This block used to assert that the
# analytic constant was the wrong one "in TWO ways" (missing axis-swap, flipped
# yaw sign). Both claims were wrong: the two rotations share an identical
# image-right axis (0.7071, -0.7071, 0) and differed by exactly one 90 deg pitch
# about it. Restoring that pitch — the value HANDOFF_phase2_zed_renderer.md
# recorded as "the correct flip" but never wrote to any URDF — makes the chain
# reproduce the constant exactly. The constant was right all along.
#
# The 2026-08-13 measurement that the target sits at camera-frame Z = -0.275 m,
# 0/80 frames in view, was a symptom of the same 90 deg, not a second
# independent blocker. It should not reproduce now.
#
# NOT yet verified against the physical rig: scripts/hw/collect_handeye.py
# measures T_link6_cam by eye-in-hand calibration and has never been run.
##

URDF_OPTICAL_OFFSET_POS: tuple[float, float, float] = (-0.08374, 0.001113, 0.035)
URDF_OPTICAL_OFFSET_QUAT: tuple[float, float, float, float] = (0.92388, 0.0, 0.0, -0.382683)

# Near/far clip (m). Near is kept small: IsaacLab warns that the near clip can
# shift the effective camera origin forward, which would bias
# `distance_to_image_plane` against the analytic optical frame.
CAMERA_CLIPPING_RANGE: tuple[float, float] = (0.01, 20.0)

##
# The ZED housing box has to be hidden, because the lens is inside it.
#
# `left_zed_camera_center` carries a 0.03 x 0.163 x 0.037 visual box at
# `xyz 0 0 -0.016` (dual_piper.urdf:299-314), so in that link's frame it spans
#     x: -0.0150 .. +0.0150   y: -0.0815 .. +0.0815   z: -0.0345 .. +0.0025
# and the left-lens frame at (-0.01, 0.06, 0) is INSIDE it on all three axes —
# on z by only 2.5 mm. The composed optical +Z resolves to camera_center's +X,
# so the far wall sits at 0.015 - (-0.010) = 0.0250 m dead ahead.
#
# That is exactly what the sensor returned before this was added: a constant
# 0.0250 m plane owning 44.7% of the frame, 71.5% of pixels closer than 10 cm,
# and a uniform dark-grey slab in RGB matching `zed_mat` (0.25, 0.25, 0.25).
# The URDF offset is not at fault — it is right, and the housing is in the way.
#
# A real ZED never sees its own housing, so hiding it is the correct fix rather
# than a workaround. `UsdGeom` visibility is a RENDER-ONLY attribute: the
# CollisionAPI on the housing is untouched, PhysX is unaffected, and the physics
# neutrality guaranteed above therefore still holds. Set False to reproduce the
# pre-fix measurement.
#
# Only `left_zed_camera_center` actually carries geometry; the other `left_zed*`
# links are massless frame markers, so hiding the whole subtree is a no-op for
# them and stays correct if a mesh is ever added to one.
#
# UNAFFECTED by the 2026-08-14 mount flip. The lens-inside-housing geometry is
# internal to the ZED chain (camera_center -> left_camera -> optical), none of
# which changed; `left_zed_mount_joint` only reorients the whole assembly on the
# wrist. Optical +Z is still camera_center +X and the wall is still 0.0250 m
# ahead, so this hide is still required. Two separate URDF problems, one fixed.
##

HIDE_ZED_PRIM_PATH_SUBSTR: str = "/Robot/left_zed"

# Target sphere: 5 cm diameter, saturated red, fully dielectric so it reads as a
# flat colour blob rather than picking up specular highlights off the dome light.
TARGET_MARKER_RADIUS: float = 0.025
TARGET_MARKER_COLOR: tuple[float, float, float] = (1.0, 0.05, 0.05)


def _focal_length_for_half_fov(half_fov_deg: float, horizontal_aperture: float) -> float:
    """Focal length (cm) giving a horizontal HALF-FOV of ``half_fov_deg``.

    Inverse of ``half_fov = atan(horizontal_aperture / (2 * focal_length))``.
    Derived rather than hardcoded so it cannot drift from the pointing-cone
    reward's ``half_fov_deg``, which is the value the estimator's geometric
    visibility flag uses.
    """
    return (0.5 * horizontal_aperture) / math.tan(math.radians(half_fov_deg))


##
# Target marker — physics-free sphere at the commanded target pose.
##

TARGET_MARKER_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/TargetMarker",
    spawn=sim_utils.SphereCfg(
        radius=TARGET_MARKER_RADIUS,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=TARGET_MARKER_COLOR,
            metallic=0.0,
            roughness=0.9,
        ),
        # collision_props deliberately omitted -> no CollisionAPI is applied.
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=True,
            disable_gravity=True,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
    ),
    # Centre of the command sampling box; overwritten every step anyway.
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.325, -0.175, 0.35)),
)


##
# Env cfg.
##


@configclass
class DualPiperVisionEnvCfg(DualPiperTeacherJointPosEnvCfg):
    """v3 reach env + visible target sphere + wrist TiledCamera. Obs still 51D."""

    def __post_init__(self):
        super().__post_init__()

        # Rendering is the dominant cost; this variant is for data collection
        # and evaluation, not 4096-env training.
        self.scene.num_envs = 16

        # The v3 goal-pose debug marker is a 0.03 m sphere drawn at the same
        # pose as our 0.025 m target; leaving it on would occlude the target in
        # every frame. The command itself is untouched.
        self.commands.right_ee_pose.debug_vis = False

        # Visible target.
        self.scene.target_marker = TARGET_MARKER_CFG

        # Wrist camera. The half-FOV is the CAMERA constant, not the reward's.
        #
        # CHANGED 2026-09-01. This used to read
        #     half_fov_deg = self.rewards.left_camera_pointing.params["half_fov_deg"]
        # so that "the rendered field and the estimator's geometric `visible` flag describe
        # the same cone by construction". That construction is now DELIBERATELY BROKEN,
        # because the two quantities were shown to be different things: the camera's optical
        # field is a measurement (52.640 deg, derived from the real ZED's fx=183.23), while
        # the pointing cone is a pre-registered policy threshold (55.0 deg) that `model_399`
        # was trained against and that must not move (HANDOFF_STEP10 §4).
        #
        # CONSEQUENCE, stated rather than hidden: the estimator's geometric `visible` flag
        # now describes a cone 2.36 deg WIDER than the rendered image's horizontal half-field,
        # so a target between 52.640 and 55.0 deg off-axis reads "visible" while being off the
        # frame. That gap already existed and was larger in the vertical axis -- the cone is
        # circular and the sensor is 16:9, so only ~75% of the cone's solid angle is inside
        # the image (`dual_piper_v5s_obs`). Tying the two constants together never fixed that;
        # it only hid the horizontal component of it.
        focal_length = _focal_length_for_half_fov(CAMERA_HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)

        self.scene.wrist_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam",
            update_period=0.0,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            # distance_to_image_plane = perpendicular Z (a depth map), which is
            # what perception.geometry.backproject expects and what the real
            # ZED publishes on depth_registered. NOT distance_to_camera.
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=focal_length,
                horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
                clipping_range=CAMERA_CLIPPING_RANGE,
            ),
            offset=TiledCameraCfg.OffsetCfg(
                pos=URDF_OPTICAL_OFFSET_POS,
                rot=URDF_OPTICAL_OFFSET_QUAT,
                convention="ros",
            ),
        )


@configclass
class DualPiperVisionEnvCfg_PLAY(DualPiperVisionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


##
# Env — syncs the target marker to the command before anything renders.
##


class DualPiperVisionEnv(ManagerBasedRLEnv):
    """``ManagerBasedRLEnv`` that keeps ``target_marker`` on the commanded pose.

    Ordering matters, and it is subtler than "sync at the top of step".
    ``ManagerBasedRLEnv.step`` renders RTX sensors *inside* the physics
    decimation loop but resamples the command at the *end* of the step, so
    there are two different poses in play on a resample step:

    * the command in force while the frame was rendered, and
    * the command in force once ``step`` returns.

    The sphere is synced at BOTH ends of ``step``. The leading sync makes the
    rendered frame show the command that is actually in force during that step;
    the trailing sync re-establishes the invariant ``marker pose == current
    command pose`` after the end-of-step resample, so anything that inspects
    the env between steps sees a consistent scene. Without the trailing sync
    the marker sits on the *previous* command for one full step after every
    resample (every 120 steps at ``sim.dt=1/60``, ``decimation=2``,
    ``resampling_time_range=(4.0, 4.0)``), which is invisible in a short test
    and silently corrupts one frame in every resample cycle.

    ``_reset_idx`` is overridden too because ``command_manager.reset`` runs
    inside it, after ``mode="reset"`` events — a reset-mode event term would
    otherwise see a stale command.

    For data collection, pair the rendered frame with
    :attr:`target_marker_pose_w` rather than with a freshly read command: that
    attribute records the pose the sphere actually had when the frame was
    rendered. On a resample step the live command has already moved on, so
    reading ``command_manager`` after ``step`` mislabels that frame.
    """

    command_name: str = "right_ee_pose"
    marker_name: str = "target_marker"

    def _sync_target_marker(self):
        marker: RigidObject = self.scene[self.marker_name]
        robot = self.scene["robot"]
        command = self.command_manager.get_command(self.command_name)
        # Same root-frame -> world transform the reward and the
        # `target_position_world` observation use, so the sphere lands exactly
        # on the target the policy is rewarded for reaching.
        pos_w, quat_w = combine_frame_transforms(
            robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3], command[:, 3:7]
        )
        pose_w = torch.cat([pos_w, quat_w], dim=-1)
        marker.write_root_pose_to_sim(pose_w)
        # Label for the frame rendered with the sphere in this pose.
        self.target_marker_pose_w = pose_w.clone()

    def step(self, action):
        self._sync_target_marker()  # frame renders on the in-force command
        out = super().step(action)
        self._sync_target_marker()  # re-pair after the end-of-step resample
        return out

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._sync_target_marker()
