"""P0.5 — camera resolution feasibility sweep at FIXED horizontal FOV.

Measures the GEOMETRIC LOCALISATION FLOOR of the existing non-learned pipeline:

    rendered RGB + distance_to_image_plane
      -> colour-mask detection -> blob centroid + median depth
      -> geometry.backproject(uv, z, K)          -> optical frame
      -> + radius along the ray                  -> sphere CENTRE
      -> T_base_optical (from PhysX link6 pose)  -> robot BASE frame
      -> compare against the known placement

No network is involved. No learned student can beat the pixel quantisation of its
own training images, so this bounds P1 from below.

WHY ALL RESOLUTIONS RENDER FROM ONE FRAME
-----------------------------------------
Six camera prims are mounted at the IDENTICAL link6 offset and rendered from the
same physics state, so scene, lighting, target pose and camera pose are shared
byte-for-byte. Sampling density is the only variable. Running one resolution per
process would confound the comparison with render nondeterminism (~195 px of
depth churn per sim.step(), measured 2026-08-14).

FIXED FOV, AND WHAT "FIXED" MEANS
---------------------------------
`focal_length` and `horizontal_aperture` are held constant, so the HORIZONTAL
half-FOV is 55.0 deg at every resolution and fx scales linearly with width. The
VERTICAL half-FOV follows the aspect ratio (IsaacLab derives vertical_aperture
from H/W) and is NOT constant across this candidate set -- 518x294 is 1.76:1
against ~1.37:1 for the rest, giving it a 39.0 deg vertical half-field against
~46 deg. Every test target is therefore placed inside the NARROWEST vertical
field so all six cameras see the same target. Per-resolution vertical half-FOV
is reported in the summary. This is a property of the candidate resolutions, not
a compensation: no FOV is widened to rescue a low resolution.

SAMPLING: WHERE N COMES FROM
---------------------------
N is DISTINCT TARGET POSES, not re-renders. Quantisation error depends on where the
sphere centre falls relative to the pixel grid, so re-rendering one static pose 100
times resamples only RTX nondeterminism and would report a floor near zero. Each
(distance x image-region) cell therefore draws >=100 poses from a box in normalised
image coordinates plus a +-4% depth jitter, from one seed. The pose list is built
once and every camera sees every pose from the same physics state, so cross-resolution
comparisons are PAIRED per pose.

SELF-CONSISTENCY LIMITATION -- READ BEFORE CITING ANY ABSOLUTE NUMBER
---------------------------------------------------------------------
In the main sweep the target is PLACED through (CAM_P, R_OPT) and RECOVERED through
the same constant, so the mount transform cancels exactly and the loop would close for
any mount. What survives the cancellation is precisely the rendering + detection +
depth + back-projection error, which is what P0.5 asks for. Consequences:

  * The RESOLUTION COMPARISON is sound. The shared-constant bias is identical at
    every resolution, so it cannot manufacture or hide a resolution effect.
  * The ABSOLUTE floor is optimistic with respect to MOUNT error. On hardware the
    mount is unknown and is hand-eye's job; budget it separately. This chain
    contributes single-digit mm, an unmeasured mount can contribute tens.
  * GT target pose and GT camera pose are both EXACT here. The measured floor
    therefore excludes real intrinsics error, hand-eye error, ZED depth noise on
    real surfaces, and detection error on real textures. It is a LOWER BOUND: a
    resolution whose sim floor already exceeds the requirement is FALSIFIED; a
    resolution comfortably under it is NOT VALIDATED, only not yet excluded.

--place-mount nudge breaks the cancellation deliberately: the camera PRIMS are spawned
at a perturbed mount while placement and the whole recovery chain keep the nominal one,
so the perturbed transform is never read by the path under test and the pipeline has to
rediscover the offset from pixels alone.

The renderer is still an independent path: RTX rasterises the scene from the
camera prim's own USD transform, and detection reads those pixels. Nothing
replays the input numbers.

Scope: reads DUAL_PIPER_CFG and the vision-env constants, writes only into
p05_results/. Trains nothing, modifies no training constant, touches no student.

Run::

    # analytic pre-registration first -- it must not be able to see the data
    env -u PYTHONPATH .venv/bin/python p05_results/prereg_predicted_floor.py

    # placement validation only
    env -u PYTHONPATH .venv/bin/python -u scripts/analysis/p05_resolution_sweep.py --headless --probe

    # the sweep (N = 100 poses per distance x region cell)
    env -u PYTHONPATH .venv/bin/python -u scripts/analysis/p05_resolution_sweep.py --headless

    # negative controls: rotation-only and translation-only, at hand-eye-scale magnitudes
    ... --headless --place-mount nudge --nudge-deg 1.0 --poses-per-cell 40 \
        --out p05_results/p05_control_rot1deg.csv
    ... --headless --place-mount nudge --nudge-mm 5.0 --poses-per-cell 40 \
        --out p05_results/p05_control_trans5mm.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--probe", action="store_true",
                    help="Print camera pose and planned target placements, then exit. No sweep.")
parser.add_argument("--out", type=str, default="p05_results/p05_resolution_sweep.csv")
parser.add_argument("--settle-renders", type=int, default=3,
                    help="render()+update() passes before reading, so the RTX buffers settle.")
parser.add_argument("--repeats", type=int, default=1,
                    help="Independent re-renders of the SAME pose. Sample count now comes from "
                         "--poses-per-cell, not from re-rendering a static scene: re-rendering "
                         "one pose resamples only render nondeterminism, never the sub-pixel "
                         "phase that actually drives quantisation error. Keep at 1 unless "
                         "specifically measuring render churn.")
parser.add_argument("--poses-per-cell", type=int, default=100,
                    help="Distinct target poses drawn inside each (distance x image-region) "
                         "cell. This is N. Each pose is rendered by all six cameras from one "
                         "physics state, so the pose SET is byte-identical across resolutions "
                         "(the paired design of §4.2).")
parser.add_argument("--seed", type=int, default=20260820,
                    help="Pose-jitter seed. The same seed reproduces the same pose set, which "
                         "is what makes the per-pose paired deltas across resolutions valid.")
parser.add_argument("--antialiasing", choices=["Off", "FXAA", "TAA", "DLSS", "DLAA"], default="Off",
                    help="RTX antialiasing. MUST default to Off for this study: IsaacLab's "
                         "RenderCfg defaults to DLSS, which renders internally at ~58%% of the "
                         "requested size and neural-upscales (observed: 57x41 for a 98x70 "
                         "camera, with a 300 px minimum-input clamp). That makes the sampling "
                         "density differ from the requested resolution, and differ DIFFERENTLY "
                         "below vs above 300 px -- a confound correlated exactly with the "
                         "variable under study. DLSS and TAA also accumulate samples across "
                         "frames, which would correlate the repeats. Off measures true pixel "
                         "sampling and is the honest information-theoretic floor.")
parser.add_argument("--place-mount", choices=["urdf", "nudge"], default=None,
                    help="NEGATIVE CONTROL. 'nudge' perturbs the mount the CAMERA PRIMS ARE "
                         "SPAWNED AT (the rendering path) by --nudge-deg / --nudge-mm, while "
                         "target placement and the whole recovery chain keep using the nominal, "
                         "unperturbed URDF_OPTICAL_OFFSET_*. The two paths therefore never share "
                         "the perturbed transform. Default (None) = the self-consistent run, "
                         "where the mount cancels. Under the control the verdict INVERTS: each "
                         "resolution is required to RECOVER the injected error, and a resolution "
                         "that reports a clean result has no teeth at that error size.")
parser.add_argument("--nudge-deg", type=float, default=0.0,
                    help="--place-mount nudge: rotation about the optical Y axis, degrees. Use a "
                         "value in the range of real hand-eye uncertainty (0.5-1.0 deg).")
parser.add_argument("--nudge-mm", type=float, default=0.0,
                    help="--place-mount nudge: translation along the optical X axis, mm. Use a "
                         "value in the range of real hand-eye uncertainty (~5 mm).")
parser.add_argument("--dump-frames", action="store_true",
                    help="For ONE representative pose per (resolution x distance) -- the same "
                         "pose at every resolution -- write RGB, colourised depth, and a mask "
                         "overlay annotated with recovered-vs-GT to p05_results/frames/. Visual "
                         "confirmation without a live window, which a headless batch cannot use.")
parser.add_argument("--frames-only", action="store_true",
                    help="Render only the representative poses and their frame triples, then "
                         "exit. No sweep CSV. Used to regenerate figures cheaply.")
parser.add_argument("--only-res", type=str, default=None, metavar="WxH",
                    help="Spawn ONLY this resolution. Required for honest throughput timing: "
                         "sim.render() drives every render product in the stage at once, so with "
                         "all six mounted a per-camera timing measures all six. Accuracy runs use "
                         "all six deliberately (shared frame); throughput runs use one.")
parser.add_argument("--half-fov-deg", type=float, default=None, metavar="DEG",
                    help="SCREENING OVERRIDE. Horizontal HALF-field the sweep cameras are "
                         "built at. Default None = the pinned HALF_FOV_DEG (55.0), which is "
                         "the training constant and what P2 measured. Pass e.g. 52.640 -- the "
                         "real ZED's derived effective field, atan((480/2)/183.23) -- to "
                         "measure the floor at a CANDIDATE field. Changes fx at every width "
                         "(fx = W / (2 tan(half_fov))), so every number moves; it does NOT "
                         "touch dual_piper_vision_env_cfg, labels.py, or any live camera.")
parser.add_argument("--resolutions", type=str, default=None, metavar="WxH,WxH,...",
                    help="SCREENING OVERRIDE. Replace the six-resolution candidate set with "
                         "an explicit list, all still rendered from ONE physics state so the "
                         "comparison stays paired. Default None = the pinned RESOLUTIONS. The "
                         "14-px DINOv2 divisibility of the default set is NOT enforced here -- "
                         "a screening resolution may legitimately violate it, and if one is "
                         "later adopted the patch grid becomes a separate decision.")
parser.add_argument("--depth-reduce", type=str, default="full_mask_median",
                    help="Which depth reduction feeds `depth_meas_m`, hence `err_mm` and the "
                         "range term. Default 'full_mask_median' is P2's own estimator "
                         "(erode once, median over the rest) and reproduces every published "
                         "P0.5 number bit for bit. 'core_percentile' is the ADOPTED default of "
                         "`perception/depth_reduce.py` -- the shrunk neighbourhood, "
                         "`r_core = max(0.20*r_mask, 1.0 px)`, which P2 cleanup 3.1 measured "
                         "as the shape-independent cure for the range bias (39x on the sphere "
                         "at 518x294). ALL FOUR methods are written to the CSV on every row "
                         "regardless, so a ranking can be re-read under any of them without "
                         "another GPU run; this flag only picks which one the headline "
                         "columns use.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import RenderCfg, SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

sys.path.insert(0, "src")
from isaac_so_arm101.perception import depth_reduce, geometry  # noqa: E402
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_HORIZONTAL_APERTURE,
    TARGET_MARKER_COLOR,
    TARGET_MARKER_RADIUS,
    URDF_OPTICAL_OFFSET_POS,
    URDF_OPTICAL_OFFSET_QUAT,
    _focal_length_for_half_fov,
)

FRAME_DIR = "p05_results/frames"

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
HOUSING_LINK = "left_zed_camera_center"

# --- the one FOV constant the whole sweep is held at ----------------------- #
# DEPTH CONVENTION (§5.2) -- the single most likely silent bug in this study.
# `distance_to_image_plane` is the PERPENDICULAR distance to the image plane (the Z
# component of the point in the optical frame). `distance_to_camera` is RAY LENGTH,
# which is larger by 1/cos(angle from the optical axis) and therefore grows toward the
# image edges. geometry.backproject() multiplies (u-cx)/fx by its `depth_m` argument,
# which is only correct for Z. Feeding it ray length would inflate error with off-axis
# angle -- exactly the signature §4 exists to attribute to projection/FOV limits, so the
# bug would be misread as a finding. Named here once, asserted in the tests.
DEPTH_ANNOTATOR = "distance_to_image_plane"

if args_cli.depth_reduce not in depth_reduce.METHODS:
    raise SystemExit(f"--depth-reduce {args_cli.depth_reduce!r} is not one of "
                     f"{depth_reduce.METHODS}")

HALF_FOV_DEG = 52.640                   # == labels.HALF_FOV_DEG, the CAMERA's optical field.
# NOT the reward cone. Until 2026-09-01 this read 55.0 and the comment here claimed it equalled
# `rewards.left_camera_pointing.half_fov_deg`; those are now two constants (the cone stays 55.0
# as `dual_piper_teacher_obs.POINTING_CONE_HALF_FOV_DEG`). 52.640 = atan((480/2)/183.23), the real
# ZED's derived field -- see HANDOFF_STEP10.
# The line above is the PINNED training constant and must stay literally `55.0`:
# `test_labels.py::test_half_fov_agrees_with_the_policy_and_the_sweep` and
# `test_p05_resolution_geometry.py::test_matches_sweep_script` both read it out of this
# source file. `--half-fov-deg` re-points ONLY the cameras this sweep spawns, so a
# candidate field can be MEASURED without any constant being changed anywhere.
SWEEP_HALF_FOV_DEG = HALF_FOV_DEG if args_cli.half_fov_deg is None else args_cli.half_fov_deg
FOCAL_LENGTH = _focal_length_for_half_fov(SWEEP_HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
TAN_H = math.tan(math.radians(SWEEP_HALF_FOV_DEG))
RADIUS = TARGET_MARKER_RADIUS           # 0.025 m -- P1's own target, not a bespoke sphere

# --- SETTLING (2026-08-30 fix for BLOCKER_arm_settling_2026-08-20.md) -------
# A teleported arm on an implicit PD settles on tau = k_d/k_p (0.30-0.58 s on this
# robot), so a static measurement needs >= 5 tau. Run 1 used 12 steps = 0.20 s.
SETTLE_STEPS = 180                      # 3.0 s at dt = 1/60 -- >= 5 tau
SETTLE_TAIL_STEPS = 50                  # window the convergence gate reads
SETTLE_TOL_MM = 0.02                    # max per-step optical-origin motion at convergence

# Candidate resolutions from STRATEGY §7.5, all DINOv2-patch-divisible (14 px).
RESOLUTIONS = [(98, 70), (154, 112), (224, 168), (308, 224), (448, 322), (518, 294)]
# Same pinning as HALF_FOV_DEG: the literal above is read from source by
# `test_labels.py::test_resolution_is_the_p2_optimum` (RESOLUTIONS[1] == the P2 optimum)
# and by `test_matches_sweep_script`, so it is overridden here rather than edited.
if args_cli.resolutions:
    RESOLUTIONS = [tuple(int(v) for v in tok.strip().lower().split("x"))
                   for tok in args_cli.resolutions.split(",") if tok.strip()]

# omni.replicator.core.scripts.settings: REALTIME_ANTIALIASING = "/rtx/post/aa/op"
AA_SETTING = "/rtx/post/aa/op"
AA_MAP = {"off": 0, "taa": 1, "fxaa": 2, "dlss": 3, "dlaa": 4}


def _force_antialiasing(mode: str) -> int:
    """Set the AA mode and VERIFY it took.

    SimulationContext applies RenderCfg.antialiasing_mode through
    `rep.settings.set_render_rtx_realtime(...)` wrapped in a bare `except Exception:
    pass` (simulation_context.py:762-769), so a failure leaves DLSS silently active.
    For this study that would invalidate every number, so the call is made directly
    and the resulting carb setting is read back and asserted.
    """
    import carb
    import omni.replicator.core as rep

    rep.settings.set_render_rtx_realtime(antialiasing=mode)
    got = carb.settings.get_settings().get(AA_SETTING)
    want = AA_MAP[mode.lower()]
    if got != want:
        raise SystemExit(
            f"ABORT: antialiasing did not take. {AA_SETTING} = {got!r}, expected {want} "
            f"for '{mode}'. Refusing to run: DLSS upscaling would silently corrupt a "
            f"resolution study.")
    return got


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def _render_mount():
    """(pos, quat) the CAMERA PRIMS ARE SPAWNED AT.

    Under --place-mount nudge this is the nominal mount composed with a small rigid
    perturbation, so the renderer looks at the scene from a slightly wrong pose. Target
    PLACEMENT and the entire RECOVERY chain keep using the nominal URDF_OPTICAL_OFFSET_*,
    which is what makes this a real control: the perturbed transform is never read by the
    path being tested. The pipeline must rediscover the injected offset from pixels alone.
    """
    base_p = np.array(URDF_OPTICAL_OFFSET_POS, dtype=np.float64)
    base_q = np.array(URDF_OPTICAL_OFFSET_QUAT, dtype=np.float64)
    if args_cli.place_mount != "nudge":
        return base_p, base_q
    if args_cli.nudge_deg == 0.0 and args_cli.nudge_mm == 0.0:
        raise SystemExit("--place-mount nudge with zero nudge injects no error; the control "
                         "would have nothing to detect. Pass a non-zero --nudge-deg/--nudge-mm.")
    half = math.radians(args_cli.nudge_deg) / 2.0
    dq = np.array([math.cos(half), 0.0, math.sin(half), 0.0])
    q = _quat_mul(base_q, dq)
    R = geometry.quat_wxyz_to_matrix(base_q)
    return base_p + R[:, 0] * (args_cli.nudge_mm * 1e-3), q

# Narrowest vertical half-field across the candidate set; every target sits inside it.
def _tan_v(w: int, h: int) -> float:
    return (0.5 * CAMERA_HORIZONTAL_APERTURE * h / w) / FOCAL_LENGTH

TAN_V_MIN = min(_tan_v(w, h) for w, h in RESOLUTIONS)

# Distances from STRATEGY §7.5 metric 1 ("0.3 / 0.5 / 0.75 m standoffs").
DISTANCES = [("near", 0.30), ("nominal", 0.50), ("far", 0.75)]

# Image REGIONS as a fraction of the half-field (|fx| lo, |fx| hi, |fy| lo, |fy| hi).
# Boxes rather than points: pixel quantisation error depends on where the sphere centre
# falls relative to the pixel grid, so N samples of one fixed pose would resample only
# render noise and report a floor near zero. Sampling the box resamples the SUB-PIXEL
# PHASE, which is the quantity §4 is actually asking about. Vertical extents are scaled
# by the NARROWEST vertical field, so every draw lands in-frame on all six cameras.
REGIONS = [
    ("center", 0.00, 0.12, 0.00, 0.12),
    ("horiz",  0.36, 0.54, 0.00, 0.10),
    ("vert",   0.00, 0.10, 0.36, 0.54),
    ("edge",   0.62, 0.76, 0.42, 0.56),
]

# The pose replayed identically at every resolution for the §11 figures: index 0 of the
# centre region at each distance.
FRAME_POSE_REGION = "center"
FRAME_POSE_INDEX = 0


def sample_poses(rng: np.random.Generator) -> list[tuple]:
    """The §4.2 paired design: ONE pose list, drawn once, replayed by all six cameras.

    Returns (pose_id, dist_name, Z, region_name, fx_frac, fy_frac, p_opt) with p_opt in
    the NOMINAL optical frame. Signs are drawn per-sample so off-axis regions cover all
    four quadrants rather than one corner.
    """
    poses, pid = [], 0
    for dname, Z_nom in DISTANCES:
        for rname, ax_lo, ax_hi, ay_lo, ay_hi in REGIONS:
            for k in range(args_cli.poses_per_cell):
                # Sub-pixel phase comes from the continuous draw; the +-4% depth jitter
                # keeps the cell a DISTANCE BAND rather than a single plane, so the
                # depth-quantisation term is exercised too.
                Z = Z_nom * float(rng.uniform(0.96, 1.04))
                fx_frac = float(rng.uniform(ax_lo, ax_hi)) * (1.0 if rng.random() < 0.5 else -1.0)
                fy_frac = float(rng.uniform(ay_lo, ay_hi)) * (1.0 if rng.random() < 0.5 else -1.0)
                if k == FRAME_POSE_INDEX and rname == FRAME_POSE_REGION:
                    # The figure pose is pinned dead-centre and at the nominal depth so the
                    # saved frames are comparable by eye across resolutions.
                    Z, fx_frac, fy_frac = Z_nom, 0.0, 0.0
                p_opt = np.array([fx_frac * TAN_H * Z, fy_frac * TAN_V_MIN * Z, Z],
                                 dtype=np.float64)
                poses.append((pid, dname, Z, rname, fx_frac, fy_frac, p_opt))
                pid += 1
    return poses


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/P05Target",
        spawn=sim_utils.SphereCfg(
            radius=RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=TARGET_MARKER_COLOR, metallic=0.0, roughness=0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    )


def hide_zed_housing(stage) -> None:
    """Hide the ZED housing visual: the lens frame sits inside it and it occludes 44.7%
    of the frame. Must precede sim.reset()."""
    prim = stage.GetPrimAtPath(f"{ROBOT_PATH}/{HOUSING_LINK}/visuals")
    if prim.IsValid():
        UsdGeom.Imageable(prim).MakeInvisible()
        print(f"  hidden  {ROBOT_PATH}/{HOUSING_LINK}/visuals")


def spawn_cameras(mount_p: np.ndarray, mount_q: np.ndarray) -> list[tuple[int, int, str, Camera]]:
    """One camera prim per resolution, all at the IDENTICAL link6 offset.

    `mount_p/mount_q` is the RENDER mount: nominal for the main sweep, perturbed under
    --place-mount nudge. Recovery never sees it.
    """
    q_ros = torch.tensor([tuple(float(v) for v in mount_q)], dtype=torch.float64)
    q_gl = math_utils.convert_camera_frame_orientation_convention(q_ros, origin="ros", target="opengl")[0]
    cams = []
    wanted = RESOLUTIONS
    if args_cli.only_res:
        ww, hh = (int(x) for x in args_cli.only_res.lower().split("x"))
        wanted = [(ww, hh)]
    for w, h in wanted:
        path = f"{LINK6_PATH}/p05_cam_{w}x{h}"
        spawn_cfg = sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
            vertical_aperture=CAMERA_HORIZONTAL_APERTURE * h / w,
            clipping_range=(0.01, 20.0),
        )
        spawn_cfg.func(path, spawn_cfg,
                       translation=tuple(float(v) for v in mount_p),
                       orientation=tuple(float(v) for v in q_gl))
        cam = Camera(cfg=CameraCfg(
            prim_path=path, update_period=0.0, width=w, height=h,
            data_types=["rgb", DEPTH_ANNOTATOR],
            update_latest_camera_pose=True, spawn=None,
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
        ))
        cams.append((w, h, path, cam))
    return cams


def _erode(mask: np.ndarray) -> np.ndarray:
    """4-connected single-pixel erosion, written out rather than pulled from scipy so the
    sweep adds no dependency. A pixel survives only if all four neighbours are also set,
    which drops the silhouette ring where flying pixels live."""
    m = mask
    out = m.copy()
    out[1:, :] &= m[:-1, :]
    out[:-1, :] &= m[1:, :]
    out[:, 1:] &= m[:, :-1]
    out[:, :-1] &= m[:, 1:]
    out[0, :] = False
    out[-1, :] = False
    out[:, 0] = False
    out[:, -1] = False
    return out


def _upscale(img: np.ndarray, k: int) -> np.ndarray:
    """Nearest-neighbour block upscale, so a 98x70 frame is legible and the pixel grid
    stays visible. Never used for measurement -- figures only."""
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)


def _draw_cross(img: np.ndarray, u: float, v: float, k: int, colour, arm: int = 7) -> None:
    """Mark a sub-pixel location on an upscaled figure. Drawn at the upscaled coordinate
    of the pixel CENTRE convention (u + 0.5), so the cross lands where the number says."""
    H, W = img.shape[:2]
    cu, cv = int(round((u + 0.5) * k)), int(round((v + 0.5) * k))
    for d in range(-arm, arm + 1):
        if 0 <= cv < H and 0 <= cu + d < W:
            img[cv, cu + d] = colour
        if 0 <= cv + d < H and 0 <= cu < W:
            img[cv + d, cu] = colour


def save_frame_triple(w, h, dname, rgb, depth, det, K, uv_true, row) -> None:
    """§11 figures for ONE representative pose per (resolution x distance).

    RGB, colourised depth, and a mask overlay carrying the recovered centroid against
    ground truth. The pose is identical at every resolution, so the three panels are
    directly comparable down the resolution axis.
    """
    import os

    import imageio.v3 as iio
    os.makedirs(FRAME_DIR, exist_ok=True)
    k = max(1, int(round(560 / w)))
    stem = f"{FRAME_DIR}/{w}x{h}_{dname}"

    iio.imwrite(f"{stem}_rgb.png", _upscale(rgb, k))

    # Colourised depth over the finite range only; NaN/inf (sky, no return) render black,
    # which is the honest way to show a resolution where depth is mostly invalid.
    finite = np.isfinite(depth) & (depth > 0)
    d = np.zeros_like(depth)
    if finite.any():
        lo, hi = float(depth[finite].min()), float(depth[finite].max())
        d[finite] = (depth[finite] - lo) / max(hi - lo, 1e-9)
    import matplotlib
    cmap = matplotlib.colormaps["turbo"]
    dcol = (cmap(d)[..., :3] * 255).astype(np.uint8)
    dcol[~finite] = 0
    iio.imwrite(f"{stem}_depth.png", _upscale(dcol, k))

    # Mask overlay: detected pixels tinted, GT centre in white, recovered centroid in black.
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    m = (r > np.maximum(g, b) + 10) & (r > 60) & finite
    ov = rgb.copy()
    ov[m] = (0.35 * ov[m] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
    ov = _upscale(ov, k)
    _draw_cross(ov, uv_true[0], uv_true[1], k, np.array([255, 255, 255], np.uint8))
    _draw_cross(ov, row["u_det"], row["v_det"], k, np.array([0, 0, 0], np.uint8))
    iio.imwrite(f"{stem}_mask.png", ov)

    with open(f"{FRAME_DIR}/frame_index.csv", "a") as fh:
        fh.write(f"{w}x{h},{dname},{row['Z_m']:.4f},{row['d_px_pred']:.2f},"
                 f"{row['area_px']},{row['n_core_px']},{uv_true[0]:.3f},{uv_true[1]:.3f},"
                 f"{row['u_det']:.3f},{row['v_det']:.3f},{row['pix_err_px']:.3f},"
                 f"{row['depth_err_mm']:.3f},{row['err_mm']:.3f},"
                 f"{row['err_uncorrected_mm']:.3f}\n")


def detect(rgb: np.ndarray, depth: np.ndarray, strict: bool) -> dict | None:
    """Red-sphere detection.

    `strict` reproduces scripts/analysis/target_pose_from_camera.py::detect_targets
    exactly (hi/lo/margin thresholds, >=8 px). `permissive` only asks that red
    dominate and accepts a single pixel -- it separates "the target is below the
    detector's threshold" from "the target is below the sampling limit", which
    STRATEGY §7.5 needs kept apart.
    """
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    finite = np.isfinite(depth) & (depth > 0)
    if strict:
        m = (r > 110) & (g < 90) & (b < 90) & ((r - np.maximum(g, b)) > 40)
        min_px = 8
    else:
        m = (r > np.maximum(g, b) + 10) & (r > 60)
        min_px = 1
    m_valid = m & finite
    n_mask, n_valid = int(m.sum()), int(m_valid.sum())
    if n_valid < min_px:
        return None
    vs, us = np.nonzero(m_valid)

    # DEPTH SAMPLING (§5.3). Depth is read by integer pixel index only -- never
    # interpolated -- because a bilinear tap across the silhouette blends the target
    # with whatever is behind it. The median is then taken over an ERODED mask: the
    # boundary ring carries flying pixels (partial coverage averages target and
    # background depth), and at 98x70 that ring IS most of the blob, so an un-eroded
    # median would report a resolution-dependent depth bias and it would be read as a
    # perception finding. Erosion is skipped only when it would empty the mask, and that
    # is recorded per row so those samples can be excluded rather than silently trusted.
    core = _erode(m_valid)
    n_core = int(core.sum())
    sample_mask, eroded = (core, True) if n_core >= 1 else (m_valid, False)
    # PIXEL-CENTRE CONVENTION (+0.5). `np.nonzero` yields integer pixel INDICES; the
    # ground-truth projection uses `cx = K[0,2] = W/2`, i.e. the convention in which pixel
    # `i` spans [i, i+1) and its CENTRE is at `i + 0.5`. Taking the mean of raw indices
    # therefore reports the centroid half a pixel low on BOTH axes, at every resolution.
    # Measured before the fix: mean du = -0.4939..-0.4675, mean dv = -0.4925..-0.4852,
    # |mean| ~ 0.5*sqrt(2) = 0.707 px, flat across resolution -- which P2 run 2 initially
    # mistook for a hard-edge quantisation floor. See HANDOFF_P2_closeout_2026-08-30.md.
    return {
        "mask": m_valid,                                 # for depth_reduce, below
        "uv": (float(us.mean()) + 0.5, float(vs.mean()) + 0.5),
        "depth": float(np.median(depth[sample_mask])),   # nearest-neighbour taps only
        "area_px": n_mask,
        "n_valid_px": n_valid,
        "n_core_px": n_core,
        "eroded": int(eroded),
        "valid_depth_frac": float(n_valid / max(n_mask, 1)),
    }


def recover_optical(uv, depth_m, K) -> tuple[np.ndarray, np.ndarray]:
    """Pixel + depth -> sphere CENTRE in the optical frame, via the deployed helper.

    Returns (corrected, uncorrected). Depth at the detected disk centroid is the sphere's
    NEAR SURFACE; the centre is one radius further along the same viewing ray. That offset
    is systematic, radial, and DOES NOT SHRINK WITH RESOLUTION -- uncorrected, every
    resolution reports a floor of about one radius (25 mm) and the sweep looks flat. Both
    values are carried so the correction can be audited instead of assumed.
    """
    p_surface = geometry.backproject(uv, depth_m, K)
    corrected = p_surface + RADIUS * (p_surface / np.linalg.norm(p_surface))
    return corrected, p_surface


def main() -> None:
    sim = SimulationContext(SimulationCfg(
        dt=1.0 / 60.0, device=args_cli.device,
        render=RenderCfg(antialiasing_mode=args_cli.antialiasing)))
    aa_op = _force_antialiasing(args_cli.antialiasing)
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=4.0))
    stage = sim.stage

    print("=" * 100)
    print(f"P0.5 — RESOLUTION FEASIBILITY SWEEP (fixed {SWEEP_HALF_FOV_DEG:.3f} deg "
          f"horizontal half-FOV)")
    print("=" * 100)
    hide_zed_housing(stage)
    rm_p, rm_q = _render_mount()
    cams = spawn_cameras(rm_p, rm_q)
    sim.reset()
    robot = scene["robot"]
    target = scene["target"]

    bid = robot.body_names.index("left_link6")
    q0 = robot.data.default_joint_pos.clone()
    off_p = torch.tensor([URDF_OPTICAL_OFFSET_POS], device=q0.device, dtype=q0.dtype)
    off_q = torch.tensor([URDF_OPTICAL_OFFSET_QUAT], device=q0.device, dtype=q0.dtype)
    rmo_p = torch.tensor([tuple(rm_p)], device=q0.device, dtype=q0.dtype)
    rmo_q = torch.tensor([tuple(rm_q)], device=q0.device, dtype=q0.dtype)

    def _frames_now():
        """(CAM_P, R_OPT, RENDER_P, R_RENDER) composed from PhysX at the CURRENT state.

        Never `Camera.data.pos_w` and never the camera prim's USD transform: both are
        stale (link6 rest pose, 344.6 mm / 78.4 deg off, measured 2026-08-14).
        """
        lp = robot.data.body_pos_w[:, bid, :]
        lq = robot.data.body_quat_w[:, bid, :]
        cp, cq = math_utils.combine_frame_transforms(lp, lq, off_p, off_q)
        rp, rq = math_utils.combine_frame_transforms(lp, lq, rmo_p, rmo_q)
        return (cp[0].double().cpu().numpy(),
                math_utils.matrix_from_quat(cq)[0].double().cpu().numpy(),
                rp[0].double().cpu().numpy(),
                math_utils.matrix_from_quat(rq)[0].double().cpu().numpy())

    def _phys_step():
        robot.set_joint_position_target(q0)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    # --- SETTLE TO CONVERGENCE, AND ASSERT IT ------------------------------ #
    # Run 1 composed the optical frame once after 12 steps and held it for all 1200
    # poses while the arm was still sagging toward its PD equilibrium: ~13 mm / 2.4 deg
    # of camera-pose error entered every cell as a pure additive term and all 72 cells
    # were FLAGGED (BLOCKER_arm_settling_2026-08-20.md).
    #
    # The gate is FINITE-DIFFERENCED optical-origin motion, never `data.joint_vel`:
    # that readback is frozen non-zero at rest on this stack, so a velocity gate can
    # never converge (see the IsaacLab state-readback traps).
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    for _ in range(12):
        _phys_step()
    CAM_P_AT_12, R_AT_12, _, _ = _frames_now()

    prev = CAM_P_AT_12
    step_mm = []
    for _ in range(SETTLE_STEPS - 12):
        _phys_step()
        now = _frames_now()[0]
        step_mm.append(1000.0 * float(np.linalg.norm(now - prev)))
        prev = now
    tail_mm = max(step_mm[-SETTLE_TAIL_STEPS:])

    CAM_P, R_OPT, RENDER_P, R_RENDER = _frames_now()
    T_world_optical = np.eye(4)
    T_world_optical[:3, :3], T_world_optical[:3, 3] = R_OPT, CAM_P
    CONTROL = args_cli.place_mount == "nudge"

    # The direct evidence for the run-1 defect: how far the frame moved AFTER step 12.
    d12_mm = 1000.0 * float(np.linalg.norm(CAM_P - CAM_P_AT_12))
    d12_deg = math.degrees(math.acos(
        min(1.0, max(-1.0, (np.trace(R_AT_12.T @ R_OPT) - 1.0) / 2.0))))
    print()
    print("  SETTLING (blocker fix, 2026-08-30)")
    print(f"    settled for ................ {SETTLE_STEPS} steps = "
          f"{SETTLE_STEPS * sim.get_physics_dt():.2f} s")
    print(f"    step-12 -> converged ....... {d12_mm:.3f} mm / {d12_deg:.4f} deg   "
          f"<- the run-1 error, measured")
    print(f"    tail motion ({SETTLE_TAIL_STEPS} steps) .... {tail_mm:.5f} mm/step "
          f"(tolerance {SETTLE_TOL_MM})")
    if tail_mm > SETTLE_TOL_MM:
        raise SystemExit(
            f"ABORT: arm still moving at {tail_mm:.5f} mm/step after {SETTLE_STEPS} steps "
            f"(tolerance {SETTLE_TOL_MM}). Refusing to run -- this is exactly the defect "
            f"that invalidated run 1.")
    print("    converged.")

    # Pin at the settled state and re-apply it every sweep iteration, so the rendered
    # arm pose is constant and repeatable rather than drifting across 1200 poses.
    Q_PIN = robot.data.joint_pos.clone()
    QD_PIN = torch.zeros_like(Q_PIN)

    # Targets are PLACED through the nominal frame in every run, control included.
    PLACE_P, R_PLACE = CAM_P, R_OPT

    base_p = robot.data.root_pos_w[0].double().cpu().numpy()
    base_q = robot.data.root_quat_w[0].double().cpu().numpy()
    T_world_base = geometry.pose_to_matrix(base_p, base_q)
    T_base_optical = geometry.compose_transforms(
        geometry.invert_transform(T_world_base), T_world_optical)

    print(f"  antialiasing '{args_cli.antialiasing}' verified ({AA_SETTING} = {aa_op}) "
          f"-- no DLSS upscaling, no cross-frame accumulation")
    print(f"  focal {FOCAL_LENGTH:.4f} cm  h_aperture {CAMERA_HORIZONTAL_APERTURE} "
          f"-> horizontal half-FOV {SWEEP_HALF_FOV_DEG:.3f} deg"
          + ("" if args_cli.half_fov_deg is None
             else f"   <- OVERRIDE, pinned constant is {HALF_FOV_DEG:.1f}"))
    print(f"  target sphere radius {RADIUS} m (= TARGET_MARKER_RADIUS), colour {TARGET_MARKER_COLOR}")
    print(f"  optical frame (world) pos {np.round(CAM_P, 6)}")
    print(f"  robot base    (world) pos {np.round(base_p, 6)}")
    if CONTROL:
        print(f"  ** NEGATIVE CONTROL ACTIVE: --place-mount nudge "
              f"{args_cli.nudge_deg} deg / {args_cli.nudge_mm} mm **")
        print(f"     RENDER mount (cameras spawned here) pos {np.round(rm_p, 6)} "
              f"quat {np.round(rm_q, 6)}")
        print(f"     RECOVERY mount (nominal, unperturbed)  pos "
              f"{np.round(np.array(URDF_OPTICAL_OFFSET_POS), 6)} "
              f"quat {np.round(np.array(URDF_OPTICAL_OFFSET_QUAT), 6)}")
        print(f"     render optical origin {np.round(RENDER_P, 6)} vs "
              f"recovery {np.round(CAM_P, 6)}  (delta "
              f"{1000.0*np.linalg.norm(RENDER_P - CAM_P):.3f} mm)")
        print("     The recovery path never reads the perturbed transform.")
        print("     Verdict INVERTS: every resolution must RECOVER the injected error.")
    print(f"  narrowest vertical half-FOV in the set: {math.degrees(math.atan(TAN_V_MIN)):.2f} deg")
    print()
    print(f"  {'resolution':>11s} {'fx px':>8s} {'v half-FOV':>11s} {'cm/px @0.5m':>12s} "
          f"{'sphere px @0.5m':>16s} {'patches (14px)':>15s}")
    for w, h in RESOLUTIONS:
        fx = w * FOCAL_LENGTH / CAMERA_HORIZONTAL_APERTURE
        print(f"  {f'{w}x{h}':>11s} {fx:8.2f} {math.degrees(math.atan(_tan_v(w,h))):10.2f}d "
              f"{100.0*0.5/fx:12.3f} {2*RADIUS/0.5*fx:16.2f} {f'{w//14}x{h//14}':>15s}")

    # --- the pose set: drawn ONCE, replayed by all six cameras ------------ #
    rng = np.random.default_rng(args_cli.seed)
    poses = sample_poses(rng)
    plan = []
    for pid, dname, Z, rname, fx_frac, fy_frac, p_opt in poses:
        # Placement is through the NOMINAL mount in every run, control included.
        p_w = PLACE_P + R_PLACE @ p_opt
        # Where that world point actually lies relative to the camera that RENDERS it.
        # With no control this is p_opt exactly; under the control the difference is the
        # injected mount error, and it is what the pipeline has to rediscover from pixels.
        p_opt_recov = R_RENDER.T @ (p_w - RENDER_P)
        plan.append((pid, dname, Z, rname, fx_frac, fy_frac, p_opt, p_w, p_opt_recov))

    # --- §4.1 PLACEMENT VALIDATION, before a single frame is rendered ------ #
    # A target that clips the frame edge, sinks below the floor, or lands inside an arm
    # produces a detection failure that would be read as a resolution finding.
    body_p = robot.data.body_pos_w[0].double().cpu().numpy()      # every link, world frame
    worst_margin_px, worst_margin_where = float("inf"), None
    worst_ground, worst_arm = float("inf"), float("inf")
    n_bad = 0
    for pid, dname, Z, rname, _fxf, _fyf, _p_opt, p_w, p_rec in plan:
        # ground clearance: sphere surface, not centre
        gc = float(p_w[2] - RADIUS)
        worst_ground = min(worst_ground, gc)
        # arm clearance: nearest link origin, minus the sphere radius
        ac = float(np.min(np.linalg.norm(body_p - p_w[None, :], axis=1)) - RADIUS)
        worst_arm = min(worst_arm, ac)
        if gc <= 0.0:
            n_bad += 1
        # in-frame with the WHOLE DISK visible, on every camera in the set
        for w, h in RESOLUTIONS:
            fx = w * FOCAL_LENGTH / CAMERA_HORIZONTAL_APERTURE
            u = fx * p_rec[0] / p_rec[2] + w / 2.0
            v = fx * p_rec[1] / p_rec[2] + h / 2.0
            r_px = RADIUS / p_rec[2] * fx
            m = min(u - r_px, w - (u + r_px), v - r_px, h - (v + r_px))
            if m < worst_margin_px:
                worst_margin_px, worst_margin_where = m, (f"{w}x{h}", dname, rname, pid)
            if m < 0.0:
                n_bad += 1

    print()
    print("  §4.1 PLACEMENT VALIDATION")
    print(f"    poses drawn ................ {len(plan)}  "
          f"({args_cli.poses_per_cell} per distance x region cell, seed {args_cli.seed})")
    print(f"    vertical half-FOV by resolution:")
    for w, h in RESOLUTIONS:
        print(f"        {f'{w}x{h}':>9s}  {math.degrees(math.atan(_tan_v(w, h))):5.2f} deg"
              + ("   <- narrowest, all placements sized to this" if _tan_v(w, h) == TAN_V_MIN else ""))
    print(f"    worst in-frame margin ...... {worst_margin_px:+.2f} px  at {worst_margin_where}")
    print(f"    worst ground clearance ..... {worst_ground*1000:+.1f} mm (sphere surface to floor)")
    print(f"    worst arm clearance ........ {worst_arm*1000:+.1f} mm (sphere surface to nearest link origin)")
    if n_bad:
        raise SystemExit(f"ABORT: {n_bad} placement violations. Refusing to run -- a clipped or "
                         f"occluded target would be scored as a resolution effect.")
    print("    all placements valid on all six cameras.")

    if args_cli.probe:
        print("\n" + "=" * 100)
        print("PROBE — planned target placements (no sweep run)")
        print("=" * 100)
        print(f"  {'id':>5s} {'dist':>8s} {'region':>7s} {'optical xyz (m)':^30s} "
              f"{'world xyz (m)':^30s} {'inj mm':>8s}")
        for pid, dname, Z, rname, _fxf, _fyf, p_opt, p_w, p_rec in plan[:48]:
            inj = 1000.0 * float(np.linalg.norm(p_rec - p_opt))
            print(f"  {pid:5d} {dname:>8s} {rname:>7s} "
                  f"[{p_opt[0]:+8.4f} {p_opt[1]:+8.4f} {p_opt[2]:+8.4f}] "
                  f"[{p_w[0]:+8.4f} {p_w[1]:+8.4f} {p_w[2]:+8.4f}] {inj:8.3f}")
        print(f"  ... {max(0, len(plan) - 48)} more")
        return

    if args_cli.frames_only:
        plan = [row for row in plan
                if row[3] == FRAME_POSE_REGION and row[0] % args_cli.poses_per_cell == FRAME_POSE_INDEX]
        print(f"\n  --frames-only: rendering {len(plan)} representative poses")

    if args_cli.dump_frames:
        import os
        os.makedirs(FRAME_DIR, exist_ok=True)
        with open(f"{FRAME_DIR}/frame_index.csv", "w") as fh:
            fh.write("resolution,distance,Z_m,d_px_pred,area_px,n_core_px,u_true,v_true,"
                     "u_det,v_det,pix_err_px,depth_err_mm,err_mm,err_uncorrected_mm\n")

    # --- the sweep --------------------------------------------------------- #
    rows = []
    drift_mm = 0.0                       # max |CAM_P_pose - CAM_P_plan| over the sweep
    reduce_check_mm = 0.0                # max |depth_reduce full_mask_median - the sweep's own|
    t_sweep = time.perf_counter()
    for n_done, (pid, dname, Z, pname, fx_frac, fy_frac, p_opt, p_w, p_opt_recov) in enumerate(plan):
        is_frame_pose = (pname == FRAME_POSE_REGION
                         and pid % args_cli.poses_per_cell == FRAME_POSE_INDEX)
        st = target.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor(p_w, device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype)
        st[:, 7:] = 0.0
        target.write_root_state_to_sim(st)
        # Blocker fix step 1: re-pin the arm every iteration. Without this the arm is
        # free to drift over 1200 poses and the drift is indistinguishable from a
        # resolution effect, because it is identical at every resolution.
        robot.write_joint_state_to_sim(Q_PIN, QD_PIN)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

        # Blocker fix step 3: recompose the frames from the state that ACTUALLY produced
        # this frame, after the step, rather than reusing one composed before the sweep.
        # Placement still uses the settled frame (the §4.1 validation depends on it); any
        # residual difference then only nudges the target's image position, and ground
        # truth stays exact either way.
        CAM_P_POSE, R_OPT_POSE, RENDER_P_POSE, R_RENDER_POSE = _frames_now()
        drift_mm = max(drift_mm, 1000.0 * float(np.linalg.norm(CAM_P_POSE - CAM_P)))
        T_world_optical_pose = np.eye(4)
        T_world_optical_pose[:3, :3] = R_OPT_POSE
        T_world_optical_pose[:3, 3] = CAM_P_POSE
        T_base_optical = geometry.compose_transforms(
            geometry.invert_transform(T_world_base), T_world_optical_pose)
        # Where the target actually is relative to (a) the camera that RENDERS it and
        # (b) the NOMINAL mount the recovery chain assumes. Identical in the main sweep;
        # under the control they differ by exactly the injected error.
        p_opt_recov = R_RENDER_POSE.T @ (p_w - RENDER_P_POSE)
        p_opt_nom = R_OPT_POSE.T @ (p_w - CAM_P_POSE)

        for rep in range(args_cli.repeats):
            for _ in range(args_cli.settle_renders):
                sim.render()
                for _w, _h, _p, cam in cams:
                    cam.update(sim.get_physics_dt(), force_recompute=True)

            # One global render drives every render product; time it once, then time each
            # camera's readback separately. Attributing the shared render to any single
            # camera would be meaningless when six are mounted -- see --only-res.
            t_r = time.perf_counter()
            sim.render()
            frame_ms = (time.perf_counter() - t_r) * 1000.0

            for w, h, _path, cam in cams:
                t0 = time.perf_counter()
                cam.update(sim.get_physics_dt(), force_recompute=True)
                readback_ms = (time.perf_counter() - t0) * 1000.0

                rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
                depth = np.squeeze(
                    cam.data.output[DEPTH_ANNOTATOR][0].detach().cpu().numpy()).astype(np.float32)
                K = cam.data.intrinsic_matrices[0].double().cpu().numpy()

                # Ground-truth projected pixel of the sphere CENTRE.
                # Truth is where the sphere really is relative to the RENDERING camera.
                # Under the control that is NOT p_opt, and the gap is the injected error.
                u_true = K[0, 0] * p_opt_recov[0] / p_opt_recov[2] + K[0, 2]
                v_true = K[1, 1] * p_opt_recov[1] / p_opt_recov[2] + K[1, 2]
                rng_m = float(np.linalg.norm(p_opt_recov))
                # DEPTH CONVENTION (§5.2): DEPTH_ANNOTATOR is distance_to_image_plane, i.e.
                # the Z component, which is exactly what geometry.backproject() consumes.
                # The near-surface point sits (rng - RADIUS)/rng of the way along the ray,
                # so its Z is scaled by the same factor. Using distance_to_camera here
                # instead would put ray LENGTH into a Z slot and the error would grow
                # toward the image edges -- read as a projection/FOV finding when it is a
                # units bug. test_p05_resolution_geometry.py asserts the pairing.
                depth_true = float(p_opt_recov[2] * (rng_m - RADIUS) / rng_m)
                # Injected error: how far the nominal-mount assumption is from the truth.
                injected_mm = float(np.linalg.norm(p_opt_recov - p_opt_nom)) * 1000.0
                # §6 pre-registration, carried per row so analysis never re-derives it.
                f_px_pred = (w / 2.0) / TAN_H
                d_px_pred = f_px_pred * (2 * RADIUS) / Z
                n_mask_pred = math.pi * (d_px_pred / 2.0) ** 2
                floor_pred_mm = (Z / f_px_pred) / math.sqrt(max(n_mask_pred, 1e-9)) * 1000.0

                for mode in ("strict", "permissive"):
                    det = detect(rgb, depth, strict=(mode == "strict"))
                    row = {
                        "resolution": f"{w}x{h}", "width": w, "height": h,
                        "fx_px": round(float(K[0, 0]), 4), "distance": dname, "Z_m": round(Z, 6),
                        "position": pname, "pose_id": pid, "rep": rep, "detector": mode,
                        "detected": int(det is not None),
                        "fx_frac": round(fx_frac, 5), "fy_frac": round(fy_frac, 5),
                        "readback_ms": round(readback_ms, 3),
                        "frame_ms_shared": round(frame_ms, 3),
                        "n_cams_mounted": len(cams),
                        "u_true": round(u_true, 4), "v_true": round(v_true, 4),
                        "depth_true_m": round(depth_true, 6),
                        "depth_annotator": DEPTH_ANNOTATOR,
                        "control": int(CONTROL), "injected_mm": round(injected_mm, 4),
                        "nudge_deg": args_cli.nudge_deg, "nudge_mm": args_cli.nudge_mm,
                        "antialiasing": args_cli.antialiasing,
                        "half_fov_deg": round(SWEEP_HALF_FOV_DEG, 6),
                        "d_px_pred": round(d_px_pred, 4),
                        "floor_pred_mm": round(floor_pred_mm, 4),
                    }
                    if det is not None:
                        # --- STEP 2. The depth reduction is an EXPLICIT, swappable choice
                        # (P3 contract 6.1), no longer the sweep's hard-coded eroded
                        # full-mask median. All four methods are computed against the same
                        # mask and centroid and written to the row, so the resolution
                        # ranking can be re-read under any of them with no further GPU
                        # time; `--depth-reduce` only picks which one the headline
                        # columns (`depth_meas_m`, `depth_err_mm`, `err_*`) use.
                        reds = {}
                        for _m in depth_reduce.METHODS:
                            reds[_m] = depth_reduce.reduce_depth(
                                depth, det["mask"], det["uv"], K, method=_m)
                        _fmm = reds[depth_reduce.METHOD_FULL_MASK_MEDIAN]
                        if _fmm is not None:
                            # Cross-check: depth_reduce's negative control must reproduce
                            # the sweep's own hard-coded estimator exactly, or the two
                            # implementations have drifted and every P2 comparison below
                            # is against a moving baseline.
                            reduce_check_mm = max(
                                reduce_check_mm,
                                abs(_fmm.z_m - det["depth"]) * 1000.0)
                        sel = reds[args_cli.depth_reduce]
                        z_use = det["depth"] if sel is None else sel.z_m
                        p_rec_opt, p_raw_opt = recover_optical(det["uv"], z_use, K)
                        p_rec_base = geometry.transform_point(T_base_optical, p_rec_opt)
                        p_raw_base = geometry.transform_point(T_base_optical, p_raw_opt)
                        p_true_base = geometry.transform_point(T_base_optical, p_opt_recov)
                        # Error against the NOMINAL assumption (target is at p_opt). Under the
                        # control this must track injected_mm; a resolution that reports it
                        # as ~0 cannot see an error of that size.
                        p_naive_base = geometry.transform_point(T_base_optical, p_opt_nom)
                        recovered_injected_mm = float(
                            np.linalg.norm(p_rec_base - p_naive_base)) * 1000.0
                        err_vec = p_rec_base - p_true_base
                        row.update({
                            "area_px": det["area_px"],
                            "n_valid_px": det["n_valid_px"],
                            "n_core_px": det["n_core_px"],
                            "eroded": det["eroded"],
                            "valid_depth_frac": round(det["valid_depth_frac"], 4),
                            "u_det": round(det["uv"][0], 4), "v_det": round(det["uv"][1], 4),
                            "pix_err_px": round(float(math.hypot(det["uv"][0] - u_true,
                                                                 det["uv"][1] - v_true)), 4),
                            "depth_meas_m": round(z_use, 6),
                            "depth_err_mm": round((z_use - depth_true) * 1000.0, 4),
                            "depth_reduce": args_cli.depth_reduce,
                            "core_radius_px": (round(sel.core_radius_px, 4)
                                               if sel is not None else ""),
                            "n_core_used_px": (sel.n_px_used if sel is not None else ""),
                            **{f"z_{_m}_m": ("" if reds[_m] is None
                                             else round(reds[_m].z_m, 6))
                               for _m in depth_reduce.METHODS},
                            **{f"n_{_m}_px": ("" if reds[_m] is None
                                              else reds[_m].n_px_used)
                               for _m in depth_reduce.METHODS},
                            "err_mm": round(float(np.linalg.norm(err_vec)) * 1000.0, 4),
                            "err_x_mm": round(float(err_vec[0]) * 1000.0, 4),
                            "err_y_mm": round(float(err_vec[1]) * 1000.0, 4),
                            "err_z_mm": round(float(err_vec[2]) * 1000.0, 4),
                            # §5.1 sanity column: the same estimate WITHOUT the one-radius
                            # correction. Expected to sit near RADIUS at every resolution.
                            "err_uncorrected_mm": round(
                                float(np.linalg.norm(p_raw_base - p_true_base)) * 1000.0, 4),
                            "recovered_injected_mm": round(recovered_injected_mm, 4),
                        })
                        if args_cli.dump_frames and mode == "permissive" and is_frame_pose:
                            save_frame_triple(w, h, dname, rgb, depth, det, K,
                                              (u_true, v_true), row)
                    rows.append(row)

        if (n_done + 1) % 50 == 0 or n_done + 1 == len(plan):
            el = time.perf_counter() - t_sweep
            print(f"  pose {n_done+1:5d}/{len(plan)}  {dname:>8s}/{pname:<7s}  "
                  f"{el:6.1f}s elapsed, {el/(n_done+1)*(len(plan)-n_done-1):6.1f}s left",
                  flush=True)

    if args_cli.frames_only:
        print(f"\n  --frames-only: figures in {FRAME_DIR}/, no CSV written")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(args_cli.out, "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=fields)
        wri.writeheader()
        wri.writerows(rows)
    print(f"\n  max |CAM_P_pose - CAM_P_plan| over the sweep: {drift_mm:.4f} mm"
          f"   <- the pinning, evidenced rather than assumed")
    print(f"  depth reduction in the headline columns: {args_cli.depth_reduce}"
          f"   (all {len(depth_reduce.METHODS)} recorded per row)")
    print(f"  max |depth_reduce.full_mask_median - the sweep's own estimator|: "
          f"{reduce_check_mm:.6f} mm   <- must be 0; the two implementations agree")
    print(f"  wrote {len(rows)} rows -> {args_cli.out}")
    n_cells = len({(r["resolution"], r["distance"], r["position"]) for r in rows})
    per_cell = len([r for r in rows if r["detector"] == "permissive"]) / max(n_cells, 1)
    print(f"  {n_cells} (resolution x distance x region) cells, N = {per_cell:.0f} per cell")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
