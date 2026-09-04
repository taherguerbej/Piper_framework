"""DEMO (STEP37) -- reference vs student, PAIRED. Video, not metrics. Policy frozen.

  Rollout A (reference): v5-S on the privileged bearing; the Phase C student is computed on every
                         frame and NOT fed (STEP36's harness as-is).
  Rollout B (student):   identical seed, targets, right-arm stream and start; observation term 4 =
                         normalize(K^-1 [u, v, 1]) from the student's keypoint when c_hat >= T_NONE,
                         else the bearing to the BOX CENTRE from the FK camera pose (PRIOR); term 5 =
                         the student's range when c_hat >= T_RANGE, else the last such value, else the
                         distance to the box centre. No BRIDGE. The privileged bearing is used NOWHERE
                         in B's observation.

ONE env, ONE observation term class in two modes. In mode "priv" the term returns EXACTLY what the
untouched env's terms return -- it calls `mdp.target_bearing_cam` / `mdp.target_range_norm` -- and
runs the student for the overlays only. In mode "student" it returns the adapter's output.

Before B runs: 200 GT keypoints (the true target projected with the live K) pushed through the
adapter must equal the sim's true bearing to 1e-6 (float64 path), and the term's own float32 path
is reported beside it. Sign and frame errors are caught here, not in the video.

    .venv/bin/python -u scripts/rsl_rl/v5s_demo_student.py --outdir p3_results/v5s_noise/demo_step37
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", default="logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt")
parser.add_argument("--student-ckpt", default="p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt")
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=1050)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--outdir", required=True)
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S")
parser.add_argument("--env-spacing", type=float, default=12.0)
parser.add_argument("--fps", type=int, default=15)
parser.add_argument("--right-anchor-q", type=float, nargs=6, default=[-0.7249, 2.4940, -2.3962, 1.0888, 0.7642, -0.2077])
parser.add_argument("--conditions", nargs="+", default=["static", "moving"])
parser.add_argument("--modes", nargs="+", default=["A", "B"])
parser.add_argument("--n-xcheck", type=int, default=200)
parser.add_argument("--live", action="store_true",
                    help="GUI viewer, ONE env, real-time paced, episodes alternate static/moving, a Tk window "
                         "with the wrist tile; NOTHING is written to disk. Default mode B (student-fed).")
parser.add_argument("--no-wrist-window", action="store_true")
parser.add_argument("--start", default="pair", choices=["pair", "operator-home"],
                    help="operator-home: BOTH arms start at robot_ops HOME_POSE_OPEN and run the V3.1 (i) "
                         "transition (v5s_transition.plan, FK clearance monitored) to HOME/REST before v5-S is enabled")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.live:
    args_cli.num_envs = 1
    if args_cli.modes == ["A", "B"]:
        args_cli.modes = ["B"]
args_cli.headless = not args_cli.live
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.managers import ManagerTermBase  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "scripts" / "vision")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.mdp as mdp  # noqa: E402
import v5s_regime  # noqa: E402
from isaac_so_arm101.perception import geometry, labels  # noqa: E402
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import DualPiperV5SPPORunnerCfg  # noqa: E402
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_CLIPPING_RANGE, CAMERA_HALF_FOV_DEG, CAMERA_HEIGHT, CAMERA_HORIZONTAL_APERTURE, CAMERA_WIDTH,
    TARGET_MARKER_CFG, URDF_OPTICAL_OFFSET_POS, URDF_OPTICAL_OFFSET_QUAT, _focal_length_for_half_fov)
from isaac_so_arm101.training.mdp.dual_piper_teacher_obs import _optical_frame_world_pose  # noqa: E402
import p4_phase_c as pc  # noqa: E402

CAM = dict(body_name="left_link6", offset_pos=ZED_OPTICAL_OFFSET_POS, offset_quat=ZED_OPTICAL_OFFSET_QUAT, command_name="right_ee_pose")
T_NONE, T_RANGE = pc.T_NONE, pc.T_RANGE                  # 0.10, 0.90 -- D2c, never tuned
RANGE_NORM_M = 2.0
FRUSTUM_DEG = 52.640
SCENE_W, SCENE_H = 336, 252
SCENE_POS = (1.05, -0.85, 0.72)          # env frame; front-right-above, both bases, the box and REST in frame
SCENE_LOOK = (0.22, -0.18, 0.26)
SCENE_FOCAL = 16.0                       # half-FOV atan(20.955/32) = 33.2 deg -> +-0.7 m at 1.1 m
T0 = time.time()


# ------------------------------------------------------------------ small maths
def look_at_quat_ros(pos, look):
    """wxyz quaternion for a ROS-convention camera (+Z forward, +Y down, +X right) at `pos` looking at `look`."""
    z = np.asarray(look, float) - np.asarray(pos, float); z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0])); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 1)
    w = math.sqrt(max(1.0 + np.trace(R), 0.0)) / 2.0
    q = np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    return tuple(float(v) for v in q / np.linalg.norm(q))


def bearing_from_uv(u, v, K):
    """THE ADAPTER's term 4: normalize(K^-1 [u, v, 1]) -- pinhole, no skew. torch."""
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    return d / d.norm(dim=-1, keepdim=True)


def quat_to_R_t(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


# ------------------------------------------------------------------ env
class DemoEnv(ManagerBasedRLEnv):
    """v5-S env + marker sync (vision env's double sync) + housing hidden (P3's)."""

    def __init__(self, cfg, **kw):
        super().__init__(cfg, **kw)
        from pxr import UsdGeom
        n = 0
        for prim in self.sim.stage.Traverse():
            p = str(prim.GetPath())
            if "/Robot/left_zed_camera_center/visuals" in p and p.endswith("visuals"):
                UsdGeom.Imageable(prim).MakeInvisible(); n += 1
        self.n_housing_hidden = n
        self._sync_target_marker()

    def _sync_target_marker(self):
        marker: RigidObject = self.scene["target_marker"]
        robot = self.scene["robot"]
        command = self.command_manager.get_command("right_ee_pose")
        pos_w, quat_w = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3], command[:, 3:7])
        marker.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=-1))

    def step(self, action):
        self._sync_target_marker(); out = super().step(action); self._sync_target_marker(); return out

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids); self._sync_target_marker()


class Holder:
    net = None; mode = "priv"


class StudentLive(ManagerTermBase):
    """Term 4 in both modes; publishes term 5 and everything the overlays need."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.h: Holder = cfg.params["holder"]
        N = env.num_envs
        self._last_range = torch.full((N,), float("nan"), device=env.device)
        self.output_range_norm = torch.zeros(N, 1, device=env.device)
        self.last = None
        env.v5s_student_live = self

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        self._last_range[idx] = float("nan")
        return {}

    def __call__(self, env, holder):
        cam = env.scene["wrist_cam"]
        cam.update(env.physics_dt, force_recompute=True)       # the reset path renders but does not update sensors
        rgb = cam.data.output["rgb"]; dep = cam.data.output["distance_to_image_plane"].squeeze(-1)
        K = cam.data.intrinsic_matrices[0]
        pr = student_predict(self.h.net, rgb, dep, K)
        # --- the adapter ----------------------------------------------------------------------
        b_live = bearing_from_uv(pr["u"], pr["v"], K)
        opt_pos, opt_quat = _optical_frame_world_pose(env, CAM["body_name"], CAM["offset_pos"], CAM["offset_quat"])
        robot = env.scene["robot"]
        centre_w = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, self.h.box_centre.expand(env.num_envs, 3))[0]
        p_prior = subtract_frame_transforms(opt_pos, opt_quat, centre_w)[0]
        r_prior = p_prior.norm(dim=-1)
        b_prior = p_prior / r_prior[:, None].clamp(min=1e-6)
        live = pr["c_hat"] >= T_NONE
        claim = pr["c_hat"] >= T_RANGE
        r_student = pr["point_cam"].norm(dim=-1)
        self._last_range = torch.where(claim, r_student, self._last_range)
        have = ~torch.isnan(self._last_range)
        r_used = torch.where(have, self._last_range, r_prior)
        r_src = torch.where(claim, 0, torch.where(have, 1, 2))
        b_adapter = torch.where(live[:, None], b_live, b_prior)
        if self.h.mode == "priv":
            b_out = mdp.target_bearing_cam(env, **CAM)                        # the ORIGINAL term 4
            self.output_range_norm = mdp.target_range_norm(env, **CAM)        # the ORIGINAL term 5
        else:
            b_out = b_adapter
            self.output_range_norm = (r_used[:, None] / RANGE_NORM_M).clamp(0.0, 1.0)
        self.last = {"u": pr["u"], "v": pr["v"], "c_hat": pr["c_hat"], "range_hat": r_student, "live": live,
                     "claim": claim, "r_src": r_src, "r_used": r_used, "b_adapter": b_adapter, "K": K}
        return b_out


def student_range_term(env, holder):
    return env.v5s_student_live.output_range_norm


@torch.no_grad()
def student_predict(net, rgb_u8, depth, K):
    rgb = rgb_u8.float() / 255.0
    d = depth.float()
    valid = torch.isfinite(d) & (d > 0.01) & (d < 20.0)
    d = torch.where(valid, d, torch.zeros_like(d))
    dn = ((d.clamp(0.10, 2.00) - 0.10) / 1.90) * valid
    x = torch.cat([rgb.permute(0, 3, 1, 2), dn[:, None], valid.float()[:, None]], 1)
    o = net(x, d, K)
    p = pc.p4.backproject_t(o["u"], o["v"], o["z"], K)
    return {"u": o["u"], "v": o["v"], "z": o["z"], "c_hat": torch.sigmoid(o["conf_logit"]).flatten(), "point_cam": p}


def build_cfg(holder):
    spec = gym.spec(args_cli.task)
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.scene.env_spacing = args_cli.env_spacing
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.actions.right_arm_action.seed = args_cli.seed
    regime = v5s_regime.install(cfg, regime="R-deploy", start_pose="home", right_anchor_q=args_cli.right_anchor_q)
    r = cfg.commands.right_ee_pose.ranges
    holder.box_centre = torch.tensor([0.5 * (r.pos_x[0] + r.pos_x[1]), 0.5 * (r.pos_y[0] + r.pos_y[1]), 0.5 * (r.pos_z[0] + r.pos_z[1])],
                                     device=args_cli.device)
    holder.box_lo = np.array([r.pos_x[0], r.pos_y[0], r.pos_z[0]]); holder.box_hi = np.array([r.pos_x[1], r.pos_y[1], r.pos_z[1]])
    cfg.commands.right_ee_pose.debug_vis = False
    cfg.scene.target_marker = TARGET_MARKER_CFG
    focal = _focal_length_for_half_fov(CAMERA_HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
    cfg.scene.wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam", update_period=0.0, width=CAMERA_WIDTH, height=CAMERA_HEIGHT,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=CAMERA_HORIZONTAL_APERTURE, clipping_range=CAMERA_CLIPPING_RANGE),
        offset=TiledCameraCfg.OffsetCfg(pos=URDF_OPTICAL_OFFSET_POS, rot=URDF_OPTICAL_OFFSET_QUAT, convention="ros"))
    cfg.scene.scene_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/scene_cam", update_period=0.0, width=SCENE_W, height=SCENE_H, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=SCENE_FOCAL, horizontal_aperture=CAMERA_HORIZONTAL_APERTURE, clipping_range=(0.05, 30.0)),
        offset=TiledCameraCfg.OffsetCfg(pos=SCENE_POS, rot=look_at_quat_ros(SCENE_POS, SCENE_LOOK), convention="ros"))
    cfg.sim.render.antialiasing_mode = "Off"
    cfg.rerender_on_reset = True
    if args_cli.live:
        cfg.viewer.eye = (1.15, -1.0, 0.85)          # the same vantage as the scene camera, a little closer
        cfg.viewer.lookat = (0.22, -0.18, 0.28)
    # the ONE term class, both modes
    cfg.observations.policy.target_bearing_cam.func = StudentLive
    cfg.observations.policy.target_bearing_cam.params = {"holder": holder}
    cfg.observations.policy.target_range_norm.func = student_range_term
    cfg.observations.policy.target_range_norm.params = {"holder": holder}
    return cfg, regime


# ------------------------------------------------------------------ drawing
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 16)
UP = 2
TILE_W, TILE_H = CAMERA_WIDTH * UP + 6 + SCENE_W, CAMERA_HEIGHT * UP + 46
GAP = 8
WHITE, GOLD, DIMGOLD, GREEN, RED, CYAN = (255, 255, 255), (255, 200, 0), (150, 120, 40), (40, 220, 60), (255, 60, 60), (60, 200, 255)


def cross(draw, u, v, col, r=6, w=2):
    draw.line([(u - r, v), (u + r, v)], fill=col, width=w); draw.line([(u, v - r), (u, v + r)], fill=col, width=w)


def draw_tile(wrist_u8, scene_u8, ov, box_edges_px):
    """One env, one step -> PIL image TILE_W x TILE_H. `ov` = overlay dict of python floats/str."""
    tile = Image.new("RGB", (TILE_W, TILE_H), (18, 18, 18))
    w = Image.fromarray(wrist_u8).resize((CAMERA_WIDTH * UP, CAMERA_HEIGHT * UP), Image.NEAREST)
    d = ImageDraw.Draw(w)
    if ov["gt_uv"] is not None:
        cross(d, (ov["gt_uv"][0] - 0.5) * UP, (ov["gt_uv"][1] - 0.5) * UP, WHITE, r=7, w=2)
    cross(d, (ov["u"] - 0.5) * UP, (ov["v"] - 0.5) * UP, GOLD if ov["c_hat"] >= T_NONE else DIMGOLD, r=7, w=2)
    if ov["state"] == "PRIOR":
        d.rectangle([2, 2, 70, 20], fill=(120, 0, 0)); d.text((6, 3), "PRIOR", fill=WHITE, font=FONT_B)
    tile.paste(w, (0, 0))
    s = Image.fromarray(scene_u8)
    ds = ImageDraw.Draw(s)
    for a, b in box_edges_px:
        if a is not None and b is not None:
            ds.line([tuple(a), tuple(b)], fill=GREEN, width=1)
    tile.paste(s, (CAMERA_WIDTH * UP + 6, 0))
    dt = ImageDraw.Draw(tile)
    y0 = CAMERA_HEIGHT * UP + 4
    dt.text((4, y0), f"env {ov['env']}  step {ov['step']:4d}   theta {ov['theta']:5.1f} deg   c_hat {ov['c_hat']:.2f}", fill=WHITE, font=FONT)
    rng = f"range_hat {ov['range_hat']:.3f} / GT {ov['range_gt']:.3f} m"
    st = ov["mode"] + "  " + ov["state"] + (f"  range<-{ov['r_src']}" if ov["mode"] == "B" else "")
    dt.text((4, y0 + 20), f"{st:34s} {rng}", fill=(GOLD if ov["state"] == "LIVE" else (RED if ov["state"] == "PRIOR" else CYAN)), font=FONT)
    return tile


def row_image(tiles, step, cond, mode):
    W = len(tiles) * TILE_W + (len(tiles) - 1) * GAP
    row = Image.new("RGB", (W, TILE_H), (18, 18, 18))
    for i, t in enumerate(tiles):
        row.paste(t, (i * (TILE_W + GAP), 0))
    return row


# ------------------------------------------------------------------ V3.1 (i): operator home -> task pair
def run_transition(env, right, obs):
    """Teleport BOTH arms to the operator home (robot_ops HOME_POSE_OPEN), then move them on the
    planned joint-space lines at the deployment rate with the FK inter-arm clearance monitored every
    step; hold if the bar is crossed. The left arm is driven through the SAME D1/D2 action path the
    policy uses (a = q_norm(q_target)); the right arm through the exogenous term's command."""
    import v5s_transition as tr
    from operator_home_check import read_operator_homes
    hq = np.array(read_operator_homes()["HOME_POSE_OPEN"]["q"])
    robot = env.scene["robot"]
    left = env.action_manager.get_term("left_arm_action")
    lids = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
    rids = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
    q = robot.data.joint_pos.clone()
    q[:, lids] = torch.tensor(hq, dtype=q.dtype, device=q.device); q[:, rids] = torch.tensor(hq, dtype=q.dtype, device=q.device)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    right._q_cmd[:] = q[:, rids]; right._q_target[:] = q[:, rids]
    left.reset()                                        # bridge re-anchors on the teleported state
    plan = tr.plan(hq, hq, np.array(v5s_regime.HOME_POSE_K1), np.array(args_cli.right_anchor_q))
    print(f"[transition] operator home -> (HOME, REST): {plan['order']}, {plan['steps']} steps = {plan['duration_s']:.1f} s, "
          f"min FK clearance {plan['min_clearance_m']:.3f} m (bar {plan['bar_m']}) {'CLEARS' if plan['clears_bar'] else 'VIOLATES'}", flush=True)
    LEFT = [robot.body_names.index(b) for b in ("left_link3", "left_link4", "left_link5", "left_link6")]
    RIGHT = [robot.body_names.index(b) for b in ("right_link3", "right_link4", "right_link5", "right_link6")]
    t_wall = time.perf_counter(); dmin_all = 1e9; held = 0
    for k in range(plan["steps"]):
        qL = torch.tensor(plan["q_left"][k], dtype=torch.float32, device=env.device).expand(env.num_envs, 6)
        qR = torch.tensor(plan["q_right"][k], dtype=torch.float32, device=env.device).expand(env.num_envs, 6)
        # the monitor on the READINGS (sim: joint state), same links as the penalty
        lp, rp = robot.data.body_pos_w[:, LEFT], robot.data.body_pos_w[:, RIGHT]
        dmin = float((lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).min())
        dmin_all = min(dmin_all, dmin)
        if dmin < plan["bar_m"]:
            held += 1; qL = robot.data.joint_pos[:, lids]; qR = robot.data.joint_pos[:, rids]   # hold
        right._q_cmd[:] = qR; right._q_target[:] = qR
        a = left.q_norm(qL)
        obs, _, _, _, _ = env.step(a.clamp(-1.0, 1.0))
        if args_cli.live:
            lag = (t_wall + (k + 1) * env.step_dt) - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
    print(f"[transition] done: realised min clearance {dmin_all:.3f} m, held steps {held}; v5-S enabled", flush=True)
    return obs


# ------------------------------------------------------------------ rollout
def run_rollout(env, policy, right, holder, cond, mode, frame_dir: Path):
    holder.mode = "priv" if mode == "A" else "student"
    right.set_motion(cond == "moving")
    right.reseed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    obs, _ = env.reset()
    robot = env.scene["robot"]
    wcam, scam = env.scene["wrist_cam"], env.scene["scene_cam"]
    N = env.num_envs
    if args_cli.start == "operator-home":
        obs = run_transition(env, right, obs)
    LEFT = [robot.body_names.index(b) for b in ("left_link3", "left_link4", "left_link5", "left_link6")]
    RIGHT = [robot.body_names.index(b) for b in ("right_link3", "right_link4", "right_link5", "right_link6")]
    # scene-camera pose (fixed): for the box wireframe
    scam.update(env.physics_dt, force_recompute=True)
    s_pos = scam.data.pos_w.clone(); s_R = quat_to_R_t(scam.data.quat_w_ros)
    s_K = scam.data.intrinsic_matrices
    lo, hi = holder.box_lo, holder.box_hi
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if sum(corners[i] != corners[j]) == 1]

    def project_scene(p_w):                       # (N,8,3) world -> pixel per env
        p = torch.einsum("nji,nkj->nki", s_R, p_w - s_pos[:, None])   # R^T (p - pos)
        u = s_K[:, None, 0, 0] * p[..., 0] / p[..., 2] + s_K[:, None, 0, 2]
        v = s_K[:, None, 1, 1] * p[..., 1] / p[..., 2] + s_K[:, None, 1, 2]
        return torch.stack([u, v], -1), p[..., 2] > 0
    corners_w = env.scene.env_origins[:, None, :] + torch.tensor(corners, device=env.device, dtype=torch.float32)[None]
    cpx, cok = project_scene(corners_w)
    box_edges = [[(tuple(cpx[n, i].tolist()) if cok[n, i] else None, tuple(cpx[n, j].tolist()) if cok[n, j] else None)
                  for i, j in edges] for n in range(N)]
    if not args_cli.live:
        frame_dir.mkdir(parents=True, exist_ok=True)
    win = None
    if args_cli.live and not args_cli.no_wrist_window:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.axis("off")
        try:
            fig.canvas.manager.set_window_title(f"v5-S live  [{cond} / {mode}]   white + = GT keypoint, gold + = student keypoint")
        except Exception:
            pass
        win = (fig, ax, None)
    t_wall = time.perf_counter()
    M = {k: np.zeros((args_cli.steps, N), np.float32) for k in ("theta", "c_hat", "u", "v", "range_hat", "range_gt", "inter_arm", "live", "claim", "r_src", "in_fr", "b_err")}
    P = np.zeros((args_cli.steps, N, 3), np.float32)
    step_obs0 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in obs.items()} if isinstance(obs, dict) else obs.clone()
    for t in range(args_cli.steps):
        a = policy(obs)
        obs, _, _, _, _ = env.step(a.clamp(-1.0, 1.0))
        L = env.v5s_student_live.last
        p_cam, cos_a, theta = mdp.camera_target_geometry(env, **CAM)
        K = L["K"]
        gt_uv = torch.stack([K[0, 0] * p_cam[:, 0] / p_cam[:, 2] + K[0, 2], K[1, 1] * p_cam[:, 1] / p_cam[:, 2] + K[1, 2]], -1)
        b_true = p_cam / p_cam.norm(dim=-1, keepdim=True)
        lp, rp = robot.data.body_pos_w[:, LEFT], robot.data.body_pos_w[:, RIGHT]
        dmin = (lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values
        th = torch.rad2deg(theta)
        M["theta"][t] = th.cpu().numpy(); M["c_hat"][t] = L["c_hat"].cpu().numpy(); M["u"][t] = L["u"].cpu().numpy(); M["v"][t] = L["v"].cpu().numpy()
        M["range_hat"][t] = L["range_hat"].cpu().numpy(); M["range_gt"][t] = p_cam.norm(dim=-1).cpu().numpy(); M["inter_arm"][t] = dmin.cpu().numpy()
        M["live"][t] = L["live"].cpu().numpy(); M["claim"][t] = L["claim"].cpu().numpy(); M["r_src"][t] = L["r_src"].cpu().numpy()
        M["in_fr"][t] = (th <= FRUSTUM_DEG).cpu().numpy()
        M["b_err"][t] = torch.rad2deg(torch.acos((L["b_adapter"] * b_true).sum(-1).clamp(-1, 1))).cpu().numpy()
        P[t] = p_cam.cpu().numpy()
        wr = wcam.data.output["rgb"].cpu().numpy(); sc = scam.data.output["rgb"].cpu().numpy()
        tiles = []
        for n in range(N):
            z_ok = float(p_cam[n, 2]) > 0.0
            ov = {"env": n, "step": t, "theta": float(th[n]), "c_hat": float(L["c_hat"][n]), "u": float(L["u"][n]), "v": float(L["v"][n]),
                  "gt_uv": ((float(gt_uv[n, 0]), float(gt_uv[n, 1])) if z_ok else None),
                  "range_hat": float(L["range_hat"][n]), "range_gt": float(p_cam[n].norm()), "mode": mode,
                  "state": ("PRIV" if mode == "A" else ("LIVE" if bool(L["live"][n]) else "PRIOR")),
                  "r_src": ["student", "held", "prior"][int(L["r_src"][n])]}
            tiles.append(draw_tile(wr[n], sc[n], ov, box_edges[n]))
        if args_cli.live:
            if win is not None and t % 2 == 0:
                fig, ax, im = win
                arr = np.asarray(tiles[0])
                if im is None:
                    im = ax.imshow(arr); win = (fig, ax, im)
                else:
                    im.set_data(arr)
                fig.canvas.draw_idle(); fig.canvas.flush_events()
            # real-time pacing: one policy step per 1/30 s
            lag = (t_wall + (t + 1) * env.step_dt) - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
            if not simulation_app.is_running():
                print("[live] viewer closed -- stopping", flush=True); break
        else:
            row_image(tiles, t, cond, mode).save(frame_dir / f"{t:04d}.jpg", quality=90)
        if t % 200 == 0:
            print(f"  [{cond}/{mode}] step {t}  theta {M['theta'][t].round(1)}  c {M['c_hat'][t].round(2)}  {time.time()-T0:.0f}s", flush=True)
    if win is not None:
        import matplotlib.pyplot as plt
        plt.close(win[0])
    if not args_cli.live:
        np.savez_compressed(frame_dir / "metrics.npz", **M, p_cam=P, target_b=env.command_manager.get_command("right_ee_pose")[:, :3].cpu().numpy())
    return M, P


# ------------------------------------------------------------------ the cross-check
def adapter_xcheck(P, K_np, n=200, seed=0):
    """200 GT keypoints (true target projected with the live K) through the adapter vs the sim's true
    bearing. float64 path (must be <= 1e-6) and the term's own float32 torch path (reported)."""
    rng = np.random.default_rng(seed)
    p = P.reshape(-1, 3).astype(np.float64)
    p = p[p[:, 2] > 0.02]
    pick = rng.choice(len(p), size=n, replace=False)
    p = p[pick]
    uv = geometry.project(p, K_np)                                 # the repo's ONE projection
    d = np.stack([(uv[:, 0] - K_np[0, 2]) / K_np[0, 0], (uv[:, 1] - K_np[1, 2]) / K_np[1, 1], np.ones(n)], 1)
    b_ad = d / np.linalg.norm(d, axis=1, keepdims=True)
    b_true = p / np.linalg.norm(p, axis=1, keepdims=True)
    e64 = np.abs(b_ad - b_true).max()
    ang64 = np.degrees(np.arccos(np.clip((b_ad * b_true).sum(1), -1, 1))).max()
    Kt = torch.tensor(K_np, dtype=torch.float32)
    b32 = bearing_from_uv(torch.tensor(uv[:, 0], dtype=torch.float32), torch.tensor(uv[:, 1], dtype=torch.float32), Kt).double().numpy()
    e32 = np.abs(b32 - b_true).max()
    # a deliberate sign flip on v must be CAUGHT (so the check has teeth)
    b_flip = bearing_from_uv(torch.tensor(uv[:, 0], dtype=torch.float32), torch.tensor(-uv[:, 1] + 2 * K_np[1, 2], dtype=torch.float32), Kt).double().numpy()
    e_flip = np.abs(b_flip - b_true).max()
    return {"n": n, "float64_max_abs": float(e64), "float64_max_angle_deg": float(ang64), "float32_term_max_abs": float(e32),
            "pass_1e-6_float64": bool(e64 <= 1e-6), "pass_1e-6_float32": bool(e32 <= 1e-6),
            "v_sign_flip_max_abs_must_be_large": float(e_flip)}


# ------------------------------------------------------------------ main
def main():
    out = Path(args_cli.outdir); out.mkdir(parents=True, exist_ok=True)
    holder = Holder()
    cfg, regime = build_cfg(holder)
    # the observation manager calls the term ONCE at construction (for its dims): the net must exist
    holder.net = pc.make_net_c(offset="ray").to(pc.DEV)
    holder.net.load_state_dict(torch.load(args_cli.student_ckpt, map_location=pc.DEV)); holder.net.eval()
    env = DemoEnv(cfg=cfg)
    import carb
    assert carb.settings.get_settings().get("/rtx/post/aa/op") == 0
    agent_cfg = DualPiperV5SPPORunnerCfg()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)
    right = env.action_manager.get_term("right_arm_action")
    print(f"[demo] N={env.num_envs} spacing={cfg.scene.env_spacing} housing hidden {env.n_housing_hidden} regime {regime}  t={time.time()-T0:.0f}s", flush=True)
    R = {"args": {k: v for k, v in vars(args_cli).items() if k != "device"}, "regime": regime, "T_NONE": T_NONE, "T_RANGE": T_RANGE}
    results = {}
    if args_cli.live:
        print(f"[live] ONE env, viewer on {os.environ.get('DISPLAY')}, mode(s) {args_cli.modes}, episodes alternate "
              f"{args_cli.conditions}; close the viewer window or Ctrl-C to stop. Nothing is written.", flush=True)
        ep = 0
        with torch.inference_mode():
            while simulation_app.is_running():
                cond = args_cli.conditions[ep % len(args_cli.conditions)]
                mode = args_cli.modes[ep % len(args_cli.modes)]
                print(f"[live] episode {ep}: {cond} / {'A reference (privileged)' if mode == 'A' else 'B student-fed'}", flush=True)
                M, _ = run_rollout(env, policy, right, holder, cond, mode, out / "live_unused")
                th = M["theta"][:, 0]; w = np.where(th < 15.0)[0]
                print(f"[live]   steps->theta<15: {int(w[0]) if len(w) else 'never'}   mean theta {th.mean():.1f} deg   "
                      f"LIVE frac {M['live'][:, 0].mean():.3f}   inter-arm min {M['inter_arm'][:, 0].min():.3f} m", flush=True)
                ep += 1
        sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
    # --- actor sensitivity to the bearing input (term 4 = obs[18:21]): how much does the action
    # move for a 0.16 deg (the student's median error) and a 5 deg rotation of the bearing?
    with torch.inference_mode():
        right.set_motion(False); right.reseed(args_cli.seed); torch.manual_seed(args_cli.seed)
        obs0, _ = env.reset()
        o = obs0["policy"].clone() if isinstance(obs0, dict) else obs0.clone()
        a0 = policy(obs0).clone()
        sens = {}
        for deg in (0.16, 5.0):
            b = o[:, 18:21]
            ax = torch.tensor([0.0, 1.0, 0.0], device=b.device).expand_as(b)
            e = ax - (ax * b).sum(-1, keepdim=True) * b; e = e / e.norm(dim=-1, keepdim=True)
            b2 = math.cos(math.radians(deg)) * b + math.sin(math.radians(deg)) * e
            o2 = o.clone(); o2[:, 18:21] = b2
            a2 = policy({"policy": o2, **{k: v for k, v in obs0.items() if k != "policy"}} if isinstance(obs0, dict) else o2)
            sens[str(deg)] = float((a2 - a0).abs().max())
        R["actor_sensitivity_max_abs_daction"] = sens
        print(f"[sensitivity] max|d action| for a bearing rotation of 0.16 deg: {sens['0.16']:.5f}, 5 deg: {sens['5.0']:.4f}  (actions in [-1,1])", flush=True)
        for cond in args_cli.conditions:
            for mode in args_cli.modes:
                if mode == "B" and "xcheck" not in R:
                    Ma, Pa = results[(cond, "A")]
                    K_np = env.scene["wrist_cam"].data.intrinsic_matrices[0].double().cpu().numpy()
                    R["xcheck"] = adapter_xcheck(Pa, K_np, n=args_cli.n_xcheck)
                    X = R["xcheck"]
                    print(f"[xcheck] {X['n']} GT keypoints -> adapter: float64 max|d| {X['float64_max_abs']:.2e} ({X['float64_max_angle_deg']:.2e} deg), "
                          f"float32 term path {X['float32_term_max_abs']:.2e}; v-sign-flip control {X['v_sign_flip_max_abs_must_be_large']:.2f}  "
                          f"-> {'PASS' if X['pass_1e-6_float64'] else 'FAIL'} (1e-6, float64)", flush=True)
                    if not X["pass_1e-6_float64"]:
                        raise SystemExit("ABORT: adapter cross-check failed; B not run")
                print(f"[demo] rollout {cond}/{mode} ...", flush=True)
                results[(cond, mode)] = run_rollout(env, policy, right, holder, cond, mode, out / "frames" / f"{cond}_{mode}")
    (out / "demo.json").write_text(json.dumps(R, indent=2, default=float))
    print(f"[demo] rollouts done  t={time.time()-T0:.0f}s", flush=True)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback; traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
