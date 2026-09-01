"""Verification for the vision-scene prerequisite (target sphere + wrist camera).

Runs the 8 checks from the task spec. No training, no gradient steps.

    .venv/bin/python -u scripts/vision/verify_vision_scene.py --mode vision
    .venv/bin/python -u scripts/vision/verify_vision_scene.py --mode v3

``--mode v3`` is the regression check that the untouched v3 task still builds
and still produces a 51D observation. It runs in its own process because
IsaacLab does not support tearing down and rebuilding a sim in one app session.
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Verify the dual-Piper vision scene.")
parser.add_argument("--mode", choices=["vision", "v3"], default="vision")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/model_1499.pt",
)
parser.add_argument("--out_dir", type=str, default="outputs/vision_scene_check")
parser.add_argument("--num_envs", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# RTX sensors only render when cameras are enabled.
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs with the app up."""

import math
import os

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from pxr import UsdPhysics

import isaac_so_arm101.tasks  # noqa: F401  (registers all repo gym ids)
import isaac_so_arm101.training.mdp as teacher_mdp
import isaaclab.sim as sim_utils  # noqa: F401
import isaaclab.utils.math as math_utils
import isaaclab_tasks  # noqa: F401
from isaac_so_arm101.perception import geometry
from isaac_so_arm101.training import dual_piper_vision_env_cfg as vis_cfg_mod
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaaclab_tasks.utils import load_cfg_from_registry
from torch import nn

VISION_TASK = "Isaac-Dual-Piper-Reach-Vision-v0"
VISION_PLAY_TASK = "Isaac-Dual-Piper-Reach-Vision-Play-v0"
V3_TASK = "Isaac-Dual-Piper-Teacher-Reach-v0"
V3_PLAY_TASK = "Isaac-Dual-Piper-Teacher-Reach-Play-v0"

FAILURES: list[str] = []


def banner(n: int, title: str) -> None:
    print(f"\n{'=' * 72}\nCHECK {n} — {title}\n{'=' * 72}", flush=True)


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# v3 regression mode.
# ---------------------------------------------------------------------------


def run_v3_regression() -> None:
    banner(1, "v3 regression — untouched task still builds and is still 51D")
    for tid in (V3_TASK, V3_PLAY_TASK):
        report(f"{tid} registered", tid in gym.registry)

    cfg = load_cfg_from_registry(V3_TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = 4
    cfg.sim.device = args_cli.device or cfg.sim.device
    env = gym.make(V3_TASK, cfg=cfg)
    obs, _ = env.reset()
    dim = obs["policy"].shape[-1]
    report("v3 observation dim == 51", dim == 51, f"got {dim}")
    report("v3 action dim == 12", env.unwrapped.action_manager.total_action_dim == 12,
           f"got {env.unwrapped.action_manager.total_action_dim}")
    report("v3 scene has no camera sensor", len(env.unwrapped.scene.sensors) == 0,
           f"sensors={list(env.unwrapped.scene.sensors.keys())}")
    for _ in range(5):
        env.step(torch.zeros(4, 12, device=env.unwrapped.device))
    report("v3 steps without error", True)
    env.close()


# ---------------------------------------------------------------------------
# Vision-scene checks.
# ---------------------------------------------------------------------------


def load_frozen_v3_actor(path: str, device: str) -> nn.Module:
    """Rebuild the v3 actor MLP straight from the checkpoint state dict.

    Avoids the rsl-rl runner (which wants a wrapped vec env). The v3 runner cfg
    uses empirical_normalization=False, so there is no observation normalizer to
    reproduce — the actor consumes the raw 51D observation.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    actor_sd = {k[len("actor.") :]: v for k, v in sd.items() if k.startswith("actor.")}
    in_dim = actor_sd["0.weight"].shape[1]
    hidden1 = actor_sd["0.weight"].shape[0]
    hidden2 = actor_sd["2.weight"].shape[0]
    out_dim = actor_sd["4.weight"].shape[0]
    actor = nn.Sequential(
        nn.Linear(in_dim, hidden1),
        nn.ELU(),
        nn.Linear(hidden1, hidden2),
        nn.ELU(),
        nn.Linear(hidden2, out_dim),
    )
    actor.load_state_dict(actor_sd)
    actor.to(device).eval()
    print(f"  loaded actor {in_dim}->{hidden1}->{hidden2}->{out_dim} from iter {ckpt.get('iter')}")
    return actor


def command_world_pose(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Commanded target pose in world frame — same transform the rewards use."""
    robot = env.scene["robot"]
    command = env.command_manager.get_command("right_ee_pose")
    return math_utils.combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3], command[:, 3:7]
    )


def visibility(env, half_fov_deg: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(visible bool [N], cos_angle [N]) — the estimator's geometric FOV cone test."""
    opt_pos_w, opt_quat_w = teacher_mdp.dual_piper_teacher_obs._optical_frame_world_pose(
        env, "left_link6", ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT
    )
    target_w, _ = command_world_pose(env)
    z_local = torch.zeros_like(opt_pos_w)
    z_local[:, 2] = 1.0
    fwd = math_utils.quat_apply(opt_quat_w, z_local)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    to_t = target_w - opt_pos_w
    to_t = to_t / to_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    cos_angle = (fwd * to_t).sum(dim=-1)
    return cos_angle > math.cos(math.radians(half_fov_deg)), cos_angle


def save_rgb(path: str, rgb: np.ndarray) -> None:
    Image.fromarray(rgb[..., :3].astype(np.uint8)).save(path)


def save_depth(path: str, depth: np.ndarray) -> None:
    """Depth -> grayscale PNG, near = bright. Non-finite pixels are written black."""
    d = depth.astype(np.float32).copy()
    finite = np.isfinite(d) & (d > 0)
    img = np.zeros(d.shape, dtype=np.uint8)
    if finite.any():
        lo, hi = float(d[finite].min()), float(d[finite].max())
        span = max(hi - lo, 1e-6)
        norm = np.clip((d - lo) / span, 0.0, 1.0)
        img[finite] = (255 * (1.0 - norm[finite])).astype(np.uint8)
    Image.fromarray(img).save(path)


def run_vision_checks() -> None:
    out_dir = os.path.abspath(args_cli.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- 1. registration ----------------
    banner(1, "Import / registration")
    for tid in (VISION_TASK, VISION_PLAY_TASK, V3_TASK, V3_PLAY_TASK):
        report(f"{tid} registered", tid in gym.registry)
    print("  (v3 build+step regression runs in --mode v3, separate process)")

    env_cfg = load_cfg_from_registry(VISION_TASK, "env_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device

    # ---------------- 2. camera offset ----------------
    banner(2, "Camera offset == repo T_link6_optical")
    T = geometry.T_link6_optical()
    pos_repo, quat_repo = geometry.matrix_to_pose(T)
    off = env_cfg.scene.wrist_cam.offset
    print(f"  perception/geometry.py T_link6_optical(): pos={np.array2string(pos_repo, precision=8)}")
    print(f"                                            quat_wxyz={np.array2string(quat_repo, precision=8)}")
    print(f"  training ZED_OPTICAL_OFFSET_POS/QUAT:     pos={ZED_OPTICAL_OFFSET_POS}")
    print(f"                                            quat_wxyz={ZED_OPTICAL_OFFSET_QUAT}")
    print(f"  configured TiledCameraCfg.OffsetCfg:      pos={off.pos}")
    print(f"                                            rot={off.rot}  convention={off.convention!r}")

    src_pos_ok = np.allclose(np.array(ZED_OPTICAL_OFFSET_POS), pos_repo, atol=1e-6, rtol=0)
    src_rot_ok = np.allclose(np.array(ZED_OPTICAL_OFFSET_QUAT), quat_repo, atol=1e-6, rtol=0)
    report("the two repo sources agree with each other", src_pos_ok and src_rot_ok)
    report(
        "cfg position == repo (atol 1e-6)",
        np.allclose(np.array(off.pos), pos_repo, atol=1e-6, rtol=0),
        f"max |d| = {np.abs(np.array(off.pos) - pos_repo).max():.3e} m",
    )
    report(
        "cfg quaternion == repo (atol 1e-6)",
        np.allclose(np.array(off.rot), quat_repo, atol=1e-6, rtol=0),
        f"max |d| = {np.abs(np.array(off.rot) - quat_repo).max():.3e}",
    )
    report("convention is 'ros' (+Z fwd, +X right, +Y down)", off.convention == "ros")

    # ---------------- 3. FOV ----------------
    banner(3, "Rendered horizontal half-FOV == pointing-cone half angle")
    spawn = env_cfg.scene.wrist_cam.spawn
    cone_half = env_cfg.rewards.left_camera_pointing.params["half_fov_deg"]
    est_half = env_cfg.observations.policy.estimated_target_position.params["half_fov_deg"]
    cfg_half = math.degrees(math.atan(spawn.horizontal_aperture / (2.0 * spawn.focal_length)))
    print(f"  focal_length        = {spawn.focal_length:.6f} cm")
    print(f"  horizontal_aperture = {spawn.horizontal_aperture:.6f} cm")
    print(f"  resolution          = {env_cfg.scene.wrist_cam.width} x {env_cfg.scene.wrist_cam.height}"
          f"  (14*{env_cfg.scene.wrist_cam.width // 14}, 14*{env_cfg.scene.wrist_cam.height // 14})")
    print(f"  camera horizontal half-FOV = {cfg_half:.6f} deg")
    print(f"  pointing-cone half_fov_deg = {cone_half:.6f} deg  (reward)")
    print(f"  estimator  half_fov_deg    = {est_half:.6f} deg  (visible flag)")
    report("|camera half-FOV - cone half angle| < 0.5 deg", abs(cfg_half - cone_half) < 0.5,
           f"diff = {abs(cfg_half - cone_half):.2e} deg")
    report("reward cone and estimator cone agree", abs(cone_half - est_half) < 1e-9)
    va = spawn.horizontal_aperture * env_cfg.scene.wrist_cam.height / env_cfg.scene.wrist_cam.width
    vert_half = math.degrees(math.atan(va / (2.0 * spawn.focal_length)))
    print(f"  NOTE vertical half-FOV     = {vert_half:.4f} deg (square pixels, derived)")
    print("       The reward cone is rotationally symmetric at "
          f"{cone_half:.1f} deg but the image is a rectangle, so a target between "
          f"{vert_half:.1f} and {cone_half:.1f} deg of elevation is 'visible' yet off-frame vertically.")

    # ---------------- build the env ----------------
    print("\n[build] creating the vision env ...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        total_vram = torch.cuda.get_device_properties(0).total_memory
        free_before, _ = torch.cuda.mem_get_info()
    env = gym.make(VISION_TASK, cfg=env_cfg)
    unwrapped = env.unwrapped
    device = unwrapped.device
    cam = unwrapped.scene["wrist_cam"]
    marker = unwrapped.scene["target_marker"]
    obs, _ = env.reset()
    report("observation dim unchanged at 51 (camera not in obs)", obs["policy"].shape[-1] == 51,
           f"got {obs['policy'].shape[-1]}")
    print(f"  camera output keys: {list(cam.data.output.keys())}")
    report("camera provides rgb + distance_to_image_plane",
           set(cam.data.output.keys()) >= {"rgb", "distance_to_image_plane"})

    K = cam.data.intrinsic_matrices[0].cpu().numpy()
    rt_half = math.degrees(math.atan(env_cfg.scene.wrist_cam.width / (2.0 * K[0, 0])))
    print(f"  runtime intrinsics fx={K[0,0]:.4f} fy={K[1,1]:.4f} cx={K[0,2]:.4f} cy={K[1,2]:.4f}")
    report("runtime half-FOV from intrinsics matches cone (<0.5 deg)", abs(rt_half - cone_half) < 0.5,
           f"runtime {rt_half:.4f} deg vs cone {cone_half:.4f} deg")

    zero_act = torch.zeros(unwrapped.num_envs, 12, device=device)

    # ---------------- 4. object tracks the command ----------------
    # The spec asks for 50 steps, but the command only resamples every
    # resampling_time_range / (sim.dt * decimation) = 120 steps here, so a
    # 50-step test never crosses a resample: it would pass against a marker
    # that is merely static. Run past one resample boundary instead, derived
    # from the cfg so it cannot drift.
    step_dt = env_cfg.sim.dt * env_cfg.decimation
    resample_s = max(env_cfg.commands.right_ee_pose.resampling_time_range)
    n_steps = int(math.ceil(resample_s / step_dt)) + 30
    banner(4, f"Target sphere tracks the command pose ({n_steps} steps, spec minimum 50)")
    print(f"  env step dt = {step_dt:.5f} s, command resamples every {resample_s:.1f} s "
          f"= {resample_s / step_dt:.0f} steps")
    max_err = 0.0
    max_err_on_resample = 0.0
    resamples = 0
    label_err = 0.0
    prev_target = command_world_pose(unwrapped)[0].clone()
    for _ in range(n_steps):
        env.step(zero_act)
        tgt_w, _ = command_world_pose(unwrapped)
        err = (marker.data.root_pos_w - tgt_w).norm(dim=-1).max().item()
        max_err = max(max_err, err)
        # The cached render-time label must match where the sphere actually is.
        label_err = max(label_err, (unwrapped.target_marker_pose_w[:, :3] - marker.data.root_pos_w)
                        .norm(dim=-1).max().item())
        if (tgt_w - prev_target).norm(dim=-1).max().item() > 1e-6:
            resamples += 1
            max_err_on_resample = max(max_err_on_resample, err)
        prev_target = tgt_w.clone()
    print(f"  max ||marker_pos_w - command_pos_w|| over {n_steps} steps x {unwrapped.num_envs} envs "
          f"= {max_err:.3e} m")
    print(f"  steps on which the command changed (resample/reset): {resamples}")
    print(f"  max tracking error ON those resample steps: {max_err_on_resample:.3e} m")
    print(f"  max ||target_marker_pose_w - marker_pos_w|| (render-time label): {label_err:.3e} m")
    report("max tracking error < 1e-4 m", max_err < 1e-4)
    report("the command actually moved during the test (test is not vacuous)", resamples > 0,
           f"{resamples} resample step(s)")
    report("tracking holds across a resample", resamples > 0 and max_err_on_resample < 1e-4)
    report("render-time label matches the sphere pose", label_err < 1e-6)

    # ---------------- 5. no physics ----------------
    banner(5, "Target sphere is physics-free")
    stage = unwrapped.sim.stage
    root_path = "/World/envs/env_0/TargetMarker"
    collided = []
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if p.startswith(root_path) and prim.HasAPI(UsdPhysics.CollisionAPI):
            collided.append(p)
    print(f"  prims under {root_path} with UsdPhysics.CollisionAPI: {collided or 'none'}")
    report("no collision API anywhere on the marker", len(collided) == 0)

    rb = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(root_path))
    kinematic = bool(rb.GetKinematicEnabledAttr().Get()) if rb else False
    print(f"  UsdPhysics.RigidBodyAPI.kinematicEnabled = {kinematic}")
    report("marker body is kinematic (PhysX never integrates it)", kinematic)

    # Freeze the per-step sync so gravity/contacts would actually show up.
    sync = unwrapped._sync_target_marker
    unwrapped._sync_target_marker = lambda: None
    z0 = marker.data.root_pos_w[:, 2].clone()
    p0 = marker.data.root_pos_w.clone()
    for _ in range(100):
        env.step(zero_act)
    dz = (marker.data.root_pos_w[:, 2] - z0).abs().max().item()
    dp = (marker.data.root_pos_w - p0).norm(dim=-1).max().item()
    unwrapped._sync_target_marker = sync
    print(f"  with pose-sync disabled, 100 steps: max |dz| = {dz:.3e} m, max |dp| = {dp:.3e} m")
    report("marker height unchanged under gravity, dz < 1e-4 m", dz < 1e-4)

    # ---------------- 6. rendering sanity ----------------
    banner(6, "Frozen v3 policy, 200 steps — capture frames")
    actor = load_frozen_v3_actor(os.path.abspath(args_cli.checkpoint), device)
    obs, _ = env.reset()
    saved_vis, saved_hid, paths = 0, 0, []
    best_centre = (-2.0, None)  # (cos_angle, payload) for check 7

    W, H = env_cfg.scene.wrist_cam.width, env_cfg.scene.wrist_cam.height
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R_MARK = vis_cfg_mod.TARGET_MARKER_RADIUS
    # Label-honesty tally: of the frames the geometric cone calls visible, how
    # many actually show the sphere?
    n_vis = n_vis_inframe = n_vis_hit = n_vis_occluded = 0
    occl_frac_sum = 0.0
    n_frames = 0

    for step in range(200):
        with torch.inference_mode():
            act = actor(obs["policy"])
        obs, _, _, _, _ = env.step(act)
        vis, cos_angle = visibility(unwrapped, cone_half)
        rgb = cam.data.output["rgb"]
        depth = cam.data.output["distance_to_image_plane"]

        # Project the sphere centre using the pose it HAD when this frame was
        # rendered (not a freshly read command, which has already resampled on
        # resample steps).
        opt_pos, opt_quat = teacher_mdp.dual_piper_teacher_obs._optical_frame_world_pose(
            unwrapped, "left_link6", ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT
        )
        tgt_w = unwrapped.target_marker_pose_w[:, :3]
        Rw = math_utils.matrix_from_quat(opt_quat)
        p_opt = torch.bmm(Rw.transpose(1, 2), (tgt_w - opt_pos).unsqueeze(-1)).squeeze(-1)
        zc = p_opt[:, 2]
        uu = fx * p_opt[:, 0] / zc + cx
        vv = fy * p_opt[:, 1] / zc + cy

        for e in range(unwrapped.num_envs):
            n_frames += 1
            d_e = depth[e, ..., 0]
            occl_frac_sum += float(((d_e > 0) & torch.isfinite(d_e) & (d_e < 0.05)).float().mean())
            if not bool(vis[e]):
                continue
            n_vis += 1
            ui, vi = int(round(float(uu[e]))), int(round(float(vv[e])))
            z = float(zc[e])
            if not (z > 0 and 0 <= ui < W and 0 <= vi < H):
                continue
            n_vis_inframe += 1
            meas = float(d_e[vi, ui])
            surf = z - R_MARK  # the ray hits the sphere's near surface
            if meas < surf - 0.01:
                n_vis_occluded += 1  # something nearer than the sphere
            elif abs(meas - surf) <= 0.01:
                n_vis_hit += 1
                # Only an UNOCCLUDED, on-axis frame can test depth fidelity,
                # which is what check 7 is actually for.
                if cos_angle[e].item() > best_centre[0]:
                    best_centre = (
                        cos_angle[e].item(),
                        {
                            "step": step,
                            "env": e,
                            "target_w": tgt_w[e].clone(),
                            "opt_pos": opt_pos[e].clone(),
                            "opt_quat": opt_quat[e].clone(),
                            "depth": d_e.clone(),
                            "rgb": rgb[e].clone(),
                        },
                    )

        # Visible frames want a settled arm, so they keep the 20-step warmup.
        # NOT-visible frames must NOT: the v3 policy is trained to point the
        # camera and keeps the target inside the 55 deg cone almost always once
        # settled, so the only reliable supply of visible=False frames is the
        # handful of steps right after a reset or a command resample, before the
        # camera has slewed. Skipping those is what left the earlier 200-step
        # run with 1 hidden frame instead of 2.
        for e in range(unwrapped.num_envs):
            want_vis = bool(vis[e]) and saved_vis < 6 and step >= 20
            want_hid = (not bool(vis[e])) and saved_hid < 2
            if not (want_vis or want_hid):
                continue
            tag = "visible" if want_vis else "hidden"
            idx = saved_vis if want_vis else saved_hid
            ang = math.degrees(math.acos(float(np.clip(cos_angle[e].item(), -1, 1))))
            base = f"{tag}{idx}_step{step:03d}_env{e:02d}_ang{ang:04.1f}deg"
            rp = os.path.join(out_dir, base + "_rgb.png")
            dp_ = os.path.join(out_dir, base + "_depth.png")
            save_rgb(rp, rgb[e].cpu().numpy())
            save_depth(dp_, depth[e, ..., 0].cpu().numpy())
            paths += [rp, dp_]
            if want_vis:
                saved_vis += 1
            else:
                saved_hid += 1
            break  # one frame per step keeps the samples decorrelated
        if saved_vis >= 6 and saved_hid >= 2:
            break

    report("captured 6 frames with visible=True", saved_vis == 6, f"got {saved_vis}")
    report("captured 2 frames with visible=False", saved_hid == 2, f"got {saved_hid}")
    print("  saved:")
    for p in paths:
        print(f"    {p}")

    # ---- label honesty: does visible=True mean the sphere is actually in the image? ----
    print("\n  --- geometric label vs what the image actually shows ---")
    print(f"  frames rendered (steps x envs)            : {n_frames}")
    print(f"  mean image fraction closer than 5 cm      : {occl_frac_sum / max(n_frames, 1):6.1%}"
          "   <- the arm's own geometry in front of the lens")
    print(f"  frames with geometric visible=True        : {n_vis}")
    print(f"    of those, sphere projects inside the image: {n_vis_inframe}"
          f"  ({n_vis_inframe / max(n_vis, 1):.1%})")
    print(f"    of those, sphere is the nearest surface   : {n_vis_hit}"
          f"  ({n_vis_hit / max(n_vis, 1):.1%})  <- genuinely seen")
    print(f"    of those, occluded by nearer geometry     : {n_vis_occluded}"
          f"  ({n_vis_occluded / max(n_vis, 1):.1%})")
    report(
        "visible=True frames mostly show the sphere (>80%)",
        n_vis > 0 and n_vis_hit / n_vis > 0.80,
        f"only {n_vis_hit / max(n_vis, 1):.1%} genuinely show it — the geometric label "
        "does not describe these images",
    )

    # ---------------- 7. depth sanity ----------------
    banner(7, "Depth at the projected target pixel vs true camera-frame Z")
    print("  (frame chosen among the most on-axis frames where the sphere is the NEAREST\n"
          "   surface at its own pixel — an occluded pixel measures the occluder, not the\n"
          "   sphere, and would test nothing about depth fidelity)")
    cos_a, b = best_centre
    if b is None:
        report("captured an on-axis frame with the sphere unoccluded", False,
               "no frame in 200 steps showed the sphere at its projected pixel")
    else:
        pr = os.path.join(out_dir, f"check7_step{b['step']:03d}_env{b['env']:02d}_rgb.png")
        pd = os.path.join(out_dir, f"check7_step{b['step']:03d}_env{b['env']:02d}_depth.png")
        save_rgb(pr, b["rgb"].cpu().numpy())
        save_depth(pd, b["depth"].cpu().numpy())
        print(f"  analysed frame saved: {pr}")
        print(f"                        {pd}")
        # world -> optical frame
        R = math_utils.matrix_from_quat(b["opt_quat"].unsqueeze(0))[0]
        p_opt = R.T @ (b["target_w"] - b["opt_pos"])
        x, y, z = (float(v) for v in p_opt)
        u = K[0, 0] * x / z + K[0, 2]
        v = K[1, 1] * y / z + K[1, 2]
        ui, vi = int(round(u)), int(round(v))
        d = b["depth"].cpu().numpy()
        in_frame = 0 <= ui < d.shape[1] and 0 <= vi < d.shape[0]
        print(f"  frame: step {b['step']}, env {b['env']}, "
              f"off-axis angle {math.degrees(math.acos(min(cos_a, 1.0))):.2f} deg")
        print(f"  target in optical frame: x={x:+.5f} y={y:+.5f} z={z:+.5f} m")
        print(f"  projected pixel (u, v) = ({u:.2f}, {v:.2f}) -> ({ui}, {vi}), in frame: {in_frame}")
        if in_frame:
            meas = float(d[vi, ui])
            print(f"  measured distance_to_image_plane at that pixel = {meas:.5f} m")
            print(f"  true camera-frame Z of the target CENTRE        = {z:.5f} m")
            print(f"  raw error (measured - true)                     = {meas - z:+.5f} m")
            corr = meas + vis_cfg_mod.TARGET_MARKER_RADIUS - z
            print(f"  sphere radius                                   = {vis_cfg_mod.TARGET_MARKER_RADIUS:.5f} m")
            print(f"  radius-corrected error                          = {corr:+.5f} m")
            print("  (the ray hits the sphere SURFACE, ~one radius nearer than the centre)")
            report("radius-corrected depth error < 5 mm", abs(corr) < 5e-3, f"{abs(corr) * 1000:.2f} mm")
        else:
            report("projected target pixel lies inside the image", False)

    # ---------------- 8. VRAM ----------------
    banner(8, f"Peak GPU memory at {unwrapped.num_envs} envs")
    if torch.cuda.is_available():
        free_after, _ = torch.cuda.mem_get_info()
        print(f"  device                       : {torch.cuda.get_device_name(0)}")
        print(f"  total VRAM                   : {total_vram / 2**20:8.1f} MiB")
        print(f"  torch peak allocated         : {torch.cuda.max_memory_allocated() / 2**20:8.1f} MiB")
        print(f"  torch peak reserved          : {torch.cuda.max_memory_reserved() / 2**20:8.1f} MiB")
        print(f"  process+driver delta (free before - free after)"
              f": {(free_before - free_after) / 2**20:8.1f} MiB")
        print(f"  device-wide in use now       : {(total_vram - free_after) / 2**20:8.1f} MiB")
    else:
        print("  CUDA not available")

    env.close()


if __name__ == "__main__":
    try:
        if args_cli.mode == "v3":
            run_v3_regression()
        else:
            run_vision_checks()
    finally:
        print(f"\n{'=' * 72}")
        if FAILURES:
            print(f"RESULT: {len(FAILURES)} FAILED — {FAILURES}")
        else:
            print("RESULT: all checks passed")
        print("=" * 72, flush=True)
    simulation_app.close()
    sys.exit(1 if FAILURES else 0)
