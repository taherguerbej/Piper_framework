"""STEP36 / B -- COST PROBE of the render-in-the-loop harness (V3.1 (d)), plus the two cross-checks.
READ-ONLY on the policy; the student's output is COMPUTED every step but NOT fed to the policy
(that wiring is Phase 1a itself). The cost is the same either way.

The harness = the v5-S eval env at the frozen pair (regime R-deploy, HOME start, REST anchor)
+ a `TiledCamera` on `left_link6` at the ZED optical offset (224x126, focal solved from the
52.640 deg half-field, AA Off -- the P3 generator's settings) + the P3 target sphere synced to
the command (the vision env's double sync) + the ZED housing hidden (P3's `--housing hidden`)
+ the Phase C student (`p4_phase_c.make_net_c`, val-selected checkpoint) on every frame.

  (a) K: the live `intrinsic_matrices` of every env vs `labels.default_intrinsics(224,126)`.
  (b) 50 pilot frames replayed in the loop (left q, right default, sphere at the pilot's
      target_w): in-loop render + student vs the pilot's stored render + the same student.

    .venv/bin/python -u scripts/rsl_rl/v5s_render_probe.py --num-envs 64 --steps 200 --outdir ...
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", default="logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt")
parser.add_argument("--student-ckpt", default="p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt")
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--outdir", required=True)
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S")
parser.add_argument("--env-spacing", type=float, default=None, help="default: the task cfg's")
parser.add_argument("--antialiasing", default="Off")
parser.add_argument("--right-anchor-q", type=float, nargs=6,
                    default=[-0.7249, 2.4940, -2.3962, 1.0888, 0.7642, -0.2077])   # REST, V3.1 (g)
parser.add_argument("--xcheck-pilot", type=int, default=0, help="replay this many CLEAR pilot frames")
parser.add_argument("--pilot", default="/mnt/data/datasets/p4/pilot_5k_ld1/isaac_smoke.npz")
parser.add_argument("--pilot-manifest", default="/mnt/data/datasets/p4/pilot_5k_ld1/manifest.csv")
parser.add_argument("--settle-renders", type=int, default=3)
parser.add_argument("--skip-rollout", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "vision"))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.mdp as mdp  # noqa: E402
import v5s_regime  # noqa: E402
from isaac_so_arm101.perception import labels  # noqa: E402
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import DualPiperV5SPPORunnerCfg  # noqa: E402
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (  # noqa: E402
    ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT)
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_CLIPPING_RANGE, CAMERA_HALF_FOV_DEG, CAMERA_HEIGHT, CAMERA_HORIZONTAL_APERTURE,
    CAMERA_WIDTH, TARGET_MARKER_CFG, URDF_OPTICAL_OFFSET_POS, URDF_OPTICAL_OFFSET_QUAT,
    _focal_length_for_half_fov)
from isaac_so_arm101.training.mdp.dual_piper_teacher_obs import _optical_frame_world_pose  # noqa: E402
import p4_phase_c as pc  # noqa: E402  (loads p4_smoke_p2 as `pc.p4`; no argv side effects)

CAM = dict(body_name="left_link6", offset_pos=ZED_OPTICAL_OFFSET_POS, offset_quat=ZED_OPTICAL_OFFSET_QUAT,
           command_name="right_ee_pose")
AA_SETTING = "/rtx/post/aa/op"
AA_MAP = {"off": 0, "taa": 1, "fxaa": 2, "dlss": 3, "dlaa": 4}
T0 = time.time()


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024.0
    return float("nan")


def hwm_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024.0
    return float("nan")


def gpu_used_mb():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        return float(out.decode().strip().split("\n")[0])
    except Exception:
        return float("nan")


class ProbeEnv(ManagerBasedRLEnv):
    """v5-S env + the vision env's marker sync (both ends of step, and on reset) + housing hide."""

    command_name = "right_ee_pose"
    marker_name = "target_marker"

    def __init__(self, cfg, **kw):
        super().__init__(cfg, **kw)
        # P3's `--housing hidden`: `left_zed_camera_center/visuals` made invisible, every env.
        from pxr import UsdGeom
        n = 0
        for prim in self.sim.stage.Traverse():
            p = str(prim.GetPath())
            if "/Robot/left_zed_camera_center/visuals" in p and p.endswith("visuals"):
                UsdGeom.Imageable(prim).MakeInvisible(); n += 1
        self.n_housing_hidden = n
        self._sync_target_marker()

    def _sync_target_marker(self):
        marker: RigidObject = self.scene[self.marker_name]
        robot = self.scene["robot"]
        command = self.command_manager.get_command(self.command_name)
        pos_w, quat_w = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w,
                                                 command[:, :3], command[:, 3:7])
        pose_w = torch.cat([pos_w, quat_w], dim=-1)
        marker.write_root_pose_to_sim(pose_w)
        self.target_marker_pose_w = pose_w.clone()

    def step(self, action):
        self._sync_target_marker()
        out = super().step(action)
        self._sync_target_marker()
        return out

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._sync_target_marker()


def build_cfg():
    spec = gym.spec(args_cli.task)
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.env_spacing is not None:
        cfg.scene.env_spacing = args_cli.env_spacing
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.actions.right_arm_action.seed = args_cli.seed
    regime = v5s_regime.install(cfg, regime="R-deploy", start_pose="home", right_anchor_q=args_cli.right_anchor_q)
    # --- the harness additions, from the vision env cfg, VERBATIM values ------------------
    cfg.commands.right_ee_pose.debug_vis = False        # the orange 0.03 debug sphere would occlude
    cfg.scene.target_marker = TARGET_MARKER_CFG
    focal = _focal_length_for_half_fov(CAMERA_HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
    cfg.scene.wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam", update_period=0.0,
        width=CAMERA_WIDTH, height=CAMERA_HEIGHT, data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
                                         clipping_range=CAMERA_CLIPPING_RANGE),
        offset=TiledCameraCfg.OffsetCfg(pos=URDF_OPTICAL_OFFSET_POS, rot=URDF_OPTICAL_OFFSET_QUAT, convention="ros"))
    cfg.sim.render.antialiasing_mode = args_cli.antialiasing
    return cfg, regime, focal


def load_student():
    net = pc.make_net_c(offset="ray").to(pc.DEV)
    net.load_state_dict(torch.load(args_cli.student_ckpt, map_location=pc.DEV))
    net.eval()
    return net


@torch.no_grad()
def student_predict(net, rgb_u8, depth, K):
    """EXACTLY `p4_smoke_p2.Data.batch` + `Net.forward` + `backproject_t`, on live tensors.
    rgb_u8 (B,H,W,3) uint8, depth (B,H,W) float32 (metres), K (3,3)."""
    rgb = rgb_u8.float() / 255.0
    d = depth.float()
    valid = torch.isfinite(d) & (d > 0.01) & (d < 20.0)
    d = torch.where(valid, d, torch.zeros_like(d))
    dn = ((d.clamp(0.10, 2.00) - 0.10) / 1.90) * valid
    x = torch.cat([rgb.permute(0, 3, 1, 2), dn[:, None], valid.float()[:, None]], 1)
    o = net(x, d, K)
    p = pc.p4.backproject_t(o["u"], o["v"], o["z"], K)
    return {"u": o["u"], "v": o["v"], "z": o["z"], "c_hat": torch.sigmoid(o["conf_logit"]).flatten(),
            "point_cam": p, "route_depth": o["route_depth"]}


def main():
    out = Path(args_cli.outdir); out.mkdir(parents=True, exist_ok=True)
    R = {"args": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args_cli).items()
                  if k not in ("device",)}, "device": args_cli.device}
    cfg, regime, focal = build_cfg()
    R["regime"] = regime
    t_build0 = time.time()
    env = ProbeEnv(cfg=cfg)
    R["t_env_build_s"] = time.time() - t_build0
    # AA verified the way P3 does it
    import carb
    aa = carb.settings.get_settings().get(AA_SETTING)
    R["antialiasing_op"] = aa
    if aa != AA_MAP[args_cli.antialiasing.lower()]:
        raise SystemExit(f"ABORT: antialiasing did not take ({AA_SETTING}={aa!r})")
    agent_cfg = DualPiperV5SPPORunnerCfg()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)
    net = load_student()
    cam = env.scene["wrist_cam"]
    robot = env.scene["robot"]
    right = env.action_manager.get_term("right_arm_action")
    print(f"[probe] N={env.num_envs} spacing={cfg.scene.env_spacing} focal={focal:.6f} AA op={aa} "
          f"housing hidden in {env.n_housing_hidden} envs  build {R['t_env_build_s']:.1f}s  rss {rss_mb():.0f} MB gpu {gpu_used_mb():.0f} MB")
    assert env.n_housing_hidden == env.num_envs, env.n_housing_hidden

    with torch.inference_mode():
        right.set_motion(False)
        right.reseed(args_cli.seed)
        torch.manual_seed(args_cli.seed)
        obs, _ = env.reset()
        # ---------------- (a) K ------------------------------------------------------------
        K_sim = cam.data.intrinsic_matrices.double().cpu().numpy()
        K_exp = labels.default_intrinsics(CAMERA_WIDTH, CAMERA_HEIGHT)
        dK = np.abs(K_sim - K_exp[None]).max()
        R["xcheck_K"] = {"K_sim_env0": K_sim[0].tolist(), "K_expected": K_exp.tolist(),
                         "max_abs_diff_all_envs": float(dK),
                         "max_rel_diff": float((np.abs(K_sim - K_exp[None]) / np.maximum(np.abs(K_exp[None]), 1e-9)).max()),
                         "float32_ulp_at_fx": float(np.spacing(np.float32(K_exp[0, 0]))),
                         "pass_1e-6_abs": bool(dK <= 1e-6), "identical_across_envs": bool(np.abs(K_sim - K_sim[0:1]).max() == 0.0)}
        print(f"[K] sim fx={K_sim[0,0,0]:.7f} cx={K_sim[0,0,2]:.4f} cy={K_sim[0,1,2]:.4f} vs expected fx={K_exp[0,0]:.7f}: "
              f"max|dK| {dK:.3e} (float32 ulp at fx {R['xcheck_K']['float32_ulp_at_fx']:.1e}), rel {R['xcheck_K']['max_rel_diff']:.2e}, identical across envs {R['xcheck_K']['identical_across_envs']}")
        Kt = torch.tensor(K_sim[0], dtype=torch.float32, device=pc.DEV)

        # ---------------- rollout cost + live-student diagnostic -------------------------
        if not args_cli.skip_rollout:
            t_env, t_stu, t_read = [], [], []
            berr, rerr, chat, claimed, in_fr = [], [], [], [], []
            torch.cuda.reset_peak_memory_stats()
            for t in range(args_cli.warmup + args_cli.steps):
                a = policy(obs)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                obs, _, _, _, _ = env.step(a.clamp(-1.0, 1.0))
                torch.cuda.synchronize(); t1 = time.perf_counter()
                rgb = cam.data.output["rgb"]                          # (N,H,W,3) uint8, on device
                dep = cam.data.output["distance_to_image_plane"].squeeze(-1)
                torch.cuda.synchronize(); t2 = time.perf_counter()
                pr = student_predict(net, rgb, dep, Kt)
                torch.cuda.synchronize(); t3 = time.perf_counter()
                if t >= args_cli.warmup:
                    t_env.append(t1 - t0); t_read.append(t2 - t1); t_stu.append(t3 - t2)
                    p_cam, cos_a, theta = mdp.camera_target_geometry(env, **CAM)
                    b_true = p_cam / p_cam.norm(dim=-1, keepdim=True)
                    b_hat = pr["point_cam"] / pr["point_cam"].norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    berr.append(torch.rad2deg(torch.acos((b_true * b_hat).sum(-1).clamp(-1, 1))))
                    rerr.append((pr["point_cam"].norm(dim=-1) - p_cam.norm(dim=-1)).abs())
                    chat.append(pr["c_hat"]); claimed.append(pr["c_hat"] >= pc.T_RANGE)
                    in_fr.append(theta <= np.radians(52.640))
            te, tr, ts = np.array(t_env), np.array(t_read), np.array(t_stu)
            B = torch.stack(berr).cpu(); Rr = torch.stack(rerr).cpu(); C = torch.stack(chat).cpu()
            CL = torch.stack(claimed).cpu(); IF = torch.stack(in_fr).cpu()
            R["cost"] = {
                "num_envs": env.num_envs, "steps_timed": args_cli.steps,
                "env_step_ms_median": float(np.median(te) * 1e3), "env_step_ms_p90": float(np.percentile(te, 90) * 1e3),
                "env_step_ms_mean": float(te.mean() * 1e3),
                "student_ms_median": float(np.median(ts) * 1e3), "read_ms_median": float(np.median(tr) * 1e3),
                "total_ms_per_step_mean": float((te + tr + ts).mean() * 1e3),
                "env_steps_per_s": float(env.num_envs / (te + tr + ts).mean()),
                "eval_2x1050_steps_min": float(2100 * (te + tr + ts).mean() / 60.0),
                "torch_peak_alloc_mb": float(torch.cuda.max_memory_allocated() / 2**20),
                "torch_peak_reserved_mb": float(torch.cuda.max_memory_reserved() / 2**20),
                "gpu_used_mb_end": gpu_used_mb(), "rss_mb_end": rss_mb(), "rss_hwm_mb": hwm_mb(),
            }
            R["live_student"] = {
                "note": "DIAGNOSTIC ONLY: the real Phase C student on live frames, privileged policy; not a Phase 1a result",
                "in_frustum_frac": float(IF.float().mean()),
                "bearing_err_deg_in_frustum_q50_95": [float(x) for x in torch.quantile(B[IF].double(), torch.tensor([0.5, 0.95]).double())],
                "range_err_m_claimed_q50_95": ([float(x) for x in torch.quantile(Rr[CL & IF].double(), torch.tensor([0.5, 0.95]).double())] if (CL & IF).any() else None),
                "claimed_frac_in_frustum": float(CL[IF].float().mean()), "claimed_frac_out_of_frustum": (float(CL[~IF].float().mean()) if (~IF).any() else None),
                "c_hat_mean_in_frustum": float(C[IF].mean()), "c_hat_mean_out": (float(C[~IF].mean()) if (~IF).any() else None),
            }
            c = R["cost"]
            print(f"[cost] N={env.num_envs}: env.step {c['env_step_ms_median']:.1f} ms (p90 {c['env_step_ms_p90']:.1f}), read {c['read_ms_median']:.2f}, "
                  f"student {c['student_ms_median']:.1f} ms; total {c['total_ms_per_step_mean']:.1f} ms/step = {c['env_steps_per_s']:.0f} env-steps/s; "
                  f"a 2x1050-step eval = {c['eval_2x1050_steps_min']:.1f} min; torch peak {c['torch_peak_reserved_mb']:.0f} MB, gpu used {c['gpu_used_mb_end']:.0f} MB, rss {c['rss_mb_end']:.0f} MB")
            L = R["live_student"]
            print(f"[live student] in-frustum {L['in_frustum_frac']:.3f}; bearing err q50/q95 {L['bearing_err_deg_in_frustum_q50_95'][0]:.2f}/{L['bearing_err_deg_in_frustum_q50_95'][1]:.2f} deg; "
                  f"claimed in/out {L['claimed_frac_in_frustum']:.3f}/{L['claimed_frac_out_of_frustum']}; range err claimed q50/q95 {L['range_err_m_claimed_q50_95']}")

        # ---------------- (b) pilot replay ----------------------------------------------
        if args_cli.xcheck_pilot > 0:
            import csv
            n = args_cli.xcheck_pilot
            assert env.num_envs >= n, "need num_envs >= xcheck frames"
            z = np.load(args_cli.pilot)
            man = list(csv.DictReader(open(args_cli.pilot_manifest)))
            ok = [i for i, r in enumerate(man) if r["regime_name"] == "CLEAR" and r["has_occluder"] in ("False", "0")]
            rng = np.random.default_rng(args_cli.seed)
            sel = np.sort(rng.choice(ok, size=n, replace=False))
            left_ids = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
            right_ids = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
            q = robot.data.default_joint_pos.clone()
            q[:n, left_ids] = torch.tensor(z["left_q"][sel], device=env.device)
            q[:n, right_ids] = robot.data.default_joint_pos[:n, right_ids]     # P3: right arm at the cfg default
            tgt_w = torch.tensor(np.stack([[float(man[i][f"target_{ax}_w"]) for ax in "xyz"] for i in sel]),
                                 device=env.device, dtype=torch.float32)
            origins = env.scene.env_origins[:n]
            marker: RigidObject = env.scene["target_marker"]
            pose = torch.cat([origins + tgt_w, torch.tensor([[1.0, 0, 0, 0]], device=env.device).expand(n, 4)], -1)
            right._q_cmd[:n] = q[:n, right_ids]; right._q_target[:n] = q[:n, right_ids]
            dt = env.physics_dt
            # P3's `_grab` wrote the SETTLED q with the PD target still at the COMMANDED
            # (un-sagged) q, so the one physics step moved nothing. The pilot stores only the
            # settled q, so the holding target is recovered by iteration: target += (q_des -
            # q_realised) after each single-step probe from the written state. Converges in a
            # few rounds; the residual is reported as `left_q_replay`.
            marker.write_root_pose_to_sim(pose, env_ids=torch.arange(n, device=env.device))
            q_tgt = q.clone()
            for _round in range(4):                 # settle to equilibrium, correct by the FULL sag
                robot.write_joint_state_to_sim(q, torch.zeros_like(q))
                for _ in range(90):
                    robot.set_joint_position_target(q_tgt)
                    robot.write_data_to_sim(); env.scene.write_data_to_sim()
                    env.sim.step(render=False); env.scene.update(dt)
                q_tgt = q_tgt + (q - robot.data.joint_pos)
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            robot.set_joint_position_target(q_tgt)
            robot.write_data_to_sim(); env.scene.write_data_to_sim()
            env.sim.step(render=False); env.scene.update(dt)
            for _ in range(args_cli.settle_renders + 1):
                env.sim.render(); cam.update(dt, force_recompute=True)
            rgb_in = cam.data.output["rgb"][:n].clone()
            dep_in = cam.data.output["distance_to_image_plane"][:n].squeeze(-1).clone()
            # realised pose vs the pilot's
            op, oq = _optical_frame_world_pose(env, body_name=CAM["body_name"], offset_pos=CAM["offset_pos"], offset_quat=CAM["offset_quat"])
            op = (op[:n] - origins).double().cpu().numpy()
            T = z["T_world_optical"][sel].astype(np.float64)
            d_pose = np.linalg.norm(op - T[:, :3, 3], axis=1) * 1000.0
            q_real = robot.data.joint_pos[:n][:, left_ids].cpu().numpy()
            dq = np.abs(q_real - z["left_q"][sel]).max(1)
            # student: in-loop vs offline (the pilot's stored frames), same net, same K
            rgb_off = torch.tensor(z["rgb"][sel], device=env.device)
            dep_off = torch.tensor(z["depth"][sel].astype(np.float32), device=env.device)
            K_pilot = torch.tensor(z["K"], dtype=torch.float32, device=pc.DEV)
            p_in = student_predict(net, rgb_in, dep_in, Kt)
            p_off = student_predict(net, rgb_off, dep_off, K_pilot)
            gt = torch.tensor(z["point_cam_star"][sel], device=env.device)
            e_in = (p_in["point_cam"] - gt).norm(dim=-1).cpu().numpy() * 1000
            e_off = (p_off["point_cam"] - gt).norm(dim=-1).cpu().numpy() * 1000
            d_pred = (p_in["point_cam"] - p_off["point_cam"]).norm(dim=-1).cpu().numpy() * 1000
            d_c = (p_in["c_hat"] - p_off["c_hat"]).abs().cpu().numpy()
            # images
            a8 = rgb_in.cpu().numpy().astype(np.int16); b8 = rgb_off.cpu().numpy().astype(np.int16)
            dpx = np.abs(a8 - b8).max(-1)
            di = dep_in.cpu().numpy(); do = dep_off.cpu().numpy()
            vi = np.isfinite(di) & (di > 0.01) & (di < 20.0); vo = np.isfinite(do) & (do > 0.01) & (do < 20.0)
            both = vi & vo
            ddep = np.abs(di[both] - do[both])
            R["xcheck_pilot"] = {
                "n": int(n), "frames": sel.tolist(), "env_spacing": float(cfg.scene.env_spacing),
                "pose_replay_mm_median_max": [float(np.median(d_pose)), float(d_pose.max())],
                "left_q_replay_rad_maxabs_median_max": [float(np.median(dq)), float(dq.max())],
                "rgb_frac_pixels_differ": float((dpx > 0).mean()), "rgb_frac_pixels_differ_gt8": float((dpx > 8).mean()),
                "rgb_mean_abs_diff": float(dpx.mean()), "rgb_p99_abs_diff": float(np.percentile(dpx, 99)),
                "rgb_frac_frames_with_gt1pct_pixels_gt8": float(((dpx > 8).mean((1, 2)) > 0.01).mean()),
                "depth_valid_mask_agreement": float((vi == vo).mean()), "depth_abs_diff_median_m": float(np.median(ddep)),
                "depth_abs_diff_p99_m": float(np.percentile(ddep, 99)),
                "pred_inloop_vs_offline_mm_median_p95_max": [float(np.median(d_pred)), float(np.percentile(d_pred, 95)), float(d_pred.max())],
                "c_hat_inloop_vs_offline_median_max": [float(np.median(d_c)), float(d_c.max())],
                "claims_agree_frac": float(((p_in["c_hat"] >= pc.T_RANGE) == (p_off["c_hat"] >= pc.T_RANGE)).float().mean()),
                "err_vs_gt_mm_inloop_median_p95": [float(np.median(e_in)), float(np.percentile(e_in, 95))],
                "err_vs_gt_mm_offline_median_p95": [float(np.median(e_off)), float(np.percentile(e_off, 95))],
                "c_hat_inloop_mean": float(p_in["c_hat"].mean()), "c_hat_offline_mean": float(p_off["c_hat"].mean()),
                "K_inloop_minus_pilot_max": float((Kt - K_pilot).abs().max()),
            }
            X = R["xcheck_pilot"]
            print(f"[pilot replay n={n}, spacing {X['env_spacing']}] pose replay {X['pose_replay_mm_median_max'][0]:.2f}/{X['pose_replay_mm_median_max'][1]:.2f} mm (med/max); "
                  f"rgb pixels differ {100*X['rgb_frac_pixels_differ']:.1f}% (>8: {100*X['rgb_frac_pixels_differ_gt8']:.2f}%), mean|d| {X['rgb_mean_abs_diff']:.2f}, p99 {X['rgb_p99_abs_diff']:.0f}; "
                  f"depth mask agree {100*X['depth_valid_mask_agreement']:.3f}%, |dd| med {1000*X['depth_abs_diff_median_m']:.2f} mm")
            print(f"    student in-loop vs offline: |dpoint| med/p95/max {X['pred_inloop_vs_offline_mm_median_p95_max'][0]:.1f}/{X['pred_inloop_vs_offline_mm_median_p95_max'][1]:.1f}/{X['pred_inloop_vs_offline_mm_median_p95_max'][2]:.1f} mm, "
                  f"|dc_hat| med/max {X['c_hat_inloop_vs_offline_median_max'][0]:.4f}/{X['c_hat_inloop_vs_offline_median_max'][1]:.4f}, claims agree {100*X['claims_agree_frac']:.0f}%; "
                  f"err vs GT med/p95: in-loop {X['err_vs_gt_mm_inloop_median_p95'][0]:.1f}/{X['err_vs_gt_mm_inloop_median_p95'][1]:.1f} mm, offline {X['err_vs_gt_mm_offline_median_p95'][0]:.1f}/{X['err_vs_gt_mm_offline_median_p95'][1]:.1f} mm")
            np.savez_compressed(out / "xcheck_pilot.npz", rgb_in=rgb_in.cpu().numpy(), rgb_off=z["rgb"][sel],
                                dep_in=di, dep_off=do, sel=sel, p_in=p_in["point_cam"].cpu().numpy(), p_off=p_off["point_cam"].cpu().numpy(),
                                c_in=p_in["c_hat"].cpu().numpy(), c_off=p_off["c_hat"].cpu().numpy(), gt=z["point_cam_star"][sel])

    R["wall_s"] = time.time() - T0
    (out / "probe.json").write_text(json.dumps(R, indent=2, default=float))
    print(f"[probe] wrote {out}/probe.json  wall {R['wall_s']:.0f}s")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:                      # a crash must not hang in Isaac's shutdown
        import traceback
        traceback.print_exc()
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(1)
