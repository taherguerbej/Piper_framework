"""PHASE 1b (STEP40) -- the reacher behind the latched gate. BOTH policies live in ONE env, frozen.

  left  arm: v5-S (model_399) on the student adapter, claim = c_hat >= 0.90 AND border 20 px AND FK
             mask (V3.1 (j')), latch at N = 10 consecutive claims with |dR| < 10 mm (window mean).
  right arm: v5-R (the Stage 1e j5-clip standard) on ITS trained observation (26-D,
             dual_piper_v5r_env_cfg.py:159-185) whose estimator is REPLACED by `LatchedEstimator`:
             before the latch "unavailable" (never acquired -> box centre, staleness at the cap 30,
             confidence 0 -- the trained cold-start regime); after the latch the latched point in
             base frame every step (fresh, staleness 0, confidence 1), with the trained 1-step delay.
  post-latch ABORT OFF. The (j') perception-abort is computed and LOGGED, not applied.
  episode: operator home -> transition (V3.1 (i)) -> v5-S tracks -> latch -> v5-R reaches.
  success = right link6 ORIGIN within 3 cm of the TRUE target, held 30 consecutive steps
            (v5-R's documented `success_at_3cm` criterion on the link6 origin).
  cross-check (B2): on 50 rollout states the TRUE camera-frame target lifted through the FK camera pose,
            expressed in `right_base_link` through v5-R's own adapter, == the privileged
            `true_target_pos_rightbase` to the STEP33 floor.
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
parser.add_argument("--v5s-ckpt", default="logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt")
parser.add_argument("--v5r-ckpt", required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=1050)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--outdir", required=True)
parser.add_argument("--env-spacing", type=float, default=12.0)
parser.add_argument("--right-anchor-q", type=float, nargs=6, default=[-0.7249, 2.4940, -2.3962, 1.0888, 0.7642, -0.2077])
parser.add_argument("--start", default="operator-home", choices=["operator-home", "pair"])
parser.add_argument("--n-xcheck", type=int, default=50)
parser.add_argument("--success-m", type=float, default=0.03)
parser.add_argument("--hold-steps", type=int, default=30)
parser.add_argument("--latch-mode", default="range", choices=["range", "base"], help="V3.1 (l): stability on the base-frame lifted point")
parser.add_argument("--post-success-hold", action="store_true",
                    help="V3.1 (l'): freeze the reacher when it has FINISHED -- within 3 cm AND settled (EE displacement "
                         "< --settle-mm over --settle-steps), or --freeze-timeout steps after the 3 cm crossing (flagged)")
parser.add_argument("--settle-mm", type=float, default=1.0)
parser.add_argument("--settle-steps", type=int, default=10)
parser.add_argument("--freeze-timeout", type=int, default=150)
parser.add_argument("--freeze-dwell", type=int, default=0,
                    help="if > 0: freeze at exactly this many steps after the 3 cm crossing (the data-derived rule, STEP43 dwell curve); the settle test is then ignored")
parser.add_argument("--live", action="store_true", help="ONE env, Isaac viewer, real-time, wrist window with the gate overlays, episodes loop; ESC in the wrist window stops. Nothing recorded.")
parser.add_argument("--live-episode-steps", type=int, default=900)
parser.add_argument("--live-episodes", type=int, default=0, help="stop after this many live episodes (0 = loop until ESC)")
parser.add_argument("--target-x", type=float, nargs=2, default=None, metavar=("X0", "X1"), help="override the target command box x-range (root frame, m). Default = v5-R's trained box (0.25, 0.40); larger x = farther from both arms and the camera")
parser.add_argument("--target-y", type=float, nargs=2, default=None, metavar=("Y0", "Y1"), help="override the target box y-range (trained: -0.30, -0.05)")
parser.add_argument("--target-z", type=float, nargs=2, default=None, metavar=("Z0", "Z1"), help="override the target box z-range (trained: 0.25, 0.45)")
parser.add_argument("--occluder", choices=["none", "leaf", "sphere"], default="none",
                    help="AP-0 (dev/hw-mainset, 2026-09-05): occluders placed at every reset around the episode's target, fixed in the world -- "
                         "leaf = K thin green discs (occluders.sample_leaf_discs), sphere = the pilot's sphere on the reset camera's ray. none = the frozen sim-v1 scene")
parser.add_argument("--leaf-k", type=int, default=6, help="leaves per target for --occluder leaf (3 / 6 / 10)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.live:
    args_cli.num_envs = 1; args_cli.latch_mode = "base"; args_cli.post_success_hold = True
args_cli.headless = not args_cli.live; args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli); simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import ManagerTermBase, ObservationGroupCfg as ObsGroup, ObservationTermCfg as ObsTerm, SceneEntityCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms  # noqa: E402
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise  # noqa: E402

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in (ROOT / "src", HERE, ROOT / "scripts" / "vision", ROOT / "scripts" / "analysis"):
    sys.path.insert(0, str(p))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.mdp as mdp  # noqa: E402
import isaac_so_arm101.tasks.reach.mdp as reach_mdp  # noqa: E402
import isaac_so_arm101.training.agents.rsl_rl_ppo_cfg as rc  # noqa: E402
import policy_loader  # noqa: E402
import v5s_regime  # noqa: E402
import v5s_student_adapter as sa  # noqa: E402
import v5s_transition as tr  # noqa: E402
from operator_home_check import read_operator_homes  # noqa: E402
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_j5_clipped_action import J5ClippedNormalisedJointPositionActionCfg  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_teacher_obs import _optical_frame_world_pose  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_v5r_obs import adapter_estimate_to_rightbase  # noqa: E402

CAM = dict(body_name="left_link6", offset_pos=ZED_OPTICAL_OFFSET_POS, offset_quat=ZED_OPTICAL_OFFSET_QUAT, command_name="right_ee_pose")
T0 = time.time()


class LatchedEstimator(ManagerTermBase):
    """v5-R's `estimated_target_position` with the DETECTION replaced by the searcher's latch.
    Same state machine, same 1-step delay, same outputs (`env.dp_target_estimator.output_*`)."""
    STALENESS_CAP = 30.0

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        N, dev = self.num_envs, self.device
        r = env.cfg.commands.right_ee_pose.ranges
        centre_b = torch.tensor([0.5 * (r.pos_x[0] + r.pos_x[1]), 0.5 * (r.pos_y[0] + r.pos_y[1]), 0.5 * (r.pos_z[0] + r.pos_z[1])], device=dev)
        self.box_center_w = env.scene.env_origins + centre_b
        self._acquired = torch.zeros(N, dtype=torch.bool, device=dev)
        self._last_estimate = self.box_center_w.clone()
        self._staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
        self._delayed_estimate = self.box_center_w.clone(); self._delayed_staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
        self.output_estimate = self.box_center_w.clone(); self.output_staleness = torch.full((N,), self.STALENESS_CAP, device=dev)
        env.dp_target_estimator = self

    def reset(self, env_ids=None):
        idx = slice(None) if env_ids is None else env_ids
        self._acquired[idx] = False; self._last_estimate[idx] = self.box_center_w[idx]
        self._staleness[idx] = self.STALENESS_CAP; self._delayed_estimate[idx] = self.box_center_w[idx]; self._delayed_staleness[idx] = self.STALENESS_CAP
        return {}

    def __call__(self, env):
        ad = env.v5s_student_adapter
        visible = ad.latched.clone()
        latched_w = ad.latched_point_root + env.scene.env_origins
        out = self._delayed_estimate.clone(); out_s = self._delayed_staleness.clone()
        self._acquired = self._acquired | visible
        estimate = torch.where(visible[:, None], latched_w, torch.where(self._acquired[:, None], self._last_estimate, self.box_center_w))
        self._staleness = torch.where(visible, torch.zeros_like(self._staleness),
                                      torch.where(self._acquired, self._staleness + 1.0, torch.full_like(self._staleness, self.STALENESS_CAP)))
        self._last_estimate = estimate; self._delayed_estimate = estimate; self._delayed_staleness = self._staleness.clone()
        self.output_estimate = out; self.output_staleness = out_s
        return out


def build_cfg():
    spec = gym.spec("Isaac-Dual-Piper-Search-v5S")
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    # optional target-box override (demo: 'a bit farther'). v5-R was trained on the cfg's box; anything outside it is
    # OOD for the reacher. Applied BEFORE v5s_regime.install (it reads pos_y[1] for the anchor filter) and before the
    # adapter / LatchedEstimator, which take the box centre from these ranges at run time -- so PRIOR, the estimator's
    # cold-start centre and the rendered target sphere all follow the override consistently.
    r = cfg.commands.right_ee_pose.ranges; TRAINED_BOX = dict(x=tuple(r.pos_x), y=tuple(r.pos_y), z=tuple(r.pos_z))
    for ax, val in (('x', args_cli.target_x), ('y', args_cli.target_y), ('z', args_cli.target_z)):
        if val is not None:
            assert val[0] < val[1], f'--target-{ax}: need lo < hi, got {val}'
            setattr(r, f'pos_{ax}', (float(val[0]), float(val[1])))
    cfg.scene.num_envs = args_cli.num_envs; cfg.sim.device = args_cli.device; cfg.seed = args_cli.seed
    cfg.actions.right_arm_action.seed = args_cli.seed
    regime = v5s_regime.install(cfg, regime="R-deploy", start_pose="home", right_anchor_q=args_cli.right_anchor_q)
    # the RIGHT arm is v5-R's, not exogenous: its standard (j5-clipped) D1/D2 term, verbatim
    cfg.actions.right_arm_action = J5ClippedNormalisedJointPositionActionCfg(
        asset_name="robot", joint_names=["right_joint.*"], integrate_from="command", clip_action=1.0,
        clipped_joint_name="right_joint5", clipped_joint_limit=0.7)
    # the searcher's terms 4/5 -> the student adapter with the (j') claim rule
    aspec = sa.SPECS["student-gate-base" if args_cli.latch_mode == "base" else "student-gate"]; sa.install(cfg, aspec, CAM)
    # v5-R's observation, verbatim from dual_piper_v5r_env_cfg.py:118-185, estimator replaced
    @configclass
    class EstimateCfg(ObsGroup):
        estimated_target_position = ObsTerm(func=LatchedEstimator)
        def __post_init__(self): self.enable_corruption = False; self.concatenate_terms = True
    @configclass
    class ReacherCfg(ObsGroup):
        right_q_norm = ObsTerm(func=mdp.right_q_norm, noise=Unoise(n_min=-0.01, n_max=0.01), params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])})
        right_qdot_norm = ObsTerm(func=mdp.right_qdot_norm, noise=Unoise(n_min=-0.01, n_max=0.01), params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])})
        right_last_action = ObsTerm(func=reach_mdp.last_action, params={"action_name": "right_arm_action"})
        target_pos_rightbase = ObsTerm(func=mdp.target_pos_rightbase)
        ee_to_target = ObsTerm(func=mdp.ee_to_target_rightbase)
        staleness = ObsTerm(func=mdp.estimate_staleness)
        confidence = ObsTerm(func=mdp.target_confidence)
        def __post_init__(self): self.enable_corruption = True; self.concatenate_terms = True
    cfg.observations.estimate = EstimateCfg()
    cfg.observations.reacher = ReacherCfg()
    sa.add_render_scene(cfg, env_spacing=args_cli.env_spacing, occluder=None if args_cli.occluder == "none" else args_cli.occluder, leaf_k=args_cli.leaf_k)
    # STEP41 fix: the transition (400 steps) + the rollout must fit in ONE episode. STEP40 ran 400 + 1050
    # inside a 36 s (1080-step) episode and every env RESET at step 680 (new target, latch cleared) --
    # its end-of-rollout numbers are contaminated. 60 s covers 1800 steps; the target stays once/episode.
    cfg.episode_length_s = 60.0
    cfg.commands.right_ee_pose.resampling_time_range = (61.0, 61.0)
    if args_cli.live:
        cfg.viewer.eye = (1.15, -1.0, 0.85); cfg.viewer.lookat = (0.22, -0.18, 0.28)
    return cfg, regime, aspec


# ------------------------------------------------------------------ live mode (STEP42)
def live_loop(env, robot, left, right, ad, v5s, v5r, lids, rids, LEFT, RIGHT, ee_id, inter_arm, true_target_w):
    """One env, viewer, real time, wrist window with the gate overlays; episodes loop until ESC."""
    import matplotlib; matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
    FONT_B = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 17)
    UP, W, H = 2, sa.CAMERA_WIDTH, sa.CAMERA_HEIGHT
    stop = {"esc": False}
    plt.ion(); fig, ax = plt.subplots(figsize=(9.5, 6.2)); ax.axis("off")
    fig.canvas.mpl_connect("key_press_event", lambda e: stop.__setitem__("esc", True) if e.key == "escape" else None)
    fig.canvas.mpl_connect("close_event", lambda e: stop.__setitem__("esc", True))
    try: fig.canvas.manager.set_window_title("Phase 1b live -- wrist camera: white + GT, gold + student   [ESC stops]")
    except Exception: pass
    im = None
    hq = np.array(read_operator_homes()["HOME_POSE_OPEN"]["q"])
    cam = env.scene["wrist_cam"]
    ep = 0
    print(f"[live] ONE env, viewer on {os.environ.get('DISPLAY')}; base-frame latch, post-success hold ON; episodes of {args_cli.live_episode_steps} steps with a new target each; ESC in the wrist window stops. Nothing recorded.", flush=True)
    with torch.inference_mode():
        while simulation_app.is_running() and not stop["esc"] and (args_cli.live_episodes <= 0 or ep < args_cli.live_episodes):
            torch.manual_seed(args_cli.seed + ep)
            obs, _ = env.reset()
            # deployment start: operator home -> transition (V3.1 (i)), real-time paced
            q = robot.data.joint_pos.clone(); q[:, lids] = torch.tensor(hq, dtype=q.dtype, device=q.device); q[:, rids] = torch.tensor(hq, dtype=q.dtype, device=q.device)
            robot.write_joint_state_to_sim(q, torch.zeros_like(q)); left.reset(); right.reset()
            plan = tr.plan(hq, hq, np.array(v5s_regime.HOME_POSE_K1), np.array(args_cli.right_anchor_q))
            t_wall = time.perf_counter()
            for k in range(plan["steps"]):
                qL = torch.tensor(plan["q_left"][k], dtype=torch.float32, device=env.device)[None]; qR = torch.tensor(plan["q_right"][k], dtype=torch.float32, device=env.device)[None]
                if float(inter_arm().min()) < plan["bar_m"]:
                    qL = robot.data.joint_pos[:, lids]; qR = robot.data.joint_pos[:, rids]
                obs, _, _, _, _ = env.step(torch.cat([right.q_norm(qR), left.q_norm(qL)], -1).clamp(-1, 1))
                if k % 3 == 0 and im is not None:
                    fig.canvas.flush_events()
                lag = (t_wall + (k + 1) * env.step_dt) - time.perf_counter()
                if lag > 0: time.sleep(lag)
                if stop["esc"] or not simulation_app.is_running(): break
            if stop["esc"] or not simulation_app.is_running(): break
            ad.reset(None); env.dp_target_estimator.reset(None)
            hold = 0; reached_at = -1; latch_t = -1; latch_err = float("nan"); end_err = float("nan"); dmin_ep = 1e9; wb_run = 0; wb = 0
            crossed = -1; frozen_t = -1; frozen_err = float("nan"); frozen_timeout = False; ee_hist = []; hold_a = None
            t_wall = time.perf_counter()
            for t in range(args_cli.live_episode_steps):
                a_left = policy_loader.act(v5s, obs["policy"]); a_right = policy_loader.act(v5r, obs["reacher"])
                frozen = frozen_t >= 0
                if frozen:
                    a_right = right.q_norm(robot.data.joint_pos[:, rids])   # ratchet hold (see the measured path)
                obs, _, _, _, _ = env.step(torch.cat([a_right, a_left], -1).clamp(-1, 1))
                L = ad.last
                p_cam, cos_a, theta = mdp.camera_target_geometry(env, **CAM)
                tw = true_target_w(); ee = robot.data.body_pos_w[:, ee_id]; err = float((ee - tw).norm()); d = float(inter_arm().min()); dmin_ep = min(dmin_ep, d)
                latched = bool(ad.latched[0])
                if latched and latch_t < 0:
                    latch_t = t; latch_err = float((ad.latched_point_root[0] - (tw[0] - env.scene.env_origins[0])).norm()) * 1000
                if latched and err < args_cli.success_m: hold += 1
                elif not frozen: hold = 0
                if reached_at < 0 and hold >= args_cli.hold_steps: reached_at = t
                # (l') freeze: within 3 cm AND settled (EE diameter over the last settle_steps < settle_mm), or timeout
                within_now = latched and err < args_cli.success_m
                if within_now and crossed < 0: crossed = t
                ee_hist.append(ee[0].clone()); ee_hist = ee_hist[-args_cli.settle_steps:]
                E = torch.stack(ee_hist); diam_mm = float((E[:, None] - E[None, :]).norm(dim=-1).max()) * 1000 if len(ee_hist) >= args_cli.settle_steps else float("inf")
                if frozen_t < 0 and latched and crossed >= 0:
                    if args_cli.freeze_dwell > 0:
                        if t - crossed >= args_cli.freeze_dwell: frozen_t = t; frozen_err = err * 1000; hold_a = a_right.clone()
                    elif within_now and t - crossed >= args_cli.settle_steps - 1 and diam_mm < args_cli.settle_mm:
                        frozen_t = t; frozen_err = err * 1000; hold_a = a_right.clone()
                    elif t - crossed >= args_cli.freeze_timeout:
                        frozen_t = t; frozen_err = err * 1000; frozen_timeout = True; hold_a = a_right.clone()
                # (j') would-be abort, logged
                est_root = ad._win_pts[-1][0]
                dis = float((est_root - ad.latched_point_root[0]).norm()) * 1000 > 20.0
                cc = bool(L["c_hat"][0] >= sa.T_RANGE) and float(sa.border_dist_px(L["u"], L["v"])[0]) >= 20.0 and bool(ad._acc["fk_clear"][-1][0])
                wb_run = wb_run + 1 if (latched and cc and dis) else 0
                if wb_run == 10: wb += 1
                # ---- the wrist window
                if t % 2 == 0:
                    rgb = cam.data.output["rgb"][0].cpu().numpy()
                    K = L["K"]; u, v = float(L["u"][0]), float(L["v"][0]); c = float(L["c_hat"][0])
                    z_ok = float(p_cam[0, 2]) > 0
                    gu = float(K[0, 0] * p_cam[0, 0] / p_cam[0, 2] + K[0, 2]) if z_ok else None; gv = float(K[1, 1] * p_cam[0, 1] / p_cam[0, 2] + K[1, 2]) if z_ok else None
                    tile = Image.new("RGB", (W * UP, H * UP + 150), (18, 18, 18))
                    wimg = Image.fromarray(rgb).resize((W * UP, H * UP), Image.NEAREST); dw = ImageDraw.Draw(wimg)
                    def cross(x, y, col, r=7):
                        dw.line([(x - r, y), (x + r, y)], fill=col, width=2); dw.line([(x, y - r), (x, y + r)], fill=col, width=2)
                    if gu is not None: cross((gu - 0.5) * UP, (gv - 0.5) * UP, (255, 255, 255))
                    cross((u - 0.5) * UP, (v - 0.5) * UP, (255, 200, 0) if c >= sa.T_NONE else (150, 120, 40))
                    tile.paste(wimg, (0, 0)); dt = ImageDraw.Draw(tile); y = H * UP + 4
                    src = ["LIVE", "BRIDGE", "PRIOR"][int(L["src"][0])]
                    bd = float(sa.border_dist_px(L["u"], L["v"])[0]); fk_ok = bool(ad._acc["fk_clear"][-1][0]); claim = bool(ad._acc["claim"][-1][0])
                    masked = [] if claim else ([] if c < sa.T_RANGE else (["MASKED-border"] if bd < 20 else []) + ([] if fk_ok else ["MASKED-FK"]))
                    claim_txt = "CLAIM" if claim else (" ".join(masked) if masked else "no claim (c_hat < 0.90)")
                    dt.text((4, y), f"ep {ep}  step {t:4d}   theta {float(torch.rad2deg(theta[0])):5.1f} deg   c_hat {c:.2f}   range {float(L['c_hat'].new_tensor(0)) if False else float(ad._win_r[-1][0]):.3f} / GT {float(p_cam[0].norm()):.3f} m", fill=(255, 255, 255), font=FONT)
                    dt.text((4, y + 20), f"source {src:6s}   {claim_txt:32s}   claim run {int(ad._claim_run[0]):2d}/10", fill=(255, 200, 0) if src == "LIVE" else (255, 60, 60), font=FONT)
                    if latched:
                        dt.text((4, y + 40), f"LATCHED at step {latch_t}   latch error {latch_err:5.1f} mm (privileged, overlay only)", fill=(60, 220, 60), font=FONT_B)
                    else:
                        dt.text((4, y + 40), "not latched", fill=(150, 150, 150), font=FONT_B)
                    if not latched: st = "WITHHELD"
                    elif frozen: st = f"HELD (frozen at step {frozen_t}{', TIMEOUT' if frozen_timeout else ''})   error {err*1000:5.1f} mm"
                    elif err < args_cli.success_m: st = (f"SETTLING   EE-to-target {err*1000:5.1f} mm   dwell {t - crossed:3d}/{args_cli.freeze_dwell}" if args_cli.freeze_dwell > 0 else
                                                        f"SETTLING   EE-to-target {err*1000:5.1f} mm   |dEE| {diam_mm if diam_mm < 1e9 else float('nan'):4.1f} mm / {args_cli.settle_steps} steps   held {hold:2d}/{args_cli.hold_steps}")
                    elif t - latch_t < 10: st = f"RELEASED   EE-to-target {err*1000:6.1f} mm"
                    else: st = f"REACHING   EE-to-target {err*1000:6.1f} mm"
                    dt.text((4, y + 66), f"reacher: {st}", fill=(60, 200, 255), font=FONT_B)
                    dt.text((4, y + 92), f"inter-arm clearance {d:.3f} m (min this episode {dmin_ep:.3f})   (j') would-be aborts {wb}", fill=(255, 255, 255), font=FONT)
                    dt.text((4, y + 116), "white + = GT keypoint   gold + = student keypoint   ESC = stop", fill=(140, 140, 140), font=FONT)
                    arr = np.asarray(tile)
                    if im is None: im = ax.imshow(arr)
                    else: im.set_data(arr)
                    fig.canvas.draw_idle(); fig.canvas.flush_events()
                lag = (t_wall + (t + 1) * env.step_dt) - time.perf_counter()
                if lag > 0: time.sleep(lag)
                if stop["esc"] or not simulation_app.is_running(): break
                end_err = err
            print(f"[live] episode {ep}: latch step {latch_t if latch_t >= 0 else 'never'}  latch error {latch_err:.1f} mm  3cm crossing {crossed if crossed >= 0 else 'never'}  "
                  f"freeze step {frozen_t if frozen_t >= 0 else 'never'}{' TIMEOUT' if frozen_timeout else ''}  error at freeze {frozen_err:.1f} mm  end error {end_err*1000:.1f} mm  "
                  f"inter-arm min {dmin_ep:.3f} m  would-be aborts {wb}", flush=True)
            ep += 1
    print("[live] stopped", flush=True)


def main():
    out = Path(args_cli.outdir); out.mkdir(parents=True, exist_ok=True)
    cfg, regime, aspec = build_cfg()
    env = sa.RenderEnv(cfg=cfg)
    robot = env.scene["robot"]
    terms = env.action_manager.active_terms
    assert terms == ["right_arm_action", "left_arm_action"], terms
    left = env.action_manager.get_term("left_arm_action"); right = env.action_manager.get_term("right_arm_action")
    obs, _ = env.reset()
    nS, nR = obs["policy"].shape[1], obs["reacher"].shape[1]
    assert (nS, nR) == (23, 26), (nS, nR)
    v5s = policy_loader.load_actor(args_cli.v5s_ckpt, 23, obs["critic"].shape[1], 6, rc.DualPiperV5SPPORunnerCfg(), device=args_cli.device)
    v5r = policy_loader.load_actor(args_cli.v5r_ckpt, 26, 13, 6, rc.DualPiperV5RJ5ClipPPORunnerCfg(), device=args_cli.device)
    ad = env.v5s_student_adapter
    lids = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]; rids = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
    LEFT = [robot.body_names.index(b) for b in ("left_link3", "left_link4", "left_link5", "left_link6")]
    RIGHT = [robot.body_names.index(b) for b in ("right_link3", "right_link4", "right_link5", "right_link6")]
    ee_id = robot.body_names.index("right_link6"); rb_id = robot.body_names.index("right_base_link")
    hard_lo, hard_hi = robot.data.joint_pos_limits[0, :, 0], robot.data.joint_pos_limits[0, :, 1]
    N = env.num_envs
    R = {"args": {k: v for k, v in vars(args_cli).items() if k != "device"}, "regime": regime, "adapter": dict(vars(aspec), cam=None),
         "housing_hidden": env.n_housing_hidden, "action_terms": terms}
    rb = cfg.commands.right_ee_pose.ranges; box = dict(x=tuple(rb.pos_x), y=tuple(rb.pos_y), z=tuple(rb.pos_z))
    trained = dict(x=(0.25, 0.40), y=(-0.30, -0.05), z=(0.25, 0.45))   # dual_piper_v5r_env_cfg.py:96-98
    ood = any(box[a][0] < trained[a][0] - 1e-9 or box[a][1] > trained[a][1] + 1e-9 for a in box)
    box_txt = f"target box x={box['x']} y={box['y']} z={box['z']}" + ("" if box == trained else f"  OVERRIDE (v5-R trained on x={trained['x']} y={trained['y']} z={trained['z']})" + ("  -- partly OUTSIDE the trained box: reacher OOD" if ood else "  -- inside the trained box"))
    print(f"[p1b] N={N} spacing={cfg.scene.env_spacing} obs policy {nS} reacher {nR}; v5-R ckpt {args_cli.v5r_ckpt}; {box_txt}", flush=True)

    def inter_arm():
        lp, rp = robot.data.body_pos_w[:, LEFT], robot.data.body_pos_w[:, RIGHT]
        return (lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values

    def true_target_w():
        return combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, env.command_manager.get_command("right_ee_pose")[:, :3])[0]

    if args_cli.live:
        live_loop(env, robot, left, right, ad, v5s, v5r, lids, rids, LEFT, RIGHT, ee_id, inter_arm, true_target_w)
        sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
    with torch.inference_mode():
        torch.manual_seed(args_cli.seed)
        obs, _ = env.reset()
        # ---------------- the deployment start (V3.1 (i))
        if args_cli.start == "operator-home":
            hq = np.array(read_operator_homes()["HOME_POSE_OPEN"]["q"])
            q = robot.data.joint_pos.clone(); q[:, lids] = torch.tensor(hq, dtype=q.dtype, device=q.device); q[:, rids] = torch.tensor(hq, dtype=q.dtype, device=q.device)
            robot.write_joint_state_to_sim(q, torch.zeros_like(q)); left.reset(); right.reset()
            plan = tr.plan(hq, hq, np.array(v5s_regime.HOME_POSE_K1), np.array(args_cli.right_anchor_q))
            dmin_all, held = 1e9, 0
            for k in range(plan["steps"]):
                qL = torch.tensor(plan["q_left"][k], dtype=torch.float32, device=env.device).expand(N, 6)
                qR = torch.tensor(plan["q_right"][k], dtype=torch.float32, device=env.device).expand(N, 6)
                dmin = float(inter_arm().min()); dmin_all = min(dmin_all, dmin)
                if dmin < plan["bar_m"]:
                    held += 1; qL = robot.data.joint_pos[:, lids]; qR = robot.data.joint_pos[:, rids]
                obs, _, _, _, _ = env.step(torch.cat([right.q_norm(qR), left.q_norm(qL)], -1).clamp(-1, 1))
            # the transition's frames must not count as claims: reset the adapter's latch/claim state
            ad.reset(None); env.dp_target_estimator.reset(None)
            R["transition"] = {"order": plan["order"], "steps": plan["steps"], "planned_min_clearance_m": plan["min_clearance_m"], "realised_min_clearance_m": dmin_all, "held_steps": held}
            print(f"[p1b] transition {plan['order']} {plan['steps']} steps, realised min clearance {dmin_all:.3f} m, held {held}; policies enabled", flush=True)
        # ---------------- both policies live
        T = args_cli.steps
        cmd0 = env.command_manager.get_command("right_ee_pose")[:, :3].clone()
        M = {k: np.zeros((T, N), np.float32) for k in ("theta", "ee_err", "inter_arm", "latched", "stale", "conf", "claim", "c_hat", "wb_abort", "ok_hold", "jl_margin", "src")}
        xc_steps = set(np.random.default_rng(0).choice(np.arange(20, T), size=args_cli.n_xcheck, replace=False).tolist())
        xc = []
        latched_pt_w_true = torch.zeros(N, 3, device=env.device)
        hold = torch.zeros(N, dtype=torch.long, device=env.device); reached_at = torch.full((N,), -1, dtype=torch.long, device=env.device)
        # (l') freeze state: 3 cm crossing, EE history for the settle test, freeze step / error / timeout flag
        crossed_at = torch.full((N,), -1, dtype=torch.long, device=env.device)
        frozen_at = torch.full((N,), -1, dtype=torch.long, device=env.device); freeze_err = torch.zeros(N, device=env.device)
        hold_a = torch.zeros((N, 6), device=env.device)
        freeze_timeout = torch.zeros(N, dtype=torch.bool, device=env.device)
        ee_hist = torch.full((args_cli.settle_steps, N, 3), float("nan"), device=env.device)
        wb_run = torch.zeros(N, dtype=torch.long, device=env.device); wb_abort_step = torch.full((N,), -1, dtype=torch.long, device=env.device)
        contact_prev = torch.zeros(N, dtype=torch.bool, device=env.device); contact_events = torch.zeros(N, dtype=torch.long, device=env.device)
        for t in range(T):
            a_left = policy_loader.act(v5s, obs["policy"]); a_right = policy_loader.act(v5r, obs["reacher"])
            if args_cli.post_success_hold:
                frozen = frozen_at >= 0                              # V3.1 (l'): the reacher has FINISHED -> hold
                # Hold = re-target to the current joint reading each step. Under the implicit PD this
                # ratchets ~1 mm at the EE over 400 steps (STEP43: 2.2 mm at freeze -> 3.2 mm at the end,
                # 3 seeds). Holding the LAST COMMAND constant was tried and is WORSE (4.0-4.3 / 6.2-7.6 mm):
                # the policy's command at the freeze is not the arm's equilibrium, so the arm keeps moving
                # toward it. Both are sim PD artefacts of the hold; the deployment number is err_at_freeze.
                a_right = torch.where(frozen[:, None], right.q_norm(robot.data.joint_pos[:, rids]), a_right)
            obs, _, _, _, _ = env.step(torch.cat([a_right, a_left], -1).clamp(-1, 1))
            L = ad.last
            p_cam, cos_a, theta = mdp.camera_target_geometry(env, **CAM)
            tw = true_target_w(); ee = robot.data.body_pos_w[:, ee_id]
            err = (ee - tw).norm(dim=-1)
            d = inter_arm()
            # success hold: 30 consecutive steps within 3 cm, only after the latch
            within = (err < args_cli.success_m) & ad.latched
            hold = torch.where(within, hold + 1, torch.zeros_like(hold))
            reached_at = torch.where((reached_at < 0) & (hold >= args_cli.hold_steps), torch.full_like(reached_at, t), reached_at)
            # (l') freeze rule: within 3 cm AND settled, or timeout after the 3 cm crossing
            crossed_at = torch.where((crossed_at < 0) & within, torch.full_like(crossed_at, t), crossed_at)
            ee_hist = torch.roll(ee_hist, -1, 0); ee_hist[-1] = ee
            diam = (ee_hist[:, None] - ee_hist[None, :]).norm(dim=-1).nan_to_num(0.0).amax(dim=(0, 1))
            if args_cli.freeze_dwell > 0:
                settled = (crossed_at >= 0) & ((t - crossed_at) >= args_cli.freeze_dwell)
                timeout = torch.zeros_like(settled)
            else:
                settled = within & (crossed_at >= 0) & ((t - crossed_at) >= args_cli.settle_steps - 1) & (diam * 1000.0 < args_cli.settle_mm)
                timeout = (crossed_at >= 0) & ((t - crossed_at) >= args_cli.freeze_timeout)
            new_freeze = (frozen_at < 0) & ad.latched & (settled | timeout)
            frozen_at = torch.where(new_freeze, torch.full_like(frozen_at, t), frozen_at)
            hold_a = torch.where(new_freeze[:, None], a_right, hold_a)   # the command that was in force at the freeze
            freeze_err = torch.where(new_freeze, err, freeze_err); freeze_timeout = freeze_timeout | (new_freeze & timeout & ~settled)
            # (j') would-be abort: confident AND both masks clear AND sustained 10 frames disagreeing > 20 mm (LOGGED only)
            est_root = ad._win_pts[-1]                                       # this step's estimated point (root frame)
            dis = (est_root - ad.latched_point_root).norm(dim=-1) * 1000.0 > 20.0
            confident_clear = (L["c_hat"] >= sa.T_RANGE) & (sa.border_dist_px(L["u"], L["v"]) >= 20.0)
            fk_ok = torch.as_tensor(ad._acc["fk_clear"][-1], device=env.device) if "fk_clear" in ad._acc else torch.ones(N, dtype=torch.bool, device=env.device)
            wb = ad.latched & confident_clear & fk_ok & dis
            wb_run = torch.where(wb, wb_run + 1, torch.zeros_like(wb_run))
            wb_abort_step = torch.where((wb_abort_step < 0) & (wb_run >= 10), torch.full_like(wb_abort_step, t), wb_abort_step)
            # contact proxy: link-origin distance below 0.05 m (the interpenetration point, STAGE 3 notes)
            c_now = d < 0.05; contact_events += (c_now & ~contact_prev).long(); contact_prev = c_now
            # joint-limit margin (hard limits), both arms
            qj = robot.data.joint_pos; jl = torch.minimum(qj - hard_lo, hard_hi - qj).min(dim=-1).values
            for k, v in (("theta", torch.rad2deg(theta)), ("ee_err", err), ("inter_arm", d), ("latched", ad.latched), ("stale", env.dp_target_estimator.output_staleness),
                         ("conf", obs["reacher"][:, -1]), ("claim", torch.as_tensor(ad._acc["claim"][-1], device=env.device)), ("c_hat", L["c_hat"]),
                         ("wb_abort", wb), ("ok_hold", within), ("jl_margin", jl), ("src", L["src"])):
                M[k][t] = v.float().cpu().numpy()
            # B2 cross-check states: TRUE camera-frame target lifted through the FK pose -> world -> right_base via v5-R's adapter
            if t in xc_steps:
                op, oq = _optical_frame_world_pose(env, CAM["body_name"], CAM["offset_pos"], CAM["offset_quat"])
                lifted_w = sa.lift(op, oq, p_cam)
                via_adapter = adapter_estimate_to_rightbase(robot, rb_id, lifted_w)
                priv = mdp.true_target_pos_rightbase(env)
                xc.append(float((via_adapter - priv).norm(dim=-1).max()))
            if t % 200 == 0:
                print(f"  step {t}: latched {int(ad.latched.sum())}/{N}  reached {int((reached_at >= 0).sum())}  ee_err med {float(err.median()):.3f}  theta med {float(torch.rad2deg(theta).median()):.1f}  d_min {float(d.min()):.3f}  {time.time()-T0:.0f}s", flush=True)
        # no reset may have happened inside the rollout: the command must be unchanged since enable
        assert torch.equal(env.command_manager.get_command("right_ee_pose")[:, :3], cmd0), "episode reset inside the rollout"
        R["no_reset_in_rollout"] = True
        # ---------------- per-env results
        ls = ad.latch_step.cpu().numpy(); lp = ad.latched_point_root.cpu().numpy(); tw_root = (true_target_w() - env.scene.env_origins).cpu().numpy()
        latched = ls >= 0
        latch_err_mm = np.linalg.norm(lp - tw_root, axis=1) * 1000.0
        ra = reached_at.cpu().numpy(); wb_s = wb_abort_step.cpu().numpy(); ce = contact_events.cpu().numpy()
        post = np.zeros((T, N), bool)
        for n in range(N):
            if latched[n]: post[ls[n]:, n] = True
        res = {
            "n_envs": int(N), "n_latched": int(latched.sum()),
            "time_to_latch_steps_med_p90": [float(np.median(ls[latched])), float(np.percentile(ls[latched], 90))] if latched.any() else None,
            "false_latches_gt10mm": int((latch_err_mm[latched] > 10.0).sum()), "latch_err_mm_med_p95": [float(np.median(latch_err_mm[latched])), float(np.percentile(latch_err_mm[latched], 95))] if latched.any() else None,
            "reach_success_given_latch": int(((ra >= 0) & latched).sum()), "reach_success_frac": float(((ra >= 0) & latched).sum() / max(latched.sum(), 1)),
            "time_to_reach_steps_after_latch_med_p90": [float(np.median((ra - ls)[(ra >= 0) & latched])), float(np.percentile((ra - ls)[(ra >= 0) & latched], 90))] if ((ra >= 0) & latched).any() else None,
            "ee_err_end_m_med_p90": [float(np.median(M["ee_err"][-1])), float(np.percentile(M["ee_err"][-1], 90))],
            "min_inter_arm_during_reach_m_q10_50_min": ([float(np.percentile(M["inter_arm"][post].reshape(-1), 10)) if post.any() else None, float(np.median(M["inter_arm"][post])) if post.any() else None, float(M["inter_arm"][post].min()) if post.any() else None]),
            "contact_events_envs": int((ce > 0).sum()), "contact_events_total": int(ce.sum()),
            "joint_limit_min_margin_rad": float(M["jl_margin"].min()),
            "wb_aborts_jprime": int(((wb_s >= 0) & latched).sum()),
            "searcher_after_latch_in_view": float((M["theta"][post] < 55.0).mean()) if post.any() else None, "searcher_after_latch_tight15": float((M["theta"][post] < 15.0).mean()) if post.any() else None,
            "xcheck_B2_max_residual_m": max(xc) if xc else None, "xcheck_B2_n": len(xc),
            "float32_ulp_world_m": float(np.spacing(np.float32(float(robot.data.root_pos_w.abs().max())))),
            "stale_after_latch_frac_zero": float((M["stale"][post] == 0).mean()) if post.any() else None,
        }
        R["result"] = res
        print(f"[p1b] latched {res['n_latched']}/{N} (t med/p90 {res['time_to_latch_steps_med_p90']}), false latches {res['false_latches_gt10mm']}, latch err med/p95 {res['latch_err_mm_med_p95']} mm; "
              f"reach success {res['reach_success_given_latch']}/{res['n_latched']} = {res['reach_success_frac']:.4f}, time-to-reach {res['time_to_reach_steps_after_latch_med_p90']}; "
              f"ee_err end med/p90 {res['ee_err_end_m_med_p90']}; inter-arm during reach q10/50/min {res['min_inter_arm_during_reach_m_q10_50_min']}; contact envs {res['contact_events_envs']}; "
              f"(j') would-be aborts {res['wb_aborts_jprime']}/{res['n_latched']}; xcheck B2 max {res['xcheck_B2_max_residual_m']:.2e} m (ulp {res['float32_ulp_world_m']:.1e}); searcher post-latch in_view {res['searcher_after_latch_in_view']} tight {res['searcher_after_latch_tight15']}", flush=True)
        res["false_latches_gt20mm"] = int((latch_err_mm[latched] > 20.0).sum()); res["never_latched"] = int((~latched).sum())
        fa = frozen_at.cpu().numpy(); fe = freeze_err.cpu().numpy() * 1000; ft = freeze_timeout.cpu().numpy(); ca = crossed_at.cpu().numpy()
        fz = (fa >= 0) & latched
        res["freeze_rule"] = {"enabled": bool(args_cli.post_success_hold), "settle_mm": args_cli.settle_mm, "settle_steps": args_cli.settle_steps, "timeout_steps": args_cli.freeze_timeout,
                              "frozen": int(fz.sum()), "timeouts": int((ft & fz).sum()),
                              "steps_latch_to_freeze_med_p90": [float(np.median((fa - ls)[fz])), float(np.percentile((fa - ls)[fz], 90))] if fz.any() else None,
                              "steps_crossing_to_freeze_med_p90": [float(np.median((fa - ca)[fz])), float(np.percentile((fa - ca)[fz], 90))] if fz.any() else None,
                              "err_at_freeze_mm_med_p90": [float(np.median(fe[fz])), float(np.percentile(fe[fz], 90))] if fz.any() else None,
                              "not_frozen_by_end": int((latched & (fa < 0)).sum())}
        res["ee_err_end_m_p90_latched"] = float(np.percentile(M["ee_err"][-1][latched], 90)) if latched.any() else None
        res["ee_err_end_m_max_latched"] = float(M["ee_err"][-1][latched].max()) if latched.any() else None
        R["result"] = res
        adapter_arrays = {("adapter_" + k): v for k, v in ad.arrays().items()}
        np.savez_compressed(out / "phase1b.npz", **M, **adapter_arrays, latch_step=ls, latched_point_root=lp, target_root=tw_root, reached_at=ra, wb_abort_step=wb_s, contact_events=ce,
                            frozen_at=fa, freeze_err_mm=fe, freeze_timeout=ft, crossed_at=ca)
        print(f"[p1b] freeze rule {res['freeze_rule']}", flush=True)
    (out / "phase1b.json").write_text(json.dumps(R, indent=2, default=float))
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback; traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
