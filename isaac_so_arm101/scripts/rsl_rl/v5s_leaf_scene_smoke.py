#!/usr/bin/env python3
"""AP-0 -- SCENE SMOKE for the v5-S render env's opt-in occluders (no policy, no rollout).

    .venv/bin/python -u scripts/rsl_rl/v5s_leaf_scene_smoke.py --occluder leaf --leaf-k 6 --num-envs 4 --out p3_results/ap0/v5s_scene_smoke

Builds the v5-S env exactly as eval_v5s/v5s_phase1b do (regime R-deploy, start pose home, render
scene) with `add_render_scene(occluder=...)`, resets, renders the wrist camera ONCE, and checks the
one thing the hook has to get right: the leaves are where `occluders.sample_leaf_discs` put them --
the depth-buffer visible_fraction (`synthetic.visible_fraction_from_depth`, the label's rule) of
the target agrees with the analytic `occluders.leaf_visible_fraction` on the SAME discs expressed
in the rendered camera's frame, and green leaf pixels appear in the frame. The camera pose is
composed from PhysX `body_pos_w` after one physics step (before it, it is the spawn pose --
2026-08-14 trap), by the same `_optical_frame_world_pose` the adapter uses. Writes one PNG per env
(GT target +, white) and a JSON. Nothing about v5-S, v5-R or the student is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--occluder", choices=["leaf", "sphere", "none"], default="leaf")
parser.add_argument("--leaf-k", type=int, default=6)
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=4343)
parser.add_argument("--env-spacing", type=float, default=12.0)
parser.add_argument("--out", type=Path, required=True)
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
from isaaclab.utils.math import matrix_from_quat  # noqa: E402

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import isaac_so_arm101.training  # noqa: E402,F401
import v5s_regime  # noqa: E402
import v5s_student_adapter as sa  # noqa: E402
from isaac_so_arm101.perception import geometry, labels, occluders, synthetic  # noqa: E402
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_teacher_obs import _optical_frame_world_pose  # noqa: E402


def main():
    t0 = time.perf_counter()
    spec = gym.spec("Isaac-Dual-Piper-Search-v5S")
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    cfg.scene.num_envs = args_cli.num_envs; cfg.sim.device = args_cli.device; cfg.seed = args_cli.seed
    cfg.actions.right_arm_action.seed = args_cli.seed
    v5s_regime.install(cfg, regime="R-deploy", start_pose="home")
    sa.add_render_scene(cfg, env_spacing=args_cli.env_spacing, occluder=None if args_cli.occluder == "none" else args_cli.occluder, leaf_k=args_cli.leaf_k)
    env = sa.RenderEnv(cfg=cfg)
    env.reset()
    # one physics step with the CURRENT joint targets so body_pos_w is live; the action term is not driven
    env.sim.step(); env.scene.update(env.physics_dt)
    env._sync_target_marker()
    cam = env.scene["wrist_cam"]
    env.sim.render(); cam.update(env.physics_dt, force_recompute=True)
    rgb = cam.data.output["rgb"][..., :3].detach().cpu().numpy().astype(np.uint8)
    depth = np.squeeze(cam.data.output["distance_to_image_plane"].detach().cpu().numpy(), axis=-1).astype(np.float32)
    K = cam.data.intrinsic_matrices[0].double().cpu().numpy()
    pos_w, quat_w = _optical_frame_world_pose(env, "left_link6", ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT)
    R_w = matrix_from_quat(quat_w).double().cpu().numpy(); p_w = pos_w.double().cpu().numpy()
    tgt_w = env._target_w(torch.arange(env.num_envs, device=env.device))
    H, W = depth.shape[1], depth.shape[2]
    rows = []
    args_cli.out.mkdir(parents=True, exist_ok=True)
    import imageio.v3 as iio
    for n in range(env.num_envs):
        T = np.eye(4); T[:3, :3] = R_w[n]; T[:3, 3] = p_w[n]
        Tinv = geometry.invert_transform(T)
        c_cam = geometry.transform_point(Tinv, tgt_w[n])
        sph = synthetic.Sphere(c_cam, labels.TARGET_RADIUS_M)
        vf_depth, n_vis, n_fp = synthetic.visible_fraction_from_depth(sph, depth[n].astype(np.float64), K)
        g, r, b = (rgb[n][..., i].astype(np.int16) for i in (1, 0, 2))
        green = int(((g > np.maximum(r, b) + 10) & (g > 40)).sum())
        row = {"env": n, "target_w": tgt_w[n].tolist(), "target_cam": c_cam.tolist(), "in_frustum": bool(labels.in_frustum(c_cam, K)),
               "vf_depth": vf_depth, "n_vis": n_vis, "n_footprint": n_fp, "green_px": green, "regime_depth": labels.classify_regime(labels.in_frustum(c_cam, K), vf_depth).name}
        if args_cli.occluder == "leaf":
            discs_cam = occluders.transform_discs(Tinv, env.ap0_discs_w[n])
            vf_an, _, _ = occluders.leaf_visible_fraction(sph, discs_cam, K, (H, W))
            # the leaves alone (no robot links): compare against a depth buffer with the links masked is not possible here, so
            # report both and the difference; a link in the sightline shows as vf_depth < vf_analytic
            row.update(vf_analytic_leaf=vf_an, abs_dvf=abs(vf_depth - vf_an), n_leaves=len(env.ap0_discs_w[n]),
                       leaf_radii=[d.radius_m for d in env.ap0_discs_w[n]], leaf_dist_to_target=[float(np.linalg.norm(d.centre - tgt_w[n])) for d in env.ap0_discs_w[n]])
        elif args_cli.occluder == "sphere":
            sw = env.ap0_sphere_w[n]
            if np.all(np.isfinite(sw)):
                occ = synthetic.Sphere(geometry.transform_point(Tinv, sw[:3]), float(sw[3]))
                vf_an, _, _ = synthetic.visible_fraction_from_depth(sph, occluders.analytic_depth(K, (H, W), spheres=(occ,)), K)
                row.update(vf_analytic_sphere=vf_an, abs_dvf=abs(vf_depth - vf_an), sphere_w=sw.tolist())
            else:
                row.update(sphere_w=None)
        uv = geometry.project(c_cam, K)
        img = np.kron(rgb[n], np.ones((4, 4, 1), np.uint8))
        if np.all(np.isfinite(uv)):
            cu, cv = int(round(uv[0] * 4)), int(round(uv[1] * 4))
            for d in range(-8, 9):
                if 0 <= cv < img.shape[0] and 0 <= cu + d < img.shape[1]: img[cv, cu + d] = 255
                if 0 <= cv + d < img.shape[0] and 0 <= cu < img.shape[1]: img[cv + d, cu] = 255
        iio.imwrite(args_cli.out / f"env{n}_{args_cli.occluder}_vf{vf_depth:.2f}.png", img)
        rows.append(row)
        print(f"  env {n}: in_frustum {row['in_frustum']}  vf_depth {vf_depth:.3f} ({row['regime_depth']})" + (f"  vf_analytic {row.get('vf_analytic_leaf', row.get('vf_analytic_sphere', float('nan'))):.3f}  |d| {row.get('abs_dvf', float('nan')):.3f}" if 'abs_dvf' in row else "") + f"  green px {green}")
    out = {"occluder": args_cli.occluder, "leaf_k": args_cli.leaf_k, "num_envs": env.num_envs, "seed": args_cli.seed, "K": K.tolist(), "image": [W, H],
           "housing_hidden": env.n_housing_hidden, "rows": rows, "wall_s": time.perf_counter() - t0}
    (args_cli.out / "scene_smoke.json").write_text(json.dumps(out, indent=2))
    d = [r["abs_dvf"] for r in rows if "abs_dvf" in r]
    print(f"\n  {args_cli.occluder}: {len(rows)} envs, green px per frame {[r['green_px'] for r in rows]}, |vf_depth - vf_analytic| {np.round(d, 3).tolist() if d else 'n/a'}   ({time.perf_counter()-t0:.0f} s)")
    env.close()
    return 0


if __name__ == "__main__":
    import os, traceback
    try:
        rc = main()
    except Exception:  # noqa: BLE001
        traceback.print_exc(); rc = 1
    sys.stdout.flush(); os._exit(rc)
