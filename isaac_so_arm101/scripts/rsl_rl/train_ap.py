"""Phase C/D — train ONE AP policy with rsl_rl PPO on APRecoverVecEnv (PHASE_B_PREREG_2026-09-13.md §4-5).

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/train_ap.py --w-dense 1.0 --w-time 0.0 --training-seed 0 --iters 400 \
      --num-envs 128 --outdir logs/rsl_rl/ap_v1/f3_wd1_wt0_seed0

The optimiser is `DualPiperV5SStandardPPORunnerCfg` verbatim except experiment_name / max_iterations (PHASE_B §4).
train_scene_seed = 30000 + 7 * training_seed (per-env streams advance at every async reset; disjoint from 12345-7 and 22345-7).
Writes model_<I>.pt, summary.json (wall-clock, VRAM, steps/s, episode buckets over training) and episodes.csv.
Refuses a non-empty --outdir (a grid cell is never appended to or overwritten silently; pass --overwrite to wipe it).
The actor initialisation is seeded with training_seed IMMEDIATELY before the runner is built (the env re-seeds torch with the
scene seed during construction) -- PHASE_B §8, 2026-09-13.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--w-dense", type=float, required=True)
parser.add_argument("--w-time", type=float, required=True)
parser.add_argument("--training-seed", type=int, required=True)
parser.add_argument("--iters", type=int, required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--outdir", required=True)
parser.add_argument("--save-interval", type=int, default=100)
parser.add_argument("--scene-seed", type=int, default=None, help="override the namespace rule (diagnostics only)")
parser.add_argument("--overwrite", action="store_true", help="wipe a non-empty --outdir instead of refusing it")
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S", help="Isaac task id = the PLANT (VEL15_RL_PREREG §5.1; every Phase-D policy trained on the default)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(); args.headless = True; args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import isaac_so_arm101.rsl_rl_patches  # noqa: E402,F401  (per-dim action std logging; RSL_RL_STD_CEILING stays unset)
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import DualPiperV5SStandardPPORunnerCfg  # noqa: E402
from ap_rl_env import APRecoverVecEnv  # noqa: E402
from ap_rl_action import seed_policy_init  # noqa: E402

out = ROOT / args.outdir
if out.exists() and any(out.iterdir()):
    if not args.overwrite:
        print(f"[train_ap] REFUSED: {out} is not empty (pass --overwrite to wipe it)", flush=True); app.close(); os._exit(2)
    import shutil; shutil.rmtree(out)
out.mkdir(parents=True, exist_ok=True)
scene_seed = args.scene_seed if args.scene_seed is not None else 30000 + 7 * args.training_seed
assert scene_seed not in (12345, 12346, 12347, 22345, 22346, 22347)
torch.manual_seed(args.training_seed); np.random.seed(args.training_seed)
t0 = time.perf_counter()
env = APRecoverVecEnv(num_envs=args.num_envs, device=args.device, scene_seed=scene_seed, w_dense=args.w_dense, w_time=args.w_time,
                      task=args.task, log_episodes=out / "episodes.csv")
t_build = time.perf_counter() - t0
seed_policy_init(args.training_seed)        # the actor init belongs to training_seed, not to the scene seed / reset workload
cfg = DualPiperV5SStandardPPORunnerCfg()
cfg.experiment_name = "ap_v1"; cfg.max_iterations = args.iters; cfg.save_interval = args.save_interval; cfg.seed = args.training_seed
cfg.obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
cfg_d = cfg.to_dict()
(out / "runner_cfg.json").write_text(json.dumps(cfg_d, indent=1, default=str))
(out / "env_cfg.json").write_text(json.dumps(env.cfg, indent=1, default=str))
runner = OnPolicyRunner(env, cfg_d, log_dir=str(out), device=args.device)
print(f"[train_ap] env built {t_build:.0f} s; task {args.task}; scene_seed {scene_seed} training_seed {args.training_seed} iters {args.iters} "
      f"w_dense {args.w_dense} w_time {args.w_time}; actor obs {env.get_observations()['policy'].shape[1]}", flush=True)
t1 = time.perf_counter()
runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=False)
t_learn = time.perf_counter() - t1
runner.save(str(out / f"model_{args.iters}.pt"))
summ = {"iters": args.iters, "task": args.task, "num_envs": args.num_envs, "scene_seed": scene_seed, "training_seed": args.training_seed, "w_dense": args.w_dense,
        "w_time": args.w_time, "wall_build_s": t_build, "wall_learn_s": t_learn, "s_per_iter": t_learn / args.iters,
        "env_steps": env.total_steps, "env_steps_per_s": env.total_steps / t_learn, "vram_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
        "resets": env.n_resets, "reset_attempts": env.n_reset_attempts, "reset_tries_max": int(env.reset_tries.max()), "reject_hist": env.reject_hist,
        "checkpoint": str(out / f"model_{args.iters}.pt")}
(out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1), flush=True)
print("[starts]", env.save_starts(out / "train_starts.npz")); env.close(); app.close()
