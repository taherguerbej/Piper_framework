"""Assert `policy_loader.load_actor` == the runner's inference policy on the live env's observations.
Run once per policy (v5-S on its task, v5-R on its task) -- ~40 s each.

    .venv/bin/python -u scripts/rsl_rl/check_policy_loader.py --task Isaac-Dual-Piper-Search-v5S --checkpoint ... --runner-cfg DualPiperV5SPPORunnerCfg
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True); parser.add_argument("--checkpoint", required=True); parser.add_argument("--runner-cfg", required=True)
parser.add_argument("--num-envs", type=int, default=64); parser.add_argument("--steps", type=int, default=30)
AppLauncher.add_app_launcher_args(parser); args_cli = parser.parse_args(); args_cli.headless = True
app_launcher = AppLauncher(args_cli); simulation_app = app_launcher.app
import gymnasium as gym, importlib, torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import isaac_so_arm101.training  # noqa: E402,F401
import isaac_so_arm101.training.agents.rsl_rl_ppo_cfg as rc  # noqa: E402
import policy_loader  # noqa: E402
spec = gym.spec(args_cli.task); mod, cls = spec.kwargs["env_cfg_entry_point"].split(":")
cfg = getattr(importlib.import_module(mod), cls)(); cfg.scene.num_envs = args_cli.num_envs; cfg.sim.device = args_cli.device; cfg.seed = 12345
env = gym.make(args_cli.task, cfg=cfg); agent_cfg = getattr(rc, args_cli.runner_cfg)()
wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args_cli.device); runner.load(args_cli.checkpoint)
policy = runner.get_inference_policy(device=args_cli.device)
obs, _ = env.unwrapped.reset()
n_act = obs["policy"].shape[1]; n_cr = obs["critic"].shape[1]; n_a = env.unwrapped.action_manager.total_action_dim
ac = policy_loader.load_actor(args_cli.checkpoint, n_act, n_cr, n_a, agent_cfg, device=args_cli.device)
worst = 0.0
with torch.inference_mode():
    for t in range(args_cli.steps):
        a1 = policy(obs); a2 = policy_loader.act(ac, obs["policy"])
        worst = max(worst, float((a1 - a2).abs().max()))
        obs, _, _, _, _ = env.unwrapped.step(a1.clamp(-1, 1))
print(f"[loader-check] {args_cli.task} {Path(args_cli.checkpoint).name}: actor obs {n_act}, critic extra {n_cr}, actions {n_a}; max|runner - direct| over {args_cli.steps} steps x {args_cli.num_envs} envs = {worst:.3e}  -> {'IDENTICAL' if worst == 0.0 else ('OK (float)' if worst < 1e-5 else 'MISMATCH')}", flush=True)
sys.stdout.flush(); os._exit(0 if worst < 1e-5 else 1)
