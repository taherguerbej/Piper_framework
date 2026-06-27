"""1-env smoke test of Isaac-Piper-Visual-Reach-v0.

Steps the env 50 times with zero actions and prints obs shape + the last 3
dims (px_err, py_err, depth_norm) every 10 steps to confirm the visual
observation pipeline is wired up.

Run::

    uv run python scratch_visual_reach_smoke.py --enable_cameras
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaac_so_arm101.tasks  # registers the envs

from isaaclab_tasks.utils import parse_env_cfg


def main() -> None:
    env_cfg = parse_env_cfg(
        "Isaac-Piper-Visual-Reach-v0",
        device=args_cli.device,
        num_envs=1,
    )
    env = gym.make("Isaac-Piper-Visual-Reach-v0", cfg=env_cfg)
    obs, _ = env.reset()

    policy_obs = obs["policy"]
    print(f"[smoke] policy obs shape: {tuple(policy_obs.shape)}", flush=True)
    print(f"[smoke] step   0 last3 = {policy_obs[0, -3:].cpu().numpy()}", flush=True)

    act_dim = env.action_space.shape[-1]
    zero_act = torch.zeros((1, act_dim), device=args_cli.device)

    first_nonzero = None
    nonzero_count = 0
    for step in range(1, 401):
        obs, _, _, _, _ = env.step(zero_act)
        v = obs["policy"][0, -3:].cpu().numpy()
        if step % 50 == 0:
            print(f"[smoke] step {step:3d} last3 = {v}", flush=True)
        if (v != 0).any():
            nonzero_count += 1
            if first_nonzero is None:
                first_nonzero = (step, v.copy())
                print(f"[smoke] FIRST non-zero at step {step}: {v}", flush=True)

    print(
        f"[smoke] summary: non-zero visual obs in {nonzero_count}/400 steps; "
        f"first non-zero = {first_nonzero}",
        flush=True,
    )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
