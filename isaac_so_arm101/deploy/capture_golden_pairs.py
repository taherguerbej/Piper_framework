"""capture_golden_pairs.py — Layer 2.5: dump real (obs, action) pairs from Isaac.

Runs the trained reach policy for a few steps and saves every observation the
network actually saw and the action it actually produced. The standalone
loader (oscbf side) must reproduce these actions from these observations to
~1e-5 — that is the bit-level proof that observation reconstruction and
action decoding are correct, independent of any behavioral test.

Run from the isaac_so_arm101 repo root:
    uv run python capture_golden_pairs.py --task Isaac-Piper-Reach-v0
Output:
    golden_pairs_reach.npz   (obs: [N,29], act: [N,6], plus metadata)

Then on the oscbf side:
    import numpy as np, torch
    d = np.load("golden_pairs_reach.npz")
    net = torch.jit.load("policy.pt"); net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(d["obs"])).numpy()
    print("max |err| =", np.abs(pred - d["act"]).max())   # want < 1e-5
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Piper-Reach-v0")
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--out", type=str, default="golden_pairs_reach.npz")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
import gymnasium as gym

import isaac_so_arm101.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg, get_checkpoint_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from isaaclab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    env_cfg.scene.num_envs = 1
    env_cfg.observations.policy.enable_corruption = False  # clean pairs

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    import os
    log_root = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    resume_path = get_checkpoint_path(
        log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
    )
    print(f"[golden] loading checkpoint: {resume_path}")

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=agent_cfg.device)

    # Also capture the articulation defaults + joint names as metadata so the
    # oscbf side can cross-check its constants against THIS run.
    robot = env.unwrapped.scene["robot"]
    joint_names = list(robot.joint_names)
    defaults = robot.data.default_joint_pos[0].cpu().numpy()

    obs, _ = env.get_observations()
    all_obs, all_act = [], []
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            act = policy(obs)
            all_obs.append(obs[0].cpu().numpy().copy())
            all_act.append(act[0].cpu().numpy().copy())
            obs, _, _, _ = env.step(act)

    all_obs = np.asarray(all_obs, np.float32)
    all_act = np.asarray(all_act, np.float32)
    np.savez(
        args_cli.out,
        obs=all_obs,
        act=all_act,
        joint_names=np.asarray(joint_names),
        default_joint_pos=defaults,
        checkpoint=str(resume_path),
    )
    print(f"[golden] saved {all_obs.shape[0]} pairs to {args_cli.out}")
    print(f"[golden] obs dim = {all_obs.shape[1]}, act dim = {all_act.shape[1]}")
    print(f"[golden] joint order: {joint_names}")
    print(f"[golden] defaults:    {np.round(defaults, 3)}")

    env.close()


main()
simulation_app.close()
