"""0b — frozen-v3 evaluation with actions clipped to +/-1.

Loads the v3 checkpoint and rolls it out twice under the UNCHANGED v3
absolute-offset action space: once unclipped (the baseline), once with the
RslRlVecEnvWrapper clipping actions to +/-1. Reports position error to the TRUE
target and success@3cm, so we can quantify how much of v3's reach depended on
saturating a +/-1 action space with |a| = 10-12.

Evaluation only -- no training, no config edits.

Usage:
    .venv/bin/python scripts/analysis/eval_v3_clipped.py \
        --task Isaac-Dual-Piper-Teacher-Reach-Play-v0 --num_envs 128 \
        --episodes 3 --headless
"""

import argparse
import sys

from isaaclab.app import AppLauncher

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "rsl_rl"))
import cli_args  # noqa: E402  isort: skip

parser = argparse.ArgumentParser(description="Frozen-v3 clipped-action evaluation.")
parser.add_argument("--task", type=str, default="Isaac-Dual-Piper-Teacher-Reach-Play-v0")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--checkpoint_path", type=str, default=None,
                    help="Explicit .pt path. Defaults to the newest run's highest model_*.pt.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--disable_fabric", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
import isaac_so_arm101.tasks  # noqa: F401, E402
import isaac_so_arm101.training  # noqa: F401, E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def ee_error_to_true_target(env, command_name="right_ee_pose", ee_body="right_link6"):
    """|| right_link6 - true target ||, world frame, per env."""
    asset = env.unwrapped.scene["robot"]
    cmd = env.unwrapped.command_manager.get_command(command_name)
    tgt_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, cmd[:, :3])
    ee_w = asset.data.body_pos_w[:, asset.body_names.index(ee_body), :]
    return (tgt_w - ee_w).norm(dim=-1)


def rollout(env, policy, num_steps, clip):
    """Roll out and accumulate per-step error to the true target.

    `clip` reproduces exactly what RslRlVecEnvWrapper.step does when
    clip_actions is set: torch.clamp(actions, -c, +c) immediately before
    env.step. It is applied here rather than via the wrapper because Isaac Sim
    stalls when a second ManagerBasedRLEnv is created in the same process, so
    both conditions must share one env.
    """
    errs = []
    raw_max = 0.0
    obs = env.get_observations()
    with torch.inference_mode():
        for _ in range(num_steps):
            a = policy(obs)
            raw_max = max(raw_max, a.abs().max().item())
            if clip is not None:
                a = torch.clamp(a, -clip, clip)
            obs, _rew, _dones, _extras = env.step(a)
            errs.append(ee_error_to_true_target(env))
    e = torch.stack(errs)  # (T, N)
    return e, raw_max


def report(name, e, raw_max):
    flat = e.flatten()
    print(f"\n--- {name} ---")
    print(f"  raw |a| max over rollout : {raw_max:.3f}   (policy output, pre-clip)")
    print(f"  position error to TRUE target (all steps, all envs, n={flat.numel()}):")
    print(f"    mean {flat.mean().item()*100:.3f} cm   p95 {flat.quantile(0.95).item()*100:.3f} cm")
    print(f"    success@3cm {(flat < 0.03).float().mean().item()*100:.1f} %")
    # settled = last 25% of each
    tail = e[int(0.75 * e.shape[0]):].flatten()
    print(f"  settled (last 25% of steps, n={tail.numel()}):")
    print(f"    mean {tail.mean().item()*100:.3f} cm   p95 {tail.quantile(0.95).item()*100:.3f} cm")
    print(f"    success@3cm {(tail < 0.03).float().mean().item()*100:.1f} %")
    return flat.mean().item(), flat.quantile(0.95).item(), (flat < 0.03).float().mean().item()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed

    if args_cli.checkpoint_path:
        resume_path = args_cli.checkpoint_path
    else:
        log_root = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        runs = sorted(d for d in os.listdir(log_root) if os.path.isdir(os.path.join(log_root, d)))
        run_dir = os.path.join(log_root, runs[-1])
        ckpts = [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")]
        newest = max(ckpts, key=lambda f: int(f[len("model_"):-len(".pt")]))
        resume_path = os.path.join(run_dir, newest)
    print(f"[0b] checkpoint: {resume_path}")

    steps_per_ep = int(env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation))
    num_steps = steps_per_ep * args_cli.episodes
    print(f"[0b] {args_cli.num_envs} envs x {args_cli.episodes} episodes "
          f"= {num_steps} steps ({steps_per_ep} steps/episode)")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)  # clipping applied in rollout()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    results = {}
    for label, clip in (("UNCLIPPED baseline", None), ("CLIPPED to +/-1", 1.0)):
        # Re-seed so both conditions face the same reset states and the same
        # command-resampling sequence; otherwise the comparison is confounded.
        # The reset must run inside inference_mode too: the previous rollout
        # left inference tensors in the articulation buffers, and resetting
        # outside the context tries to update them in place.
        with torch.inference_mode():
            torch.manual_seed(args_cli.seed)
            env.unwrapped.seed(args_cli.seed)
            env.reset()
        e, raw_max = rollout(env, policy, num_steps, clip)
        results[label] = report(label, e, raw_max)
    env.close()

    (m0, p0, s0), (m1, p1, s1) = results["UNCLIPPED baseline"], results["CLIPPED to +/-1"]
    print("\n=== 0b SUMMARY: cost of clipping v3 to the nominal action space ===")
    print(f"  mean error   {m0*100:.2f} cm -> {m1*100:.2f} cm   ({m1/max(m0,1e-9):.1f}x)")
    print(f"  p95 error    {p0*100:.2f} cm -> {p1*100:.2f} cm   ({p1/max(p0,1e-9):.1f}x)")
    print(f"  success@3cm  {s0*100:.1f} %  -> {s1*100:.1f} %")


if __name__ == "__main__":
    main()
    simulation_app.close()
