# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Noise-envelope robustness sweep for the frozen dual-Piper reach-est (v3) checkpoint.

Loads a checkpoint, freezes it (deterministic / mean actions, no training), and sweeps
the simulated-perception noise parameters (Gaussian sigma, per-episode bias, and an
extra forced-dropout probability that simulates detection misses) beyond what the
policy was trained on. The resulting table defines the acceptance envelope the real
ZED perception module needs to meet.

Does NOT modify training configs or launch any training. Overrides are applied to the
live `estimated_target_position` term instance after env creation (`env.dp_target_estimator`),
never to the registered task defaults.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Noise-envelope sweep for the dual-Piper reach-est policy.")
parser.add_argument("--num_envs", type=int, default=128, help="Number of parallel envs per sweep cell.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--episodes", type=int, default=3, help="Full episodes to run per sweep cell.")
parser.add_argument(
    "--discard_s", type=float, default=2.0, help="Acquisition seconds discarded at the start of each episode."
)
parser.add_argument(
    "--final_window_s", type=float, default=1.0, help="Trailing window per episode used for the error metrics."
)
parser.add_argument("--sigma_list", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05], help="noise_std grid (m).")
parser.add_argument("--bias_list", type=float, nargs="+", default=[0.01, 0.02, 0.03], help="bias_mag grid (m).")
parser.add_argument(
    "--dropout_list", type=float, nargs="+", default=[0.0, 0.10], help="extra_dropout_prob grid (per step)."
)
parser.add_argument(
    "--baseline_only",
    action="store_true",
    help="Run only the (sigma=0.01, bias=0.01, dropout=0.0) training-condition cell, for verification.",
)
parser.add_argument("--out", type=str, default="noise_envelope_results.csv", help="Output CSV path.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# this script only ever runs a headless numerical sweep — never rendered
args_cli.headless = True
args_cli.enable_cameras = False

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import itertools
import os

import gymnasium as gym
import numpy as np
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import combine_frame_transforms

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
import isaac_so_arm101.tasks  # noqa: F401  (registers Isaac-Dual-Piper-* and other repo tasks)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

EE_BODY_NAME = "right_link6"
COMMAND_NAME = "right_ee_pose"


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Sweep the noise envelope of the frozen checkpoint."""
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed if agent_cfg.seed is not None else 0
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # resolve checkpoint (same lookup as play.py) — never modifies training configs.
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Loading model checkpoint from: {resume_path}")

    try:
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(
                f"[ERROR] CUDA OOM creating {args_cli.num_envs} envs. Re-run with a smaller "
                "--num_envs (e.g. 128 or 64)."
            )
            simulation_app.close()
            return
        raise

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    estimator = getattr(env.unwrapped, "dp_target_estimator", None)
    if estimator is None:
        raise RuntimeError(
            f"Task '{args_cli.task}' has no 'dp_target_estimator' obs term — this script only evaluates the "
            "v3 reach-est stack (estimated_target_position observation)."
        )

    # load the frozen checkpoint. No training: get_inference_policy returns the
    # deterministic policy mean (rsl_rl ActorCritic.act_inference), not a sampled action.
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.device)

    asset = env.unwrapped.scene["robot"]
    ee_body_id = asset.body_names.index(EE_BODY_NAME)

    def true_target_and_ee_pos():
        command = env.unwrapped.command_manager.get_command(COMMAND_NAME)
        true_pos_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, command[:, :3])
        ee_pos_w = asset.data.body_pos_w[:, ee_body_id, :]
        return true_pos_w, ee_pos_w

    step_dt = env.unwrapped.step_dt
    ep_len_steps = env.unwrapped.max_episode_length
    discard_steps = round(args_cli.discard_s / step_dt)
    final_window_steps = round(args_cli.final_window_s / step_dt)
    if discard_steps + final_window_steps > ep_len_steps:
        raise ValueError(
            f"discard_s ({args_cli.discard_s}) + final_window_s ({args_cli.final_window_s}) exceeds the "
            f"{ep_len_steps * step_dt:.1f}s episode length."
        )
    final_start_step = ep_len_steps - final_window_steps
    print(
        f"[INFO] step_dt={step_dt:.4f}s | episode={ep_len_steps} steps | discard={discard_steps} steps | "
        f"final window={final_window_steps} steps (local steps [{final_start_step}, {ep_len_steps}))"
    )

    def run_cell(sigma: float, bias: float, dropout: float) -> dict:
        # Override the live estimator's params in place (never the registered task
        # defaults) — reset() and __call__() both read from this same dict.
        estimator.cfg.params["noise_std"] = sigma
        estimator.cfg.params["bias_mag"] = bias
        estimator.cfg.params["extra_dropout_prob"] = dropout

        obs, _ = env.reset()
        n_envs = env.num_envs
        device = env.device

        final_err_true_sum = torch.zeros(n_envs, device=device)
        final_err_est_sum = torch.zeros(n_envs, device=device)
        final_count = torch.zeros(n_envs, device=device)
        stale_sum = torch.zeros(n_envs, device=device)
        stale_count = torch.zeros(n_envs, device=device)

        for _ in range(args_cli.episodes):
            for local_step in range(ep_len_steps):
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)

                if local_step < discard_steps:
                    continue

                # The env that just timed out/reset this very step already reflects
                # the NEXT episode's post-reset state, not the state that produced
                # this transition — exclude those envs from this step's stats.
                valid = (dones == 0).float()

                true_pos_w, ee_pos_w = true_target_and_ee_pos()
                err_true = (true_pos_w - ee_pos_w).norm(dim=-1)
                stale_sum += valid * (estimator.output_staleness > 0).float()
                stale_count += valid

                if local_step >= final_start_step:
                    err_est = (estimator.output_estimate - ee_pos_w).norm(dim=-1)
                    final_err_true_sum += valid * err_true
                    final_err_est_sum += valid * err_est
                    final_count += valid

        err_true = (final_err_true_sum / final_count.clamp(min=1)).cpu().numpy()
        err_est = (final_err_est_sum / final_count.clamp(min=1)).cpu().numpy()
        stale_frac = (stale_sum / stale_count.clamp(min=1)).cpu().numpy()

        row = {
            "sigma": sigma,
            "bias": bias,
            "dropout": dropout,
            "mean_error_true": float(err_true.mean()),
            "median_error_true": float(np.median(err_true)),
            "p95_error_true": float(np.percentile(err_true, 95)),
            "mean_error_est": float(err_est.mean()),
            "success_at_3cm": float((err_true < 0.03).mean()),
            "success_at_5cm": float((err_true < 0.05).mean()),
            "stale_frac": float(stale_frac.mean()),
        }
        row["verdict"] = "PASS" if row["success_at_5cm"] > 0.9 else "FAIL"
        return row

    def print_row(row: dict):
        print(
            f"sigma={row['sigma']:.2f} bias={row['bias']:.2f} dropout={row['dropout']:.2f} | "
            f"err_true mean/median/p95 = {row['mean_error_true']*100:5.2f}/"
            f"{row['median_error_true']*100:5.2f}/{row['p95_error_true']*100:5.2f} cm | "
            f"err_est mean = {row['mean_error_est']*100:5.2f} cm | "
            f"succ@3cm={row['success_at_3cm']:.2f} succ@5cm={row['success_at_5cm']:.2f} | "
            f"stale={row['stale_frac']:.2f} | {row['verdict']}"
        )

    # every env.reset()/env.step() across every sweep cell must run under the same
    # inference_mode context — Isaac Lab's internal buffers become inference tensors
    # the first time it's entered, so a later cell's reset() outside this block would
    # try to write those buffers in-place and raise.
    with torch.inference_mode():
        print(f"[INFO] Running BASELINE cell (sigma=0.01, bias=0.01, dropout=0.0) for verification...")
        baseline_row = run_cell(0.01, 0.01, 0.0)
        print_row(baseline_row)

        if baseline_row["mean_error_true"] > 0.10 or baseline_row["success_at_3cm"] <= 0.85:
            print(
                "[ERROR] Baseline row looks broken (expected mean error_true in the 1-2.5cm band and "
                "success@3cm > 0.85). Likely a checkpoint-loading or obs-ordering issue. Stopping "
                "WITHOUT running the full sweep."
            )
            env.close()
            simulation_app.close()
            return

        print("[INFO] Baseline looks sane.")

        if args_cli.baseline_only:
            env.close()
            simulation_app.close()
            return

        grid = list(itertools.product(args_cli.sigma_list, args_cli.bias_list, args_cli.dropout_list))
        print(f"[INFO] Running full sweep: {len(grid)} cells x {args_cli.episodes} episodes each.")
        rows = [baseline_row] if (0.01, 0.01, 0.0) not in grid else []
        for i, (sigma, bias, dropout) in enumerate(grid):
            if (sigma, bias, dropout) == (0.01, 0.01, 0.0):
                rows.append(baseline_row)
                print(f"[{i + 1}/{len(grid)}] (baseline, already computed)")
                continue
            print(f"[{i + 1}/{len(grid)}] sigma={sigma} bias={bias} dropout={dropout} ...")
            row = run_cell(sigma, bias, dropout)
            print_row(row)
            rows.append(row)

    rows.sort(key=lambda r: (r["sigma"], r["bias"], r["dropout"]))
    print("\n=== Noise-envelope sweep results (sorted by sigma, bias) ===")
    for row in rows:
        print_row(row)

    fieldnames = [
        "sigma",
        "bias",
        "dropout",
        "mean_error_true",
        "median_error_true",
        "p95_error_true",
        "mean_error_est",
        "success_at_3cm",
        "success_at_5cm",
        "stale_frac",
        "verdict",
    ]
    with open(args_cli.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[INFO] Wrote {len(rows)} rows to {args_cli.out}")

    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
