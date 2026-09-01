"""v4a verification (task spec §6). Does NOT train.

Runs the checks that decide whether v4a is wired correctly before any GPU time
is spent on it:

  1. the task module imports and both v4a ids are registered
  2. a 16-env / 100-step dry run driven by RANDOM actions sampled OUTSIDE the
     bound, U(-5, 5), asserting:
       - obs is [16, 51] with no NaNs, rewards finite
       - the applied action satisfies |a| <= 1 + 1e-6 after clipping
       - delta semantics: q_des - q_measured_prev == scale * a_clipped
       - the soft-envelope penalty is ~0 mid-range and clearly negative when a
         joint is forced against its soft limit
       - every reward term shows up in the episode info, with magnitudes
  3. the resolved cfg is printed: action class + scale, clip path, decimation,
     episode length, full reward-weight table, entropy coef

    .venv/bin/python scripts/analysis/verify_v4a.py --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--task", type=str, default="Isaac-Dual-Piper-Delta-Reach-v4a")
parser.add_argument("--wrapper_clip", choices=["on", "off"], default="on",
                    help="'on' exercises the training path (RslRlVecEnvWrapper clamp). "
                         "'off' removes it so the action TERM's own clamp is what "
                         "gets tested — that is the deployment path, where no "
                         "wrapper exists. Both must bound the action.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym                                          # noqa: E402
import torch                                                     # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper                # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg                   # noqa: E402

import isaac_so_arm101.training  # noqa: F401,E402  (registers the v4a tasks)
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import (     # noqa: E402
    DualPiperDeltaV4aPPORunnerCfg,
)
from isaac_so_arm101.training.dual_piper_delta_v4a_env_cfg import (  # noqa: E402
    DELTA_SCALE_RAD,
    VEL_SOFT_RATIO,
)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    # ---------------------------------------------------------------- §6.1
    print("\n=== 1. registration ===")
    ids = set(gym.registry.keys())
    for tid in ("Isaac-Dual-Piper-Delta-Reach-v4a",
                "Isaac-Dual-Piper-Delta-Reach-Play-v4a"):
        check(f"{tid} registered", tid in ids)
    for tid in ("Isaac-Dual-Piper-Teacher-Reach-v0",
                "Isaac-Dual-Piper-Teacher-Reach-Play-v0"):
        check(f"v3 {tid} still registered", tid in ids)

    agent_cfg = DualPiperDeltaV4aPPORunnerCfg()
    env_cfg = parse_env_cfg(args_cli.task, num_envs=args_cli.num_envs)

    # ---------------------------------------------------------------- §6.3
    print("\n=== 3. resolved cfg ===")
    la = env_cfg.actions.left_arm_action
    ra = env_cfg.actions.right_arm_action
    print(f"  action term class     : {la.class_type.__name__}")
    print(f"  left  scale           : {la.scale} rad/step  joints={la.joint_names}")
    print(f"  right scale           : {ra.scale} rad/step  joints={ra.joint_names}")
    print(f"  clip path 1 (train)   : agent_cfg.clip_actions = {agent_cfg.clip_actions}"
          f"  (torch.clamp in RslRlVecEnvWrapper.step)")
    print(f"  clip path 2 (deploy)  : action term clip_action = {la.clip_action} / {ra.clip_action}"
          f"  (torch.clamp in process_actions)")
    print(f"  this run exercises    : wrapper clamp {args_cli.wrapper_clip.upper()}")
    print(f"  decimation            : {env_cfg.decimation}")
    print(f"  sim dt                : {env_cfg.sim.dt}  -> policy {1/(env_cfg.sim.dt*env_cfg.decimation):.1f} Hz")
    print(f"  episode_length_s      : {env_cfg.episode_length_s}")
    print(f"  resampling_time_range : {env_cfg.commands.right_ee_pose.resampling_time_range}")
    print(f"  soft_pos_limit_factor : {env_cfg.scene.robot.soft_joint_pos_limit_factor}")
    print(f"  vel soft_ratio        : {VEL_SOFT_RATIO:.4f}"
          f"  -> {VEL_SOFT_RATIO * 1.5:.3f} rad/s effective cap")
    print(f"  entropy_coef          : {agent_cfg.algorithm.entropy_coef}")
    print(f"  max_iterations        : {agent_cfg.max_iterations}")
    print(f"  experiment_name       : {agent_cfg.experiment_name}")
    print("  reward weights:")
    for n, t in sorted(env_cfg.rewards.__dict__.items()):
        if t is not None and hasattr(t, "weight"):
            print(f"    {n:<38} {t.weight}")

    check("delta scale is the deployment clamp at 30 Hz",
          abs(la.scale * 30.0 - 0.15) < 1e-9 and la.scale == ra.scale,
          f"{la.scale} rad/step * 30 Hz = {la.scale*30:.3f} rad/s")
    check("clip_actions is set", agent_cfg.clip_actions == 1.0)
    check("decimation is 2", env_cfg.decimation == 2)
    check("entropy_coef is 0.001", agent_cfg.algorithm.entropy_coef == 0.001)

    # ---------------------------------------------------------------- §6.2
    print("\n=== 2. dry run: 16 envs, 100 steps, random actions U(-5, 5) ===")
    wrapper_clip = agent_cfg.clip_actions if args_cli.wrapper_clip == "on" else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=wrapper_clip)
    u = env.unwrapped
    robot = u.scene["robot"]

    obs = env.get_observations()
    ot = obs["policy"] if isinstance(obs, dict) or hasattr(obs, "keys") else obs
    check("policy obs shape is [16, 51]", tuple(ot.shape) == (args_cli.num_envs, 51),
          str(tuple(ot.shape)))
    check("metrics group is separate from the policy group",
          "metrics" in obs.keys() and tuple(obs["metrics"].shape) == (args_cli.num_envs, 1),
          f"groups={sorted(obs.keys())}")

    # rsl-rl must accept the extra observation group without complaint.
    from rsl_rl.runners import OnPolicyRunner
    try:
        OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        check("rsl-rl OnPolicyRunner accepts the extra 'metrics' obs group", True)
    except Exception as exc:  # noqa: BLE001
        check("rsl-rl OnPolicyRunner accepts the extra 'metrics' obs group", False, repr(exc))

    lids = robot.find_joints(["left_joint.*"], preserve_order=True)[0]
    rids = robot.find_joints(["right_joint.*"], preserve_order=True)[0]
    act_ids = list(lids) + list(rids)   # action vector order: left block, then right

    worst_applied = 0.0
    worst_delta_err = 0.0
    nan_obs = nan_rew = False
    rows = []

    with torch.inference_mode():
        for step in range(args_cli.steps):
            a_raw = (torch.rand(u.num_envs, u.action_manager.total_action_dim,
                                device=u.device) * 10.0) - 5.0
            q_prev = robot.data.joint_pos[:, act_ids].clone()
            obs, rew, _dones, extras = env.step(a_raw)

            # raw_actions is what the action term kept after its own clamp; with
            # the wrapper off this is the only thing bounding the action.
            a_applied = torch.cat([
                u.action_manager.get_term("left_arm_action").raw_actions,
                u.action_manager.get_term("right_arm_action").raw_actions,
            ], dim=1)
            worst_applied = max(worst_applied, a_applied.abs().max().item())

            # Delta semantics: the term commands q_des = q_measured + scale * a,
            # latched once per policy step. Compare against the position TARGET,
            # not the achieved position — the achieved position lags through the
            # PD actuator. If this drifts, the term is re-integrating inside the
            # decimation loop.
            q_des = robot.data.joint_pos_target[:, act_ids]
            expected = q_prev + DELTA_SCALE_RAD * a_applied
            err = (q_des - expected).abs()
            worst_delta_err = max(worst_delta_err, err.max().item())
            if step < 3:
                rows.append((step, q_prev[0, :3].tolist(), a_applied[0, :3].tolist(),
                             q_des[0, :3].tolist(), expected[0, :3].tolist()))

            ot = obs["policy"] if hasattr(obs, "keys") else obs
            nan_obs |= bool(torch.isnan(ot).any())
            nan_rew |= bool(torch.isnan(rew).any() or torch.isinf(rew).any())

    check("no NaNs in observations", not nan_obs)
    check("no NaN/Inf in rewards", not nan_rew)
    check(f"applied |a| <= 1 + 1e-6 despite U(-5,5) input "
          f"(wrapper clamp {args_cli.wrapper_clip})",
          worst_applied <= 1.0 + 1e-6, f"worst applied |a| = {worst_applied:.6f}")
    check("delta semantics q_des == q_prev + scale*a (latch holds across decimation)",
          worst_delta_err < 1e-5,
          f"worst |q_des - (q_prev + scale*a)| = {worst_delta_err:.3e} rad")
    check("commanded rate never exceeds the 0.15 rad/s deployment clamp",
          worst_applied * DELTA_SCALE_RAD * 30.0 <= 0.15 + 1e-6,
          f"worst = {worst_applied * DELTA_SCALE_RAD * 30.0:.6f} rad/s")

    print("\n  delta-semantics sample (env 0, first 3 joints):")
    print(f"  {'step':>4} {'q_prev':>26} {'a_applied':>26} {'q_des (sim)':>26} {'q_prev+scale*a':>26}")
    for s, qp, aa, qd, ex in rows:
        f = lambda v: "[" + " ".join(f"{x:+.5f}" for x in v) + "]"  # noqa: E731
        print(f"  {s:>4} {f(qp):>26} {f(aa):>26} {f(qd):>26} {f(ex):>26}")

    # --- soft-envelope penalty: mid-range vs forced against the limit ---
    print("\n  soft-envelope penalty force-test:")
    from isaaclab.envs.mdp import joint_pos_limits
    from isaaclab.managers import SceneEntityCfg

    cfg_r = SceneEntityCfg("robot", joint_names=["right_joint.*"])
    cfg_r.resolve(u.scene)
    soft = robot.data.soft_joint_pos_limits

    with torch.inference_mode():
        # mid-range: exact midpoint of the soft envelope
        q_mid = robot.data.joint_pos.clone()
        q_mid[:] = 0.5 * (soft[..., 0] + soft[..., 1])
        robot.write_joint_state_to_sim(q_mid, torch.zeros_like(q_mid))
        robot.set_joint_position_target(q_mid)
        robot.write_data_to_sim()
        u.sim.step(render=False)
        robot.update(u.sim.get_physics_dt())
        pen_mid = joint_pos_limits(u, cfg_r).mean().item()

        # forced 0.2 rad PAST the upper soft limit on every right joint
        q_bad = robot.data.joint_pos.clone()
        q_bad[:, cfg_r.joint_ids] = soft[:, cfg_r.joint_ids, 1] + 0.2
        robot.write_joint_state_to_sim(q_bad, torch.zeros_like(q_bad))
        robot.set_joint_position_target(q_bad)
        robot.write_data_to_sim()
        u.sim.step(render=False)
        robot.update(u.sim.get_physics_dt())
        pen_bad = joint_pos_limits(u, cfg_r).mean().item()

    w = env_cfg.rewards.right_joint_pos_limits.weight
    print(f"    mid-range        : term {pen_mid:.6f}  -> reward {w*pen_mid:+.4f}")
    print(f"    0.2 rad past cap : term {pen_bad:.6f}  -> reward {w*pen_bad:+.4f}")
    check("envelope penalty ~0 mid-range", abs(pen_mid) < 1e-3, f"{pen_mid:.2e}")
    check("envelope penalty clearly negative past the soft limit",
          w * pen_bad < -0.5, f"reward {w*pen_bad:+.4f}")

    # --- reward terms present in episode info, with magnitudes ---
    # Episode_Reward/* is written by _reset_idx, i.e. only when an episode ENDS.
    # An episode here is episode_length_s / step_dt = 720 policy steps and this
    # dry run is 100, so those keys hold nothing but the zeros the initial reset
    # wrote — present, but not a magnitude. The reward manager's running
    # _episode_sums are the real numbers, so read those and report the mean
    # per-step contribution of each term. That is what §2 asks for: the balance
    # between the new envelope/velocity penalties and the existing funnel.
    print("\n  reward terms in episode info (Episode_Reward/*, written on reset only):")
    ep = extras.get("log", {})
    ep_rew = {k: v for k, v in ep.items() if k.startswith("Episode_Reward")}
    declared = [n for n, t in env_cfg.rewards.__dict__.items()
                if t is not None and hasattr(t, "weight")]
    for k in sorted(ep_rew):
        v = ep_rew[k]
        print(f"    {k:<58} {float(v):+.5f}")
    if all(abs(float(v)) < 1e-12 for v in ep_rew.values()):
        print(f"    (all zero as expected: {args_cli.steps} steps run, "
              f"{round(u.max_episode_length)} steps per episode — no episode ended)")
    missing = [d for d in declared if not any(d in k for k in ep_rew)]
    check("all declared reward terms appear in episode info", not missing, str(missing))

    # RewardManager.compute accumulates func * weight * dt into _episode_sums
    # (reward_manager.py:149), so these are what the agent actually receives per
    # step — weight AND step_dt applied. Divide by step_dt for the raw term value.
    print(f"\n  typical reward magnitudes (mean per-step contribution over "
          f"{args_cli.steps} steps; weight AND step_dt={u.step_dt:.4f}s applied, "
          f"i.e. what the agent receives):")
    sums = u.reward_manager._episode_sums
    per_step = {n: (s.mean().item() / args_cli.steps) for n, s in sums.items()}
    total = sum(per_step.values())
    for n in sorted(per_step, key=lambda k: -abs(per_step[k])):
        share = abs(per_step[n]) / max(sum(abs(v) for v in per_step.values()), 1e-12)
        print(f"    {n:<38} {per_step[n]:+.5f}   ({share:5.1%} of |total|)")
    print(f"    {'SUM':<38} {total:+.5f}")
    check("the new envelope penalty is live and negative under random actions",
          per_step["left_joint_pos_limits"] < 0.0 or per_step["right_joint_pos_limits"] < 0.0,
          f"left {per_step['left_joint_pos_limits']:+.5f} "
          f"right {per_step['right_joint_pos_limits']:+.5f}")
    check("the new velocity penalty is live",
          per_step["left_joint_vel_limits"] <= 0.0 and per_step["right_joint_vel_limits"] <= 0.0,
          f"left {per_step['left_joint_vel_limits']:+.5f} "
          f"right {per_step['right_joint_vel_limits']:+.5f}")
    check("no weight-0 reward terms (RewardManager.compute skips them silently)",
          all(t.weight != 0.0 for n, t in env_cfg.rewards.__dict__.items()
              if t is not None and hasattr(t, "weight")),
          str([n for n, t in env_cfg.rewards.__dict__.items()
               if t is not None and hasattr(t, "weight") and t.weight == 0.0]))

    print("\n  v4a metrics in the log channel:")
    for k in sorted(ep):
        if k.startswith("Metrics/v4a/"):
            print(f"    {k:<58} {float(ep[k]):+.5f}")
    check("v4a metrics are being logged",
          any(k.startswith("Metrics/v4a/") for k in ep))
    check("v3 estimator metrics still logged",
          any(k.startswith("Metrics/reach_est/") for k in ep))

    env.close()

    print("\n=== 4. train command (NOT run here) ===")
    print("  .venv/bin/python scripts/rsl_rl/train.py \\\n"
          "      --task Isaac-Dual-Piper-Delta-Reach-v4a \\\n"
          "      --headless --num_envs 4096 --max_iterations 1500")

    print(f"\n=== RESULT: {'ALL CHECKS PASSED' if not FAILURES else 'FAILURES: ' + ', '.join(FAILURES)} ===")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
