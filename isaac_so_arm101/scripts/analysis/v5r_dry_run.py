"""STAGE 1 / v5-R — pre-training dry run. 16 envs, random actions, no learning.

Checks, in order:
  1. the observation is 26-D and the critic set is 39-D
  2. no NaN/Inf anywhere in either group, ever
  3. `confidence` and `staleness` derive correctly from the dropout state --
     verified against the state machine, not just range-checked
  4. the adapter's `target_pos_rightbase` matches a HAND-COMPUTED transform
  5. the action clip is live and `q` stays inside the soft envelope
  6. the left arm is exogenous, rate-legal, and its anchor is randomised

Run::

    .venv/bin/python -u scripts/analysis/v5r_dry_run.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--action-range", type=float, default=5.0)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import isaac_so_arm101.training  # noqa: E402,F401  (registers the task)
from isaac_so_arm101.teacher_compat.left_arm_sources import (  # noqa: E402
    DEPLOY_RATE_LIMIT_RAD_PER_STEP,
)
from isaac_so_arm101.training.dual_piper_v5r_env_cfg import DualPiperV5REnvCfg  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"{name}: {detail}")


def banner(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def main() -> None:
    torch.manual_seed(args_cli.seed)
    cfg = DualPiperV5REnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    env = gym.make("Isaac-Dual-Piper-Reach-v5R", cfg=cfg).unwrapped

    banner("STAGE 1 / v5-R — dry run")
    obs, _ = env.reset()
    robot = env.scene["robot"]
    right_ids = env.action_manager.get_term("right_arm_action")._joint_ids
    left_ids = env.action_manager.get_term("left_arm_action")._joint_ids
    base_id = robot.body_names.index("right_base_link")
    ee_id = robot.body_names.index("right_link6")

    # Locate policy terms by NAME, never by a hardcoded slice. The first dry run used
    # fixed offsets, and when the group turned out to be 29-D instead of 26-D every
    # downstream check silently compared the wrong columns -- three "failures" that were
    # really one.
    om = env.observation_manager
    names = om.active_terms["policy"]
    dims = [int(d[0]) for d in om.group_obs_term_dim["policy"]]
    starts, acc = {}, 0
    for nm, d in zip(names, dims):
        starts[nm] = (acc, acc + d)
        acc += d
    print("  policy layout:")
    for nm, (a, b) in starts.items():
        print(f"    {nm:<24} [{a:2d}:{b:2d}]")
    sl_tgt = slice(*starts["target_pos_rightbase"])
    sl_ee = slice(*starts["ee_to_target"])
    i_conf = starts["confidence"][0]

    # ---------------------------------------------------------- 1. dimensions
    banner("1. observation and action dimensions")
    d_pol = obs["policy"].shape[1]
    d_cri = obs["critic"].shape[1]
    check("policy group is 26-D", d_pol == 26, f"got {d_pol}")
    check("critic supplement is 13-D", d_cri == 13, f"got {d_cri}")
    check("actor+critic set is 39-D", d_pol + d_cri == 39, f"got {d_pol + d_cri}")
    check("action space is 6-D (left term is 0-D)",
          env.action_manager.total_action_dim == 6,
          f"got {env.action_manager.total_action_dim}, "
          f"dims {env.action_manager.action_term_dim}")

    # ------------------------------------------------------------- 2-6. rollout
    banner(f"2-6. rolling {args_cli.steps} steps, a ~ U(-{args_cli.action_range:g}, "
           f"+{args_cli.action_range:g})")
    soft = robot.data.soft_joint_pos_limits
    max_a = 0.0
    worst_adapter = 0.0
    worst_ee = 0.0
    conf_violations = 0
    fresh_conf_err = 0.0
    prior_conf_max = 0.0
    envelope_excursion = {"right": 0.0, "left": 0.0}
    left_rate_max = 0.0
    cmd_rate_max = 0.0
    cmd_exc = 0.0
    nan_steps = 0
    anchors: list[torch.Tensor] = []
    q_left_prev = robot.data.joint_pos[:, left_ids].clone()
    left_term = env.action_manager.get_term("left_arm_action")
    cmd_prev = left_term._q_des.clone()

    for _ in range(args_cli.steps):
        a = (torch.rand(env.num_envs, 6, device=env.device) * 2 - 1) * args_cli.action_range
        a = a.clamp(-1.0, 1.0)  # what RslRlVecEnvWrapper's clip_actions=1.0 does
        obs, _, _, _, _ = env.step(a)

        pol, cri = obs["policy"], obs["critic"]
        if not (torch.isfinite(pol).all() and torch.isfinite(cri).all()):
            nan_steps += 1
        max_a = max(max_a, float(env.action_manager.action.abs().max()))

        # -- 4. the adapter, against a hand-computed transform ------------------
        # right_base_link has identity orientation relative to the articulation root in
        # this URDF, so the hand computation is a plain translation. Verified rather than
        # assumed: the quaternion is checked below.
        est_w = env.dp_target_estimator.output_estimate
        base_w = robot.data.body_pos_w[:, base_id]
        hand = est_w - base_w
        worst_adapter = max(worst_adapter, float((pol[:, sl_tgt] - hand).abs().max()))
        hand_ee = est_w - robot.data.body_pos_w[:, ee_id]
        worst_ee = max(worst_ee, float((pol[:, sl_ee] - hand_ee).abs().max()))

        # -- 3. confidence vs the dropout/staleness state ----------------------
        s = env.dp_target_estimator.output_staleness
        conf = pol[:, i_conf]
        fresh = s == 0
        if fresh.any():
            fresh_conf_err = max(fresh_conf_err, float((conf[fresh] - 1.0).abs().max()))
        conf_violations += int(((conf < 0.0) | (conf > 1.0)).sum())
        # -- 5. the envelope --------------------------------------------------
        q = robot.data.joint_pos
        for arm, ids in (("right", right_ids), ("left", left_ids)):
            exc = max(
                float((soft[:, ids, 0] - q[:, ids]).clamp(min=0).max()),
                float((q[:, ids] - soft[:, ids, 1]).clamp(min=0).max()),
            )
            envelope_excursion[arm] = max(envelope_excursion[arm], exc)

        # -- 6. the left arm ---------------------------------------------------
        q_left = robot.data.joint_pos[:, left_ids]
        left_rate_max = max(left_rate_max, float((q_left - q_left_prev).abs().max()))
        q_left_prev = q_left.clone()
        # The COMMAND is what this term controls and what must be deployment-legal; the
        # measured rate additionally contains gravity transients the PD is resolving.
        cmd_rate_max = max(cmd_rate_max, float((left_term._q_des - cmd_prev).abs().max()))
        cmd_prev = left_term._q_des.clone()
        cmd_exc = max(cmd_exc, float(
            (soft[:, left_ids, 0] - left_term._q_des).clamp(min=0).max()),
            float((left_term._q_des - soft[:, left_ids, 1]).clamp(min=0).max()))
        anchors.append(left_term._anchor_offset.clone())

    check("no NaN/Inf in any observation", nan_steps == 0, f"{nan_steps} bad steps")
    check("adapter target_pos_rightbase == hand-computed",
          worst_adapter < 1e-5, f"worst |diff| {worst_adapter:.3e} m")
    check("ee_to_target == estimate - right_link6 ORIGIN",
          worst_ee < 1e-5, f"worst |diff| {worst_ee:.3e} m")
    check("right_base_link is unrotated wrt the root (hand check is valid)",
          float((robot.data.body_quat_w[:, base_id] - robot.data.root_quat_w).abs().max()) < 1e-5)
    check("confidence in [0, 1]", conf_violations == 0, f"{conf_violations} violations")
    check("confidence == 1 exactly when the estimate is fresh",
          fresh_conf_err < 1e-6, f"worst |conf-1| {fresh_conf_err:.3e}")
    check("max |a| <= 1 (clip is live)", max_a <= 1.0 + 1e-6, f"{max_a:.10f}")
    check("RIGHT q never leaves the soft envelope (metric 7)",
          envelope_excursion["right"] < 1e-9,
          f"{envelope_excursion['right'] * 1e3:.4f} mrad")
    check("LEFT COMMAND stays inside the soft envelope",
          cmd_exc < 1e-9, f"{cmd_exc * 1e3:.4f} mrad")
    check("LEFT measured q stays near the soft envelope (PD transient only)",
          envelope_excursion["left"] < 0.05,
          f"{envelope_excursion['left'] * 1e3:.4f} mrad")
    check("left COMMAND is rate-legal (<= 0.005 rad/policy step)",
          cmd_rate_max <= DEPLOY_RATE_LIMIT_RAD_PER_STEP + 1e-6,
          f"max {cmd_rate_max:.5f} rad/step vs limit {DEPLOY_RATE_LIMIT_RAD_PER_STEP}")
    print(f"    REPORTED (not gated): left MEASURED rate max {left_rate_max:.5f} rad/step "
          f"= {left_rate_max * 30:.3f} rad/s -- command plus the PD's gravity transient")

    spread = torch.stack(anchors).std(dim=0).max()
    across = anchors[-1].std(dim=0)
    check("left posture anchor varies ACROSS envs (randomised per episode)",
          float(across.min()) > 0.1, f"per-joint std {across.tolist()}")
    print(f"    (anchor is constant within an episode: max std over time {float(spread):.2e})")

    # ---------------------------------------------------- confidence semantics
    banner("3b. confidence vs staleness — the exact formula, sampled")
    s = env.dp_target_estimator.output_staleness
    conf = obs["policy"][:, i_conf]
    order = s.argsort()[:8]
    print(f"    {'staleness':>10}{'confidence':>12}{'exp(-s/10)':>12}")
    for i in order.tolist():
        print(f"    {float(s[i]):>10.1f}{float(conf[i]):>12.4f}{float(torch.exp(-s[i] / 10)):>12.4f}")

    banner("RESULT")
    if FAILURES:
        print(f"  {len(FAILURES)} CHECK(S) FAILED:")
        for f in FAILURES:
            print(f"    - {f}")
    else:
        print("  all checks passed")
    env.close()
    simulation_app.close()
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
