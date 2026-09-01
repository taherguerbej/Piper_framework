"""STAGE 1g — reproduce and classify the plant velocity-limit breach. DIAGNOSTIC.

Stage 1f measured, on BOTH the baseline and the constrained reacher, measured joint
velocity reaching 6.89 rad/s (46x the 0.15 rad/s bridge clamp) and joints up to 2.57 rad
outside their soft envelope, in ~0.2% of steps, NOT at spawn (tested and refuted).

`bridge_math.py`'s clamp on `qdot_cmd` is verified correct (Stage 1f item 1), so the
breach is downstream of the command. This isolates WHICH of two things is true:

  (a) COMMAND-WIRING BUG -- the actuator was never given the clamped command, or
      `velocity_limit_sim` never reached PhysX. Discriminator: the runtime DOF max
      velocity is not 0.15, or `qdot_cmd` at the breach step is itself > 0.15.
  (b) SOLVER / CONSTRAINT INTERACTION -- the command WAS legal and PhysX produced a
      larger velocity anyway, e.g. a joint-limit or contact impulse. Discriminator:
      `qdot_cmd` is at +-0.15, the DOF max velocity IS 0.15, and the breach coincides
      with the joint being at or past a limit, with the drive torque saturated.

Run::

    .venv/bin/python -u scripts/analysis/v5r_velocity_breach_repro.py \
        --task Isaac-Dual-Piper-Reach-v5R-j5clip \
        --checkpoint <path/to/model_1499.pt>
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Dual-Piper-Reach-v5R-j5clip")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=1080)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--solver-pos-iter", type=int, default=None,
                    help="diagnostic toggle: override PhysX position iterations")
parser.add_argument("--solver-vel-iter", type=int, default=None,
                    help="diagnostic toggle: PhysX VELOCITY iterations (default cfg = 0). "
                         "maxJointVelocity is a velocity-level constraint; with zero "
                         "velocity iterations the solver never runs the pass that "
                         "enforces it.")
parser.add_argument("--vel-limit", type=float, default=None,
                    help="diagnostic toggle: override right-arm velocity_limit_sim")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import isaac_so_arm101.training  # noqa: E402,F401
from isaac_so_arm101.training.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    DualPiperV5RJ5ClipPPORunnerCfg,
)

QDOT_MAX = 0.15


def main() -> int:
    torch.manual_seed(args_cli.seed)
    spec = gym.spec(args_cli.task)
    mod, cls = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.actions.left_arm_action.seed = args_cli.seed
    if args_cli.vel_limit is not None:
        cfg.scene.robot.actuators["right_arm"].velocity_limit_sim = args_cli.vel_limit
        print(f"[toggle] right-arm velocity_limit_sim -> {args_cli.vel_limit}")
    if args_cli.solver_vel_iter is not None:
        cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = (
            args_cli.solver_vel_iter)
        print(f"[toggle] solver_velocity_iteration_count -> {args_cli.solver_vel_iter}")
    if args_cli.solver_pos_iter is not None:
        cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count = (
            args_cli.solver_pos_iter)
        print(f"[toggle] solver_position_iteration_count -> {args_cli.solver_pos_iter}")

    wrapped = gym.make(args_cli.task, cfg=cfg)
    agent_cfg = DualPiperV5RJ5ClipPPORunnerCfg()
    runner = OnPolicyRunner(RslRlVecEnvWrapper(wrapped, clip_actions=agent_cfg.clip_actions),
                            agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)
    env = wrapped.unwrapped
    robot = env.scene["robot"]
    right = env.action_manager.get_term("right_arm_action")
    jids = right._joint_ids
    jnames = list(right._joint_names)

    # ---- WHAT DID PHYSX ACTUALLY GET? The first (a)-vs-(b) discriminator. -------
    print("\n" + "=" * 78)
    print("RUNTIME PLANT LIMITS (config says velocity_limit_sim = 0.15 on right_arm)")
    print("=" * 78)
    view = robot.root_physx_view
    try:
        dof_max_vel = view.get_dof_max_velocities().to(env.device)[0]
        print("  PhysX DOF max velocity, right joints:")
        for n, j in zip(jnames, jids):
            print(f"    {n:<14} {float(dof_max_vel[j]):.4f} rad/s")
    except Exception as e:                                    # noqa: BLE001
        dof_max_vel = None
        print(f"  get_dof_max_velocities unavailable: {e}")
    sl = robot.data.soft_joint_pos_limits[0]
    hl = robot.data.joint_pos_limits[0] if hasattr(robot.data, "joint_pos_limits") else None
    print("  soft limits (0.9 envelope) / hard limits:")
    for n, j in zip(jnames, jids):
        h = f"[{float(hl[j,0]):+.4f}, {float(hl[j,1]):+.4f}]" if hl is not None else "n/a"
        print(f"    {n:<14} soft [{float(sl[j,0]):+.4f}, {float(sl[j,1]):+.4f}]  hard {h}")

    # ---- roll out, recording everything the classification needs ---------------
    obs, _ = env.reset()
    Q, V, T, QC, QD, EFF, DIST = [], [], [], [], [], [], []
    lids = [robot.body_names.index(b) for b in
            ("left_link3", "left_link4", "left_link5", "left_link6")]
    rids = [robot.body_names.index(b) for b in
            ("right_link3", "right_link4", "right_link5", "right_link6")]
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            a = policy(obs)
            obs, _, term, trunc, _ = env.step(a.clamp(-1.0, 1.0))
            done = (term | trunc)
            Q.append(robot.data.joint_pos[:, jids].clone())
            V.append(robot.data.joint_vel[:, jids].clone())
            T.append(robot.data.applied_torque[:, jids].clone())
            QC.append(right._joint_pos_target.clone())     # bridge position target
            QD.append(right._qdot_cmd.clone())             # bridge velocity command
            EFF.append(done.clone())
            lp = robot.data.body_pos_w[:, lids]
            rp = robot.data.body_pos_w[:, rids]
            DIST.append((lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1)
                        .flatten(1).min(1).values.clone())
    Q, V, T = torch.stack(Q), torch.stack(V), torch.stack(T)
    QC, QD, D = torch.stack(QC), torch.stack(QD), torch.stack(EFF)
    DI = torch.stack(DIST)
    valid = ~D

    absV = V.abs()
    masked = absV.masked_fill(~valid.unsqueeze(-1), 0.0)
    flat = masked.argmax()
    t = int(flat // (masked.shape[1] * 6))
    n = int((flat // 6) % masked.shape[1])
    j = int(flat % 6)

    print("\n" + "=" * 78)
    print("BREACH LOCATED")
    print("=" * 78)
    print(f"  max measured |qdot| = {float(masked.max()):.4f} rad/s  "
          f"= {float(masked.max())/QDOT_MAX:.1f}x the {QDOT_MAX} clamp")
    print(f"  at step {t}, env {n}, joint {jnames[j]} (col {j})")
    print(f"  breach rate: {float((masked > QDOT_MAX).float().mean()):.6f} of (step,env,joint) samples")
    print(f"  steps with ANY joint over clamp: {float((masked > QDOT_MAX).any(-1)[valid].float().mean()):.6f}")

    lo, hi = float(sl[jids[j], 0]), float(sl[jids[j], 1])
    hlo = float(hl[jids[j], 0]) if hl is not None else float("nan")
    hhi = float(hl[jids[j], 1]) if hl is not None else float("nan")
    print(f"\n  {jnames[j]}  soft [{lo:+.4f}, {hi:+.4f}]  hard [{hlo:+.4f}, {hhi:+.4f}]")
    print(f"\n  {'step':>6}{'q':>10}{'qdot':>10}{'q_cmd':>10}{'qdot_cmd':>10}"
          f"{'torque':>10}{'outside':>9}")
    print("  " + "-" * 67)
    for k in range(max(0, t - 8), min(Q.shape[0], t + 9)):
        q = float(Q[k, n, j]); v = float(V[k, n, j])
        out = "HARD" if (q < hlo or q > hhi) else ("soft" if (q < lo or q > hi) else "")
        print(f"  {k:>6}{q:>10.4f}{v:>10.4f}{float(QC[k,n,j]):>10.4f}"
              f"{float(QD[k,n,j]):>10.4f}{float(T[k,n,j]):>10.4f}{out:>9}"
              + ("   <== MAX" if k == t else ""))

    # ---- classify --------------------------------------------------------------
    qd_at = abs(float(QD[t, n, j]))
    vlim_ok = dof_max_vel is not None and abs(float(dof_max_vel[jids[j]]) - QDOT_MAX) < 1e-3
    q_at = float(Q[t, n, j])
    at_limit = (q_at < lo or q_at > hi)
    print("\n" + "=" * 78)
    print("CLASSIFICATION")
    print("=" * 78)
    print(f"  qdot_cmd at breach step        : {qd_at:.4f}  "
          f"({'LEGAL, <= 0.15' if qd_at <= QDOT_MAX + 1e-6 else 'ILLEGAL, > 0.15'})")
    print(f"  PhysX DOF max velocity == 0.15 : {vlim_ok}")
    print(f"  joint outside its soft envelope: {at_limit}")
    over = (masked > QDOT_MAX)
    q_out = ((Q < sl[jids, 0]) | (Q > sl[jids, 1]))
    coincide = float((over & q_out)[over].float().mean()) if over.any() else float("nan")
    print(f"  fraction of ALL breaches where the joint is outside its envelope: {coincide:.4f}")
    # ---- IS IT CONTACT? The joint-limit hypothesis is refuted above (0% of
    # breaches occur outside the envelope), so the remaining candidate for an
    # impulse PhysX does not bound by maxJointVelocity is an inter-arm collision.
    over_any = (masked > QDOT_MAX).any(-1) & valid
    print("\n" + "=" * 78)
    print("IS THE IMPULSE A COLLISION? inter-arm min distance, breach vs non-breach")
    print("=" * 78)
    db, dn = DI[over_any], DI[valid & ~over_any]
    for lab, d in (("breach steps    ", db), ("non-breach steps", dn)):
        if d.numel():
            q = torch.quantile(d.float(), torch.tensor([0.0, .05, .25, .5], device=d.device))
            print(f"  {lab}  n={d.numel():>7}  min {float(q[0]):.4f}  "
                  f"p05 {float(q[1]):.4f}  p25 {float(q[2]):.4f}  median {float(q[3]):.4f}")
    for thr in (0.05, 0.08, 0.12):
        fb = float((db < thr).float().mean()) if db.numel() else float("nan")
        fn = float((dn < thr).float().mean()) if dn.numel() else float("nan")
        print(f"  frac with inter-arm dist < {thr:.2f} m :  breach {fb:.4f}   non-breach {fn:.4f}")
    print(f"  inter-arm distance at THE max-breach step: {float(DI[t, n]):.4f} m")

    # ---- IS IT THE PD's OWN TERMINAL VELOCITY? ---------------------------------
    # The D2 emulator commands a POSITION target that LEADS the measured position.
    # An implicit PD chasing a constant lead settles at qdot = (k_p/k_d)*lead, which
    # is independent of maxJointVelocity. If that predicts the observed breach
    # velocities, the plant's velocity legality never rested on the DOF limit at all.
    act = robot.actuators["right_arm"]
    kp = act.stiffness[0, :].clone(); kd = act.damping[0, :].clone()
    print("\n" + "=" * 78)
    print("PD TERMINAL VELOCITY:  qdot_term = (k_p/k_d) * lead,  vs the 0.15 clamp")
    print("=" * 78)
    lead_now = (QC - Q).abs()
    ratio = (kp / kd)
    print(f"  {'joint':<14}{'k_p':>7}{'k_d':>7}{'k_p/k_d':>9}{'lead cap':>10}"
          f"{'qdot_term at cap':>18}")
    for i, nm in enumerate(jnames):
        cap = 25.0 / float(kp[i])          # anti-windup cap = effort_limit / stiffness
        print(f"  {nm:<14}{float(kp[i]):>7.0f}{float(kd[i]):>7.0f}{float(ratio[i]):>9.2f}"
              f"{cap:>10.4f}{float(ratio[i])*cap:>18.4f}")
    pred = lead_now * ratio
    over = masked > QDOT_MAX
    if over.any():
        o, pr = masked[over], pred[over]
        print(f"\n  at the {int(over.sum())} breach samples:")
        print(f"    observed |qdot|          mean {float(o.mean()):.4f}  max {float(o.max()):.4f}")
        print(f"    predicted (k_p/k_d)*lead mean {float(pr.mean()):.4f}  max {float(pr.max()):.4f}")
        print(f"    frac where observed <= predicted : {float((o <= pr).float().mean()):.4f}")
        oc, pc = o - o.mean(), pr - pr.mean()
        print(f"    Pearson r(observed, predicted)   : "
              f"{float((oc*pc).sum()/(oc.norm()*pc.norm()+1e-12)):.4f}")
        print(f"    frac of breaches where predicted > 0.15 : "
              f"{float((pr > QDOT_MAX).float().mean()):.4f}")

    if qd_at > QDOT_MAX + 1e-6 or not vlim_ok:
        print("\n  => (a) COMMAND-WIRING BUG: the plant was not given a legal command,")
        print("        or velocity_limit_sim never reached PhysX.")
    else:
        print("\n  => (b) SOLVER / CONSTRAINT INTERACTION: the command was legal and the")
        print("        DOF limit was set, yet PhysX produced a larger velocity.")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
