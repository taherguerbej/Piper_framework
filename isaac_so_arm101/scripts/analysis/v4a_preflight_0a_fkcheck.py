"""Validate the offline URDF FK used by 0a against Isaac Sim itself.

0a's whole answer (scale vs episode length) rests on a hand-rolled FK parsed
from the URDF. If that FK is wrong — a missed rpy, a wrong frame convention —
0a produces confident nonsense. So: drive the real articulation to a set of
joint configurations, read right_link6 back out of the simulator, and compare
against the offline chain in the ROBOT ROOT frame (the frame UniformPoseCommand
samples in).

Small and headless: 4 envs, no training, no policy.

    .venv/bin/python scripts/analysis/v4a_preflight_0a_fkcheck.py --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np                                              # noqa: E402
import torch                                                    # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv                      # noqa: E402
from isaaclab.utils.math import quat_rotate_inverse              # noqa: E402

import isaac_so_arm101.training  # noqa: F401,E402  (registers the task)
from isaac_so_arm101.training.dual_piper_teacher_joint_pos_env_cfg import (  # noqa: E402
    DualPiperTeacherJointPosEnvCfg_PLAY,
)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from v4a_preflight_0a import URDF, fk, load_chain                # noqa: E402


def main() -> int:
    cfg = DualPiperTeacherJointPosEnvCfg_PLAY()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device if hasattr(args_cli, "device") else "cuda:0"
    # This is a KINEMATIC check. With gravity on, the implicit PD drives settle
    # to a droop (torque/stiffness) rather than to the commanded configuration,
    # leaving ~3 mm of steady-state error that has nothing to do with the FK.
    cfg.sim.gravity = (0.0, 0.0, 0.0)
    env = ManagerBasedRLEnv(cfg=cfg)
    env.reset()

    robot = env.scene["robot"]
    body_idx = robot.find_bodies("right_link6")[0][0]
    joint_ids, joint_names = robot.find_joints(["right_joint.*"], preserve_order=True)
    print(f"[fkcheck] right joints in sim order: {joint_names}")

    chain = load_chain(URDF, "right_link6")
    movable = [j.name for j in chain if not j.fixed]
    print(f"[fkcheck] right joints in URDF order: {movable}")
    assert movable == list(joint_names), (
        "joint ORDER differs between URDF chain and sim — 0a's per-joint "
        f"displacement would be scrambled.\n  urdf={movable}\n  sim ={joint_names}")

    # A spread of configurations, not just the default: a frame error can hide
    # at one pose and blow up at another.
    rng = np.random.default_rng(0)
    q_tests = [np.array([0.0, 0.8, -1.2, 0.0, -0.6, 0.0])]
    lo = np.array([-2.618, 0.0, -2.967, -1.745, -1.22, -2.0944])
    up = np.array([2.618, 3.14, 0.0, 1.745, 1.22, 2.0944])
    for _ in range(args_cli.num_envs - 1):
        q_tests.append(rng.uniform(lo * 0.6, up * 0.6))
    q_tests = np.stack(q_tests)

    q = robot.data.joint_pos.clone()
    for e in range(args_cli.num_envs):
        q[e, joint_ids] = torch.tensor(q_tests[e], dtype=q.dtype, device=q.device)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    # Hold the written pose. Writing joint STATE alone is not enough: the
    # implicit PD drives keep whatever position TARGET the reset left behind, so
    # the arm is pulled off the written configuration during the settling steps
    # below. Without this the check measures gravity sag (~25 mm at q_default,
    # all of it in -z) and blames the offline FK for it.
    robot.set_joint_position_target(q)
    robot.write_data_to_sim()
    for _ in range(4):                     # let the write settle into the buffers
        env.sim.step(render=False)
        robot.update(env.sim.get_physics_dt())

    # Prove the arm actually held the commanded configuration — if it drifted,
    # the position comparison below is meaningless.
    q_read = robot.data.joint_pos[:, joint_ids].cpu().numpy()
    q_drift = np.abs(q_read - q_tests).max()
    print(f"[fkcheck] worst joint drift after settling: {q_drift:.6f} rad")

    p_w = robot.data.body_pos_w[:, body_idx]
    root_p = robot.data.root_pos_w
    root_q = robot.data.root_quat_w
    p_root = quat_rotate_inverse(root_q, p_w - root_p).cpu().numpy()

    print(f"\n{'env':>3}  {'sim (root frame)':>28}  {'offline FK':>28}  {'err mm':>8}")
    errs = []
    for e in range(args_cli.num_envs):
        p_fk = fk(chain, q_tests[e])[:3, 3]
        err = np.linalg.norm(p_root[e] - p_fk) * 1000.0
        errs.append(err)
        print(f"{e:>3}  {np.round(p_root[e], 4)!s:>28}  "
              f"{np.round(p_fk, 4)!s:>28}  {err:>8.3f}")

    worst = max(errs)
    print(f"\n[fkcheck] worst error {worst:.3f} mm over {len(errs)} configs")
    # 1 mm is far below the 3 cm success threshold and the 1 cm estimator noise;
    # anything larger means a real frame bug, not numerical noise.
    ok = worst < 1.0
    print("[fkcheck] " + ("PASS — 0a's kinematics match the simulator"
                          if ok else "FAIL — offline FK disagrees with sim; "
                                     "0a's numbers are NOT trustworthy"))
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    raise SystemExit(code)
