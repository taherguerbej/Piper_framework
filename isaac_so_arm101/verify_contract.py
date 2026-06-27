"""verify_contract.py — settle the sim↔real contract questions before deployment.

Answers, definitively, from the actual trained environment:
  V1. Joint ORDER inside the joint_pos observation (arm first? fingers where?)
  V2. Gripper action SIGN convention (a[6] sign → open or close?)
  Plus: default joint pose as the articulation actually stores it (the exact
  vector the deploy node must subtract), and the obs layout decomposition.

Run from the isaac_so_arm101 repo root:
    uv run python verify_contract.py
"""

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import torch
import gymnasium as gym

import isaac_so_arm101.tasks  # noqa: F401  (registers the tasks)
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Isaac-Piper-Lift-Cube-Play-v0"  # corruption disabled → clean reads

env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
env = gym.make(TASK, cfg=env_cfg)
robot = env.unwrapped.scene["robot"]

print("\n" + "=" * 70)
print("V1 — JOINT ORDERING (this is the order inside the joint_pos obs)")
print("=" * 70)
for i, name in enumerate(robot.joint_names):
    print(f"  [{i}] {name}")

print("\nDEFAULT JOINT POS (the vector the deploy node must subtract):")
defaults = robot.data.default_joint_pos[0].cpu().numpy()
for name, val in zip(robot.joint_names, defaults):
    print(f"  {name:25s} = {val:+.4f}")

obs, _ = env.reset()
print(f"\nobs['policy'] shape: {tuple(obs['policy'].shape)}  (expect (1, 25))")


def hold_action(a6: float, n: int = 200):
    """Step with zero arm action and constant gripper action; report fingers."""
    a = torch.zeros((1, 7), device=env.unwrapped.device)
    a[0, 6] = a6
    out = None
    for _ in range(n):
        out = env.step(a)
    q = robot.data.joint_pos[0].cpu().numpy()
    fingers = {
        name: round(float(q[i]), 4)
        for i, name in enumerate(robot.joint_names)
        if "finger" in name.lower() or name in ("joint7", "joint8")
    }
    print(f"  a[6] = {a6:+.1f}  →  finger joints: {fingers}")
    return out


print("\n" + "=" * 70)
print("V2 — GRIPPER ACTION SIGN (watch which sign drives fingers to 0.05/−0.05)")
print("=" * 70)
print("  (fingers near ±0.05 = OPEN, near 0.0 = CLOSED)")
out = hold_action(+1.0)
out = hold_action(-1.0)
out = hold_action(+1.0)  # confirm it reopens

print("\n" + "=" * 70)
print("OBS LAYOUT DECOMPOSITION (sanity check on the 25-dim split)")
print("=" * 70)
o = out[0]["policy"][0].cpu().numpy()
print(f"  obs[ 0: 8] joint_pos_rel : {o[0:8].round(3)}")
print(f"  obs[ 8:11] object_pos    : {o[8:11].round(3)}")
print(f"  obs[11:18] goal cmd      : {o[11:18].round(3)}   (pos3 + quat wxyz4)")
print(f"  obs[18:25] last action   : {o[18:25].round(3)}")
print("\nWith arm action = 0 all run: obs[0:8] should be ~0 except the moving")
print("fingers — if instead the FIRST entries moved, fingers come FIRST in the")
print("ordering and the deploy obs builder must be reordered.")

env.close()
simulation_app.close()
