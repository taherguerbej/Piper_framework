import numpy as np
import torch

# ============================================================
# Must match training exactly
# ============================================================

Q_DEFAULT_FULL = np.array([
    0.0,
    0.8,
   -1.2,
    0.0,
   -0.6,
    0.0,
    0.05,
   -0.05,
], dtype=np.float32)

# fixed target pose inside training workspace
TARGET_POSE = np.array([
    0.35,
    0.125,
    0.30,
    1.0,
    0.0,
    0.0,
    0.0,
], dtype=np.float32)

# ============================================================
# Load exported policy
# ============================================================

POLICY_PATH = (
    "/mnt/data/isaac_so_arm101/"
    "logs/rsl_rl/piper_reach/"
    "2026-06-11_14-13-41/exported/policy.pt"
)

print(f"Loading: {POLICY_PATH}")

policy = torch.jit.load(POLICY_PATH)
policy.eval()

# ============================================================
# Build observation
# ============================================================

q = Q_DEFAULT_FULL.copy()

qdot = np.zeros(8, dtype=np.float32)

last_action = np.zeros(6, dtype=np.float32)

joint_pos_rel = q - Q_DEFAULT_FULL
joint_vel_rel = qdot

obs = np.concatenate([
    joint_pos_rel,   # 8
    joint_vel_rel,   # 8
    TARGET_POSE,     # 7
    last_action,     # 6
])

print("obs shape =", obs.shape)

assert obs.shape == (29,)

obs_t = torch.tensor(obs, dtype=torch.float32)

# ============================================================
# Run inference
# ============================================================

with torch.no_grad():
    action = policy(obs_t)

action = action.cpu().numpy()

print("action shape =", action.shape)
print("action =", action)
print("min =", action.min())
print("max =", action.max())

Q_DEFAULT_ARM = np.array([
    0.0,
    0.8,
   -1.2,
    0.0,
   -0.6,
    0.0,
])

ACTION_SCALE = 0.5

q_des = Q_DEFAULT_ARM + ACTION_SCALE * action

K_BRIDGE = 5.0

q_current = Q_DEFAULT_ARM.copy()

qdot_des = K_BRIDGE * (q_des - q_current)

print("\nDesired joint velocities:")
print(qdot_des)

print("\nDesired arm joints:")
print(q_des)
