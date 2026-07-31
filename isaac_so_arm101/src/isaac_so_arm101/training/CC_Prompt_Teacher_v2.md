# Task: Prepare dual-Piper teacher env v2 for fresh training run

Repo: `/mnt/data/isaac_so_arm101`
Task files: `.../dual_piper_teacher/` — `__init__.py`, `dual_piper_teacher_env_cfg.py`, `dual_piper_teacher_joint_pos_env_cfg.py`, `mdp/dual_piper_teacher_obs.py`, agents runner cfg.

Some of these changes may already be partially applied. Treat every item as "verify or set" — make the file match the spec, don't blindly append.

## 1. Simulation timing (CRITICAL)

In `dual_piper_teacher_env_cfg.py`:
- `decimation = 2` (it is currently 1 — this caused value-function divergence in the last run; do NOT leave it at 1)
- `episode_length_s = 20.0`
- physics dt stays 1/60

## 2. Observations

Keep the existing policy group (joint_pos_rel, joint_vel_rel, last_action per arm with Unoise ±0.01; privileged: target_position_world, inter_arm_min_distance, left_camera_frame_pose — no noise on privileged terms).

Add ONE new privileged term in `mdp/dual_piper_teacher_obs.py`:

```python
def right_ee_to_target(env, command_name: str, ee_body_name: str = "right_link6"):
    """3D vector from right EE to target, world frame. Privileged."""
    # target world pos from the command manager (same source as target_position_world)
    # ee world pos from robot body state for right_link6
    # return target_pos_w - ee_pos_w  (shape [num_envs, 3])
```

Register it in the obs group after `target_position_world`. No noise. New obs dim = 50. Update any hardcoded 47s (docstrings, comments, asserts).

## 3. Rewards

Set the reward manager to exactly this stack:

| Term | std / params | Weight |
|---|---|---|
| right_ee_position_tracking (tanh) | std=0.3 | 2.0 |
| right_ee_position_tracking_fine | std=0.1 | 3.0 |
| right_ee_position_tracking_ultra | std=0.02 | 4.0 |
| left_camera_pointing_cone | half_fov=55° | 0.15 |
| inter_arm_collision_penalty | threshold 0.05 m, sharpness 50 | -10.0 |
| action_rate_l2 | — | -0.001 |
| left_joint_vel_l2 | — | -0.0005 |
| right_joint_vel_l2 | — | -0.0005 |

Add the ultra term if missing (same tanh tracking function as fine, std=0.02). NO orientation tracking anywhere (known to cause policy collapse).

## 4. Search-behavior initialization (distillation prerequisite)

In `dual_piper_teacher_joint_pos_env_cfg.py`:
- Keep `left_joint1` default = -1.0 rad.
- Add/modify a reset EventTerm so `left_joint1` initial position is sampled uniformly in **[-1.6, -0.4] rad** each episode (±0.6 around default). Other joints keep existing reset behavior.
- Goal: ~1/3 of episodes start with the target outside the camera FOV cone, forcing the teacher to learn to swing the camera onto the target (search behavior the student will inherit via DAgger).
- Play variant keeps this randomization ON (we need to visually verify search), but keeps obs corruption off.

## 5. Actions

Unchanged: 12D joint position, scale 0.5 left / 0.25 right.

## 6. PPO runner cfg

- `learning_rate = 5.0e-4`
- `schedule = "adaptive"`, `desired_kl = 0.01`
- Keep: 24 steps/env, clip 0.2, entropy 0.005, 5 epochs, 4 minibatches, γ=0.99, λ=0.95, MLP [256,128] ELU, init noise std 1.0
- `max_iterations = 1500`, save every 50
- `experiment_name = "dual_piper_teacher_v2"` (fresh run — do NOT resume the old checkpoint; obs dim changed 47→50 and reward scale changed)

## 7. Verification (do this, don't skip)

1. `python -c` import check of the task module — no syntax/registration errors.
2. Dry run: instantiate `Isaac-Dual-Piper-Teacher-Reach-v0` with `num_envs=16`, headless, step 50 random actions. Assert:
   - obs tensor shape [16, 50]
   - no NaNs in obs or rewards
   - all 8 reward terms appear in the episode-info keys
3. Print the resolved env cfg (decimation, episode_length_s, reward weights) so I can eyeball it.
4. Do NOT launch the full training — I run GPU jobs myself. Just print the exact train command:

```
python scripts/rsl_rl/train.py --task Isaac-Dual-Piper-Teacher-Reach-v0 --headless --num_envs 4096 --max_iterations 1500
```

## Success criteria for the run (for reference, not your job)

- Value loss stable (no divergence past iter 100)
- Position error < 0.03 m by iter 1500 (was 0.084)
- Camera pointing ≥ 0.40 despite weight cut, including search-start episodes
- Collision penalty → ~0 by iter 300
