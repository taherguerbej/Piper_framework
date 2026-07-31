# Task: Dual-Piper env v3 — train reach on estimated (noisy) target

Repo: `/mnt/data/isaac_so_arm101`
Task: `dual_piper_teacher` (rename experiment, keep module path).
Baseline: the v2 spec (decimation 2, 20 s episodes, tanh funnel rewards, adaptive KL, left_joint1 init randomization). If v2 changes are not yet applied, apply them as part of this task — see sections below, they are restated where relevant.

Core change vs v2: the policy no longer observes the true target position. It observes a
**simulated perception estimate** (noise + bias + delay + FOV-conditional dropout) plus a
staleness scalar. Rewards still use the TRUE target (rewards may be privileged; obs must not be).

## 1. Timing (restated, CRITICAL)
- `decimation = 2` (never 1 — caused value divergence), physics dt 1/60, `episode_length_s = 20.0`.

## 2. New obs term: EstimatedTargetPosition (class-based, stateful)

Implement in `mdp/dual_piper_teacher_obs.py` as a `ManagerTermBase` subclass (needs per-env
buffers and a reset callback):

State per env:
- `bias` (3,): sampled at reset ~ U(-0.01, 0.01) m per axis, constant within episode
- `last_estimate` (3,): last valid estimate (init = first-step true target + bias + noise)
- `staleness` (1,): int steps since last valid update
- `delay_buffer`: 1-step delay (store previous computed estimate, output that)

Per step logic:
1. Compute true target world pos (same source as old `target_position_world`).
2. Visibility check: reuse the pointing-cone math (`left_camera_pointing_cone` geometry) —
   target is VISIBLE iff cos(angle between optical +Z and target ray) > cos(55°).
3. If visible: `estimate = true + bias + N(0, 0.01)` per axis; `staleness = 0`;
   update `last_estimate`.
   If NOT visible: `estimate = last_estimate` (frozen); `staleness += 1`.
4. Output the 1-step-delayed estimate.

Also add `estimate_staleness` obs term: `min(staleness, 30) / 30.0` (1D, normalized).

## 3. Observation group (51D total)

| Dims | Term | Notes |
|---|---|---|
| 36 | both arms: joint_pos_rel, joint_vel_rel, last_action | Unoise ±0.01 on pos/vel as before |
| 3 | estimated_target_position | NEW — replaces target_position_world |
| 3 | est_ee_to_target | NEW — estimate minus right_link6 world pos (derived from the SAME estimate, not truth) |
| 1 | estimate_staleness | NEW |
| 1 | inter_arm_min_distance | keep (FK-deployable) |
| 7 | left_camera_frame_pose | keep (FK-deployable) |

Remove: `target_position_world`, and any true `right_ee_to_target` if present.
Update hardcoded obs-dim numbers (47/50 → 51) in docstrings/asserts.

## 4. Rewards (use TRUE target everywhere — unchanged from v2)

| Term | Params | Weight |
|---|---|---|
| right_ee_position_tracking | tanh std 0.3 | 2.0 |
| right_ee_position_tracking_fine | tanh std 0.1 | 3.0 |
| right_ee_position_tracking_ultra | tanh std 0.02 | 4.0 |
| left_camera_pointing_cone | 55° half-FOV | 0.15 |
| inter_arm_collision_penalty | thresh 0.05, sharp 50 | -10.0 |
| action_rate_l2 | | -0.001 |
| left/right_joint_vel_l2 | | -0.0005 each |

No orientation tracking. Note: pointing now matters twice — via its own reward AND because
losing the target freezes the reach policy's estimate. Do not increase its weight.

## 5. Init / events (restated from v2)
- `left_joint1` reset ~ U(-1.6, -0.4) rad (≈1/3 of episodes start target-out-of-FOV → forces
  search AND exercises the dropout path from step 1 of every episode).
- Actions unchanged: 12D, scale 0.5 left / 0.25 right.

## 6. PPO runner
- lr 5e-4, schedule "adaptive", desired_kl 0.01
- 24 steps/env, clip 0.2, entropy 0.005, 5 epochs, 4 minibatches, γ 0.99, λ 0.95
- MLP [256,128] ELU, init noise std 1.0, max_iterations 1500, save every 50
- `experiment_name = "dual_piper_reach_est_v3"` — fresh run (obs dim changed)

## 7. Logging additions (important for analysis)
Log per-iteration episode means for:
- position error to TRUE target (existing metric)
- position error to ESTIMATE (new — the gap between the two ≈ noise floor)
- mean staleness, fraction of steps with stale estimate

## 8. Verification (mandatory, no full training launch)
1. Import/registration check of the task module.
2. Dry run 16 envs, 100 random-action steps. Assert:
   - obs shape [16, 51], no NaNs in obs/rewards
   - staleness obs is 0 when pointing at target, grows when camera aimed away
     (force-test: set left_joint1 to +1.0 for a few envs, confirm estimate freezes)
   - estimate differs from true target by ~1–3 cm typically (bias+noise sanity)
3. Print resolved cfg (decimation, episode length, reward weights, obs term list).
4. Print train command only:
```
python scripts/rsl_rl/train.py --task Isaac-Dual-Piper-Teacher-Reach-v0 --headless --num_envs 4096 --max_iterations 1500
```

## Expected results (reference)
- Error to ESTIMATE: < 3 cm by iter 1500
- Error to TRUE target: estimate-error + ~0.5–1 cm (bias floor ≈ E|U(±1cm)| ≈ 0.5 cm/axis) — 
  ~2–4 cm total is success
- Pointing ≥ 0.40; staleness fraction low (<10%) late in training (policy learns to keep target visible)
- Value loss stable past iter 100
