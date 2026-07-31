# Task: Noise-envelope robustness sweep on the frozen v3 reach checkpoint

Repo: `/mnt/data/isaac_so_arm101`. Scripts live in `scripts/rsl_rl/` (NOT scripts/reinforcement_learning/).
Checkpoint: latest in `logs/rsl_rl/dual_piper_reach_est_v3/`.

Goal: evaluate the FROZEN policy (no training, deterministic/mean actions) under harder
perception conditions than it was trained on, producing a table that defines the acceptance
requirements for the real ZED perception module.

## 1. Make the noise parameters overridable

In `mdp/dual_piper_teacher_obs.py`, the EstimatedTargetPosition term currently hardcodes:
- Gaussian sigma = 0.01 m/axis
- per-episode bias range = ±0.01 m/axis
- delay = 1 step

Expose these as cfg params on the term (defaults unchanged so training cfg is untouched):
`noise_sigma`, `bias_range`, `extra_dropout_prob` (NEW: per-step probability of forcing a
dropout even when the target is visible — simulates detection misses; default 0.0).

## 2. Evaluation script: `scripts/rsl_rl/eval_noise_envelope.py`

Based on play.py (env creation + checkpoint loading), headless, deterministic actions
(use the policy mean, i.e. inference mode of rsl_rl OnPolicyRunner.get_inference_policy).

Sweep grid (4 x 3 x 2 = 24 cells + 1 baseline):
- noise_sigma ∈ {0.01, 0.02, 0.03, 0.05}
- bias_range ∈ {0.01, 0.02, 0.03}
- extra_dropout_prob ∈ {0.0, 0.10}
- baseline cell: (0.01, 0.01, 0.0) = training conditions

Per cell: 256 envs, run 3 full episodes (episode_length 20 s), after discarding the first
2 s of each episode (acquisition phase), record per-env:
- final-1s mean position error to TRUE target (the deployment metric)
- final-1s mean error to estimate
- stale fraction over the episode
- success rate: fraction of envs with final error < 3 cm, and < 5 cm

## 3. Output

Write `noise_envelope_results.csv` (one row per cell: sigma, bias, dropout, mean/median/p95
error_true, success@3cm, success@5cm, stale_frac) and print a formatted table sorted by
sigma then bias. Also print an automatic verdict line per cell: PASS if success@5cm > 0.9.

## 4. Constraints

- Do NOT modify training configs or the registered train task defaults.
- Do NOT launch any training.
- Reuse the existing task registration; override the estimator params via env cfg
  modification after parsing (hydra-style override or direct cfg attribute set before
  env creation — whichever the repo's play.py pattern supports).
- Sequential cells are fine (25 short runs); print progress per cell.
- If VRAM is tight with 256 envs + sim init overhead, 128 envs is acceptable — note it.

## 5. Verification before handing back

Run ONLY the baseline cell end-to-end and print its row. Expected: mean error_true in the
1–2.5 cm band (deterministic should beat the 1.5 cm training metric or match it),
success@3cm > 0.85. If the baseline row looks broken (e.g. >10 cm), stop and report —
likely a checkpoint-loading or obs-ordering issue, do not run the full sweep.

Then print the command for me to run the full sweep myself.
