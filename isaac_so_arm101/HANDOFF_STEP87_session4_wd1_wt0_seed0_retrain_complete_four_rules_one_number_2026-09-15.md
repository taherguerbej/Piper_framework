# STEP87 — Session 4 COMPLETE: `wd1_wt0_seed0` retrained in the vfwindow root (3.46 h, health clean, disjoint PASS, last-quarter A 0.354); old-root and new-root seed 0 share the first 12 episodes then diverge; four trained policies now show FOUR different heading rules and ONE outcome

**2026-09-15 00:50, `dev/hw-mainset`, HEAD `62c772abd`, nothing committed. Root `p3_results/phaseD/grid_e0_vfwindow_20260914/`.
Session 4 was launched by me at 20:47 on the operator's explicit "launch the next session" (STEP80 §4 line, session log
`p3_results/phaseD/session_20260914-2047.log`). Descriptive only — no validation or benchmark number exists yet.**

## 1. Session record

| item | value |
|---|---|
| wall | 3.46 h (20:47 → 00:15), 6.22 s/it, 3.9 env-steps/s, VRAM 0.94 GB |
| resets | 28,776 accepted, tries max 6, 0 exhausted, 0 flagged starts |
| disjointness | benchmark ∩ train 0, validation ∩ train 0 — PASS |
| health | `IMPLEMENTATION FLAGS: none`; report `grid_e0_vfwindow_20260914/health_seed0.json` (written with `--out` so Session 1's old-root `phaseD/health/wd1_wt0_seed0.json` is untouched) |
| buckets, all 28,648 episodes | A 0.356 / B 0.085 / C 0.559, len 214 |
| buckets, last quarter (7,178) | **A 0.354** / B 0.082 / C 0.564 |
| launcher `status` | `wd1_wt0 seed0 COMPLETE, seed2 COMPLETE, seed1 NOT_STARTED` — **next policy = `wd1_wt0_seed1`** |

## 2. Trajectory

| it | lr | std d0 | std d1 | entropy | reward |
|---|---|---|---|---|---|
| 0 | 1.1e-3 | 0.99 | 0.99 | +2.83 | 1.26 |
| 300 | 8.7e-4 | 0.61 | 0.41 | +1.46 | 0.56 |
| 800 | 1.1e-4 | 0.38 | 0.14 | −0.09 | 0.44 |
| 1200 | 1.5e-5 | 0.32 | 0.071 | −0.96 | 0.49 |
| 1999 | 7.6e-5 | 0.32 | 0.017 | −2.40 | 0.45 |

lr first at the 1e-5 floor at it 32, 7.4 % of iterations at the floor (seed 2: 19.5 %; old seed 0: one dip). Reward flat 0.44–0.56
from it 100; correct-stop 0.353 (first 2000 episodes) → 0.342 (episodes ≈ 11–13 k) → 0.354 (last quarter): no trend.

## 3. Old-root seed 0 vs new-root seed 0 (same training seed 30000, the `_vf_core` window fix in between)

First 3,000 episodes: **identical scenes and outcomes for episodes 0–12** (env order, vf_start to 1e-4, bucket, length), then the
vf_start streams diverge at episode 13 and never re-align (same env order 1.5 %, same vf_start 0.8 %; same bucket 48 % = chance).
Reading: the fix changes vf only on the truncated-window frames (near-lens, off-axis targets); the first such frame that touches an
accepted start or a stop shifts a reset, and the per-env RNG streams advance differently from there. So old/new seed 0 are the same
seed but different trajectories after episode 13 — the AMENDMENT's "equivalence unproven" is now "diverges at episode 13, outcome
unchanged (0.367 vs 0.354, inside the ±2.9 pp band)". They must not be pooled or presented as a repeat.

## 4. The four trained policies on the same 46,208 validation observation rows (a read, not a validation run)

| | old seed 0 | old seed 1 | new seed 2 | **new seed 0** |
|---|---|---|---|---|
| heading when claimed: mean / circ. std | +5° / 15° | +72° / 68° | +40° / 25° | **+150° / 38°** |
| heading when not claimed | −69° / 58° | −13° / 99° | +27° / 77° | +101° / 55° |
| heading, vf_hat < 0.5 LIVE | −54° / 62° | −5° / 86° | +48° / 87° | +90° / 46° |
| ‖μ‖ p50 / final σ | 3.46 / (0.24, 0.04) | 3.14 / (0.23, 0.07) | 2.02 / (0.72, 0.003) | 1.52 / (0.31, 0.017) |
| heading noise p50 / p99 | 0.9° / 24° | 2.4° / 32° | 6.6° / 131° | 3.2° / 53° |
| bearing lock (1 = locked) | 0.17 | 0.07 | 0.22 | 0.30 |
| last-quarter A (training scenes) | 0.367 | 0.369 | 0.373 | 0.354 |

New seed 0 orbits LEFT/back (+150°) when claimed — the opposite side from old seed 0's +5°. Four policies, four rules spanning the
whole circle, outcomes 0.354–0.373 (range 1.9 pp, inside one A/A band). The bearing lock is the highest yet at 0.30 but still weak.
This is STEP85 §1a again: the outcome does not depend on which heading rule PPO lands on, because no rule computable from this
observation can do better than undirected driving.

## 5. What this licenses / next

- Nothing changes in the plan. Frozen order in this root: next = `wd1_wt0_seed1` (≈ 3.5 h), then `validate wd1_wt0` after the §6.1
  readout is committed. Hand-back line (STEP80 §4; GPU free, MemAvailable 9.0 GB at 00:42):
  `cd /mnt/data/isaac_so_arm101 && env -u PYTHONPATH .venv/bin/python -u /mnt/data/oscbf-piper-fork/tools/ap_phase_d_grid.py next --root p3_results/phaseD/grid_e0_vfwindow_20260914 --execute`
  then `ap_phase_d_health.py <root>/wd1_wt0_seed1 --out <root>/health_seed1.json` when the stage log ends `COMPLETE`.
- The STEP85 recommendation stands (finish + validate this configuration, then halt the grid as an adaptive, recorded decision;
  scripted `occmap` / vf_hat-memory controls; Phase D′ with `occ_sector`). Four unrelated rules with one number is the strongest
  form of the argument the data can give short of the validation itself.

## 6. Retractions

None. The interim numbers quoted at 22:20 and 23:10 (it 902 / 1387) are superseded by §1.

## 7. Files

`grid_e0_vfwindow_20260914/{health_seed0.json, wd1_wt0_seed0/train/{model_2000.pt, episodes.csv, summary.json}, stages/wd1_wt0_seed0_{train,disjoint}.log}`, `p3_results/phaseD/session_20260914-2047.log`. The readout in §3–4 was an inline script (loader = `ap_phase_d_health.actor_mean_norm`, checkpoint `model_1999.pt`).
