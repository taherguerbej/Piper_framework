# STEP86 — Session 3 COMPLETE: `wd1_wt0_seed2` (3.60 h, health clean, disjoint PASS); three seeds converge to THREE DIFFERENT heading rules with the SAME outcome ≈ 0.37 — the outcome is insensitive to the policy under this observation

**2026-09-14 20:40, `dev/hw-mainset`, HEAD `62c772abd`, nothing committed. Root `p3_results/phaseD/grid_e0_vfwindow_20260914/`
(plan pins `62c772abd`). The wrapper `relaunch.py` ran ONE `next --execute`, then the health readout, then exited — no chaining.
Descriptive only: no validation or benchmark number was produced; `validate wd1_wt0` is still one-time and still owed AFTER seeds 0/1
are retrained in this root (they were not carried over, STEP84).**

## 1. Session record

| item | value |
|---|---|
| wall | 3.60 h (16:18 → 19:54), 6.47 s/it, 3.7 env-steps/s, VRAM 0.94 GB |
| resets | 28,947 accepted of 43,046 attempts, tries max 8, 0 exhausted, 0 flagged starts |
| disjointness | benchmark ∩ train 0, validation ∩ train 0 — PASS (`stages/wd1_wt0_seed2_disjoint.log`) |
| health | `IMPLEMENTATION FLAGS: none`; report written INSIDE the root as `health_seed2.json` by the wrapper (the tool's own convention is `p3_results/phaseD/health/`; harmless — the launcher pins source files, not root contents; copy it across when convenient) |
| buckets, all 28,819 episodes | A 0.365 / B 0.083 / C 0.551, len 213 |
| buckets, last quarter (7,267) | **A 0.373** / B 0.087 / C 0.541 |
| `session_result.json` | training exit 0, health exit 0, finished 19:54:25 |
| launcher `status` | `wd1_wt0 seed2 COMPLETE`, seeds 0/1 NOT_STARTED, **next policy = `wd1_wt0_seed0`** |

## 2. Training dynamics — seed 2 is the odd one in HOW it converged, not in WHERE

| it | lr | std d0 | std d1 | entropy | reward | A (block) |
|---|---|---|---|---|---|---|
| 0 | 7.5e-4 | 1.00 | 1.01 | +2.84 | 1.21 | — |
| 100 | 2.9e-3 | 0.90 | 0.56 | +2.15 | 0.44 | 0.38 |
| 500 | 2.6e-4 | 0.66 | 0.16 | +0.58 | 0.59 | 0.38 |
| 1000 | 5.1e-5 | 0.67 | 0.035 | −0.93 | 0.48 | 0.37 |
| 1400 | **1.0e-5** | 0.70 | 0.011 | −2.01 | 0.50 | 0.37 |
| 1999 | **1.0e-5** | **0.72** | **0.003** | −3.29 | 0.68 | 0.37 |

- The adaptive-KL learning rate first touched the 1e-5 floor at iteration 95 and sat there for 19.5 % of all iterations (seeds 0/1:
  median 2.6e-4 mid-run, one dip). From ~it 1000 the actor barely moved.
- The noise collapsed on ONE raw dimension only: σ = (0.72, 0.003) vs (0.24, 0.04) and (0.23, 0.07) for seeds 0/1; σ₀ was still
  RISING in the last quarter (+0.003 / 100 it). With the normalise-raw mapping this gives a heading-dependent noise: where μ points
  along dim 0 the heading is deterministic (σ⊥ = 0.003), where it points along dim 1 the heading noise is ≈ 0.72/‖μ‖ ≈ 20°.
- `Train/mean_reward` rose in the last quarter (+0.016 / 100 it, 0.68 at the end vs 0.46–0.50 for seeds 0/1) while A did not: the
  extra is the dense term (end-vf mean 0.667 last quarter), i.e. more visibility gained per episode without more correct stops.
  Consistent with STEP82 §1 (the stop layer) and STEP85 §1a (no direction signal to convert gain into a held clear view).

## 3. The three final policies on the same 46,208 validation observation rows (seed 22345; a read, not a validation run)

Heading = atan2 of the raw mean action; 0° = orbit right (`rt`), −90° = down. Effective heading noise = |Δheading| of one Gaussian
sample of the raw action at the final σ. Bearing lock = |mean exp(i(heading − image-plane bearing angle))| (1 = locked, 0 = unrelated).

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| ‖μ‖ p50 (health tool) | 3.46 | 3.14 | 2.02 |
| heading, claim = 1 (n 20,759): mean / circ. std | **+5° / 15°** | **+72° / 68°** | **+40° / 25°** |
| heading, claim = 0 (n 25,449) | −69° / 58° | −13° / 99° | +27° / 77° |
| heading, vf_hat ≥ 0.9 LIVE | +4° / 25° | +80° / 44° | +43° / 38° |
| heading, vf_hat < 0.5 LIVE | −54° / 62° | −5° / 86° | +48° / 87° |
| heading noise p50 / p90 / p99 | 0.9° / 6.6° / 24° | 2.4° / 9.1° / 32° | 6.6° / 33° / 131° |
| sign flips (> 90°) per sample | 0.14 % | 0.13 % | 2.23 % |
| bearing lock | 0.17 | 0.07 | 0.22 |
| last-quarter A (training scenes) | 0.367 | 0.369 | 0.373 |

Reading: three seeds, three different rules — seed 0 orbits right when claimed and dives when lost; seed 1 goes up-right when
claimed with a wide spread; seed 2 holds ≈ +40° almost regardless of the confidence fields — and the outcome is the same to
within 0.6 pp on the training scenes. None keys on the bearing. This is the direct empirical form of STEP85 §1a: under this
observation the outcome is flat across the policies PPO reaches, so there was nothing for the seeds to agree on.

Script: inline in the session (loader identical to `ap_phase_d_health.actor_mean_norm`, checkpoint `model_1999.pt`); the printed
"|mu| p50" of that inline run was a matrix 1-norm and is WRONG — the health tool's per-row values in the table are the ones to use.

## 4. What this licenses

- Nothing changes in the plan. The frozen order in THIS root is seed2 → seed0 → seed1 (STEP84: no carry-over), so the next
  pre-registered step is `next` → `wd1_wt0_seed0` (≈ 3.6 h), then seed1, then `validate wd1_wt0` (after the §6.1 readout is committed).
- The operator's decision on the STEP85 recommendation (finish the configuration + validate, then halt the grid as an adaptive,
  recorded decision; run the two scripted controls; pre-register Phase D′ with `occ_sector`) is open. Retraining seeds 0/1 costs
  ≈ 7.2 h and produces the like-for-like three-seed validation that closes the first configuration properly; the alternative
  (validate on the one in-root seed plus the two out-of-root seeds) would be a deviation to record.
- Hand-back line (STEP80 §4 protocol: `setsid nohup`, poll in the foreground, one Isaac process at a time; MemAvailable was 3.2 GB
  with the last run alive — the GPU is free now):
  `cd /mnt/data/isaac_so_arm101 && env -u PYTHONPATH .venv/bin/python -u /mnt/data/oscbf-piper-fork/tools/ap_phase_d_grid.py next --root p3_results/phaseD/grid_e0_vfwindow_20260914 --execute`

## 5. Retractions

None. STEP85's mid-run figures (it 1440 at 18:49, CORRECT_STOP 0.358 on the last 2000 episodes at that time) are superseded by
the final 0.373 last-quarter value above — same plateau.

## 6. Files

`grid_e0_vfwindow_20260914/{session_result.json, session.log, health_seed2.json, wd1_wt0_seed2/train/{model_2000.pt, episodes.csv, summary.json}, stages/wd1_wt0_seed2_{train,disjoint}.log}`.
