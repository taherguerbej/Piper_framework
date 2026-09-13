# STEP81 — Session 1 complete: `wd1_wt0_seed0` analysed (health clean; the policy converged to a confidence-keyed two-mode rule with no bearing dependence and no outcome change from iteration 0 to 2000)

**2026-09-13, `dev/hw-mainset`, commits `951ff45a8` (plan) → `752b28551` → `9aa03ac12` (Session 1 record). One Phase-D policy trained.
Everything in §3–§5 is DESCRIPTIVE ONLY under PHASE_B §8 "Phase D EXECUTION" item 5: nothing here changes the order, the
rewards, the PPO parameters, the seeds, I, the stop, the scorer, or whether any remaining cell runs.** The first quotable number is
the `wd1_wt0` validation median after Session 3.

## 0. Verdict, one paragraph

The run is a clean implementation: 2000 iterations, 28,892 training episodes, 29,020 accepted resets (max 4 retries), disjointness
PASS, VRAM 0.94 GB, no NaN, no std runaway, no flags in the health readout. As a learner it did nothing to the outcome: correct-stop
sits at 0.37 in every 100-iteration block from the first to the last while the exploration std fell from 0.99 to 0.24 / 0.04 and the
entropy from +2.8 to −1.8. From about iteration 1000 the sampled action is within 1–4° of the mean, so the second half of the budget
refined a fixed rule. That rule (§3) keys the heading on the policy's own confidence signals — claim, vf_hat, source, stop_hot — and
not on the target bearing (|corr| ≤ 0.08). It is one seed; Sessions 2 and 3 say whether it is the configuration.

## 1. Health (the sanctioned read; `p3_results/phaseD/health/wd1_wt0_seed0.json`)

| item | value | note |
|---|---|---|
| wall | 4.03 h, 7.24 s/it (p10/50/90 4.4 / 6.4 / 11.2 s) | F3 was 5.30 s/it; the excess is a VS Code extension host that grew to 3–4.5 GB and pinned a core (§6) |
| env-steps | 48,000 at 3.3 /s | 24 steps × 128 envs × 2000 |
| resets | 29,020 accepted of 44,141 attempts (0.657 per attempt), tries max 4, 0 exhausted | reject_hist: vf_out_of_band 8,666, target_out_of_fov 8,278, no_ray_plan 8,225, wrong_stratum 7,773, range 1,269, clearance 35 |
| start pool | vf p10/50/90 0.27 / 0.56 / 0.84; range p50 34 cm, max 79 cm; exec_frac p50 1.00 | same shape as F3's 1,485 starts |
| disjointness | benchmark ∩ train 0, validation ∩ train 0 | `stages/wd1_wt0_seed0_disjoint.log` |
| VRAM | 0.94 GB peak (torch) | |
| std final | dim 0 0.240, dim 1 0.039 | last-quarter slope −0.010 / −0.012 per 100 it (still falling, not rising) |
| actor on 46,208 validation obs rows | \|μ\| p05/50/95 0.94 / 3.46 / 5.87, \|μ\|/σ 14.4, 0 % dead-zone | flag at 20 — the cross-seed comparison number |
| learning rate | median 2.6e-4 mid-run, 1.1e-4 at the end, one dip to 1e-5 near it 1250 | normal for the adaptive-KL rule; my mid-run "collapsed" reading was print rounding (retracted, §7) |

## 2. Training dynamics (`p3_results/phaseD/health/wd1_wt0_seed0_curves.png`)

| it | std d0 | std d1 | entropy | lr | surrogate | value loss | A (block) | return (block) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.993 | 0.992 | +2.83 | 1.1e-3 | −0.007 | 0.039 | 0.380 | 0.482 |
| 500 | 0.503 | 0.225 | +0.66 | 1.7e-4 | −0.005 | 0.011 | 0.383 | 0.489 |
| 1000 | 0.377 | 0.185 | +0.17 | 1.7e-4 | −0.003 | 0.009 | 0.390 | 0.502 |
| 1500 | 0.296 | 0.099 | −0.68 | 1.7e-4 | −0.008 | 0.012 | 0.382 | 0.481 |
| 1999 | 0.240 | 0.039 | −1.85 | 1.1e-4 | −0.005 | 0.007 | 0.367 | 0.464 |

The eight 200-iteration blocks of per-episode return span 0.455–0.502 (block SE ≈ 0.02); correct-stop spans 0.352–0.390 per 100-iteration
block (SE 0.013). The surrogate stayed at −0.005 throughout: PPO kept finding advantage every update, and it never accumulated into an
outcome change. Effective angular noise of the final policy: a 1-σ sample moves the heading by 0.6° (dim 1) / 4° (dim 0), so the
last-quarter training outcomes are, to first order, the deterministic policy's outcomes on training scenes.

## 3. What the policy learned (final checkpoint on the 46,208 validation observation rows of seed 22345 — read, not a validation run)

Heading = atan2(dim 1, dim 0) of the raw mean action; 0° is the tangent frame's `rt` axis (horizontal orbit to the right of the target),
−90° is downward. Circular std over all rows 56°, so it is not a constant.

| condition | n | mean heading | circ. std | \|μ\| p50 |
|---|---|---|---|---|
| claim = 1 | 20,759 | +5° | 15° | 5.2 |
| stop_hot = 1 | 14,119 | +12° | 10° | 5.4 |
| vf_hat ≥ 0.9, LIVE | 19,135 | +4° | 25° | 5.2 |
| vf_hat 0.5–0.9, LIVE | 10,729 | −25° | 39° | 3.2 |
| vf_hat < 0.5, LIVE | 3,854 | −54° | 62° | 1.9 |
| claim = 0 | 25,449 | −69° | 58° | 2.4 |
| source BRIDGE | 5,173 | −120° | 38° | 3.1 |
| source PRIOR | 7,317 | −75° | 49° | 2.4 |

Correlation of the heading with each observation field: claim / vf_hat / c_hat / src_live / stop_hot / claim_run 0.4–0.7; **bearing_cam x, y:
0.05–0.08; range 0.06; wall_pass_ratio 0.01**. Heading minus the image-plane bearing angle: median −29°, IQR −100°…+47°, i.e. unrelated.

Reading: a confidence-keyed switch. While the target is claimed the policy orbits right at nearly full command and holds that heading
through the 10-frame stop window; when the claim is lost it swings down/back-left with a wide spread. The circle driver, for scale, starts
at the same 0° and sweeps to 172° over an episode. The policy never uses where the target is in the image. That is consistent with the
observation carrying no signal about which way is clear (the leaf is not observed; vf_hat and its history are the only proxy), and with
AP-2's finding that the budget, not the cue, bounds success.

## 4. Outcomes, descriptive (training scenes, seed 30000; sampled actions; NOT comparable to any validation or benchmark number)

Whole run: A 0.370 / B 0.082 / C 0.548 / length 212 (n 28,892). Last quarter (it ≥ 1500, ≈ deterministic): A 0.367 / B 0.081 / C 0.552 (n 7,222).
Timeouts in the last quarter end at true vf p50 0.38, and 30 % of them end below 0.1 (target driven out of view).

By start vf (last quarter) beside the circle's validation cells (384 scenes, deterministic, 22345–7 — a different pool, shown for SHAPE only):

| start vf | policy A (train, last quarter) | n | circle correct@300 (validation) | n |
|---|---|---|---|---|
| [0.2, 0.3) | 0.279 | 959 | 0.244 | 41 |
| [0.3, 0.4) | 0.284 | 967 | 0.283 | 53 |
| [0.4, 0.5) | 0.317 | 968 | 0.373 | 51 |
| [0.5, 0.6) | 0.349 | 1,109 | 0.455 | 55 |
| [0.6, 0.7) | 0.402 | 1,058 | 0.412 | 68 |
| [0.7, 0.8) | 0.434 | 1,092 | 0.407 | 59 |
| [0.8, 0.9) | 0.479 | 1,069 | **0.702** | 57 |

Both are monotone in start vf. The one bin that separates is [0.8, 0.9), where the circle's small early sweep suffices and the policy does
not match it. This is the first thing to look at in the like-for-like `wd1_wt0` validation; it is not a finding here.
By stratum (last quarter): 3-joint-wall starts A 0.410 / B 0.050; 2-joint-wall A 0.356 / B 0.093; plain A 0.360 / B 0.086.

## 5. What this does and does not license

- **Nothing changes in the grid.** No implementation flag fired; a flat curve is a result. Session 2 = `next` → `wd1_wt0_seed1`.
- The cross-seed questions Sessions 2–3 answer: does the std collapse to ~0.04 on dim 1 again by it ~1000; does the heading rule reappear
  (claimed → ≈ 0°, lost → ≈ −90°); is \|μ\|/σ ≈ 14 again; is the last-quarter A again ≈ 0.37.
- **Phase D2 candidates, recorded now so they are pre-dated, NOT applied:** (i) an occluder cue in the observation (the strongest — the policy
  found no use for bearing, and the only clear-direction information in RL_AP_OBS_SPEC_V1 is vf_hat's history); (ii) an exploration floor
  (min std or a larger entropy coefficient — half the budget ran ≈ deterministic; `entropy_coef` 0.005 did not hold it); (iii) nothing on the
  learning rate (§7). These go into a dated D2 pre-registration after the grid, whatever the grid says.

## 6. Rig note (implementation, not the run)

A VS Code extension host grew to 3–4.5 GB and pinned a CPU core for most of the session, cutting GPU utilisation to 37–56 % and pushing the
iteration time from 3.8 s to 6–11 s. Three restarts each bought ≈ 1 h. The culprit extension is NOT identified; my Copilot-index theory was
wrong (retracted). What stands: the workspace file now carries `files.watcherExclude` / `search.exclude` for `p3_results`, `logs/rsl_rl`,
`datasets`, `.venv` (inotify watches 112k → 11k) and Copilot's local index is off; the OOM preference of the host is raised above the
training run (re-apply per host: `echo 1000 > /proc/<pid>/oom_score_adj`). Before Session 2: "Developer: Show Running Extensions" to name
the offender, or restart the host at launch time. Free RAM fell to 0.8 GB at the end of Session 1; the final save still went through.

## 7. Retractions
1. "The learning rate has collapsed to near zero" (my message at ≈ 16:35): a print rounding of 2.6e-4; the median stayed 1–4e-4. Retracted at 16:41.
2. "Copilot Chat's local index is the leak" (≈ 16:30): a fresh host with the index off reached 2 GB in 90 s and 4.5 GB in 2 h. Retracted at 17:20.
3. STEP80 §0 "no Phase-D policy has been trained" — true when written; one is now trained.

## 8. Files
- Grid root (never edited by hand): `p3_results/phaseD/grid_e0/wd1_wt0_seed0/{train/, COMPLETE.json}`, `stages/wd1_wt0_seed0_{train,disjoint}.*`.
- Outside the root: `p3_results/phaseD/health/wd1_wt0_seed0.json` (readout), `…/wd1_wt0_seed0_curves.png`, `p3_results/phaseD/session_20260913-1519.log`.
- Committed: this handoff, `PROJECT_STATE_AP` (Session 1 entry), STEP80 §8. Plan pins unchanged (`951ff45a8`); `status` shows next = `wd1_wt0_seed1`.
- Owed before `validate wd1_wt0`: the §6.1 readout, built on CPU and committed first (STEP80 §5). Not started.
