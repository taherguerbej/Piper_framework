# PHASE B — PRE-REGISTRATION of the first RL result (Phase C build, Phase D sweep and confirmation)

**2026-09-13, `dev/hw-mainset`, written from the frozen Phase A results (STEP73/STEP74/F2b) BEFORE any
environment is built, before F3 reveals the training cost, and before any policy exists.**

**STATUS: FROZEN 2026-09-13 by the operator, with executor branch E0** ("freeze Phase B with E0 and move on to
Phase C; no more coupled-arm work for now"). §3's E1 branch is NOT taken; §1.1's rows stand as the comparators; §9 item 5
is void. From here nothing below changes except through a dated amendment (§8) that names what it replaces.

Sources: `AP_PLAN_SHARPENED_2026-09-12.md` (rev 2, frozen roadmap), `PREREG_phaseA_cells_2026-09-13.md`,
HANDOFF_STEP69/71/73/74, `p3_results/phaseA/{F1,F2,F2b,F5,A2,A4,A5}`, `AP_EPISODE_CONTRACT_first_stop_v1.json`,
`scripts/rsl_rl/rl_ap_obs_spec_v1.py`, `LITERATURE_AP.md` §3. The Stage-1 prompts of 2026-09-09
(`STAGE1_PROMPT`, `PROMPT_A_stage1_prereg_task`) are superseded by this document where they differ (their
non-inferiority-vs-D4 framing was retired by the plan's §1; their loophole clause, STALL disposition and
observation-shift flags are kept verbatim below).

---

## 0. Operator decisions taken 2026-09-13 (recorded, not re-opened here)

| id | decision |
|---|---|
| G1 | the superiority gates are the **blind circle AND the random-direction driver**, each on its own paired Tango interval; **D4/memory and oracle are privileged reference rows only, never gates**. (STEP74 §0/§4 mis-stated G1 as "memory AND circle"; corrected in STEP74 rev 2 and here.) |
| O1 | `FRAME_STACK = 4`, frozen. |
| A4 | not re-opened; the true-target tangent frame stays with the **privileged-pointing caveat**; the failure mechanism is on record (STEP74 §2.1). |
| O3/F2 | resolved by F2b (§2.4): the benchmark contains sphere-surface penetration. The executor decision that follows is the ONE item this document leaves to the operator (§3). |
| endpoint | `first_stop_v1` unchanged (SHA-256 `7bb926…caa2d`). F5's 20/30 mm bars are downstream proxies for the later usable-view / v5-R validation, not gates here. |

---

## 1. The claim, as it will be tested

> A policy acting on **target observations** (`RL_AP_OBS_SPEC_V1`, deployable) improves active viewpoint recovery over
> **undirected exploration**, under the frozen `first_stop_v1` endpoint, on the frozen Stage-0b `k1_mixed` pool, through the
> executor contract that is in force when the comparators are measured.

| element | value |
|---|---|
| primary endpoint | `correct_stop_at_300` under `first_stop_v1` (stop scored at s_(k−1); A/B/C buckets; B terminal) |
| unit of analysis | two levels: each **training seed is one policy replicate**; within a replicate the paired unit is the **scene** (384 = 3 scene seeds × 128) |
| comparators (gates) | circle (persistent deterministic sweep, P1's Exhaustive analogue) and random-direction (per-step resample, P2/P4 convention), same scenes, same executor, same stop, same perception |
| reference rows (never gates) | D4 memory (privileged vf), oracle |
| statistic | paired per-scene risk difference, **Tango 95 % score interval**, Nam one-sided score test; `phasea_score_cells.py pair` (fingerprint-guarded, repeats never pooled) |
| claim rule (G1) | **for EVERY pre-registered training seed**, the Tango lower limit of (policy − circle) > 0 **and** of (policy − random) > 0 on correct-stop@300. A conjunction of two one-sided tests at α = 0.025 each; no multiplicity correction |
| noise floor | the A/A band on this pool, **±2.914 pp / ±3.73 envs per 128-scene pair, per-scene flip probability ≤ 2.313 %** (A2, STEP74 §3). Any per-seed difference inside it is noise whatever its sign; it does not replace the Tango rule, it bounds what the rule can mean |
| replicates | **3 training seeds minimum** (P7's floor); 5 if F3 permits (§5.3). Reported per seed with the median and the range; median ± SE only at ≥ 5 |

**Scope statement that travels with the claim.** Correct-stop is an image-appearance criterion at a deployable stop
(P1's Search category). Pointing geometry is privileged (the executor's tangent frame is built on the true target
direction; A4 showed the student's direction fails the 6° bar on 5.6–7.8 % of LIVE driving rows). Range in the
executor is privileged. The stop, the perception and the observation are deployable.

### 1.1 The frozen comparator rows (executor E0 = the (o) OSC/CBF with no inter-arm term; true-target frame)

| row | correct-stop@300 (of 384) | per seed 12345/12346/12347 | true-CLEAR@300 | source |
|---|---|---|---|---|
| circle (gate) | **149** | 43 / 56 / 50 | 210 | STEP69, `stage0b/k1_mixed` |
| random-direction (gate) | **131** | 35 / 45 / 51 | 179 | STEP74 A5, `phaseA/a5_random` |
| D4 memory (reference) | 178 | 53 / 66 / 59 | 264 | STEP69 |
| oracle (reference) | 170 | 57 / 55 / 58 | 260 | STEP69 |

Paired, 384 scenes, Tango 95 %: memory − circle +7.55 pp [+3.69, +11.66]; random − circle −4.69 pp [−8.58, −0.97];
random − memory −12.2 pp [−16.6, −8.2]; oracle − memory −2.08 pp [−6.21, +1.98] (inside the A/A band; unresolvable).
**These rows are valid only under E0. If §3 adopts E1, every row in this table is re-measured under E1 before the
freeze and this table is replaced by amendment; the rules of this document do not change.**

### 1.2 Seed namespaces (three, never equal)

| namespace | values | use |
|---|---|---|
| `scene_seed` (benchmark) | 12345, 12346, 12347 | the frozen 384; evaluation only; **no policy sees these scenes before its single confirmatory run** |
| `scene_seed` (validation) | **22345, 22346, 22347** | 384 validation scenes, same sampler and flags; selection only (§5.4). Disjointness from the benchmark is asserted by scene fingerprint (`report_ap_paired_stats.scene_fingerprint`) in a Phase C test, not assumed |
| `train_scene_seed` | `30000 + 7·training_seed + 1000·k` for reset batch k | training resets draw from the same sampler; never in the two sets above (asserted by the same test on a sample of training resets) |
| `driver_rng_seed` (random driver) | `SeedSequence([scene_seed, 5151, env_id])` | fixed by A5; one realisation per scene |
| `training_seed` | **0, 1, 2** (4, 5 if F3 permits) | PPO / network init / rollout sampling; bit-deterministic on this rig at fixed N (v5-S precedent) |

---

## 2. What Phase A fixed and how it enters (numbers frozen; readings pre-declared)

### 2.1 Observation — A1 accepted
`RL_AP_OBS_SPEC_V1`, 17 dims per step (bearing_cam 3, range_norm, c_hat, claim, vf_hat, claim_run_norm, latched,
wall_pass_ratio, last_action 2, src one-hot 3, stop_hot, stop_run_norm), **× FRAME_STACK 4 = 68-D actor input**, same-row
alignment, live-loop equivalence PASS on 4 cells (STEP74). `PRIVILEGED_DENYLIST` is enforced by the contract test on a
training cell (`test_obs_v1_equivalence.py`; the ast scan covers the online assembler). Frame stack at reset: the four
slots are filled with o_0 (repeat, not zeros), so the first decision sees a stationary history. o_0's one-off
(`claim = 1` with `claim_run_norm = 0`) is accepted as documented. **No proprioception is in the target observation**;
this is a known limitation of the frozen contract, listed as a post-Phase-D ablation candidate, not changed here.

### 2.2 F1 — why D4 loses CLEAR episodes: the stop's sensitivity, not time
55 D4 CLEAR-timeouts: run-broken 33, stop-blind 15, unstable 4, late-CLEAR 3. The failing conjuncts on CLEAR states are
`vf_hat > 1.036` (16 episodes), `c_hat < 0.90` (16), the 20 px border margin (10), FK-blocked (8), `vf_hat < 0.90` (4).
**Pre-declared consequence (plan D2): the time cost stays in the reward grid; the pre-registered expectation is that it
is not the winning axis, and it is the first axis dropped under the fallback rule (§5.3).** The stop is frozen; a policy
can only win by bringing perception to states the stop accepts and holding them for 10 frames.

### 2.3 F5 — localisation by view quality (downstream proxy, not a gate)
At `vf_hat ∈ [0.90, 1.036]`: median 2.6 mm, P(≤ 20 mm) 0.986; at fired (p) windows 0.9997; at `vf_hat > 1.036`: p95 444 mm,
P(≤ 20 mm) 0.749. Reported per policy at fired stops (20 mm and 30 mm bars, both), never gated.

### 2.4 F2b — the benchmark contains genuine geometric violations (operator's O3 rule fired)
From the stored joint states of BOTH arms through the actual OSCBF sphere model (`oscbf.core.manipulator.load_piper`,
17 spheres per arm, right arm `zed_mirrored=True`, Isaac base offsets; FK validated against the stored Isaac origin
distances to 4 µm on every cell):

| quantity, drive rows, 9 frozen cells | value |
|---|---|
| sphere-surface penetration (surf < 0) | **1.3–2.5 % of drive rows per cell; 2–7 envs of 128 per cell; 39 of 1,152 envs; min −4.9 cm** |
| barrier would be active (surf < 0.03) | 3.6–5.6 % of drive rows; 8–13 envs per cell |
| closest pair | **left link6 (wrist, 7.2 cm spheres) vs right link2** on ≥ 90 % of active rows; L6–R3 the rest |
| without the fictive right camera-bar spheres | penetration persists (7,714 of 8,561 rows) |
| the same in the A5 random and A4 student cells | 0.9–2.8 % of drive rows |
| the right-arm creep | **is contact**: creep begins 9–225 steps after first penetration in all 15 penetrating envs with drift > 0.005 rad, never before; deeper penetration → more creep (Spearman −0.76, p 2e-8); active-not-penetrating envs are indistinguishable from clear (p 0.17); 5 of 18 creep envs > 0.015 rad remain unexplained (`F2b/REPORT_creep.md`) |
| origin of the violation | the start sampler admits starts with the left wrist inside the right upper arm's sphere (envs 58/112/122 penetrate at step 0); the executor has no inter-arm term; Isaac resolves the contact by moving the static right arm |

**Consequence for the executor: §3.**

### 2.5 A4 — the student frame is not the executor's frame
Bar 1 FAIL (LIVE driving-row direction p95 12–36°, bar 6°), bar 4 FAIL (−2.87 pp, Tango [−5.78, −0.23]). Mechanism: LIVE
rows with ~30 px support whose bearing is off by tens of degrees, and the wrong ray keeps the view bad. Not re-opened.

---

## 3. The executor decision — DECIDED: E0 (operator, 2026-09-13). Kept as written for the record; E1 is not taken.

The operator's rule (2026-09-13): the coupled inter-arm OSCBF enters the core RL executor only if the benchmark contains
genuine geometric violations. F2b says it does (§2.4). Two branches, both pre-registered; the operator picks one at the
freeze:

| branch | executor | what changes | cost before Phase C |
|---|---|---|---|
| **E0** — keep the frozen executor | (o) OSC/CBF, no inter-arm term | nothing; the penetration is recorded as a benchmark defect (1.3–2.5 % of drive rows, 2–7 envs per cell); every policy's penetration and creep are reported beside the comparators' (§6.3); a policy is **flagged** if its penetration rows exceed 2× the circle's on the same scenes | none |
| **E1** — minimal inter-arm term (recommended) | (o) + one CBF row on the LEFT arm: h = min over the 17 × 17 sphere pairs of (d − rL − rR) − 0.03 against the **static** right arm's spheres; the same sphere model, same margin, same α as the coupled config | the left arm can no longer reach the right arm; all four comparator rows, the A/A control and F2b are **re-measured under E1** and §1.1 is replaced by amendment; the fully coupled executor with a yielding right arm stays Phase E | the CBF row (the sphere FK is 6 rigid transforms; jax is not in the Isaac venv, so it is ported to torch and checked against `load_piper` to 1e-6 on 4,096 configs), then 12 cells + 3 A/A ≈ 25 min GPU, no training |

**Why E1 is recommended.** Under E0, Isaac's self-collision is ON, the reward does not see the right arm, and a policy
that learns to push the right arm out of its own way is rewarded for it; that policy transfers to the hardware as a
collision. Under E1 the comparators, the A/A band and the policy share one executor that cannot reach the right arm, and
the claim stays one-axis (information). E1 is not the coupled executor: the right arm stays static and never yields.

**What does not change under either branch.** The stop, the perception, the observation contract, the reward grid, the
scene pools, the statistic, the readings.

---

## 4. The environment contract (Phase C builds exactly this; a build that differs is a deviation, recorded)

| element | frozen value |
|---|---|
| task | K = 1 leaf, `--leaf-place ray --ray-band train [0.20, 0.90)`, `--reset-mode direct --start-strata 0.15 0.15 0.70`, right arm static at REST with the compensated command, `--kp 1.0 --wmax 0.12 --supersample 4 --range-barrier 0.05 --j6 free --amplitude 0.30 --wall-aware` — the `run_stage0b_mixed.sh` stack verbatim |
| clock / horizon | 300 control transitions (30 Hz); `--ap2-horizon 150` reported |
| observation | §2.1; assembled ONLINE by `ObsV1Online`; `test_obs_v1_equivalence.py` must PASS on a training-mode cell before the first policy |
| action | **2-D tangent command a ∈ [−1, 1]², emitted as the unit direction a/‖a‖ at the fixed amplitude A = 0.30 · V_MAX — identical action semantics to every scripted comparator** (a ‖a‖ < 0.05 keeps the previous direction, as the drivers' stuck rule keeps theirs). Magnitude control is NOT in this experiment (it would be a second axis against the comparators); it is registered as the first Phase-D follow-up |
| executor | E0 or E1 per §3; the joint-rate CBF and the wall-aware projection unchanged; `wall_pass_ratio` logged |
| stop | the frozen (p): `claim` gate, `vf_hat ∈ [0.90, 1.036]`, hold 10; **terminates every row, policy rows included** |
| termination | A CORRECT_STOP (stop fires and true vf at s_(k−1) ≥ 0.90), B FALSE_STOP (stop fires, true vf < 0.90; terminal), C TIMEOUT (300 transitions, no stop). STALL is DROPPED as bucket and reward (v0 could not fire; STEP66); the diagnostic (cmd > 10 mm/s and exec < 2 mm/s) is logged only |
| resets | asynchronous per env at termination; the next scene from `train_scene_seed`; the frame stack refilled with the new o_0 |
| critic (scaffolded) | actor input + privileged group: true vf, true bearing (camera frame, 3), true range, `stop_hot` computed on true vf, the executor's inter-arm surface clearance (E1 only). Asymmetric actor–critic as in v5-S (`obs_groups`) |
| the loophole clause (verbatim from PROMPT_A item 4) | **privileged true vf MAY shape the reward and MAY appear in the critic; the policy may NEVER terminate on it. (p) remains the stop in EVERY row.** |
| PPO | `DualPiperV5SStandardPPORunnerCfg` verbatim except `experiment_name` and `max_iterations`: 24 steps/env, γ 0.99, λ 0.95, entropy 0.005, lr 5e-4 adaptive at KL 0.01, clip 0.2, 5 epochs / 4 minibatches, MLP [256, 128] ELU, init noise 1.0, `clip_actions = 1.0`; N = 128 envs (the VRAM ceiling with the renderer, STEP36) |
| training length | **one number I, fixed by F3 before the first grid policy and identical for every grid cell**: the largest multiple of 100 iterations such that one policy-seed runs in ≤ 3 h wall-clock at N = 128, with I ≥ 400; the checkpoint used everywhere is the FINAL iteration (no per-checkpoint selection) |
| per-dim std logging | on (`rsl_rl_patches`), the clipped-dim noise runaway is watched, `RSL_RL_STD_CEILING` off |

---

## 5. The reward grid, the sweep, the selection

### 5.1 Reward (per control transition; privileged vf allowed here, never in the actor input)

| term | definition | grid values |
|---|---|---|
| terminal | +1 at A (correct stop); 0 at B (false stop, **neutral** — pinned, not swept: 78 % of false stops fire within 0.05 of true CLEAR, STEP65 C; a penalty trains the policy away from approaching CLEAR); 0 at C | pinned |
| dense visibility | `w_dense · (vf_true(s_k) − vf_true(s_(k−1)))`, telescoping (an episode from 0.3 to 0.9 sums to 0.6 · w_dense) | **w_dense ∈ {0, 1.0, 5.0}** (P7's warning: the dense term is swept INCLUDING zero and the sweep is reported, not only its winner) |
| time cost | `−w_time` per transition until termination | **w_time ∈ {0, 1/300}** (a full budget costs exactly the terminal reward) |
| action / motion cost | none (the executor bounds the motion; `action_l2` cannot see a post-clamp runaway, memory) | pinned |
| inter-arm | none in the reward under either branch (E1 makes it infeasible; E0 reports it) | pinned |

Grid = 3 × 2 = **6 configurations × 3 seeds = 18 policies** (plan D5). Every one of the 18 is reported on validation.

### 5.2 F3 (the first Phase C measurement, one policy)
Config (w_dense 1.0, w_time 0), training_seed 0, N = 128: wall-clock per 100 iterations, VRAM, env-steps per second,
and the learning curve. F3 fixes I (§4) and decides §5.3. F3's policy is discarded (it is not seed 0 of the grid; the
grid re-trains from scratch at the fixed I so that every cell has the same budget).

### 5.3 The fallback reduction rule (decided now, so the grid is never cut to fit a result)
If 18 policies at I exceed the budget the operator sets at the freeze (proposed: 60 h GPU for the whole grid):
1. drop the time-cost axis first (`w_time = 0` only) → 9 policies (F1: time is not the lever);
2. then drop `w_dense = 5.0` → 6 policies (P7's caution against a large dense term);
3. seeds are never reduced below 3. If 6 policies still do not fit, Phase D does not run at this I and the operator
   re-scopes (a smaller I is a new pre-registration item, not a silent change).
If F3 permits ≥ 5 seeds within the same budget, seeds 3 and 4 are added to every cell of the grid that runs (not only to
the winner).

### 5.4 Selection (validation only; the benchmark is never used for selection)
- Every grid policy is evaluated ONCE on the 384 validation scenes (`scene_seed` 22345/6/7), deterministic action (the
  mean), the same harness and scorer as the benchmark (`ap1_osc.py --driver policy`, `phasea_score_cells.py score`).
- Config score = **median over its training seeds of correct-stop@300 on validation**. Winner = argmax; ties broken
  toward smaller `w_dense`, then `w_time = 0`.
- The winner's seeds (all of them; no seed is dropped) run ONCE on the benchmark. A/A control: seed 0 of the winner is
  evaluated twice on scene seed 12345 (the policy A/A band, reported beside the driver A/A band).
- Pre-declared honesty check: if the winner's benchmark correct-stop is below its validation correct-stop by more than
  the A/A band, the selection optimism is reported with the result.

### 5.5 Circle and random are not re-tuned
Both comparators are the frozen A5/STEP69 cells (E0) or their E1 re-measurements. No comparator amplitude, stuck rule
or seed is changed to move a gate.

---

## 6. Readouts and the pre-registered readings

### 6.1 Per training seed of the winner, on the benchmark (384 scenes)
correct-stop@300 and @150, true-CLEAR@300, the four buckets A/B/C (and the STALL diagnostic count), paired 2 × 2 vs
circle, vs random, vs memory, vs oracle with Tango 95 % and the exact McNemar p (`phasea_score_cells.py pair`), the
per-seed A/A band, localisation at fired stops (F5 bins, 20/30 mm), inter-arm surface clearance and penetration rows
(F2b script), right-arm max drift, `wall_pass_ratio` and CBF activity, the observation-shift flags (PROMPT_A item 9:
median shift > 0.10 or prevalence change > 0.10 against the k1_mixed reference regenerated by `stage0_obs_table.py`;
reported, never gating), wall-clock.

### 6.2 The five readings (fixed now)
1. **Every seed clears both gates** (Tango lower limit > 0 vs circle AND vs random) → the claim is accepted as stated
   in §1, with the privileged-pointing caveat. Report the median and range of the effect over seeds.
2. **Some seed fails a gate** → the claim is NOT accepted. Report which seeds and which gate; no re-training, no added
   seeds to rescue it (a larger replicate set is a new pre-registration).
3. **Every seed beats random but not circle** (or the converse) → the conjunction fails; report it as "beats the
   stochastic (deterministic) undirected sweep only". This is not a partial acceptance.
4. **The policy A/A band exceeds the driver A/A band (±2.914 pp)** → the policy is less reproducible than the drivers
   at evaluation; the gates are still read as written, and the band is reported with them.
5. **Any per-seed difference inside ±2.914 pp**, whatever its sign or its Tango interval → reported as noise-level.

### 6.3 Reported beside the result, never gating
- The full 18-policy validation table (the sweep), the learning curves, per-dim action std.
- Under E0: each policy's penetration rows and creep envs vs the circle's on the same scenes; the flag at 2×.
- The memory and oracle rows for reference; the oracle − D4 gap remains unresolvable at this budget (STEP71) and is not
  reinterpreted.

---

## 7. What is not in this experiment (so it cannot be added after a result)
K > 1 leaves; HIDDEN starts; the main-set student swap; hardware; any change to (p), to the perception, to the tangent
frame, to A = 0.30 or to the amplitude semantics; magnitude control of the action; proprioception in the actor input;
recurrence; the coupled executor with a yielding right arm (Phase E); the usable-view objective (plan §9, deferred);
a support gate on the student's direction source (A4 follow-up, not opened).

## 8. Deviations and amendments
Any change after the freeze is a dated amendment appended here, naming the section it replaces and whether any cell
had run. A result read before its amendment is reported under the rule that was in force when it was read.

- **2026-09-13 (Phase C build, before any grid policy) — §1.2 `train_scene_seed`.** The formula `30000 + 7·training_seed + 1000·k`
  described a per-batch reseed that the sampler does not have: the scene streams are per-env `SeedSequence([cfg.seed, 4243|4244, env])`
  streams that ADVANCE at every asynchronous reset. Implemented as `cfg.seed = 30000 + 7·training_seed` (train_ap.py); disjointness
  from the benchmark and validation pools is asserted by `test_ap_scene_disjoint.py` on every accepted training start (PASS on F3:
  1,485 starts, 0 overlap). Mechanism replaced, guarantee kept.
- **2026-09-13 — §1.2 / §5.4, a benchmark exposure.** The F3 timing policy (100 iterations, discarded by §5.2's rule) was evaluated
  ONCE on benchmark scene seed 12345 (`p3_results/phaseC/policy_f3_seed12345`) as the evaluation-path check (actor-on-logged-
  observations equals executed actions, max 6e-6). No selection was made on it and the policy does not enter the grid, but the
  benchmark scenes were run under a policy before the confirmatory run. Rule from here: path checks and every pre-confirmatory
  evaluation use the VALIDATION scenes (22345-7) only.
- **2026-09-13 — §4 training length I, from F3.** 5.30 s/iteration at N = 128 (24 steps/env/iteration), 0.94 GB VRAM, 4.5 env-
  steps/s wall (~1 reset per 2.5 env-steps, each with renders). The rule (≤ 3 h per policy-seed, ≥ 400, multiple of 100) gives
  **I = 2000** (2000 × 5.30 s = 2.94 h). The full 18-policy grid is 53 h GPU, inside the 60 h budget proposed in §5.3; the operator
  confirms the budget (or sets a smaller one, which triggers §5.3's reduction order) before the grid launches.

- **2026-09-13 (after the Phase C build, BEFORE any grid policy and before the confirmation checks) — five amendments from the source-level
  design audit `oscbf-piper-fork/PHASE_C_ENV_DESIGN_AUDIT_2026-09-13.md`, decided by the operator ("normalise-raw, a shared finite-checked
  action mapper, C as a true terminal without bootstrapping, seed and diagnostic fixes, abort on exhausted reset retries; E0, observations,
  stop rule, reward grid and amplitude unchanged").**
  1. **§4 action row and §4 PPO row (replaces "a ∈ [−1, 1]²" and the effect of `clip_actions = 1.0`).** The actor's raw 2-D output a is
     mapped to the unit tangent direction a/‖a‖ WITHOUT clipping; ‖a‖ ≤ 0.05 keeps the previous direction; non-finite a is a fault.
     `clip_actions = 1.0` stays in the PPO cfg verbatim but is inert on this path (no `RslRlVecEnvWrapper`) and is recorded as inert.
     Reason: clipping a direction vector first compresses every heading with ‖a‖ > 1 toward the diagonals ([2, 1] → 26.6° raw, 45°
     clipped); unclipped, the heading is exactly atan2(a) and ‖μ‖ is the policy's own precision knob. ONE function,
     `scripts/rsl_rl/ap_rl_action.direction_from_action`, is called by training (`ap_rl_env.step`), evaluation
     (`ap1_osc.py --driver policy`) and the path check; `test_ap_rl_action.py` asserts this by source scan. The F3 policy and its
     benchmark-seed path check were produced under the numerically identical private mapping (atan2 of the raw output) and are
     unaffected; the F3 policy stays discarded.
  2. **§4 termination row (replaces STEP76 §1's "`time_outs` = bucket C").** A, B and C are all TRUE terminals for the learner: the
     VecEnv returns `time_outs` all-False, so rsl_rl (`ppo.py:161-164`) never adds γ·V(s_299) to the budget's last transition. The
     budget is part of the task (the endpoint is correct-stop@300), not an artificial truncation. Magnitude, for the record: with γ = 0.99,
     γ^300 = 0.049 and a time-unaware actor, the two learning targets differ little for the policy; the choice is one of consistency
     with the registered objective. No policy had been trained under the previous setting except F3 (discarded).
  3. **§1.2 `training_seed` (implementation).** The env re-seeds torch with the scene seed during construction and its resets consume the
     global streams, so the actor initialisation depended on the scene seed and the reset workload. `train_ap.py` now calls
     `ap_rl_action.seed_policy_init(training_seed)` immediately before the runner is built; `test_ap_rl_action.py` asserts identical
     initial weights across scene seeds/workloads and distinct weights across training seeds. The per-env scene streams keep
     `cfg.seed = 30000 + 7·training_seed`; the torch global stream that later resets and PPO sampling share is seeded by
     `training_seed` from that point (v5-S's IsaacLab path had the same entanglement; replicates were always distinct and deterministic).
  4. **§4 resets (replaces "flag and admit").** An exhausted retry budget (20 tries) ABORTS the run with a `RuntimeError` naming the envs
     and the rejection reasons; it is never admitted as a start. F3: 0 of 1,485 resets reached the budget (mean 1.48 tries).
  5. **Diagnostics (no contract change).** The executor's per-step wall trace is off in training (`ap_osc.OSC(trace=False)`; it grew
     without bound — ~0.6 GB payload + 336k tensors over a 48,000-step run); the training path asserts finite observation rows
     (`ap_rl_env._assemble_rows`); `train_ap.py` refuses a non-empty output directory. STEP76's "4.5 env-steps/s" means 4.5 VECTOR
     steps/s at N = 128 (≈ 580 transitions/s); F3's 5.30 s/iteration and I = 2000 stand as timing evidence measured on the
     pre-amendment code (the amendments do not add per-step work; the trace removal slightly reduces it).
  Confirmation after these amendments (validation seeds only): `test_ap_rl_action.py` (CPU), `ap_rl_isolation_smoke.py` (N = 8, seed
  22346: partial-reset isolation exact on the control state, forced timeout, finite assertion, retry exhaustion), the no-op gate on the
  sweep path, the policy path check and `test_obs_v1_equivalence.py` on a `--driver policy` cell at seed 22345, and `ap_rl_smoke.py`
  vs the validation circle cell at 22345 — results in `p3_results/phaseC/confirm_2026-09-13/` and HANDOFF_STEP78.
- **2026-09-13 (pre-grid; recorded BEFORE Session 1; no Phase-D policy has been trained to completion) — Phase D EXECUTION:
  one policy per operator session, a frozen order, one-time interim validation, and one recorded accident.**
  1. The grid is unchanged: `w_dense {0, 1.0, 5.0} × w_time {0, 1/300} × training seeds {0, 1, 2}` = 18 policies, I = 2000, N = 128,
     PPO §4 verbatim, executor E0. (A `5.0 → 3.0` dense amendment was drafted and WITHDRAWN the same afternoon without any cell run;
     no trace of it remains in this document; HANDOFF_STEP79 §3c.)
  2. **Training order, frozen now:** `wd1_wt0` seeds 0, 1, 2 → `wd0_wt0` 0, 1, 2 → `wd5_wt0` 0, 1, 2 → `wd1_wt1` 0, 1, 2 → `wd0_wt1` 0, 1, 2
     → `wd5_wt1` 0, 1, 2 (`wtK` = w_time 0 / 1/300). Rationale: the most plausible moderate-shaping configuration first; the unshaped
     control second so shaped-vs-unshaped exists at three seeds after six sessions; the order finishes §5.3's irreducible core
     (`wd1_wt0`, `wd0_wt0`) first, so a truncated grid degrades along the reduction path already written in §5.3.
  3. **Exactly one policy per operator session** (the rig cannot run 54 h unattended): the launcher's `next` trains the first
     NOT_STARTED policy in the frozen order (train + the scene-disjointness check), writes its `COMPLETE` marker and exits, freeing
     the GPU. An INTERRUPTED policy is never resumed or silently wiped: it shows INCOMPLETE, blocks `next`, and is restarted from
     scratch only by the explicit `restart NAME` command (its partial directory is moved aside, not deleted).
  4. **Interim validation, one-time per configuration:** once all three seeds of a configuration are COMPLETE, `validate CONFIG` runs
     each of its three policies ONCE on the 384 validation scenes (22345/6/7) with §5.4's harness and scorer, and reports the
     configuration's median correct-stop@300. **These stored cells ARE the registered §5.4 validation of those policies; they are
     never re-run** (a second `validate` of the same configuration is refused) and final selection reuses them. The interim
     median is DESCRIPTIVE ONLY: it cannot change the order, the rewards, the PPO parameters, the seeds, I, the stop, the
     scorer, or whether any remaining cell runs. All 18 policies remain mandatory and are all reported in the §6.3 table.
  5. **Training-health vs scientific result.** After each session the operator may read that policy's training diagnostics
     (A/B/C bucket fractions, episode length, throughput, reset retries, VRAM, per-dim actor std, actor mean-action norm and its
     ratio to the std — with the normalise-raw mapper a growing raw mean can make the noise irrelevant while speed stays bounded,
     the analogue of the clipped-noise runaway). An IMPLEMENTATION failure there (NaN, non-finite observation, broken action
     statistics, invalid resets, a corrupt checkpoint) may halt the grid for repair, recorded here. A RESULT ("this policy scored
     35 %") cannot.
  6. **Selection and the benchmark:** the winner is selected only after all six configurations hold their stored validation
     results, by §5.4's median rule unchanged; no benchmark policy result is generated or read before that selection.
     Building and CPU-testing the benchmark/readout code meanwhile is allowed; the §6.1 readout is committed BEFORE the first
     `validate` so its analysis choices are frozen before any validation number is seen (a later readout change is an amendment).
  7. **Code state:** every Phase-D directory refers to one commit: the launcher, tests, handoffs and scripts are committed first and
     `plan.json` records that commit SHA plus the hashes of every pinned file; `prepare` refuses a dirty pinned tree.
  8. **Recorded accident (a post-freeze deviation, §8's own rule):** on 2026-09-13 at about 14:41 the operator launched the then-prepared
     continuous grid; `circle_geometry` ran and `wd0_wt0_seed0` trained for 95 iterations before the run was destroyed at 14:44 by an
     un-gated delete of the plan root (mine; HANDOFF_STEP79 §3b). **No training metric, checkpoint or result of that run was read or
     used** (the first checkpoint would have been iteration 100). `wd0_wt0_seed0` will be trained from scratch at its position in the
     order above (session 4).

## 9. Phase C deliverables that this document requires (build list, no learning)
1. The registered task (`Isaac-Dual-Piper-AP-v1`), its env cfg, the PPO runner cfg (§4), `--driver policy` in
   `ap1_osc.py` sharing the executor and stop with the scripted drivers.
2. `ObsV1Online` as the ObsTerm; the frame-stack wrapper; the contract test PASS on a training-mode cell; the
   privileged-read ast scan PASS.
3. Termination A/B/C as episode terminations; async resets; the s_0 ownership and s_300 stop-before-timeout tests.
4. The three-namespace seeding and the fingerprint disjointness test (benchmark / validation / training).
5. Under E1: the torch sphere-clearance CBF row, its check against `load_piper`, the no-op gate on the sweep path, the
   re-measured comparator rows, the A/A control and F2b under E1, then the §1.1 amendment.
6. F3, then I fixed, then the grid.
