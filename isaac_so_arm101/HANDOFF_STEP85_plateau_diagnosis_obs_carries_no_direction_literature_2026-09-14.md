# STEP85 — Why `wd1_wt0` plateaus at A ≈ 0.37: the actor's observation carries no readable direction signal (measured on the stored cells); the literature says the same; recommendation = finish the pre-registered `validate`, then HALT the grid (adaptive, recorded) and open Phase D′ with a deployable occluder cue

**2026-09-14 evening, `dev/hw-mainset`, HEAD `62c772abd` (nothing committed here). Trigger: the operator asked how to deal
with the plateau, where exactly the problem is, and what the literature offers. Session 3 (`wd1_wt0_seed2`) was RUNNING
throughout (it 1440/2000 at 18:49, ETA ≈ 19:48); the grid root was not touched. One new CPU script, no GPU cell.**

## 0. Verdict, one paragraph

Three seeds of `wd1_wt0` sit at correct-stop 0.370 / 0.376 / 0.358–0.377 (seed 2 interim, descriptive) flat from iteration 0
to 2000, in the same spot as the random-direction row (131/384 = 0.341) and below the blind circle (149/384 = 0.388). STEP81
showed the converged rule uses the confidence fields and not the bearing. This step shows WHY that is the best rule available:
the only "which way is clear" signal in `RL_AP_OBS_SPEC_V1` is the history of `vf_hat`, and on the stored k1_mixed cells the
per-step `vf_hat` change is **7.4× the per-step true-vf change** (noise over signal), the sign of the change over the 4-frame
stack agrees with the truth on **0.68** (corr **0.05**), and the memory driver's own 30-step gradient rule, run on `vf_hat`
instead of true vf, points within 45° of the true gradient on **0.27** of rows (median error 70°; 90° is random). So the
gradient the +7.6 pp privileged driver ascends is not observable through the actor's inputs, a policy over these inputs has
nothing to key a heading on except confidence, and the plateau is the optimum of the contract, not an optimisation failure.
The reward grid varies weights on that same observation; it cannot change this. The one deployable direction cue the project
built (`occ_sector`, STEP52 (g)) was excluded in STEP53 with the explicit clause "revisit only if Stage 1's ablation shows
recovery is direction-starved" — STEP81 is that showing.

## 1. Where exactly the problem is (three layers, in order of size)

### 1a. PRIMARY — the observation (measured here, `p3_results/phaseD/analysis/vfhat_gradient_readability.json`)

Script `scripts/rsl_rl/phased_vfhat_gradient_readability.py`, on the nine registered comparator cells
(`stage0b/k1_mixed/{circle,memory,oracle}_seed1234{5,6,7}`), driving LIVE rows only (`amp > 0`, `src == LIVE` both frames).

| quantity | circle 12345 / 46 / 47 | memory 12345 / 46 / 47 | oracle 12345 / 46 / 47 |
|---|---|---|---|
| per-step \|Δvf_true\| p50 | 0.0024 / 0.0024 / 0.0020 | 0.0022 / 0.0024 / 0.0019 | 0.0023 / 0.0022 / 0.0020 |
| per-step \|Δvf_hat\| p50 | 0.0149 / 0.0162 / 0.0172 | 0.0149 / 0.0161 / 0.0176 | 0.0145 / 0.0162 / 0.0179 |
| lag 4 (= FRAME_STACK, 133 ms, 1.9 mm of arc): sign agreement / corr | 0.677 / 0.050 · 0.693 / 0.015 · 0.659 / 0.059 | 0.685 / 0.032 · 0.681 / 0.027 · 0.666 / 0.066 | 0.676 / 0.065 · 0.683 / 0.022 · 0.673 / 0.075 |
| lag 30 (= `--mem-window`, 1 s, 14 mm): sign agreement | 0.802 / 0.801 / 0.804 | 0.819 / 0.804 / 0.817 | 0.820 / 0.815 / 0.823 |
| 30-step LSQ gradient on vf_hat vs on true vf: within 45° / p50 error | 0.296 / 68° · 0.276 / 70° · 0.265 / 71° | 0.293 / 68° · 0.264 / 71° · 0.249 / 73° | 0.287 / 68° · 0.263 / 71° · 0.254 / 70° |

Pooled over cells: noise/signal 7.4, lag-4 sign agreement 0.677, lag-4 corr 0.046, lag-30 sign agreement 0.812, LSQ-30 within
45° 0.272. Where the true vf moves by > 0.02 in a step (a leaf edge crossing), `vf_hat` does track the sign (0.83–0.87) — big
events are visible, the fine gradient is not. `bearing_cam` says where the TARGET is, not where the occluder is; `range`,
`wall_pass_ratio`, the source flags and the counters carry no direction either. Consequence: the information the policy would
need for gradient ascent (what D4 does with true vf for +7.6 pp) is absent from o⁻ at the policy's speed and window, and the
critic's privileged inputs cannot put it there (asymmetric AC improves the value target, not what the actor can condition on).

A memory driver on `vf_hat` (the deployable D4) has NEVER been run — every "deployable" row so far drives on privileged vf
(STEP58 qualification). The 0.27 figure predicts it lands near circle/random; it is the cheapest confirmation (§4, control ii).

### 1b. SECONDARY — the ceiling of the contract (STEP82, unchanged)

300 decisions = 10 s = 14 cm of arc; 26–37 % of scenes never reach a true-clear view even for the oracle; 15 % reach one and the
stop never fires; false stops 9–13 % are boundary cases. Best measured driver +7.6 pp over circle (≈ 2.6 A/A bands). A perfect
driver on this contract is bounded well below 0.65. No Phase D axis touches this.

### 1c. TERTIARY — the optimiser (would matter only after 1a is fixed)

- **Exploration loophole in normalise-raw.** The action is `a/‖a‖`; the Gaussian entropy bonus acts on log σ of the RAW `a`, but
  the heading noise is ≈ σ⊥/‖μ‖. Both seeds grew ‖μ‖ to p50 3.46 / 3.14 (p95 5.9 / 6.0, max 8.2 / 10.6) while σ fell to
  (0.240, 0.039) / (0.231, 0.067): heading noise ≈ 0.6–4°, at zero entropy cost. `entropy_coef` cannot hold heading exploration
  under this parametrisation; the |μ|/σ flag (14.4 / 13.6, bar 20) watches the runaway analogue, not this collapse.
- **Signal scale.** +1 terminal at γ = 0.99 is worth 0.12 at decision 0 of a median (212-step) episode; the dense term is
  per-step 0.0024 (median) × w_dense — telescoping, so it is a per-episode +0.105 on average with per-step SNR that the policy
  can only exploit if it can predict Δvf from o⁻, which 1a says it cannot.
- PPO on-policy with a 4-frame window is the configuration the APPLE authors could not make learn active perception (§3).

## 2. What the grid can and cannot answer now

The remaining 15 policies (`wd0_wt0`, `wd5_wt0`, `wd1_wt1`, `wd0_wt1`, `wd5_wt1`, ≈ 45 h) vary w_dense ∈ {0, 1, 5} and
w_time ∈ {0, 1/300} on the SAME 17-D observation. Scaling w_dense scales signal and its unobservability together; w_time
adds a constant per-step cost that only re-weights stopping earlier (B is neutral). Neither adds a bit of direction information.
Expected outcome: A within the ±2.9 pp band of 0.37 for every cell. The one cell with a distinct question is `wd0_wt0`
(sparse only: does the dense term hurt?); it is cheap (≈ 9 h) if the operator wants that control on the record.

## 3. Literature (what was read, and how far it was verified)

| work | what they had that we do not | evidence level |
|---|---|---|
| Cheng, Agarwal, Fragkiadaki, *RL of Active Vision for Manipulating Objects under Occlusions*, CoRL 2018 (PMLR 87:422–431) | the EYE actor takes a 64-D CNN embedding of the full RGB frame (occluders included) plus an amodal-box detector; learned camera 71.0 ± 2.2 % vs random camera 55.7 ± 5.7 % vs static 55.8 ± 6.6 % (Table 1); an auxiliary visibility reward did NOT help (68.4 %); could not learn from scratch with distractors — curriculum from distractor-free scenes | full text read (pdftotext) |
| Radmard, Meger, Little, Croft, *Resolving Occlusion in Active Visual Target Search of High-Dimensional Robotic Systems*, IEEE T-RO 34(3) 2018 | eye-in-hand target search that "looks behind" an occluder: particle-filter target belief + an explicit map of the OCCLUDER BOUNDARIES to compute occlusion-clearing motions; cost = info gain − action cost | abstract + search summary only |
| *Observe Then Act* (arXiv 2409.14891) | the NBV policy observes a 16³ voxel occupancy grid (occluders are in it); reward = occupancy-entropy reduction (a deployable information gain) + task; 30 demos + few-shot DQN; 76 % vs random viewpoint 4 % | HTML read via fetch summary |
| Hu et al., *Privileged Sensing Scaffolds RL* (ICLR 2024) and *Real-World RL of Active Perception Behaviors* / AAWR (NeurIPS 2025, arXiv 2512.01188) — the vocabulary `RL_AP_OBS_SPEC_V1` already uses | privileged critic + advantage-weighted regression from a few demonstrations and a coarse initial policy, instead of on-policy RL from scratch; 8 tasks, 3 robots | abstract |
| APPLE, *Toward General Active Perception via RL* (arXiv 2505.06182) | transformer over the full observation HISTORY; off-policy (SAC/CrossQ); they could not get REINFORCE/PPO to learn; random-action baseline 68–74 % shows what perception alone gives | HTML read via fetch summary |
| *Beyond Distributions: Geometric Action Control* (arXiv 2511.08234, ICLR 2026) | unit-direction + concentration parametrisation of directional actions, vMF-like without Bessel functions — the fix for §1c's loophole | search summary |
| occlusion-responsive visual tracking for redundant manipulators (arXiv 2311.03029); visibility + safety CBFs (arXiv 2411.01321) | occlusion avoidance as a term of the OSC/CBF executor — a scripted alternative on the executor side | search summary |
| the 2024–25 imitation line: Vision in Action (2506.15666), ActiveUMI (2510.01607), AV-ALOHA (2409.17435), EgoMI (2511.00153) | active-vision behaviours learned from human demonstrations; nobody trains a wrist-camera occlusion-clearing policy by on-policy RL on a summary vector | search summary |

Common thread: every working learned viewpoint policy OBSERVES the occluder (image embedding, voxel grid, occluder-boundary
map) or is initialised from demonstrations; a visibility-only reward on top of an occluder-blind observation did not produce
the behaviour in the one paper that tested exactly that (Cheng 2018, `cam-active-abstr-aux`).

## 4. Recommendation (decision, not applied)

1. **Let Session 3 finish (≈ 19:48), commit the §6.1 readout, run the one-time `validate wd1_wt0`.** That is the
   pre-registered result of the first configuration (paired Tango vs circle and random on 22345–7) and closes the question
   the plan asked, with three seeds.
2. **Then HALT the grid as an ADAPTIVE decision, recorded in PHASE_B §8** — on the structural finding of §1a, not on a number.
   Optionally keep `wd0_wt0` (≈ 9 h) as the sparse control for the record. Do not run the other 12.
3. **Two scripted controls BEFORE any Phase D′ training, validation pool only, paired Tango (each ≈ 1–2 min GPU per cell ×
   3 seeds):**
   (i) an `occmap` driver: heading = the sector opposite the occluding mass in `occ_sector`, emitted only when 5–20 occluding
   pixels are found (STEP53's "gated map", 0.73 / 0.92 same-sector / neighbour there), else hold the circle heading — deployable;
   (ii) the memory driver on `vf_hat` (`--driver memory` fed `vf_hat` instead of `LOG["vf"]`) — the deployable D4 that has never
   been run. If (i) beats circle by more than a band the cue carries recoverable information and RL has something to learn;
   if neither does, a learned policy on any function of the current adapter outputs will not either, and the next lever is the
   image itself (a small CNN on the student's red mask + depth) or the executor (§3, CBF row).
4. **Phase D′ pre-registration (only if 3(i) passes):** `occ_sector` normalised by `n_fp_hat` (8-D) + `occ_n/n_fp_hat` (1-D)
   into the actor observation; memory ≥ the driver's window (strided stack over 1 s, or rsl_rl's `ActorCriticRecurrent`);
   heading parametrised as an angle with additive noise (or GAC-style direction + concentration) so the entropy bonus acts in
   heading space; γ 0.995 or an undiscounted terminal. Same comparators, same statistic, same G1. A privileged teacher
   (memory/planner) distilled by DAgger into the same o⁻ is the cheaper existence test — if imitation cannot reproduce the
   teacher's heading from o⁻, the information is not there, PPO or not.
5. Contract v2 (budget: horizon ×2 / amplitude ×2, paired) and the stop layer (deployable discriminator for the §1b upper-gate
   population) stay separate, as STEP82 §6 has them.

## 5. What this does not claim

- No validation or benchmark number was produced or read; seed 2's interim A is descriptive.
- §1a is a readability audit of `vf_hat` against true vf on the comparator rows (their trajectories), not on the policy's own
  rollouts — the policy's rows would show the same adapter noise, since the adapter is the same, but that is inference.
- The `occ_sector` map failed its 0.85 SENSOR bar (STEP53 §7); §4.3(i) tests it as a DRIVER cue, which is a different question.
- Literature rows marked "search summary" were not read in full; the Cheng numbers are from the paper's Table 1.

## 6. Retractions / corrections of my own earlier statements

None this step. (Mid-run check at 18:49 stands: it 1440/2000, 0 tracebacks, curve flat.)

## 7. Files

- `scripts/rsl_rl/phased_vfhat_gradient_readability.py` (new, CPU) → `p3_results/phaseD/analysis/vfhat_gradient_readability.json`.
- Session 3 live: `p3_results/phaseD/grid_e0_vfwindow_20260914/` (`stages/wd1_wt0_seed2_train.log`, wrapper
  `oscbf-piper-fork/artifacts/session3_startup_2026-09-14/relaunch.py` runs ONE `next --execute`, then the health readout, then
  writes `session_result.json`; no chaining).
- Scratch: `cheng2018.txt` (pdftotext of arXiv 1811.08067) in the session scratchpad.
