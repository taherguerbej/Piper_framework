# vel15-RL pre-registration — does the Phase-D negative result replicate on the faithful plant? (2026-09-17 01:20; committed ALONE before any build step; NOT launched)

## 0. The question, and what a positive outcome can and cannot say
Phase D trained `wd1_wt0` (w_dense 1, w_time 0; PHASE_B §5.1) on the 0.15 plant, three training seeds, and found the policies at 156 / 161 /
153 correct stops on the validation pool against circle 161 and random 148 — all six Tango lower bounds ≤ 0 (V-HALT FAIL, STEP94). The plant
has since been shown to starve the left arm's corrective velocity (STEP105) and the line moved to `Isaac-Dual-Piper-Search-v5S-vel15`.
**This experiment trains the same configuration, same rule, same observation, on the vel15 plant, and reads it against the vel15
comparators.** With circle at **145** under the training rule on vel15 (STEP112), this is **not a replication of the Phase-D comparison —
it is a replication of the question against a different bar.** The 0.15 result was "policies vs circle 161"; this is "policies vs circle
145". **A vel15 pass means the conclusion is plant-dependent; it does not mean the 0.15 finding was wrong, and the write-up must not present
it that way.** A vel15 fail means the negative result replicates across the plant fix.

## 1. Design (one axis: the plant)
- **Configuration:** `wd1_wt0`, I = 2000, N = 128, training seeds 0 → 1 → 2 (scene namespace `30000 + 7·seed`, disjoint from every comparator
  pool, `test_ap_scene_disjoint.py` before each seed), executor E0, `APRecoverVecEnv` with `task = Isaac-Dual-Piper-Search-v5S-vel15`.
  **Everything else is the Phase-D pin** (`ap_rl_episode.py` rule `0.90 ≤ vf_hat ≤ 1.036`, hold 10 = `first_stop_v1`; obs assembler; reward;
  `DualPiperV5SStandardPPORunnerCfg`; `seed_policy_init`). **No checkpoint transfer from any 0.15 policy** — that would test transfer, not
  learnability, and the two would be confused in the write-up.
- **Comparators, pinned now (validation pool 22345/22346/22347, 384 scenes, vel15, live cells, frozen roots):**
  - **PRIMARY read, under the training rule `first_stop_v1`:** circle **145**, random **121** (`first_stop_v1_vel15_2026-09-17`, STEP112).
  - **SECONDARY read, under the adopted contract `acceptance_v2`:** circle **168**, random **140** (`vel15_comparators_2026-09-16`, STEP107).
  - Any change to the acceptance layer (mask radius, border margin, gate) before the reads invalidates both pairs; they are re-pinned and the
    pre-registration amended, dated. The FK mask is closed at 0.04 (STEP111); the border margin is untouched for the duration.
- **Validation:** each COMPLETE policy once per pool seed (deterministic actor) as `ap1_osc.py --driver policy --policy-ckpt … --task …-vel15`
  with the Phase-D validation args: 3 cells under `--stop-vf-hat-max 1.036` (primary) and 3 under `1.2` (secondary). The stop is the
  harness's, so one trained driver reads under both rules without retraining. Paired per-scene Tango 95 % against each comparator.
- **Floor:** the vel15 A/A band is **±0.99 pp per driver on 384** (STEP110; 0 flips / 768 scene-pairs), so **an interval clears only if
  |Δ| ≥ 4 scenes**; the stated minimum effect stays **≥ +6 / 384** (the convention of every pre-registration on this line).

## 2. Limitation of the primary read, stated before the numbers
The 1.036 upper gate refuses the same share of frames on both plants (13.8 % vs 13.5 %) but costs **23** circle stops on vel15 against **11**
on 0.15 (STEP112): **the training rule is worse-matched to the faithful plant.** A policy trained under 1.036 optimises against a gate that is
more costly here than on the plant the rule was designed for, and the bar dropped for that reason, not because the driver got worse.
**The secondary read (`acceptance_v2`, 168 / 140) is therefore the more informative one; "primary" names the rule the policy was trained
under, not the read that matters more.** Both are reported side by side in every readout, always with the comparator they belong to.

## 3. Decision rules, numeric, both directions
- **Halt (seed 0):** the seed-0 policy's paired Tango 95 % lower bound against circle 145 under `first_stop_v1` ≤ 0 → **stop the branch and
  report: the negative result replicates on the faithful plant.** Seeds 1 and 2 are not trained. (Same clause on the 0.15 line halted the
  grid; the same three-way reading applies below.)
- **Three-way reading of every policy, named in advance:** *beats both* (lb > 0 ∧ Δ ≥ +6/384 against circle AND against random) = pass for
  that seed; *beats random only* = **not a pass** (random is the floor comparator; beating it is the minimum a driver must do, STEP51/74);
  *beats neither* = fail.
- **Claim (three seeds):** "learnable on the vel15 plant under this rule" requires *beats both* on **every** seed. One seed passing and
  another failing = reported as seed-dependent, no claim, no adoption.
- **Disagreement threshold (defined before the reads exist):** the primary and secondary reads of a policy **disagree** iff one clears its
  circle comparator's lower bound (145 under v1 / 168 under v2) and the other does not. Disagreement opens the rule-change experiment
  (RL rule to 1.2, Phase-C confirm chain re-run, ≈ half a day) as a separately pre-registered item. Anything softer is a judgement made after
  seeing both numbers and is not made.
- **Pre-recorded readings for the three outcomes:**
  (a) **below circle:** random fell 158 → 140 on vel15 because the clamp had low-pass-filtered its jerk (STEP107); the four Phase-D policies
  learned confidence-keyed heading rules with spreads from +5° to +150° per claim (STEP86/87) — a jerky learned rule may now be executed,
  not smoothed, and land below the smooth circle; (b) **above circle:** the driver room is larger on vel15 (circle − random +6.25 pp under
  v1 vs +3.4 on 0.15): a policy that commands well now gets executed well; (c) **within the band of circle (my registered prediction):**
  the actor's 100 ms observation cannot read the `vf_hat` gradient (readable over 1 s, STEP90) and the plant fix does not touch that.
  **Mechanism readout that separates (a)/(b)/(c), pre-registered:** per-decision commanded heading change (p50/p95) and ever-clear count
  for the policy vs circle vs random on the same 384 scenes — the STEP107 chain measured on random, now on the policy.

## 4. Budget rule (Sprint-1 Item 3 machinery, diagnostic class) and its caveat
- Statistic `A_b` per 100-iteration block; two-window rule **K = 3, δ = 0.015, floor 600, ceiling 2000** (SPRINT1_PREREG §3.5, calibrated on
  five flat 0.15 `wd1_wt0` curves; SE of the difference 0.0104).
- **Seed 0: recorded, not enforced** (§3.5 — the first run the rule did not calibrate on): trains to 2000, the fired iteration is logged, the
  forgone gain `A(last quarter) − A(fire)` measured. Forgone gain ≤ 0.03 → the rule **is enforced on seeds 1 and 2** (3.5 h → ~1 h each if
  the plateau repeats); > 0.03 → the rule missed a learner, K/δ re-derived, recorded-not-enforced once more.
- **Slope-blindness caveat, carried in the readout template, not only in the calibration file:** the rule is blind to a rise slower than
  δ/K per block = **up to +7.5 pp over the remaining 1500 iterations**. A seed stopped at 600 that reads at circle is reported as **"stopped
  at 600, blind to a later gain of up to 7.5 pp"** — never as "did not learn". Training-time bucket fractions are never read against
  comparator rows (STEP94): only the validation cells are.

## 5. Gates before the first iteration (build list; nothing here is launched by this document)
1. `train_ap.py` gains `--task` (passed to `APRecoverVecEnv(task=…)`, default unchanged) — one line; the Phase-D pins are otherwise untouched.
2. vel15 RL smoke = the Phase-C isolation/scene-identity smoke under the vel15 task: the RL env's scenes equal the harness's on the same seed
   (128/128), first episodes agree with a `--driver policy` harness rollout to the Phase-C tolerance (STEP76/78 numbers as the bar).
3. `test_ap_scene_disjoint.py` for scene seed 30000 vs 22345–7; sweep no-op gate on the harness before validation cells.
4. A dedicated runner (not the Phase-D grid launcher, whose plan pins the 0.15 grid and the 0.15 validation circle): train → health readout
   (`ap_phase_d_health.py`) → 6 validation cells → paired readout against the four pinned comparators → the §3 decision line.
5. GPU exclusivity: nothing else on the GPU during training (15 GB / 8 GB VRAM); CPU work beside it in short `nice 15` bursts only.

## 6. In parallel (CPU only) and queued
- Store-rule offline sizing on the frozen D2 cells (D2 component; touches nothing this experiment measures).
- Queued after the decision: the rule-change experiment if §3's disagreement fires; right-arm velocity limit (own pre-registration); U-stop
  under vel15; the hardware plan's §2 caps.

## 7. Cost
Seed 0: ≈ 3.5 h training + ≈ 10 min validation. Seeds 1–2: ≈ 1 h each under the plateau rule, 3.5 h each otherwise. Zero GPU in this document.
