# STEP89 — The whole situation of the Active Perception (AP) line, 2026-09-15: midway through the first Phase-D configuration, with a measured explanation for its plateau, the registered validation still owed, and a pre-stated decision rule for what follows

**2026-09-15, `dev/hw-mainset`, HEAD `62c772abd`, nothing committed since. Written as a standalone entry point: a reader who has
only this file should know what is being tested, what is frozen, what the evidence is and how strong, what is owed, and what the
decision is. Every number has a handoff behind it (§11). No GPU cell was run for this step and no launcher state was changed.**

## 0. The situation in one paragraph

We are testing whether a policy on deployable *target* observations improves active viewpoint recovery over undirected exploration.
The pre-registered 18-policy reward grid (Phase D) is in progress: two of three seeds of its first configuration, `wd1_wt0`, are
complete in the clean root `grid_e0_vfwindow_20260914`; seed 1 has not started; the other five configurations are untouched; the
machine is idle. The two clean seeds, plus two invalidated earlier runs of the same configuration, plateau at correct-stop 0.354–0.373
during training, at the level of the random-direction comparator and below the blind circle, and they do it with four unrelated
heading rules. A CPU measurement on the stored comparator trajectories explains why: the actor's only direction-bearing input is the
`vf_hat` history, whose per-step noise is 7.4× the true visibility change, so no heading rule computable from this observation can do
better than undirected driving. This is an observation bottleneck, not a hyperparameter problem, and the reward grid varies weights
on the same observation. The registered validation of `wd1_wt0` (three seeds, validation pool, paired Tango) does not exist yet and
is owed; it decides the pre-registered question, not the mechanism. The recommendation, with the decision rule pre-stated in §6, is:
finish seed 1, commit the readout, validate, then halt the grid by an explicit pre-registration amendment and test the bottleneck
directly (privileged actor; two scripted deployable-cue drivers) before designing Phase D′.

## 1. The question, the contract and the gates (frozen)

| item | value | authority |
|---|---|---|
| claim under test | a policy on `RL_AP_OBS_SPEC_V1` (17 dims, target bearing/range, confidence, visibility estimate `vf_hat`, source flags, counters, previous action, wall-pass ratio; FRAME_STACK 4) beats undirected exploration under the `first_stop_v1` endpoint on the `k1_mixed` pool | `AP_PLAN_SHARPENED_2026-09-12.md` §1, `PHASE_B_PREREG_2026-09-13.md` §1 |
| endpoint | 300 decisions (10 s, ≈ 14 cm of arc); stop = student claim ∧ `vf_hat ∈ [0.90, 1.036]` held 10; scored on TRUE vf at s_(k−1); buckets A correct / B false (terminal) / C timeout | `AP_EPISODE_CONTRACT_first_stop_v1.json`, STEP68/69 |
| pool | `stage0b/k1_mixed`: one ray-band leaf occluder, 3 scene seeds × 128 = 384 scenes; static right arm; executor (o) OSC/CBF with NO inter-arm term (E0) | STEP65, PHASE_B §3 |
| G1 gate | beat BOTH the blind circle AND the random-direction driver, each on its own paired Tango 95 % interval, for EVERY training seed; D4 memory and oracle are privileged reference rows, never gates | PHASE_B §1, STEP75 |
| comparators on the benchmark pool | circle 149/384 (0.388), random 131/384 (0.341); reference D4 178, oracle 170 | STEP69/74 |
| A/A band | ±2.914 pp per 128-scene pair | STEP74 A2 |
| seeds | benchmark 12345–7 (seen once, by the winner); validation 22345–7 (every pre-confirmatory read); training 30000 + 7·seed | PHASE_B §1.2/§8 |
| grid | w_dense {0, 1, 5} × w_time {0, 1/300} × 3 seeds = 18 policies, 2000 PPO iterations each (≈ 3.5 h at the observed 6–7 s/it); one policy per operator session in the order wd1_wt0 → wd0_wt0 → wd5_wt0 → wd1_wt1 → wd0_wt1 → wd5_wt1; one-time `validate CONFIG` after its 3 seeds; `select` after all six | PHASE_B §5.1/§8 "Phase D EXECUTION", STEP80 |
| **halting** | **PHASE_B §8 item 4–5: interim numbers are descriptive only, "all 18 policies remain mandatory"; an IMPLEMENTATION failure may halt the grid for repair; a RESULT cannot.** Any halt on the grounds below is therefore a post-freeze AMENDMENT, to be recorded as such (§8 item 8 shows the form) | PHASE_B §8 |

## 2. How we got here (the turning points only)

- **AP-0 → AP-3 (09-05 → 09-08).** Leaf occluders built; student retrained with leaves; tangential recovery primitive; scripted
  drivers measured. Verdict AP-3: deployable planner − D4 memory inside the A/A band → "Stage 1 NO-GO" for a learned driver on those
  cues. The budget was already visible: at K = 3, 150 steps, oracle 0.384 / memory 0.342 / circle 0.278.
- **Stage 0/0b, contract, statistics (09-09 → 09-12).** `first_stop_v1` frozen; paired per-scene Tango/Nam replaces a pooled CI that
  had inflated the A/A 3×; random-direction comparator added; three seeds set as the floor.
- **Phase A (09-12/13).** Obs V1; the student's own bearing frame REJECTED (p95 error 12–36°) → the tangent frame uses the TRUE target
  direction (privileged-pointing caveat stands); right-arm creep traced to OSCBF sphere penetration (F2b).
- **Phase B frozen, Phase C built and confirmed (09-13).** VecEnv with async resets; shared normalise-raw action mapper; A/B/C true
  terminals; confirmation chain on validation seeds ALL PASS; grid launcher v2 (`next/status/validate/restart/select`, no continuous mode).
- **Incident 09-13 14:41.** The operator launched the grid; I deleted its root mid-run with an un-gated `rm -rf` while applying an
  amendment that was then withdrawn. ≈ 9 min GPU lost. Rule since: destructive steps conditioned on the check, never `;`.
- **Sessions 1–2 (09-13/14), root `grid_e0`.** `wd1_wt0` seeds 0 and 1: 0.367 / 0.369, flat from iteration 0, health clean. STEP81:
  seed 0 converged to a confidence-keyed two-mode rule with no bearing dependence.
- **STEP82 (09-13).** Levers sized offline: 26–37 % of scenes never reach a clear view in the budget; 15 % reach one and the stop
  never fires; false stops are boundary cases; best measured driver +7.6 pp over circle (not a ceiling).
- **STEP84 (09-14).** Session 3 crashed 22 s in: a latent `_vf_core` window-anchoring bug under-counted visibility for targets ≲ 3 cm
  from the lens and off-axis. Fix `62c772abd`; new root `grid_e0_vfwindow_20260914`; seeds 0/1 NOT carried over.
- **STEP85 (09-14).** The plateau diagnosed on the stored comparator cells (§4 below) and the literature read (§4c).
- **Sessions 3–4 (09-14/15), new root.** Seed 2: 0.373; seed 0 retrained: 0.354. Old vs new seed 0 identical for episodes 0–12, then
  diverge (the fix moves a reset) — never pool them.
- **STEP88 (09-15).** Can the literature help: yes, in tiers (§7). STEP89 (this file): the whole situation and the decision rule.

## 3. Current state (checked 2026-09-15 morning)

| | |
|---|---|
| active root | `p3_results/phaseD/grid_e0_vfwindow_20260914/`, plan pinned at `62c772abd`, prepared 2026-09-14 16:18 |
| `wd1_wt0` | seed0 COMPLETE (3.46 h, health no flags, disjoint PASS, last-quarter A 0.354) · seed1 **NOT_STARTED** · seed2 COMPLETE (3.60 h, no flags, PASS, A 0.373) |
| other configs | all NOT_STARTED; `circle_geometry` NONE (it runs automatically as the first stage of `validate`) |
| launcher | `next` → `wd1_wt0_seed1`; `run.lock` is a 0-byte `fcntl.flock` file — harmless |
| machine | no Isaac / `train_ap` / launcher process; MemAvailable 10.1 GB; GPU 0.6 / 8.2 GB |
| git | HEAD `62c772abd`; untracked: HANDOFF_STEP82–89, `phased_vfhat_gradient_readability.py`, `scripts/hw/fix_nvidia_uvm.sh`; modified: the project state file; fork: the shelved Phase E coupled-executor files (`ap_coupled.py`, `ap_isaac_bridge.py`, `dual_config.py` weighted objective, 09-12) untouched |
| registered results for Phase D | **none.** No validation, no benchmark. Every number in this file for a trained policy is a training-time bucket fraction on training scenes |

## 4. The evidence and how strong each piece is

### 4a. Four trained policies, four rules, one number (STEP81/86/87; descriptive)

| policy | root | claimed-mode heading (mean / circ. std) | bearing lock | last-quarter A |
|---|---|---|---|---|
| seed 0 | old `grid_e0` | +5° / 15° | 0.17 | 0.367 |
| seed 1 | old `grid_e0` | +72° / 68° | 0.07 | 0.369 |
| seed 2 | new | +40° / 25° | 0.22 | 0.373 |
| seed 0 retrained | new | +150° / 38° | 0.30 | 0.354 |

Range 1.9 pp, inside one A/A band; the random comparator sits at 0.341 and the circle at 0.388 on the benchmark pool. Every run flat
from iteration ~100 to 2000 while σ closes. The old-root pair is invalidated for the plan (pre-fix `_vf_core`) but valid as evidence of
the same phenomenon: the outcome does not depend on which heading rule PPO lands on. Strength: strong for "the outcome is insensitive
to the rule"; it says nothing by itself about *why*.

### 4b. The observation carries no readable direction (STEP85 §1a; measured on the comparator drivers' trajectories, CPU)

On the nine registered `k1_mixed` cells (circle/memory/oracle × 3 seeds), driving LIVE rows: per-step |Δvf_hat| p50 0.015–0.018 vs
per-step |Δvf_true| 0.002 (noise/signal **7.4**); over the 4-frame stack the sign of the vf_hat change agrees with the truth on 0.68
(corr 0.05); over 30 steps, 0.81; a 30-step least-squares gradient on vf_hat points within 45° of the true gradient on **0.27** of rows
(median error 70°; random = 90°). Big events (leaf-edge crossings, |Δvf| > 0.02) ARE visible (0.83–0.87). `bearing_cam` says where
the target is, not the leaf; nothing else in the 17 dims carries direction. Consequence: the +7.6 pp gradient the privileged memory
driver ascends is not observable through the actor's inputs at its speed and window; confidence is the only thing left to key on, and
that is what all four policies did. Strength: a direct measurement of the deployable signal, but on the comparator drivers' rows, not
the policies' own rollouts (same adapter, so the transfer is an inference, not a measurement). Absence of an occluder field does not by
itself prove unlearnability — the fork review's caution — which is exactly why §7 Tier 2 exists.

### 4c. The literature (STEP85 §3, STEP88 §2; Cheng 2018 read in full, the rest abstracts/summaries)

Every working learned viewpoint policy observes the occluder (Cheng 2018: CNN embedding of the full frame, learned 71.0 % vs random
55.7 %; Observe-Then-Act: voxel occupancy grid; Radmard 2018: explicit occluder-boundary map) or starts from demonstrations (AAWR,
Scaffolder). The one paper that tested a visibility reward on top of an occluder-blind observation found it did not help (Cheng 2018,
68.4 %). On-policy PPO with a short window is the configuration APPLE could not make learn. Two caveats from the fork review that I
accept: qualify any teacher for learnability from the student's inputs, not only for success (Student-Informed Teacher Training;
AAWR's own distillation failure); and exploration collapse is NOT the cause here (seed 2 kept a 24.5° heading spread and plateaued
identically) — the heading-space entropy defect (STEP85 §1c) is a precondition for reading any future grid, not an explanation of this one.

### 4d. What is bounded regardless of the policy (STEP82; registered rows)

26–37 % of k1_mixed scenes never reach a true-clear view in the 300-decision budget even for the oracle; 15 % reach one and the stop
never fires (student claims on 30–40 % of clear decisions; the 1.036 upper gate rejects 22–30 % of well-localised true-clear estimates);
false stops are boundary cases (true vf 0.88 vs the 0.90 bar). No Phase D axis and no observation change touches these.

## 5. Interpretation, stated carefully

1. The plateau is the optimum of the contract for this observation, not an optimisation failure. Evidence 4a + 4b + 4c agree; 4b is the
   load-bearing piece and it is a measurement, not a guess.
2. The reward grid cannot change it: w_dense scales a signal and its unobservability together; w_time re-weights stopping time (B is
   neutral). Expected: every remaining cell inside the band of 0.37. `wd0_wt0` (sparse only) is the only cell with a distinct question.
3. **The registered validation tests the OUTCOME, not the MECHANISM.** A `wd1_wt0` validation in the circle's band is consistent with
   4b and equally consistent with an action, reward or optimiser problem. Do not cite the validation as evidence for the observation
   hypothesis. The mechanism test is the privileged actor (§7 Tier 2).
4. `wd1_wt0` was first in the frozen order by the operator's choice, not because anything predicted it would do best. "Most promising"
   is not a grounded description.

## 6. The decision point and the rule, pre-stated (so the halt cannot be outcome-driven)

After `wd1_wt0_seed1` and the one-time `validate wd1_wt0` (paired Tango vs the validation circle rows 52/57/52 of 128 and vs random,
if the random row is produced on the validation pool — it does not exist there yet; §9):

- **G1 FAILS on `wd1_wt0`** (expected): record a post-freeze amendment to PHASE_B §8 that HALTS the remaining 15 policies, on the
  grounds of §4b (a structural measurement on the comparator rows, not a policy result) and §4c, with the fork-review caveats attached;
  optionally keep `wd0_wt0` as the sparse control (≈ 10.5 h). Then §7 Tiers 1–2.
- **G1 PASSES on all three seeds**: §4b's inference to the policies is falsified; the grid continues in the frozen order, no amendment.
- The amendment must say plainly that PHASE_B §8 forbids halting on a result, and that this halt rests on the readability measurement,
  which was made on 09-14 before any validation number existed. Date-stamp it against HANDOFF_STEP85.

## 7. What follows the halt, by cost (from STEP88; one Isaac process at a time, so GPU items are serial)

| tier | what | cost | answers |
|---|---|---|---|
| **1** | two scripted drivers on the validation pool, paired vs circle: (i) `--driver occmap` — heading opposite the occluding mass in the adapter's 8-sector `occ_sector`, gated on 5–20 occluding pixels, else the circle heading (deployable); (ii) `--driver memory` fed `vf_hat` instead of true vf (the deployable D4, never run). **Both are NEW branches in `ap1_osc.py`** (no `occmap` driver exists; the memory driver reads `LOG["vf"]` at ~line 905) → no-op gate after the edit | hours CPU + ≈ 10–15 min GPU (2 × 3 seeds × 128) | do the deployable cues carry ANY recoverable direction? Decision rule to pre-register: (i) beats circle by > one band on ≥ 2/3 seeds ⇒ Tier 3 licensed; neither ⇒ the lever is the image (small CNN on red mask + depth) or the executor |
| **2** | privileged-actor ablation: same PPO/env/action/reward/2000 it; the ACTOR additionally gets the true occluder geometry (and true vf); its own root and plan; diagnostic, never a candidate | one 3.5 h session | is the observation the bottleneck at all? Plateau at 0.37 ⇒ Tier 3 would be wasted; clears circle by > a band ⇒ §4b confirmed by construction. **Highest decision value of the three; read it first** |
| **3** | Phase D′, pre-registered only if Tier 1 (i) passes: `occ_sector/n_fp_hat` (8) + `occ_n/n_fp_hat` (1) into the actor obs; memory ≥ 1 s (strided stack or `ActorCriticRecurrent`); heading as angle + noise or GAC direction + concentration; γ 0.995 or undiscounted terminal; same comparators/statistic/G1. DAgger existence test from the Tier 1 winner into o⁻ BEFORE the grid | 3 seeds × 3.5 h + build | can a deployable policy use the cue |
| **4** | AAWR-style advantage-weighted regression from qualified driver trajectories, privileged critic | weeks | only after Tier 3 fails |

Suggested GPU order: seed 1 (3.5 h) → validate (9 cells + circle geometry, ≈ 20 min) → Tier 2 (3.5 h) → Tier 1 (15 min). CPU work
that can run beside seed 1 on request: the two driver branches + no-op gate, the Tier 1/2 pre-registrations, the §6.1 readout commit.

## 8. What none of this fixes (separate pre-registrations, STEP82 §6)

The budget ceiling (§4d; contract v2 = horizon ×2 / amplitude ×2, paired); the stop layer (a deployable discriminator for the
upper-gate rejects — true CLEAR is privileged); fixation vs acquisition (zero action is not a camera HOLD; a bounded HOLD is a new
action contract); Phase E (coupled OSCBF + yielding right arm, deferred by the operator; the shelved v1 sits untracked in the fork).

## 9. Owed items and open residuals

- **Owed before `validate`:** the §6.1 readout commit (its analysis choices must be frozen before any validation number is seen).
- **Owed for G1 on the validation pool:** only the circle exists there (52/57/52). The random-direction row on 22345–7 is needed for a
  full G1 read at validation time; memory/oracle there are optional references. ≈ 5 min GPU each.
- **Owed after `select` (if the grid ever completes):** the winner's benchmark run + policy A/A on 12345.
- Residuals: 5 unexplained creep envs; the start sampler admits penetrating starts (3 envs/cell); no proprioception in the actor;
  a support gate on the student's direction (A4 follow-up); the heading-space entropy defect (fix before any new grid).

## 10. Standing rules and traps for whoever picks this up

1. One Isaac process at a time (15 GB RAM / 8 GB VRAM); launch with `setsid nohup`, poll in the foreground; kill by PID with a
   bracketed pattern. Don't launch GPU runs unasked — hand back the command.
2. Every k1_mixed difference is read against ±2.9 pp; repeats never pooled; pre-confirmatory reads on the validation seeds only.
3. Any edit to a pinned file invalidates the plan (refused, not silently used) → new root, re-pin, and the carry-over question again.
4. After ANY edit to `ap1_osc.py`: the no-op gate vs `ap31/radial/bitid_default_seed12345`. After ANY env edit: `run_phasec_confirm.sh`
   + `test_ap_rl_action.py` on validation seeds. `torch.equal` is NaN-unaware. Env internals only inside `torch.inference_mode()`.
5. The plain launcher does NOT run the health readout; run `ap_phase_d_health.py <root>/<policy> --out <root>/health_seedN.json` by hand.
6. Old-root and new-root seeds are different trajectories after episode 13: never pool, never present as repeats.
7. Destructive steps conditioned on their check (`&&`/`if`), never `;`; the operator launches things between turns.
8. Two agent sessions have worked this line; check `pgrep` and the newest phaseD root before assuming state.

## 11. Retractions register (the ones that still matter)

STEP74 rev 1 mis-stated G1 (D4/oracle are not gates) — corrected. STEP71: the pooled A/A CI was a 3× inflation — replaced by Tango/Nam.
STEP76: `time_outs = bucket C` — retracted, C is a true terminal. STEP80: "lr collapsed" was print rounding. STEP82 rev 2: the "+7.6 pp
ceiling", "driver-independent 15 %", "critic EV 0.98" — retracted. STEP85 §1c framing of exploration collapse as a cause — corrected in
STEP88 §6. STEP79 §3b: my un-gated `rm -rf` of the live grid root — recorded.

**Added 2026-09-15 17:40, after the fork's `REVIEW_AP_results_and_next_experiments_2026-09-15.md` (another session, 17:26) — verified
against the code, not taken on trust:**
- **The 0.27 "gradient on vf_hat within 45°" figure is WITHDRAWN pending a repaired audit.** Two defects confirmed in
  `phased_vfhat_gradient_readability.py`: (a) off-by-one — the loop appends the post-step `vf` (ap1_osc.py:1035) and then the same
  step's displacement `dop` (1047), so the change caused by `dop[j]` is `vf[j]−vf[j−1]`, while the script pairs `dop[j]` with
  `vf[j+1]−vf[j]`; (b) the script fits a 3-D world-space gradient, the memory driver projects onto the (rt, up) tangent basis first
  (ap1_osc.py:376–380). The per-step noise/signal 7.4 and the lag-4/lag-30 sign agreement / corr do NOT use `dop` and are unaffected
  by (a); they stand. §4b's "Consequence" paragraph therefore rests on the sign-agreement figures alone until the LSQ is re-run.
- Lag 4 is 133 ms; the 4-frame stack spans 3 intervals = 100 ms. Report lag 3 as well. Minor.
- **"A perfect driver on this contract is bounded well below 0.65" (STEP85 §1b) and the "budget ceiling" wording in STEP88 §4 / STEP89
  §4d re-introduced the ceiling claim STEP82 rev 2 retracted.** Withdrawn again: the oracle/memory never-clear fractions are those
  drivers' failures, not a reachability bound. §4d's numbers stand as measurements; the word "ceiling" does not.
- Cheng 2018 numbers quoted here are from the arXiv version (1811.08067, `literature/cheng2018.txt` lines 376–380); the review says
  the PMLR Table 1 differs — not checked here; cite the arXiv version.
- Not accepted: "no policy on these observations can do better" was never a proof claim; §5.1 states it as the reading of 4a+4b+4c and
  §7 Tier 2 is the test. The review's own execution order (finish seed 1 → validate → explicit adaptive halt → matched-state action test
  → deployable drivers → privileged actor → one student change at a time) is compatible with §6–7; its matched-state action test
  (both signs of the occlusion-sector direction, cue availability rate under the 5–20 px gate) is a good addition to Tier 1 and is adopted.

## 12. Files and authority

`PROJECT_STATE_AP_2026-09-13.md` (map) → `PHASE_B_PREREG_2026-09-13.md` §8 (execution rules, amendments, halting) → HANDOFF_STEP85
(diagnosis + literature) → STEP87 (four rules, one number) → STEP88 (tiers) → STEP80/79/78/76 (launcher, confirmation chain, env) →
`AP_PLAN_SHARPENED_2026-09-12.md` §1–2. Fork: `PHASE_C_ENV_DESIGN_AUDIT_2026-09-13.md`, `REVIEW_AP_plateau_diagnosis_and_related_work_2026-09-14.md`.
Launcher `oscbf-piper-fork/tools/ap_phase_d_grid.py`; health `ap_phase_d_health.py`; readability `scripts/rsl_rl/phased_vfhat_gradient_readability.py`
→ `p3_results/phaseD/analysis/vfhat_gradient_readability.json`.

## 13. Hand-back line (unchanged; I will not launch it)

```
cd /mnt/data/isaac_so_arm101 && env -u PYTHONPATH .venv/bin/python -u /mnt/data/oscbf-piper-fork/tools/ap_phase_d_grid.py next --root p3_results/phaseD/grid_e0_vfwindow_20260914 --execute
```
then, when `stages/wd1_wt0_seed1_train.log` ends `COMPLETE`:
```
cd /mnt/data/isaac_so_arm101 && env -u PYTHONPATH .venv/bin/python -u /mnt/data/oscbf-piper-fork/tools/ap_phase_d_health.py p3_results/phaseD/grid_e0_vfwindow_20260914/wd1_wt0_seed1 --out p3_results/phaseD/grid_e0_vfwindow_20260914/health_seed1.json
```
Then the §6.1 readout commit, then `validate wd1_wt0` (same launcher, `validate wd1_wt0 --root ... --execute`), then §6.
