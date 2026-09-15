# STEP82 (rev 2) — Where the 300-decision budget goes: the levers for a better correct-stop rate, sized offline on the stored k1_mixed rows (no new GPU cell; the grid untouched)

**2026-09-13 evening, `dev/hw-mainset`, HEAD `31879e43c`. Trigger: the operator asked how to proceed to better results after
Session 1 (`wd1_wt0_seed0`) converged to a rule that leaves the outcome where a random-direction policy already sits (STEP81) and
the codex review (`oscbf-piper-fork/REVIEW_STEP81_first_policy_plateau_2026-09-13.md`) concurred. Everything here is read from the
REGISTERED comparator rows (circle / memory / oracle, seeds 12345–7, already-seen numbers) and Session 1's own logs; the Phase D plan
root was not touched, no `validate` was run. Rev 1 and rev 2 (same evening) incorporate
`oscbf-piper-fork/REVIEW_STEP82_budget_and_learning_claims_2026-09-13.md` and its follow-up: §§0–6 now state the REVISED conclusions;
§8 is the log of what rev 0 claimed and retracted (rev 0 text kept in the session scratchpad, not the repo).**

## 0. Verdict

Phase D asks whether a learned heading policy beats undirected driving. The best MEASURED driver (memory, privileged) gains +7.6 pp
over the circle on the benchmark (178 vs 149 of 384); that is a data point, **not a ceiling** — no driver here is shown optimal under
the deployable action/observation contract, and a driver influences both reaching a clear view and holding a centred, claimable one.
Two other layers lose more scenes than that gap, and neither is touched by the Phase D grid:

| layer | share of the 384 benchmark scenes | note |
|---|---|---|
| never reach a true-clear view within 300 decisions (10 s, 14 cm of arc at 1.4 cm/s) | circle 37 %, oracle 28 %, memory 26 % | budget/speed AND driving |
| a true-clear view WAS reached but the stop never fired | 56 / 55 / 56 scenes, only partly the SAME scenes (§1) | stop conjuncts; geometry the driver controls |
| false stop (scored on true vf < 0.90) | 9–13 %, true vf at the stop p10/p50/p90 = 0.82 / 0.88 / 0.89 | boundary cases |

"Better results" therefore need (i) the contract-v2 questions (budget, speed) asked as paired experiments, (ii) the stop layer taken
apart per conjunct and per scene, and (iii) a deployable signal for the population the upper gate currently rejects (§1b) — all
outside Phase D. The RL grid itself continues under its frozen rules (§6).

## 1. The stop layer

### 1a. Which conjunct fails on truly clear decisions (timeouts that had seen a clear view)

`claim` is a conjunction (c_hat gate, image-border margin, FK self-occlusion clearance); the stop then needs vf_hat ∈ [0.90, 1.036] held
10. F1's ordered attribution (`p3_results/phaseA/F1/REPORT.md`, STEP73) on memory's 7,650 true-clear decisions in those episodes:
confidence 2,308 · border 1,144 · FK clearance 1,077 · upper gate 2,285 · lower gate 311 · all satisfied 525 (a hold in progress).
Confidence is ~30 %, not "most"; border and FK are centring/occlusion geometry, which the DRIVER controls. Longest in-band claim run:
MEDIAN 1–2 decisions, MAX 9 on every driver (some episodes came close to the required 10).

The clear-view timeouts overlap only partly across drivers — circle∩memory 35, circle∩oracle 28, memory∩oracle 36, all three 25 —
so this loss is not a fixed perception floor; it is per-scene and partly driver-dependent.

### 1b. The upper gate rejects a well-localised population on truly clear views

Population: claim = True ∧ true vf ≥ 0.90 (PRIVILEGED, used to explain the data only) ∧ vf_hat > 1.036, decisions 0..299 of the drive.
Localisation = adapter `point_err_mm` (estimate vs true target point).

| driver | population | n | p50 | p95 | > 20 mm |
|---|---|---|---|---|---|
| circle | all decisions, all episodes | 3,963 | 3.0 | 8.9 | 0.003 |
| circle | before the original first stop (all 300 if none) | 2,162 | 3.8 | 9.8 | 0.005 |
| circle | clear-timeout episodes only | 1,420 | 4.1 | 9.7 | 0.000 |
| memory | all / before first stop / clear-timeout | 5,923 / 3,357 / 2,285 | 2.9 / 3.5 / 3.8 | 7.5 / 8.6 / 8.7 | 0.001 / 0.002 / 0.000 |
| oracle | all / before first stop / clear-timeout | 4,904 / 2,698 / 1,582 | 3.2 / 3.7 / 4.1 | 7.8 / 8.4 / 8.8 | 0.002 / 0.003 / 0.000 |
| (reference) in-band accepted, before first stop | circle / memory / oracle | 2,304 / 2,969 / 2,829 | 2.7 / 2.6 / 2.6 | 6.9 / 6.8 / 6.4 | 0.000 |

F5 (STEP73) found ~25 % of ALL live rows above 1.036 at > 20 mm (p95 ≈ 444 mm): that population mixes genuine over-claims on partial
views (bad) with these true-clear over-estimates (good). The gate has a purpose and stays. **The lever is a DEPLOYABLE discriminator
for the good sub-population** — true CLEAR is privileged and cannot be it. Any candidate is judged on held-out scenes by BOTH the
additional usable views accepted AND the additional bad estimates accepted, and a "usable view" still needs the downstream v5-R reacher
validation (usable-view / reach-success), not localisation alone. Offline sweeps of any gate are screening only: the adapter is stateful
(range memory, latch), so a rescored trace is valid only up to the first decision the new gate would have changed; candidates are
confirmed in rollout on a development pool, never on the benchmark.

## 2. The budget

`dt` = 1/30 s, 300 decisions = 10.0 s of drive, |v_tan| = 0.30 × 0.0466 = 0.014 m/s → 0.14 m of arc; target range median 0.33 m.
Even the oracle never reaches a clear view on 28 % of scenes. Oracle failures alone do not establish that more time or more speed
would help; that needs the paired experiment in §6.2. Neither the amplitude (a deployment-safety choice, STEP30) nor the window (the
frozen `first_stop_v1` endpoint) can change inside Phase D; either is a contract v2.

## 3. Session 1, the learning-signal readings (CPU, from tfevents + episodes.csv) — hypotheses, not diagnoses

| reading | value |
|---|---|
| gamma 0.99 weight of the +1 terminal in the objective at decision 0: mean episode (212 steps) / 300 steps | 0.12 / 0.05 |
| P(A) by start vf [0, 0.3) / [0.3, 0.6) / [0.6, 0.9) | 0.26 / 0.32 / 0.45 |
| Train/mean_reward first-100 / mid / last-100 iterations | 0.558 / 0.462 / 0.454 (the first window is start-up bias: short early episodes) |
| mean per-episode dense term (vf_end − vf_start) | +0.105 over 28,892 episodes (signed net drift; says nothing about per-step signal-to-noise) |

The γ^T weight is a property of what the actor optimises, whatever the bootstrapping does; it is not a demonstrated cause of the
plateau. A critic explained variance is OWED and must be computed as 1 − Var(target − prediction)/Var(target) on aligned
training-mode rollouts (the critic's privileged inputs are not in `obs_v1.npz`). The per-step vf churn was not measured here.

## 4. Live demo (operator-requested; outside the plan root)

`p3_results/phaseD/live_demo/wd1_wt0_seed0_viewer_seed22345/` — the launcher's validation command + `--viewer`, N = 8, validation
seed 22345, 2× real time; closed by ESC after the rollout, so `ap1_osc.json` exists: correct stop within the drive 3/8, true success
within the full drive 4/8, stops on a true-clear view 2/3, false exits 6/8 (median step 102, vf 0.75). A 6× re-run
(`…_slow6/`) was stopped by ESC at step 170; nothing summarised. Descriptive only; the one-time `validate wd1_wt0` is untouched.

## 5. The two codex reviews

REVIEW_STEP81 agrees with STEP81 on every fact; its correction stands: STEP81's "no bearing dependence" used a linear correlation on a
circular variable; the circular-statistics + finite-difference sensitivity test on the stored 46k validation rows is still owed.
REVIEW_STEP82 and its follow-up: accepted in full (§8); its reproduction of §1b's p95 (8.9 / 7.5 / 7.8 mm) matches.

## 6. Recommendation to the operator (decision, not applied)

1. **Phase D continues under its frozen rules.** Finish `wd1_wt0` seeds 1–2 (8 h), run the one-time `validate wd1_wt0` against the
   matching validation baselines with the §6.1 readout committed first; that establishes whether the seed-0 plateau repeats. Retain the
   `wd0_wt0` control if the budget permits (dense-vs-sparse at 3 seeds). Any halt or shrink after seeing those numbers is recorded as an
   ADAPTIVE decision (§8's own rule), never presented as the untouched plan. No γ / entropy / observation change inside this grid.
2. **Contract-v2 diagnosis, separate and paired.** On a DEVELOPMENT pool (validation seeds; the benchmark stays unseen): baseline vs
   horizon ×2 alone vs amplitude ×2 alone, same scenes, paired Tango; report correct stops, false stops, accepted-run duration,
   executed-vs-commanded motion, and the E0 inter-arm geometry (sphere penetration) — doubling the commanded amplitude changes the
   execution conditions. Fresh held-out scenes for the v2 evaluation itself.
3. **Gate-failure diagnosis.** Per scene and per conjunct (F1's attribution extended to the stored k1_mixed rows): time to first CLEAR,
   time to first accepted condition, longest accepted run; then a deployable discriminator for §1b's population, scored on held-out scenes
   by usable views gained vs bad estimates admitted, then reacher-validated. Offline sweeps as screening only (§1b).
4. **If the RL line is reopened later (Phase D′):** γ ≥ 0.995 or an undiscounted terminal, a deployable occluder cue in the observation
   (STEP81 D2 candidate), an exploration floor, proprioception — as hypotheses (§3), after the owed EV and sensitivity analyses.
   A privileged teacher speaking the student's tangent-action language remains a valid later qualification experiment.

## 7. Untracked in the fork, not mine as far as the state file records

`oscbf/dual_arm/ap_coupled.py`, `ap_isaac_bridge.py`, `ap_live_yield.py`, `ap_stored_geometry_audit.py`, `ap_execution_v1.json`,
their tests, `artifacts/ap_coupled_v1*` (09-12), and a modified `dual_config.py` — a Phase E coupled-executor draft by the look of it.
Awaiting the operator's word before touching them. The coupled safety/yielding experiment stays outside this Phase D diagnosis.

## 8. Retraction log (rev 0 → rev 2, all the same evening, after REVIEW_STEP82)

Rev 0 of this handoff claimed, and I retract:
1. **"The driving question is bounded at +7.6 pp" / "the RL grid cannot touch either lever"** — the comparator gap is not a ceiling
   (memory/oracle are not shown optimal); a driver influences centring and self-occlusion, which are stop conjuncts.
2. **"15 %, driver-independent"** — equal totals, different scenes (overlap 35 / 28 / 36, all three 25, reproduced).
3. **"The student does not claim on 60–70 % of clear decisions"** read as low confidence — `claim` is a conjunction; confidence is ~30 %
   (F1). "Longest run 1–2" without the word median; the max is 9.
4. **"Critic explained variance 0.98"** — value loss / episode-return variance is not an EV. **"Dense reward ≈ 5e-4 per decision, below
   churn"** — signed mean drift, churn unmeasured. **"Advantage starvation by the privileged critic"** (said in the session, not in rev 0
   text) — withdrawn the same evening.
5. **"The 1.036 upper gate rejects 22–30 % of clear decisions" presented as a lever to relax** — the gate stays; the lever is a deployable
   discriminator (§1b), and true CLEAR (the conditioning variable in §1b) is privileged.
Rev 1 had appended these corrections while leaving §§0–6 unchanged; rev 2 rewrote §§0–6 (the follow-up review's first point).
