TASK — Stage-1 PRE-REGISTRATION, the standing paired yardstick, and the
infrastructure inventory. Branch dev/hw-mainset. NO GPU, NO training, NO
cells. Documents and tooling only. freeze/sim-v1 untouched.

Purpose: Stage-1 is HELD until the main-set student is frozen (training
against a perception model we intend to replace would mean retraining,
not fine-tuning, because the observation's input DISTRIBUTION changes).
Everything that can be fixed before that runs is fixed here.

SEQUENCING: this task is CPU-only and may run concurrently with the
main-set dataset track (PROMPT_B). They are independent in EXECUTION
only — item A11's launch precondition CONSUMES the dataset track's
output, so the Stage-1 launch is scheduled off PROMPT_B's completion,
never off this task's.

────────────────────────────────────────────────────────────────────
A0 — INFRASTRUCTURE INVENTORY, written FIRST, because "the launch is
     mechanical" is currently false:
   Verified 2026-09-09 (STEP66 section 3): there is NO AP/RECOVER task
   registered (training/__init__.py has only the Search-v5S family), NO
   AP PPO cfg (rsl_rl_ppo_cfg.py ends at DualPiperV5SStandardPPORunnerCfg),
   and ap1_osc.py --driver has no `policy` option.
   Write the inventory: for each of the following, EXISTS / MUST BE
   BUILT, with a size estimate and the file it lands in —
     - the observation computed ONLINE as an ObsTerm (today
       RL_AP_OBS_SPEC_V0.assemble_from_cell reads SAVED CELLS offline);
     - episode termination on buckets A / B / C (today the harness runs
       a fixed step count and the stop is a state flag);
     - a reward manager reading privileged vf;
     - a policy action term emitting the 2-D tangent command;
     - a registered task id and a PPO cfg;
     - the eval path: --driver policy in the harness.
   The BUILD is a separate scoped task and is NOT performed here. This
   item exists so the held launch does not discover it.

A — STAGE1_PREREG_<date>.md, written and committed alone:

1. THE QUESTION, as it will be tested: can a policy on
   RL_AP_OBS_SPEC_V0 MATCH D4 driving on PRIVILEGED vf, on the same
   scenes? NON-INFERIORITY, not superiority.
   The arithmetic that forces this framing, with its sources: at
   3 seeds x 128 the paired test resolves ~4.3 pp (16.5 envs of 384);
   the entire privileged headroom the oracle ever showed over D4 is
   1.8 pp (STEP65 A: +7 envs, CI [-5.8, +18.7], p 0.324; mixed pool -4,
   CI [-14.7, +7.5]); the A/A churn floor is ZERO discordant pairs and
   the positive control (memory - circle) reads +42, CI [+27.3, +52.6],
   p < 1e-4. Superiority needs ~18 seeds to resolve an effect that may
   be zero.

2. MARGIN = 5 pp, PINNED, with its justification in the document:
   5 pp is ~19 episodes of 384. A policy within that loss delivers
   practically comparable RECOVER throughput to the same downstream
   latch and reacher; a larger deficit is operationally meaningful.
   The margin is frozen here and is not revisited after results.
   STATE PLAINLY IN THE DOCUMENT: 5 pp is 2.8x the entire privileged
   headroom (1.8 pp). A policy 4 pp worse than D4 passes, while the
   perfect-information oracle is only 1.8 pp better. The margin is an
   OPERATIONAL threshold and a pass must never be read as "as good as
   the oracle".

2b. THE SEED RULE — an ESCALATION, not a number. The paired CI
   half-width is 1.96*sqrt(d/N) in percentage points for a per-env
   discordance rate d, so excluding -MARGIN at a true effect of zero
   needs N > 1.96^2 * d / MARGIN^2 = 1536*d envs at MARGIN = 5 pp:
       d = 0.096 (the observed oracle-vs-memory rate) -> N > 148  (ample)
       d = 0.25                                       -> N > 384  (3 seeds, exactly the boundary)
       d > 0.25                                       -> 3 seeds CANNOT conclude
   A learned policy may be far more discordant with D4 than the oracle
   is — the oracle and D4 are both gradient followers on the same
   signal, a policy need not be. So: run 3 seeds, MEASURE d, and if the
   realised CI half-width exceeds MARGIN, escalate to ceil(1536*d/128)
   seeds. This rule is pinned NOW so it is not a post-hoc choice.

3. THE ROWS, one axis each:
   deployable policy    RL_AP_OBS_SPEC_V0 as frozen
   PRIVILEGED CONTROL   the FULL privileged information set: true
                        bearing (from p_cam_true), true range, true vf,
                        perfect claim. Everything else identical —
                        same reward, same seeds, same executor, same
                        DEPLOYABLE stop. One axis: information.
   vf_hat control       the narrow variant: RL_AP_OBS_SPEC_V0 with
                        vf_hat alone replaced by true_vf. SECONDARY,
                        and read narrowly (see below).
   D4 memory            the comparator, privileged vf, same scenes/seeds
   A/A control          the same policy evaluated twice, so the churn
                        floor is measured in every comparison
   WHY THE FULL CONTROL IS THE HEADLINE (STEP66 section 2): the
   observation is 15 dims of which TWELVE are perception-derived —
   bearing_cam (3), range_norm, c_hat, claim, vf_hat, claim_run_norm,
   latched, src_live/bridge/prior (3). Only exec_over_cmd and
   last_action are not. Swapping vf_hat alone changes 1 of 12; if the
   deficit comes from a noisy BEARING — the only field that steers —
   that row cannot see it and would read "the observation is fine"
   while the observation was the problem.
   READING: full control reaches D4 and deployable does not -> the gap
   IS the observation, and the ablation names the field. Both reach D4
   -> deployable perception is sufficient. The vf_hat control separates
   "the stop signal" from "the rest of perception" and is reported as
   that, never as "the observation".

4. THE LOOPHOLE CLAUSE, verbatim in the document: privileged true_vf
   MAY shape the reward and MAY appear in a privileged control's
   observation; the policy may NEVER terminate on it. (p) remains the
   stop in EVERY row, including both privileged controls. Without this
   a privileged control silently becomes a privileged-TERMINATION
   control and the rows stop being comparable.

5. THE FIVE PRE-REGISTERED READINGS, fixed now:
   - CI lower bound above -MARGIN -> the deployable policy MATCHES D4.
     That is the Stage-1 result and the case for the main set.
   - CI entirely below -MARGIN, and the FULL PRIVILEGED CONTROL reaches
     D4 -> the deployable observation is insufficient at K=1. Report
     which field the ablation names. A real result; it closes the
     question.
   - NEITHER the deployable policy NOR the full privileged control
     reaches D4 -> the limiter is RL ON THIS TASK, not the observation.
     STOP. Do not proceed to a main-set case on an observation argument
     the data does not support. (Pre-registered because it is arguably
     the most likely single outcome given AP-3.)
   - CI straddling -MARGIN -> INCONCLUSIVE. Apply the 2b escalation
     rule once; if it still straddles, report and STOP. Do not train
     longer to move it.
   - CI lower bound above 0 -> the policy beats D4 outright. Say so; it
     contradicts nothing, because no privileged row ever tested this
     information set.

6. THE ABLATION LIST, RETRAINED not masked, and the reason:
   masking at evaluation asks "does this trained network rely on the
   field"; RETRAINING without it asks "is the field necessary to solve
   the task". Only the second supports a claim about which deployable
   signal carries AP information. Retrain, 3 seeds each, without:
   (a) vf_hat; (b) c_hat; (c) the src_live/src_bridge/src_prior
   one-hot. The ablations run EVEN IF the main result is inconclusive —
   they are what transfers to the main-set student.
   POWER NOTE, recorded with them: the ablations are policy-vs-policy
   comparisons and are subject to the same 2b arithmetic. If they are
   not powered at 3 seeds, report them DESCRIPTIVELY with their CIs and
   do not attach significance language.

6b. THE RUN BUDGET, measured before it is committed: the matrix is
   (reward configs) x (4 rows) x (3 ablations) x (3 seeds) and NOTHING
   in the record says what one policy-seed costs. Train ONE policy,
   ONE seed, report wall-clock and VRAM, and only then pin the matrix.
   Pin a SMALL ORDERED reward sweep — proposed: dense visibility
   {0, small, large} x false-stop {neutral, moderate} = 6 configs —
   with a stated rule for which axis expands first if it is flat.

7. REWARD: components named, coefficients SWEPT, none pinned.
   terminal CLEAR; dense visibility improvement (on privileged vf);
   time cost; action/motion cost; false-stop penalty. Pre-recorded
   warning: Cheng et al. (CoRL 2018) measured an auxiliary visibility
   reward HURTING (0.663 -> 0.574); the dense coefficient is swept
   INCLUDING ZERO and the sweep is reported, not only its winner.
   The false-stop penalty sweep MUST include a value that makes
   bucket B merely neutral — bucket B is 8-15 % here and terminal, and
   STEP65 C showed 78 % of false stops fire within 0.05 of true CLEAR,
   so a large penalty would train the policy to avoid APPROACHING
   CLEAR.

8. STALL: DROPPED for Stage-1 — not a reward term, not a termination
   bucket. STALL v0 could not fire by construction (it required
   commanded > 20 mm/s against a constant 13.99 mm/s at A = 0.30) and
   the candidate replacement fires on 0.40 % of frames. Keep the
   DIAGNOSTIC only: cmd > 10 mm/s AND exec < 2 mm/s, logged, so the
   terrain stays visible. Record STALL v0's mis-specification.

9. OBSERVATION-SHIFT FLAGS, quantitative, reported not gating:
   continuous normalised fields — flag a median shift > 0.10 from the
   regime-matched reference, and report the fraction of frames outside
   that field's old p10-p90 envelope; binary fields (claim, latched,
   the source one-hot) — flag a prevalence change > 0.10.
   THE REFERENCE IS NOT STEP64's TABLE. STEP64 was computed on the
   UNSTRATIFIED pool; Stage-1 trains on the MIXED pool. Regenerate the
   reference from p3_results/stage0b/k1_mixed with
   stage0_obs_table.py — free, offline, and those cells carry b_fed and
   r_fed. Commit the regenerated table INTO the pre-registration.
   The policy changes which states it visits; that is the point. These
   flags are for interpretation, never for aborting a run.

10. THE CREEP, recorded as accepted: bounded at 0.059 rad, does not
    grow with episode length, 5.8 % of envs, onset before step 20 in
    67 of 67. The mechanism is NOT separated because the asset sets
    activate_contact_sensors=False and inter_all_min is over body
    origins, not surfaces. Accepted as a known residual WITH ITS BOUND;
    if any Stage-1 result is ever attributed to it, the bound is on
    record and contact sensors are the way to separate it.

11. THE LAUNCH PRECONDITION, explicit: Stage-1 runs only after the
    main-set student is frozen, its observation distributions are
    compared against the item-9 regenerated reference, the adapter is
    re-frozen, AND the baselines are RE-SCORED on the new student
    BEFORE training.
    Reason: D4 and circle steer on privileged vf, but (p) is NOT
    student-independent — its false-stop rate is student-dependent (the
    k straddle, STEP60), and a false stop FREEZES the arm, so D4's
    success@300 moves with the student even though its steering does
    not. If bucket B moves, the comparison is against a different D4
    than the one MARGIN was pinned against, and MARGIN would have to be
    re-justified.

B — THE STANDING YARDSTICK, promoted from a script to the instrument:

12. Generalise stage0b_paired_drivers.py into a documented module
    (paired_yardstick.py) that takes any two cell sets on matched
    scenes and returns: the 2x2 discordance table per seed and pooled;
    McNemar exact with a CI in ENVS; the realised discordance rate d
    and the 2b escalation verdict; and the A/A control table when
    repeat cells are supplied.
    Matched-scene validation is an ASSERT, not an assumption:
    start_vf, left_q, target_root and the LEAF GEOMETRY must be
    array-identical across the paired cells, and it refuses to run if
    they are not. It must also refuse to compare cells whose
    provenance differs — leaf_place, ray_band, reset_mode or the
    stratum spec — which is the never-pool rule made mechanical.
12b. PREREQUISITE for 12's leaf assert: the placed disc geometry
    (centre, normal, radius) is NOT currently saved — start_state.npz
    carries only leaf_vf_at_plan. Add it to start_state.npz first, or
    the assert is aspirational.
12c. Add an ONLINE observation assembler alongside
    assemble_from_cell, and a test that the two agree on a fixed cell.
    Training reads the online path; the pre-registered field table
    describes the offline one. Without the test they can diverge
    silently.
13. Self-test on the existing data: it must reproduce STEP65 A exactly
    — oracle vs memory +7 CI [-5.8, +18.7] p 0.324; memory vs circle
    +42 CI [+27.3, +52.6] p < 1e-4; A/A zero discordant pairs. Any
    disagreement means the module, not the record, is wrong.
14. Record it in the standing rules as THE yardstick for every driver
    comparison from here, including every comparison after the student
    swap. The seed spread is not the yardstick; the A/A band alone is
    not the yardstick.

HAND BACK: the A0 inventory; STAGE1_PREREG committed alone with its
hash; the regenerated mixed-pool observation table inside it; the
yardstick module with its self-test output and the leaf-geometry and
online-assembler prerequisites done; the standing-rule amendment.
NO cells, NO GPU. STOP.
