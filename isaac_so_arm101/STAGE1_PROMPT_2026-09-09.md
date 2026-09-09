TASK — Stage-1: the DEPLOYABLE-OBSERVATION question. Branch dev/hw-mainset.
Train ONE policy. freeze/sim-v1 untouched. NO controller redesign, NO stop
tuning, NO perception retraining, K = 1 only.

WHY THIS QUESTION AND NOT THE OTHER ONE (from Stage-0b item A):
  The pre-registered criterion fired (+9 envs) and then did NOT survive the
  paired test: oracle - memory = +7 envs on 384 matched scenes, 95 % CI
  [-5.8, +18.7], exact p 0.324, against an A/A churn floor of ZERO
  discordant pairs and a positive control (memory - circle) at +42, CI
  [+27.3, +52.6], p < 1e-4. Re-measured on the mixed pool the sign FLIPPED
  to -4, CI [-14.7, +7.5]. No target is claimed on that row.
  The arithmetic that follows from it: at 3 seeds x 128 the paired test
  resolves >= 4.3 percentage points (16.5 envs of 384). The ENTIRE
  privileged headroom the oracle ever showed over D4 is 1.8 pp. So
  "train RL to beat D4 given the same information" is not fundable at any
  seed count we will pay for -- it needs ~18 seeds to resolve an effect
  that may be zero.
  What no row has EVER tested: every driver measured to date -- circle,
  cue, memory/D4, oracle, planner -- steers on the PRIVILEGED analytic vf
  (AP3_CLOSEOUT section 5, STEP64 section on the loop). A Stage-1 policy
  reads RL_AP_OBS_SPEC_V0 and nothing else. That is a strictly harder
  problem and it is the open one.

THE QUESTION, stated as it will be tested:
  Can a policy on the DEPLOYABLE observation MATCH D4 driving on
  PRIVILEGED vf, on the same scenes?
  This is NON-INFERIORITY, not superiority. Pre-register the margin
  BEFORE training: the policy is non-inferior if the paired oracle-style
  statistic (policy - D4, success@300, matched scenes) has a 95 % CI whose
  LOWER bound is above -MARGIN. Proposed MARGIN = 5 pp (19 envs of 384);
  the operator sets the final value before any cell runs. A result whose
  CI straddles -MARGIN is INCONCLUSIVE and must be reported as such, not
  as a pass.

PINNED (Stage-0b item B's distribution, unchanged, one axis only):
  sampler            --reset-mode direct --start-strata 0.15 0.15 0.70
  leaves             K = 1, --leaf-place ray --ray-band train  [0.20, 0.90)
  achieved start     exec_frac p10/p50/p90 0.69 / 1.00 / 1.00, min 0.62
                     start vf p10/p50/p90 ~0.28 / 0.57 / 0.85
                     acceptance 0.692 per draw
  horizon            300 RECOVER steps; report success@150 and success@300
                     and time-to-CLEAR med/p90
  right arm          static: --right-anchor-q REST
                     --right-anchor-cmd -0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077
  executor + stop    the (o) OSC/CBF and the (p) stop, both FROZEN
  observation        RL_AP_OBS_SPEC_V0, 15 dims, no privileged field
  comparator         D4 memory on the SAME scenes and seeds
  yardstick          the PAIRED per-scene statistic (stage0b_paired_drivers.py),
                     McNemar exact with a CI in ENVS. The seed spread is NOT
                     the yardstick and the A/A band is NOT the yardstick.
  official           128 envs x 3 seeds; debug N = 1

SETTLE THESE BEFORE TRAINING (all three are Stage-0b's open items):
  1. STALL v0 is MIS-SPECIFIED: it requires commanded > 20 mm/s and the
     executor commands a constant 13.99 mm/s at A = 0.30, so it cannot fire
     at any terrain. Either lower the bar (a candidate that fires: exec
     < 2 mm/s while commanded > 10 mm/s, which occurs on 115 frames and
     0.40 % of driving frames) or drop the bucket. A termination bucket
     that cannot fire must not enter a reward.
  2. The FALSE-STOP terminal penalty. Bucket B is 10-15 % here and it is
     terminal, so the policy will feel it. Stage-0b showed WHY it fires:
     78 % of false stops are within 0.05 of true CLEAR and vf_hat over-reads
     by a median +0.058 at the firing window -- a boundary effect, not a
     perception failure. The penalty is a SWEPT parameter and must include
     a value that makes bucket B merely neutral, so the policy is not
     trained to avoid approaching CLEAR.
  3. Whether the right-arm creep needs contact sensors. Bounded at
     0.059 rad, not growing, 5.8 % of envs, mechanism NOT separated because
     the asset sets activate_contact_sensors=False. Acceptable as a known
     residual OR enable sensors first -- the operator's call, but decide it
     before results are attributed to it.

REWARD — define and SWEEP, do not pin:
  terminal CLEAR reward; visibility improvement (dense); time cost;
  action/motion cost; false-stop penalty; stall penalty (only if item 1
  makes STALL fireable).
  The dense visibility coefficient is SWEPT INCLUDING ZERO. Pre-recorded:
  Cheng et al. (CoRL 2018) measured an auxiliary visibility reward HURTING,
  0.663 -> 0.574. Do not pin a large dense term. Report the sweep, not the
  winner alone.
  NOTE the asymmetry that makes this tractable: the reward MAY read
  privileged vf (it is not an input), so shaping on true visibility while
  the policy observes only vf_hat is legitimate and is probably the whole
  design. Say so explicitly in the spec.

ITEMS:
  A. NO-OP GATE first: 84/84 arrays against
     ap31/radial/bitid_default_seed12345 (stage0_noop_gate.py, sweep cells
     only). STOP and report if it fails.
  B. Build the training env: same harness, --driver policy. The policy
     emits the 2-D tangent command; the OSC/CBF converts it unchanged. The
     observation is assembled from RL_AP_OBS_SPEC_V0 and the contract test
     (stage0b/stage0_obs_contract_test.py) must PASS on a training cell --
     it is verified to fail on an injected privileged read.
  C. Train ONE policy per reward configuration, 3 seeds. Report learning
     curves and the per-field observation distribution DURING training
     against STEP64's table -- if the input distribution has shifted, the
     comparison to D4 is not on the same problem.
  D. Evaluate paired against D4 on matched scenes, 128 x 3, and report the
     2 x 2 discordance table, the CI in envs, and the non-inferiority
     verdict against MARGIN. Include the A/A control cell (the same policy
     twice) so the churn floor is measured, not assumed.
  E. Ablate the observation: retrain (or evaluate, if cheap) with c_hat
     alone, with vf_hat removed, and with the source one-hot removed. That
     is what says WHICH deployable field carries the signal, and it is the
     result that transfers to the main-set student.
  F. Report the four termination buckets, never merged, scored at [k-1].

PRE-REGISTERED READINGS (write these before any number is read):
  - CI lower bound above -MARGIN: the deployable policy MATCHES D4. That
    is the Stage-1 result and the case for the main set.
  - CI entirely below -MARGIN: the deployable observation is insufficient
    for this task at K = 1. Report which field the ablation says is
    missing. This is a real result and closes the question.
  - CI straddling -MARGIN: INCONCLUSIVE. Report the seeds required at the
    observed discordance rate and stop. Do not train longer to move it.
  - If the policy beats D4 outright (CI lower bound above 0): say so, and
    note that it contradicts nothing -- the privileged rows never tested
    this information set.

STANDING RULES: pre-registrations before cells; ONE axis per comparison;
3 seeds for adopted claims; the paired statistic as the yardstick; A/A
control measured in every comparison; per-cell launch dirs; one Isaac
process at a time; stop-related metrics at [k-1]; the no-op gate after
every edit; never pool a ray cell with a spec cell and never run a
spec-reconstruction tool on a ray cell.

NOT IN SCOPE: K > 1, the main set, hardware, perception retraining, any
change to (o) or (p), stop-disabled replays, the oracle-row target.

HAND BACK: the gate result; the reward spec with its swept ranges; the
training curves and the observation-shift check; the paired evaluation
table with the CI and the non-inferiority verdict; the observation
ablation; the four buckets; wall-clock. STOP — the main-set decision is
written from D and E.
