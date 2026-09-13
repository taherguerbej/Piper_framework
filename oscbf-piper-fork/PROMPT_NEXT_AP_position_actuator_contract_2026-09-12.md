> Execution update: the lead-aware target correction, solver reduction, warmup and fixed-fixture replay below have been implemented. Read the [v1.1 handoff](HANDOFF_AP_coupled_executor_v1_1_2026-09-12.md) first. Continue with its remaining Isaac, tracking/stop and deadline validation; do not repeat completed implementation as a new task.

# TASK — close the AP position-actuator safety contract

Continue the AP coupled-execution milestone. Read
`HANDOFF_AP_coupled_executor_2026-09-12.md`, the versioned execution contract,
`artifacts/ap_coupled_v1_2026-09-12_trial03/REPORT.md`, its full NPZ traces and
`results/tracking_diagnosis.json`, and the corresponding controller, Isaac adapter
and shared D2 action-bridge sources. Inspect current instructions, HEAD and worktree;
preserve unrelated work and all previous trials.

The current milestone has NOT passed. Although 86 CPU tests pass and every recorded
QP/bridge command satisfies its velocity inequalities, the integrated position target
and measured plant cross the modeled inter-arm margin. Constrained filter latency
also exceeds the 60 Hz tick budget. Do not start teacher qualification or learning.

## Required outcome

1. Establish a versioned, explicit contract from filtered command through the actual
   position actuator. Separate measured q, measured qdot, accumulated q_target,
   commanded target increment, feedback gain and the actuator response. Determine
   the defensible sampled-time and tracking-error assumptions from the actual source
   and available plant evidence. A new inequality on velocity alone is insufficient.
2. Reproduce the failure from the saved traces without motion. Add a regression that
   catches an unsafe accumulated target even when the old QP velocity residual is
   nonpositive. Include the harder case where the target is admissible but tracking
   lag or momentum makes the intervening trajectory unsafe. Do not claim an endpoint
   test proves trajectory invariance.
3. Implement a bounded correction appropriate to the justified plant model. If a
   tracking bound or dynamics assumption cannot be justified, explicitly limit the
   claim and retain a failure/stop gate. Do not silently clip after filtering, restore
   a fixed-right mask, substitute raw nominal commands after failure, or relax the
   collision inequalities. Check the represented actuator command before writing and
   measure the response after simulation steps. Validate the stop response itself.
4. Preserve nominal right HOLD, coupled authority over all 12 joints, measured-state
   yielding references, accepted HOLD-to-v5-R handover and view-loss pause. Preserve
   the AP tangent mapping and the shared training action semantics unless an explicit
   versioned change is required and documented. Keep historical paths unchanged.
5. Address timing with bounded solver profiling, warmup and deadline behavior. Check
   the installed QPax backend implementation rather than assuming its numerical floor
   or convergence semantics. Preserve hard constraints, independent residual checks
   and explicit failure handling. Do not count paused offline simulation as real-time
   evidence. Do not optimize by dropping safety rows without a justified equivalent
   formulation and verification.
6. Run meaningful CPU regressions first. Then replay the same six fixed trial03
   fixtures, starts, commands, target/range geometry, margins and 1:1/10:1 comparison
   in a NEW result directory. Keep N=1 and at most 120 commanded physics ticks per
   fixture; register any additional bounded stop-observation ticks before running.
   Do not tune scenes, margins, residual tolerances or durations to obtain a pass.
   Save faults, traces, source/config hashes and measured violations.
7. Check Isaac availability. If usable, validate the new opt-in action-manager path
   against the actual articulation: joint order and frames, exact camera/range source,
   real per-joint lead/effort bounds, one command owner, every physics substep,
   asynchronous resets, and frozen v5-R handover from the measured yielded posture.
   Begin at N=1; use N=4 only for reset isolation. If unavailable, finish independent
   CPU/PyBullet work and identify the precise unverified Isaac boundary. Do not mark
   the milestone passed from articulation doubles or a PyBullet run alone.

The simulation result must separately report QP feasibility, nonlinear target
admissibility, measured-state and inter-arm barriers, range bounds, actual velocities,
tracking error, solver status/timing, HOLD-reference behavior and source transitions.
A positive mesh distance does not excuse a negative modeled safety margin. A successful
source switch does not qualify reacher performance from yielded postures.

Deliver code, tests, a versioned contract, fresh bounded results, a concise report and
handoff. State implemented versus verified versus failed/unavailable behavior. Continue
routine authorized implementation autonomously, but do not invent missing physical
assumptions or call a failed experiment successful.

No hardware, CAN, training, teacher qualification runs, datasets, baseline campaign,
automatic operational margin selection, CLEAR change or usable-view threshold change.
The dedicated tangent teacher and reacher-validated usable-view experiment remain later
stages, after this execution gate is established.
