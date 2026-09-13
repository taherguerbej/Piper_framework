# AP teacher qualification — experiment design v0

2026-09-10. Records the operator's agreed direction and a proposed implementation design.
No teacher is qualified yet; no new trials or optimization were run for this document.
Numerical gates, scene counts and candidate parameters must be recorded before execution.

Architecture amendment: the right arm uses **nominal HOLD with continuous coupled
12-DoF OSCBF authority**, not an immobility constraint. Once validated, the same
weighted safety layer may move either arm in all teacher/control rows. See the current
[implementation steps](AP_IMPLEMENTATION_STEPS_2026-09-10.md) and
[next execution prompt](PROMPT_NEXT_AP_coupled_executor_and_nominal_hold_2026-09-10.md).

## Question

Can a dedicated privileged teacher reliably recover a live target observation from
HIDDEN, through the **same two-dimensional tangent action interface and executor**
intended for the student?

Teacher success is an empirical prerequisite for collecting BC demonstrations. Access
to privileged geometry is not itself evidence of recovery capability or imitability.

## Candidate and control

| Row | Action | Information | Purpose |
|---|---|---|---|
| Dedicated recovery teacher | `[a1, a2]` through the shared AP executor | True target/leaf geometry, analytic visibility, feasible motion | Main qualification candidate |
| Persistent tangent search | Same action mapping and executor | Defined prior, action/motion history and deployable validity signals | Simple recovery control |
| Optional v5-S diagnostic | Its native six-joint action | Its existing observation pipeline | Determines whether acquisition behavior escapes occlusion; not a matched tangent-action baseline |

Build the dedicated teacher from the existing probing/planning infrastructure, with
bounded lookahead or persistent exploration when all local visibility probes are zero.
Evaluate feasible paths rather than selecting an endpoint without checking how to reach
it. Log the requested tangent action and the command after filtering separately.

Freeze the action basis, units, amplitude mapping, executor, student/adapter version,
stop/detection rules and control budget for the main comparison. Use the same settings
for the teacher and persistent-search control. Use nominal right HOLD with the same
validated coupled safety layer and arm weights in both rows. Reactive right motion
is allowed through that filter; do not introduce a teacher-only yielding advantage.
Record any privileged pointing used by the executor.

## Entry cases and transition contract

Evaluate these cases separately:

- Target lost behind a leaf after a valid observation, with preserved target belief.
- HIDDEN start with a supplied, explicitly characterized prior.
- The same local-recovery cases with predefined prior errors or stale estimates.
- Out-of-image loss, as a separate failure mechanism.
- No useful prior, as a supervisor/fallback test rather than an assumed solvable
  target-centered tangent task.

Use held-out scene/leaf configurations and save full placed geometry, start states,
target belief/history, initial adapter observation and all subsequent frame IDs.
Matching seeds without saved geometry is not sufficient provenance for new cells.
Keep design/debug scenes separate from qualification scenes.

Define **reliable reacquisition** before collecting qualification results: a deployable
live-detection condition that persists for a specified window, with target association,
validity and timestamps. Audit its correctness against simulator ground truth. Report
both apparent reacquisition and correct reacquisition, including false reacquisition.
The privileged teacher must not receive an easier terminal gate than its control or
future student.

This gate hands control to PARTIAL refinement; it does not assert that the view is ready
for reaching. Set timeouts and mode-transition hysteresis explicitly. Record first
events immutably and preserve failed cases.

## Readouts and decisions

Report correct and false reacquisition by the fixed budget, detection persistence after
reacquisition, time to reacquisition, camera travel, requested versus realized motion,
constraint interventions, and failures by entry case. Use paired scene counts for the
two tangent-action rows. Do not substitute imitation loss for rollout performance.

Before execution, record the required recovery/persistence rates, tolerated false
reacquisition, safety checks, evaluation population and failure rule. These values are
currently unpinned; do not choose them from the qualification results.

- If the candidate passes its predeclared qualification criteria, freeze its version
  and collect demonstrations with deployable student observations/history and its
  tangent actions.
- If it fails, report whether the failure concerns exploration, action-space reachability,
  executor feasibility, perception, or transition logic. Improve the teacher or task
  specification before BC; do not assume the student will fix teacher failure.
- Even after teacher qualification, inspect whether similar deployable histories receive
  incompatible teacher labels. Privileged geometry may distinguish cases the student
  cannot distinguish. Address that information gap before interpreting BC failure.

BC follows a qualified teacher and a frozen observation/perception pipeline. DAgger
is a later response to demonstrated student-rollout distribution shift, not an automatic
next step or a remedy for unavailable actor information.

## Two independent dependencies

**Usable-view contract:** retain the existing CLEAR=0.90 diagnostic and `first_stop_v1`
benchmark. Define a separately versioned candidate acceptance gate using localization
validity/accuracy, temporal stability and hold verification. Validate it against
downstream reach outcomes before changing operational acceptance or training PARTIAL
refinement against it. This is not a direct lowering of CLEAR.

**Right-arm yielding:** first implement and validate the coupled runtime inter-arm
constraints and weighted nominal tracking. Compare equal and asymmetric arm weights in
a separate deterministic controller experiment before freezing the teacher's executor.
The right arm remains under nominal HOLD, while safety authority can move it reactively.
At accepted handover its nominal source switches to v5-R and the safety layer stays
active. Validate compatibility with yielded right postures. A planned retreat controller
is a later extension, not a prerequisite for this architecture.

The next implementation work is the common observation/action/transition interface and
the dedicated teacher qualification harness. Statistical repair remains necessary before
inferential policy comparisons. Neither the usable-view redesign nor yielding should
silently alter the completed STEP68 measurements.
