# AP implementation steps — coupled HOLD, recovery, and reaching

2026-09-10. The operator's latest architecture supersedes earlier proposals to keep
the right arm immobile during teacher qualification or to require a separate retreat
planner for initial yielding.

## Agreed architecture

During acquisition and recovery, the right arm receives a nominal HOLD command.
One coupled 12-DoF OSCBF continuously filters both arms' nominal commands. It may
move the right arm when constraints require a correction. At accepted handover,
the right nominal source switches to v5-R; the coupled safety layer remains active.

Initial yielding is the deterministic response of this weighted safety filter.
A separate retreat planner is a later option only if reactive yielding proves
insufficient. Safety-layer integration must be validated before intentional coupled
motion is used in teacher or policy experiments.

| Pipeline state | Left nominal source | Right nominal source | Final command authority |
|---|---|---|---|
| Acquisition | Existing acquisition controller | HOLD | Coupled OSCBF |
| HIDDEN recovery | Tangent recovery driver/teacher | HOLD | Coupled OSCBF |
| PARTIAL refinement | Tangent driver, later policy | HOLD | Coupled OSCBF |
| Candidate-view verification | Camera HOLD | HOLD | Coupled OSCBF |
| Accepted handover / reach | Camera HOLD | v5-R | Coupled OSCBF |

HOLD means a nominal objective, not zeroing an arm's command after the QP. If a
safety correction invalidates the accepted camera view during reaching, pause
the reach and revalidate/reacquire through an explicit supervisor transition.

## Step 1 — build and validate the coupled execution path

Execute [the guided prompt](PROMPT_NEXT_AP_coupled_executor_and_nominal_hold_2026-09-10.md).
Keep existing baseline/controller defaults unchanged; add a versioned AP integration.

Deliver one command path, nominal HOLD semantics, configurable positive arm weights,
handover ownership, geometry/frame checks, CPU tests and bounded simulation smoke
tests. Compare equal weighting with a proposed 10:1 left:right recovery preference.
Neither ratio is an operationally validated choice yet. The safety constraints remain
the same in both rows. Do not launch teacher training, BC, PPO or hardware motion.

**Completion evidence:** final commands reach both arms; constraints can induce right
motion despite nominal HOLD; unconstrained HOLD does not create right-arm drift from
the optimizer; right-arm limits can force left-motion modification; changing nominal
source at handover does not bypass/reset the safety layer.

## Step 2 — finish the observation, transition and statistical contracts

Resolve non-claim `vf_hat` and clipping semantics; name the projected/raw command
ratio accurately; distinguish requested, filtered, commanded and measured motion.
Implement online/offline equivalence and frame stacking plus a persistent target
belief, its age and validity. Include the right arm's measured state and useful
constraint information now that it can yield.

Specify deployable HIDDEN/PARTIAL transitions, reliable reacquisition, candidate-view
verification and budget/reset behavior. Preserve history across temporary detection
loss while isolating asynchronous episode resets. Keep true geometry out of actor
mode selection and clearly document any privileged executor geometry.

Repair the paired risk-difference instrument before inferential comparisons. Distinguish
training seeds, evaluation scenes and repeated renders; preserve the old conditional
CI only as legacy. The 5 pp NI margin remains unpinned.

## Step 3 — qualify the dedicated privileged tangent teacher experimentally

Use the same frozen coupled executor, weights, perception, action mapping, nominal
right HOLD and reacquisition gate for teacher and persistent-search control. Right
corrections are allowed through the safety filter in both rows. Record their cost and
effect; do not give only the teacher a yielding executor.

Use saved matched scenes with full leaf geometry and initial observation/history.
Test leaf occlusion after prior visibility, HIDDEN starts with a known prior, prior
errors and out-of-image loss separately. No-prior cases test broader-search fallback.
The teacher must plan feasible tangent motion through regions with no immediate
visibility gradient. Native v5-S is an optional diagnostic, not the default teacher.

**Completion evidence:** predeclared correct/false reacquisition, persistence and
time/path criteria on held-out scenes. Inspect demonstration ambiguity under student
observations before moving to BC. See the amended
[qualification design](AP_TEACHER_QUALIFICATION_EXPERIMENT_v0_2026-09-10.md).

## Step 4 — validate usability against the reacher

Keep CLEAR=0.90 and `first_stop_v1` as existing diagnostics/benchmarks. Define a
separate candidate gate using target-estimate validity/accuracy, temporal stability
and hold verification. Test whether accepted views predict successful reaching,
including the right postures produced by yielding and any camera movement induced
by the safety layer during the reach.

Calibrate on development scenes, freeze the gate, then evaluate on held-out scenes.
Do not lower CLEAR to improve the reported rate. A reacher-validated `usable_view`
contract needs its own episode, failure and deadline definitions and baselines.
This track can proceed alongside teacher qualification once its interfaces work.

## Step 5 — complete dataset and student prerequisites; rebaseline

Add leaves and actual AP range/rare-case coverage to the dataset generator. Pass the
unchanged historical pilot gate and the separate small AP-design gate before large
generation. Train/accept/freeze the final student and adapter. Record initial frames,
scene identities and geometry so later comparisons are reproducible.

Requalify perception-dependent teacher/transition behavior if it changes with the
student. Generate fresh circle/D4/oracle and recovery controls under the selected
coupled executor and operational contract. STEP68's old fixed-command trajectories
cannot establish performance of this new closed-loop controller.

## Step 6 — run bounded learning experiments

Build/validate the registered training environment before optimization. Start HIDDEN
BC only with a qualified compatible teacher and frozen student inputs. Add DAgger
for demonstrated rollout distribution shift. Train PARTIAL refinement only after
its usable-view objective is defined and validated. Keep reward selection and final
evaluation scenes separate, and use independent training runs.

Evaluate modes individually and the complete acquisition → recovery → accepted
handover → reach chain. Measure usable handovers and downstream reach success along
with visibility, false transitions, time, motion, and safety interventions. A merged
mode-conditioned policy, stronger exploration or planned right-arm retreat is a
later named experiment, justified by failures of the simpler system.

## What starts now

The next prompt executes **Step 1 only**, through its tests and report. It supplies
the motion/ownership foundation for subsequent work. It does not attempt the entire
learning pipeline in one run or replace completed historical measurements.

## Execution update — 2026-09-12

Step 1 now has the v1.1 position-command correction, 88 passing CPU tests and six
passing unchanged PyBullet fixtures (720 physics ticks). The observed accumulated-
target margin failure is fixed. Constrained solves are roughly 1 ms at the median;
handover still has callback timing overruns. Actual Isaac integration, tracking and
physical-stop guarantees remain unverified. See [the current handoff](HANDOFF_AP_coupled_executor_v1_1_2026-09-12.md).

Validate the actual Isaac path and remaining execution assumptions before teacher
qualification or learning. Preserve the failed trial03 evidence and the corrected
trial06 fixtures; do not rerun a baseline campaign or change CLEAR to bypass this gate.

The follow-up v1.2 audit adds independent fresh-state stops, robust batch-fault
handling and 91 passing CPU tests. Two fault-stop rehearsals also retain the modeled
and range constraints during observed stopping. The CPU-thread comparison did not
reproduce the timing overruns; no default thread change was made. See the
[latest handoff](HANDOFF_AP_coupled_executor_v1_2_2026-09-12.md).
