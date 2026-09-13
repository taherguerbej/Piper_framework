# TASK — AP coupled executor, weighted nominal HOLD, and continuous handover

Implement and validate the next AP execution milestone. This prompt is an execution
specification, not a request for another plan. Complete the authorized code, tests,
bounded simulation checks and handoff. Stop before teacher qualification, learning,
dataset generation or hardware motion.

## 1. Objective and architecture

The right arm is under **nominal HOLD** throughout acquisition and recovery, but is
not mechanically frozen. A **single coupled 12-DoF OSCBF** continuously has authority
over both arms. It may move the right arm reactively when constraints require it.
At accepted handover, the right nominal source switches from HOLD to v5-R while
the same safety layer remains active. The left nominal source switches to camera HOLD.

Build this execution path:

```text
left acquisition/AP/camera-HOLD source -> left nominal joint motion
right HOLD/v5-R source                -> right nominal joint motion
both nominal motions + measured state -> coupled OSCBF
filtered command -> reconciled command bridge -> both arms
```

Initial yielding is deterministic weighted constraint resolution inside this coupled
filter. Do not add a learned yielding policy, mirroring, or a retreat-posture planner.
Those are separate future hypotheses. A diagnostic fixed-right constraint may be used
in tests, but it is not the main architecture.

## 2. Scope, sources and preservation

Inspect the actual checkout, applicable repository instructions, HEAD and worktree
before editing. Preserve unrelated changes and historical artifacts. The relevant
projects are `oscbf-piper-fork` and `isaac_so_arm101` under `/mnt/data`; adapt paths
to the available checkout rather than assuming all folders are writable.

Read these sources and follow the necessary call paths:

- `oscbf-piper-fork/AP_IMPLEMENTATION_STEPS_2026-09-10.md`.
- `isaac_so_arm101/HANDOFF_STEP68_ap_first_stop_contract_2026-09-10.md` and its
  `AP_EPISODE_CONTRACT_first_stop_v1` JSON/Markdown.
- `oscbf-piper-fork/oscbf/dual_arm/dual_config.py`.
- `oscbf-piper-fork/oscbf/dual_arm/dual_env.py`, `dual_policy_deploy.py`,
  `v5r_deploy.py`, and `filter_diag.py`.
- `isaac_so_arm101/scripts/rsl_rl/ap1_osc.py`, `ap1_common.py`,
  `v5s_student_adapter.py`, and the action/command bridge definitions they use.
- The v5-S and v5-R training action/observation configurations and existing tests of
  deployment/training action-space equivalence.
- The installed CBFpy implementation/configuration, including solver relaxation,
  control limits and objective conventions. Prefer installed code over assumptions
  from a different library version.

Known facts to verify: AP currently emits position actions and has no runtime
inter-arm CBF; the dual-arm filter is a joint-velocity formulation. `DualPiperFullConfig`
currently uses `P=I`, `q=-u_nom`. Its stored `objective` argument does not by itself
provide per-arm weights. v5-S emits six left-joint actions; AP uses tangent commands.

Use a new versioned integration/module or opt-in path. Preserve default legacy behavior
and frozen benchmarks. Existing AP assertions that right commands remain constant
belong to the historical path; replace them with nominal-source/final-command assertions
only in the new path. Do not erase the distinction between these controller versions.

## 3. Write the execution contract before simulation results

Create a short versioned Markdown + machine-readable contract covering:

- Arm/joint ordering, coordinate frames, units, control/physics periods and update rates.
- Each phase's left and right nominal source; exactly one final command writer per arm.
- Tangent basis, action normalization and amplitude mapping. Preserve the existing AP
  mapping for this milestone; do not change amplitude or add a radial action.
- Position-target to nominal-velocity mapping and filtered-velocity to executed-target
  mapping, with measured state, bounds, integration and tracking assumptions.
- HOLD anchor behavior, handover transitions, stale inputs, filter failure and reset rules.
- Weight configuration, collision geometry, margins, constraints, solver tolerances,
  relaxation policy and logging schema.

Record source/configuration hashes before simulation checks. Separate specifications
from measured properties. Do not claim a velocity-level inequality certifies a physical
position-controlled robot without validating the execution assumptions.

Keep `first_stop_v1`, analytic CLEAR=0.90 and the existing `(p)` behavior unchanged.
In this milestone, handover acceptance is an explicit supervisor input/test fixture;
do not pretend that a new reacher-validated usable-view gate already exists.

## 4. Implement weighted tracking of nominal commands

Expose finite, strictly positive per-arm weights with equal-weight defaults:

```text
u = [qdot_left, qdot_right]
W = block_diag(w_left * I6, w_right * I6)
objective = 0.5 * (u - u_nom)^T W (u - u_nom)
P = W
q = -W @ u_nom
```

Check the library's exact convention. Update both terms consistently: changing only
`P` distorts the unconstrained nominal solution. Reject invalid weights. Do not encode
arm priority by weakening collision barriers or assigning safety slack penalties to
one arm. Keep safety constraints identical across the weight comparison.

Compare only `1:1` and the proposed `10:1` left:right ratio in this milestone. Higher
left weight means deviating from left nominal motion costs more, so right corrections
are preferred when feasible. It does not force mirroring, guarantee right movement,
or establish strict lexicographic priority. Both arms must still respect their limits.

Do not automatically reverse weights at handover. Preserve camera-view requirements
and make any phase-dependent weight choice explicit. For the handover plumbing test,
hold the chosen weights constant while switching the right nominal source.

## 5. Implement nominal HOLD without removing safety authority

HOLD is a bounded nominal position/velocity objective supplied to the coupled filter.
Never overwrite the right component of its output with zero or a frozen joint target.
Do not reuse a deployment `--mode hold` branch that replaces the final command with
zeros. Nominal HOLD and the existing command-suppression test mode are distinct concepts.

Specify and test how the HOLD reference responds to a safety-induced displacement.
For this first implementation, use a yielding HOLD that can retain the attained
posture after intervention rather than continuously demanding return into a constrained
region. Use measured/realized state and documented intervention entry/exit logic;
do not update an anchor from an unexecuted predicted correction. Ordinary tracking
error must not silently redefine the desired HOLD posture on every tick.

Log HOLD reference, nominal velocity, filtered velocity, applied target and measured
motion separately. A zero right nominal command does not imply a zero filtered command;
zero commanded velocity does not prove mechanical immobility.

## 6. Reconcile geometry, constraints and command execution

Reuse the dual-arm collision infrastructure where appropriate, but verify its robot
geometry, joint conventions and base transforms against the AP assets. Include relevant
camera/mount and carried-object geometry or explicitly identify unsupported coverage.
Link-origin distances are not surface separation. A copied default margin is not a
validated margin for another geometry or timing model.

Audit Jacobians/gradients at representative states, distance signs, units and the
collision-pair set. Verify that the initial states used for smoke tests satisfy the
modeled constraints. Inspect whether solver relaxation is enabled; the new path must
not silently relax collision constraints to keep the nominal motion progressing.
Expose infeasibility and route it to a documented bounded stop response.

The final admissible command must account for joint/range/velocity constraints as
well as inter-arm collision. Avoid a chain in which a later clip or independent
filter invalidates a previously satisfied inequality. Check the command after its
actual bridge/integration path. Synchronize OSC command state with the applied filtered
command so it does not accumulate unexecuted demand.

Use actual measured control/physics periods. Check sample time, tracking error,
interpolation and stale-state assumptions. If available plant evidence is insufficient
for a physical guarantee, report the precise modeled property validated and the gap.

Runtime inter-arm constraints must be active on every commanded phase, including
acquisition, recovery, view verification and reaching. If a nominal source is inactive,
its arm remains part of the coupled constraint problem.

## 7. Handover and supervisor plumbing

Implement/test this source transition without changing the final safety path:

```text
Before acceptance: left recovery -> nominal; right HOLD -> nominal
At acceptance:    left camera HOLD -> nominal; right v5-R -> nominal
Every tick:      both nominal commands -> same coupled OSCBF -> command bridge
```

Initialize references from the actual state and preserve action-bridge conventions.
Test for discontinuities, stale policy commands, duplicate writers and a one-tick
filter bypass. Validate the plumbing first with deterministic stand-ins, then connect
the existing frozen v5-R inference path if its dependencies are available. No learning.

Handover from a yielded right posture is an input-distribution change for v5-R.
Record this limitation; a source-switch test is not proof that the reacher works from
all yielded postures. If the camera view becomes invalid during reaching, the supervisor
must pause nominal reaching and request revalidation/recovery while preserving safety
authority. Exercise this with an injected validity event; do not invent a new view gate.

## 8. CPU tests before simulation

Implement meaningful tests of behavior, not just configuration equality:

1. With no active constraints, weighted and unweighted solutions reproduce `u_nom`.
2. Equal weights preserve the old identity-objective solution within numerical tolerance.
3. An analytic one-dimensional coupled separation fixture confirms weight direction:
   minimizing `wL*(vL-v)^2 + wR*vR^2` subject to `vL<=vR`, for `v>0`, yields
   `vL=vR=wL*v/(wL+wR)`. Increasing left priority shifts correction toward the right.
4. A feasible nominal HOLD produces no optimizer-induced right motion. An inter-arm
   constraint can produce a nonzero right output despite right nominal HOLD.
5. Right-arm limits can force left modification; joint-wall-only blockage is not
   incorrectly attributed to the right arm. Check active-constraint diagnostics.
6. HOLD reference updates use actual intervention/motion and do not oscillate between
   the original and yielded posture in the test sequence.
7. Every phase uses the coupled filter; a handover switches nominal source without
   changing command authority. Inject camera-validity loss and exercise the pause path.
8. Final bridge/integration output matches its documented filtered command semantics;
   incompatible downstream clamping is detected rather than concealed.
9. Invalid weights, non-finite/stale state, solver failure and infeasibility produce
   explicit failures/stop behavior, never raw nominal-command fallback.
10. For any vectorized state/history implementation, asynchronous resets cannot alter
    another environment's references, sources, counters or diagnostic history.

Use independent analytic or geometry checks where useful. Run relevant existing bridge
and controller regression tests. Broaden testing only if failures or new changes justify it.

## 9. Bounded simulation verification, no hardware

After CPU checks pass, use a small deterministic smoke suite, not a baseline campaign:

- Feasible left motion with nominal right HOLD and inactive inter-arm constraints.
- Requested left motion that activates an inter-arm constraint with room for right yielding.
- The same situation with a constrained right arm, requiring left modification.
- A left-joint-wall case where moving the right arm would not solve the problem.
- An explicit accepted-handover event and a subsequent injected view-invalid event.

Start at N=1. Exercise N=4 only if needed to verify the vectorized implementation;
terminate cases at or before 300 control transitions. Use a fixed scene/command fixture
list recorded before execution. For the yielding fixture compare `1:1` and `10:1` with
identical starts, commands and safety constraints. Report these as controller tests,
not evidence of AP recovery improvement or collision certification.

Use one Isaac process at a time if Isaac is required. Check existing processes and
available runtime first; do not kill unrelated work. Do not run long sweeps, render
datasets, train networks, issue CAN commands or enable hardware. If simulator or
dependency access is unavailable, complete CPU work and report the exact unverified
integration boundary. Do not mark the full milestone passed on CPU evidence alone.

Measure minimum modeled separation, constraint residuals and violations, solver
status/latency, nominal/filtered/applied/measured motion for both arms, left task-motion
error, right correction magnitude, HOLD-reference evolution and source transitions.
Trace the actual commands sent to the simulated actuators; observing only QP output
is insufficient.

## 10. Deliverables and completion rule

Deliver:

1. Versioned execution contract, source/config hashes and integration inventory.
2. Coupled executor/HOLD/handover implementation with compatible defaults and clear
   configuration for equal versus asymmetric arm weights.
3. CPU tests and exact reproduction commands/results.
4. New smoke-result directory with fixture provenance, per-step traces and concise report.
5. Handoff stating implemented versus verified versus blocked behavior, limitations,
   files changed, residual risks and the next bounded task.

Complete the milestone only when tests establish the actual command path and the
available simulator checks pass. If some verification is blocked, retain the concrete
implementation and tests and identify the missing evidence. Do not request new approval
for ordinary authorized implementation choices; do not reinterpret missing evidence as
success or launch unrelated experiments to work around it.

The next tasks remain separate: finish observation/statistical contracts; qualify the
dedicated tangent teacher under this same executor; define and reacher-validate a new
usable-view contract; satisfy dataset/final-student requirements; regenerate baselines;
then run bounded BC/DAgger and PARTIAL RL as justified. The 5 pp NI margin remains unpinned.

No teacher qualification run, demonstration collection, BC, PPO, main-set generation,
hardware deployment, automatic margin selection or direct lowering of CLEAR is part
of this task. Return links to the code, tests, contract, smoke report and handoff.
