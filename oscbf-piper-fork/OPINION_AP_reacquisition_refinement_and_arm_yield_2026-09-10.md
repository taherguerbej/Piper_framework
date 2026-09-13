# Opinion — AP reacquisition, viewpoint refinement, and right-arm yielding

2026-09-10. Technical recommendation responding to the proposed architecture.

**Operator direction confirmed after this review:**

- Teacher qualification is an experiment. The intended teacher is a dedicated privileged
  recovery teacher emitting the same tangent actions as the student.
- Do not lower CLEAR directly. Define and validate a usable-view contract against the
  reacher before changing the operational acceptance criterion.
- Right-arm yielding is a separate deterministic controller experiment, conditional on
  runtime inter-arm safety being implemented and validated.

These three decisions supersede tentative alternatives below. Other implementation
details remain proposals. The frozen `first_stop_v1` contract is unchanged. The
[teacher qualification experiment design](AP_TEACHER_QUALIFICATION_EXPERIMENT_v0_2026-09-10.md)
makes the first decision concrete; no qualification runs have been performed yet.

**Subsequent operator clarification:** right HOLD is nominal, not mechanical freezing.
One coupled 12-DoF OSCBF retains authority over both arms throughout acquisition,
recovery and reaching. At accepted handover, the right nominal source becomes v5-R.
This supersedes the fixed-right qualification and separate retreat-supervisor proposals
in the original review below. Initial yielding is weighted reactive constraint resolution;
a retreat planner is a later extension. The current authoritative sequence and bounded
execution task are [the implementation steps](AP_IMPLEMENTATION_STEPS_2026-09-10.md)
and [the guided prompt](PROMPT_NEXT_AP_coupled_executor_and_nominal_hold_2026-09-10.md).

**I support the decomposition. I would first establish what constitutes a usable
handover and whether a teacher can solve HIDDEN recovery through the actual AP
action interface. I would introduce right-arm yielding as a separate controller
experiment after runtime collision constraints are integrated and validated.**

Three changes are being proposed together: a new operational endpoint, a new
reacquisition behavior, and a moving second arm. Each makes sense to investigate,
but changing all three in the first learning experiment would make failures hard
to diagnose and invalidate the comparators we just reconstructed.

## 1. What the current results establish

The completed [STEP68 handoff](/mnt/data/isaac_so_arm101/HANDOFF_STEP68_ap_first_stop_contract_2026-09-10.md)
reports these first-stop-terminal outcomes on the same 384 mixed-pool scene cases:

| Driver | Correct stop @300 | True CLEAR before termination @300 |
|---|---:|---:|
| Circle | 149/384 = 38.80% | 210/384 = 54.69% |
| D4 memory | 178/384 = 46.35% | 240/384 = 62.50% |
| Oracle | 170/384 = 44.27% | 233/384 = 60.68% |

D4 reaches CLEAR without delivering a correct stop in 62 cases: 55 timeouts and
7 subsequent false stops. It also has 45 false stops without earlier CLEAR.
These findings justify distinguishing view acquisition, persistence, and successful
handover. They do **not** establish that an 80–85% view would let the reacher succeed,
or that lowering the stop threshold would improve the complete pipeline.

All accepted starts in this population are PARTIAL. Some trajectories become hidden,
but these data are not a dedicated HIDDEN-start reacquisition benchmark. Likewise,
low wall-projection ratios do not establish that the right arm caused the constraint:
the existing wall projection primarily concerns left-joint limits.

## 2. Make “usable view” a reacher-facing contract

I agree with treating 90% analytic visibility as a diagnostic rather than an eventual
universal definition of usefulness. A stable, sufficiently accurate target estimate
is closer to what the reacher needs. However, “maximize view quality” still needs an
operational stop and a time budget; otherwise the policy can keep improving forever.

I would define a prospective `usable_view_v2` around a deployable acceptance gate:

- A valid, correctly associated target detection persists over a specified window.
- The target estimate is stable in the **robot/base frame**, with an error or
  uncertainty criterion calibrated against held-out ground truth. Camera-frame
  stability alone is misleading while the camera moves; stability alone also cannot
  detect a consistently biased estimate.
- The available sensing supports the reacher's required position accuracy, with
  validity, clipping and range checks appropriate to the operating setup.
- Camera motion has settled sufficiently for handover, and the current right-arm
  posture supports the intended reaching stage.

Set the thresholds using measured localization error and downstream reach outcomes,
not by choosing a lower visibility bar because it increases the success count.
Keep analytic true-vf curves, the legacy `(p)` gate, and `first_stop_v1` scores as
diagnostics during that validation. Do not retroactively relabel their failures.

Separate a **candidate usable view** from **accepted handover**: stop camera motion,
verify the estimate over a short hold window, then transfer ownership to the reacher.
If verification fails, return to recovery while the overall time budget remains;
record the rejected candidate. This is a different episode contract from
`first_stop_v1`, with its own terminal events, deadlines and baselines. Observation
dropout during right-arm reaching also needs an explicit pause/reacquire rule.

The minimum useful experiment is a matched comparison of accepted-view quality and
downstream reach success across visibility/stability bands. Offline saved traces can
screen candidate gates where the necessary signals exist; proving downstream value
requires bounded end-to-end trials. A new gate can alter subsequent motion, so offline
rescoring alone does not establish its closed-loop performance.

## 3. Separate recovery modes; make transitions observable

The hierarchy is technically sensible if it supports loss of detection and failed
handover, rather than assuming every transition moves forward:

```mermaid
flowchart LR
    A[Acquisition / global search] --> H[HIDDEN reacquisition]
    A --> P[PARTIAL refinement]
    H -->|Reliable live detection| P
    P -->|Detection lost| H
    P --> U[Candidate usable view]
    U --> V[Hold and verify]
    V -->|Accepted| R[Right-arm reach]
    V -->|Rejected| P
    R -->|Observation invalid| S[Pause reach and reassess]
    S --> H
```

Use deployable detection validity, source and age to select modes. Simulator true vf
can label evaluation strata and train privileged critics/teachers, but must not secretly
choose HIDDEN versus PARTIAL for the deployed actor. Use separate entry/exit thresholds
and persistence to prevent mode chatter. Define counter and history resets explicitly.

Start with separate HIDDEN and PARTIAL behaviors and a common observation/action
implementation. Neither necessarily needs its own learned network at first: a scripted
reacquisition baseline is valuable. Preserve target belief across mode switches;
clear it at episode reset or verified target reassignment, not automatically on every
temporary loss of detection.

Eventually compare separate policies against one mode-conditioned policy using the
same observations, budgets and safety layer. Sharing a network is an implementation
and learning hypothesis; the supervisor and handover contract should remain explicit.

Distinguish **lost after a valid observation** from **never observed/no useful prior**.
The first supports local reacquisition. The second may require broader search and cannot
assume a meaningful target-centered tangent plane is already available.

## 4. Qualify a dedicated teacher native to the AP interface

Run a teacher qualification experiment before choosing BC or direct RL. The main
candidate is the dedicated privileged tangent-action teacher. v5-S is an optional
diagnostic comparator, not a prerequisite or the default source of demonstrations.
Ground-truth bearing is useful for pointing, but it does not itself encode which way
to move around an opaque leaf. v5-S could remain accurately pointed through an occluder.

There is also a concrete interface mismatch. The current
[v5-S action configuration](/mnt/data/isaac_so_arm101/src/isaac_so_arm101/training/dual_piper_v5s_env_cfg.py:102)
emits **six normalized left-arm joint actions**. It does not emit the AP tangent pair.
Consequently `(student observation, teacher tangent action)` is not currently an
available training tuple just because v5-S can be run in the scene.

Do not take two joint-action components or casually project six numbers into two.
If reusing v5-S, reconstruct its camera motion with the correct action integration,
timing and FK, then test how much of that motion can be reproduced by the common
tangent executor. Replay the resulting two-dimensional commands and measure recovery.
Radial motion, orientation changes and null-space choices may carry the original
teacher's success; their loss can invalidate it as an AP teacher.

**The agreed target is a dedicated privileged teacher operating through the same
two-dimensional executor**, reusing the existing
[AP planner/probe infrastructure](/mnt/data/isaac_so_arm101/scripts/rsl_rl/ap1_osc.py:536).
This is a starting point, not an already validated HIDDEN teacher. Local visibility
probes can all be zero under deep occlusion. Add bounded rollout/lookahead or persistent
feasible exploration so it can cross a region with no immediate visibility improvement.
Evaluate paths as well as attractive endpoints, and terminate on the same reliable
deployable detection condition used by the student.

My order of preference is:

1. Compare a simple persistent tangent search and the dedicated privileged tangent
   teacher on the same HIDDEN cases. Optionally include v5-S in its native action space
   as a diagnostic. Build a tangent conversion only if that diagnostic justifies the
   extra work; do not make conversion a dependency of the dedicated teacher.
2. If a compatible teacher works, start with a bounded BC experiment after freezing
   the student observation pipeline. Keep demonstration splits grouped by scene/trajectory.
3. Use DAgger if rollout errors arise from visiting states absent from the demonstration
   distribution. Query the teacher on student-visited simulator states and retain a
   separate evaluation set. That is the distribution-shift problem DAgger addresses.
   [Ross, Gordon and Bagnell, 2011](https://proceedings.mlr.press/v15/ross11a.html).
4. Consider direct RL if no useful teacher emerges, or as subsequent improvement over
   a working initialization. It is not my first debugging instrument for this new mode.

**A privileged teacher can also create contradictory labels for the student.** Two
hidden scenes may present the same deployable history while their unseen leaf geometry
requires opposite teacher actions. A deterministic squared-error BC policy may average
those actions into little motion. More demonstrations and DAgger cannot reveal information
that the actor never observes. Inspect label ambiguity; give the actor useful history
and observable scene cues, and allow persistent information-gathering actions. Judge
reacquisition success in rollout, not imitation loss alone.

## 5. Keep the shared tangent interface, with explicit limits

Sharing `[a1, a2]` is the right initial abstraction: it makes the two modes use the
same low-level execution, units, feasibility handling and action logging. Define the
basis, normalization and magnitude mapping exactly. The existing scripted drivers
emit unit directions with amplitude supplied separately; a new policy interface must
state whether vector magnitude controls speed or only direction.

The important limitation is the **reference used to construct that plane**. During
hidden recovery, a deployable system needs a remembered/prior target estimate and
its age/uncertainty. Transform a stored base-frame estimate through current measured
FK into the camera frame. Do not keep treating an old camera-frame bearing as current
after the camera moves. With no usable prior, hand control back to broader acquisition.

The present AP executor uses privileged target geometry for pointing/tangent construction.
It can remain a deliberately scoped simulation executor, but then the result is still
“deployable actor observations under a privileged geometric pointing executor.” BC
does not remove that dependency.

Start HIDDEN recovery at the same amplitude and horizon as the control condition.
My first exploration change would be persistence/history, followed by a separately
tested longer budget. Increase amplitude only if evidence shows that insufficient
travel is limiting recovery. During uncertainty, faster movement can also worsen
tracking, skip detection opportunities, and consume clearance.

Report reacquisition versus elapsed time and camera path length, plus sensing validity
and collision-layer intervention. When changing amplitude or horizon, compare at
matched time/travel budgets where appropriate. If two-dimensional motion repeatedly
cannot escape otherwise recoverable cases, add a separately evaluated retreat/radial
primitive; do not treat the tangent manifold as universally sufficient.

## 6. HIDDEN observations: preserve a belief, not just a blank frame

I would supply these deployable quantities, with explicit timestamps and missing values:

| Information | Why it matters |
|---|---|
| Last valid target estimate in a stable frame, transformed to the current camera | Defines the local search reference as the camera moves |
| Time since last live detection; estimate age and calibrated uncertainty/validity | Distinguishes a recent occlusion from an exhausted prior |
| Current perception outputs, confidence, claim, LIVE/BRIDGE/PRIOR and clipping/range validity | Indicates whether reacquisition is real or only a carried estimate |
| Measured camera displacement from encoders/FK over recent steps | Shows where the camera actually went |
| Previous requested tangent actions and projected-command ratio | Separates intent from command filtering; the ratio is not measured motion |
| Left joint state/velocity or useful joint margins and feasible-direction features | Makes a blocked search direction observable |
| Right-arm state and runtime inter-arm constraint information, once yielding exists | Explains changes in available workspace |
| Mode, elapsed budget, and bounded recent history | Supports persistent search and consistent transitions |

Start with frame stacking plus persistent belief fields. A short frame stack alone
cannot retain a target last seen before the stack began. Resolve the existing non-claim
`vf_hat` semantics before using it; finite non-claim values are not automatically
reliable visibility measurements. Add compact RGB/depth/occluder cues only if they
provide information that the first interface demonstrably lacks and are available on
the intended sensor. Synthetic short-range coverage does not establish ZED usability.

## 7. Deterministic right-arm yielding and runtime collision constraints

The proposed “move only when needed” behavior is preferable to mirroring. I would make
yielding a supervisor around the shared motion executor, with hysteresis and a bounded
retreat budget. It is a separate source of camera workspace, not part of the first AP
policy's action vector.

First identify **why** a requested camera movement is constrained. A joint limit,
singularity, range barrier, external obstacle, or inter-arm constraint needs a different
response. A low existing `wall_projection_ratio` is not a reason to move the right arm.
Use active inter-arm constraints and a short predicted motion to establish that yielding
can improve feasibility. A diagnostic solve without inter-arm constraints can estimate
their contribution, but its result must never be sent to the robot.

My first yielding implementation would be conservative:

1. Try the requested left motion with the right arm holding, through runtime collision
   constraints. If feasible, leave the right arm stationary.
2. If inter-arm geometry persistently blocks progress, pause or slow the left arm and
   evaluate a small set of right-arm retreat candidates. Check the entire retreat path,
   its own collisions, and the predicted improvement to the requested left movement.
3. Execute the best admissible small retreat under the same runtime safety layer;
   re-evaluate, then resume the camera movement. If none works, remain stopped and
   request a different AP direction or a higher-level reset.
4. Stop yielding once clearance has recovered by a hysteresis margin. Do not immediately
   restore the original right posture and create an oscillation.

A single “safe home” target is insufficient: the route to it may be obstructed or may
initially reduce clearance. The right arm may also hold an object, which must be included
in its collision geometry. At handover, either return it along a validated path or
verify that v5-R can start from the yielded posture. Its old start distribution should
not be assumed to cover arbitrary retreats. Include the camera and mounting hardware
in collision coverage as well.

There is already relevant code to reuse. The
[DualPiperFullConfig](/mnt/data/oscbf-piper-fork/oscbf/dual_arm/dual_config.py:41)
defines a 12-DoF joint-velocity safety filter with inter-arm sphere distances, joint
limits, table, self-collision and base constraints. That is a useful integration starting
point. It is **not currently the AP loop's runtime inter-arm controller**. Its geometry,
base transforms, joint conventions, bounds and execution assumptions must be reconciled
with Isaac AP; copying its 3 cm default margin would not establish adequacy.

The clean conceptual interface is:

```text
left AP action -> existing nominal OSC joint motion
right hold/yield supervisor -> nominal right joint motion
both nominal motions -> one compatible runtime collision/constraint filter
filtered command -> existing robot command interface
```

A joint-velocity formulation can constrain each modeled separation `h(qL,qR)` with
`grad(h) · [qdotL,qdotR] >= -alpha(h)` while staying close to the nominal motion.
CBF/QP methods provide this way of combining performance objectives and admissible
controls, under their stated model assumptions.
[Ames et al., 2017](https://arxiv.org/abs/1609.06408).

For this implementation, the essential engineering question is whether the **actual
position commands and tracking dynamics** realize that filtered motion. AP currently
issues position actions; a velocity-level inequality on an intermediate command is
not automatically a physical collision guarantee. Account for sample time, tracking
error, latency and velocity bounds, and validate collision geometry against the assets.
Use compatible joint/range constraints in the final admissible set: a later independent
clamp/filter can invalidate an earlier one. Synchronize OSC internal command state with
the filtered command so it does not accumulate a demand the robot never executed.

Initially keep the right arm fixed in this filter and validate left-only avoidance.
Then validate stationary-left/right-retreat cases before concurrent motion. A coupled
filter may eventually coordinate both arms, but its objective must not silently move
the right arm during nominal HOLD. Infeasibility, stale state and solver failure need
an explicit bounded stop response; do not relax collision constraints merely to keep
the camera progressing. A modeled barrier is not a blanket “executes safely” claim.

## 8. Experiments and implementation order

| Order | Bounded experiment or build | What it resolves before training |
|---|---|---|
| 1 | Preserve STEP68; repair observation timing/semantics and the paired statistical tool | Gives the next contracts trustworthy inputs and comparisons |
| 2 | Define prospective usable-view and reliable-reacquisition gates; audit saved traces, then small held-out reach/hold trials | Tests whether lower-visibility stable views are operationally useful |
| 3 | Build the common recovery wrapper without optimization, with scripted modes and explicit reset/transition tests | Validates action, observation, mode, budget and handover timing |
| 4 | Qualify the dedicated privileged tangent teacher against persistent tangent search, with the right arm fixed; optional v5-S native diagnostic | Separates teacher capability, action-space limitations and lack of visual information |
| 5 | Integrate/validate runtime collision constraints with fixed right arm; test requested-direction blockage and projected/actual motion | Establishes the controller prerequisite for yielding |
| 6 | Add deterministic yielding to matched blocked scenes, first with paused left arm | Measures added feasible motion, recovery, retreat cost, handover effects and collision-layer behavior |
| 7 | After teacher, observations and final student are frozen, run bounded BC; add DAgger only for demonstrated rollout distribution shift | Tests whether HIDDEN recovery can be imitated with the information actually available |
| 8 | Train PARTIAL refinement under its frozen operational contract and shared executor; evaluate each mode and the full pipeline | Tests learned view improvement and accepted handover, followed by downstream reach success |

For HIDDEN teacher qualification, include lost-after-visible leaf occlusion, starts
hidden with a known prior, prior error, out-of-image loss, and genuinely absent/unreliable
priors. Keep these categories separate. Measure reliable reacquisition by budget,
false reacquisition, detection persistence, time/path, and constraint interventions.
Split by scene/leaf configuration, not adjacent trajectory frames. Record teacher
failures; a student cannot inherit a capability the teacher never demonstrated.

For yielding, compare right-fixed and right-yield conditions with the same AP driver
and runtime collision layer. Include right-arm-blocked and deliberately non-inter-arm-
blocked controls. Measure whether the requested left direction becomes executable,
not just whether minimum arm distance rises. Changing the second arm changes the task
distribution and requires fresh baselines before any policy comparison.

The dataset work still needs leaves, actual AP range coverage, and both the historical
pilot and new AP-design gates before the large generation. Define any additional HIDDEN
training/evaluation distributions before collecting demonstrations. Freeze the final
student and rebuild comparators before interpreting learned-policy results.

The immediate next execution prompt should cover **observation/statistical repair and
the specifications needed for teacher qualification**, with no optimization or intentional
two-arm motion. The most valuable subsequent result is a reliable HIDDEN teacher through
the actual tangent executor, together with evidence that the proposed usable-view gate
predicts successful handover. Those two results determine whether BC and PARTIAL RL are
being asked to solve well-defined, observable tasks.
