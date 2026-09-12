# HANDOFF — Active Perception Integrated Plan
**Date:** 2026-09-12  
**Status:** planning / implementation handoff  
**Scope:** HIDDEN reacquisition, PARTIAL refinement, usable-view handover, coupled dual-arm OSCBF, reactive right-arm yielding, and future ViA/BC escalation.

## 1. Executive summary

The project is moving from a single PARTIAL→CLEAR Active Perception experiment toward a fully integrated, state-based perception/manipulation pipeline:

**Acquisition/Search → HIDDEN reacquisition ↔ PARTIAL refinement → Candidate usable view → HOLD + VERIFY → Right-arm reach**

Key decisions:
- Keep `true_vf >= 0.90` as a diagnostic / historical benchmark, not the eventual universal handover goal.
- Define a separate reacher-facing `usable_view_v2` contract and validate it against downstream reach success.
- Add a dedicated HIDDEN→PARTIAL reacquisition mode.
- Use the same 2-D tangent action `[a1, a2]` for HIDDEN and PARTIAL.
- Preferred HIDDEN route: dedicated privileged tangent teacher → teacher qualification → simple BC → DAgger only if rollout distribution shift is demonstrated → ViA/Diffusion Policy only if a specific temporal/multimodal failure justifies it.
- In the intended integrated system, the right arm is nominally HOLD, not mechanically frozen; a coupled 12-DOF OSCBF may move it reactively when inter-arm constraints require yielding.
- The coupled OSCBF should remain active during reach. At handover only the nominal task changes.
- Teacher qualification, usable-view redesign, and right-arm yielding are separate experiments before full integration.

## 2. Current facts that must not be rewritten

### 2.1 Frozen AP benchmark

`first_stop_v1` remains the historical reference.

| Driver | Correct-stop@300 | True-CLEAR@300 |
|---|---:|---:|
| Circle | 149/384 = 38.80% | 210/384 = 54.69% |
| D4 memory | **178/384 = 46.35%** | **240/384 = 62.50%** |
| Oracle | 170/384 = 44.27% | 233/384 = 60.68% |

For D4:
- 62 episodes reached true CLEAR but failed to deliver a correct stop.
- 55/62 were timeouts.
- 7/62 later false-stopped.
- The operational endpoint is **46.35% correct-stop@300**, not 68.75% legacy CLEAR and not 62.5% first-stop-terminal true-CLEAR.

The frozen contract must not be silently edited or reinterpreted.

### 2.2 Oracle conclusion

There is no stable oracle advantage over D4. Do not make “beat the oracle” the central Stage-1 target.

### 2.3 Current AP limitations

Current AP still uses privileged target geometry for pointing / tangent-frame construction. Therefore the present result is still:

> learned/scripted viewpoint behavior under a privileged geometric pointing executor.

The final coupled reactive dual-arm AP executor is **not yet validated** and must not be described as current capability.

## 3. Target supervisor / state machine

The final architecture is not linear.

```text
                 ACQUISITION / SEARCH
                    /          \
                   v            v
               HIDDEN <------ PARTIAL
                 |               |
                 | reliable      | candidate
                 | detection     | usable view
                 v               v
               PARTIAL ----> HOLD + VERIFY
                               /       \
                         rejected      accepted
                            |              |
                            v              v
                         PARTIAL          REACH
                                            |
                                   observation invalid?
                                            |
                                            v
                                      PAUSE / REASSESS
                                            |
                                            v
                                          HIDDEN
```

Rules:
- `PARTIAL → HIDDEN` on reliable detection loss.
- `HIDDEN → PARTIAL` only after reliable reacquisition.
- `PARTIAL → candidate usable view` is separate from CLEAR=0.90.
- Candidate handover must be held and verified.
- Rejected candidate returns to PARTIAL while time remains.
- Perception invalidation during reach causes pause/reassess.
- Preserve target belief across temporary losses.
- Clear belief only at reset or verified target reassignment.

## 4. Operational view semantics

### 4.1 CLEAR remains a diagnostic

`true_vf >= 0.90` remains useful for:
- simulator analysis,
- historical comparisons,
- privileged reward/evaluation signals,
- understanding visibility.

It is not automatically the final handover criterion.

### 4.2 `usable_view_v2`

Define a new prospective reacher-facing acceptance contract using deployable quantities such as:
- valid and correctly associated target detection,
- persistence over a fixed window,
- stable target estimate in a robot/base frame,
- calibrated localization quality / uncertainty,
- valid range / clipping / sensor state,
- sufficiently settled camera motion,
- right-arm posture compatible with reach.

Thresholds must be selected from **measured downstream reach outcomes**, not from a desire to improve AP success counts.

Required experiment:
- compare reach success across visibility / localization / stability bands,
- use offline traces only for screening,
- validate the final gate in bounded closed-loop reach trials.

## 5. HIDDEN reacquisition

### 5.1 Objective

HIDDEN recovery does not need to reach CLEAR.

Its job is:

> recover a reliable live target observation and hand control to PARTIAL refinement.

### 5.2 Build a dedicated HIDDEN benchmark

Current Stage-0/0b accepted starts are PARTIAL, so they are not a controlled HIDDEN benchmark.

Build separate cases:
1. target lost behind a leaf after a valid observation;
2. HIDDEN start with an accurate prior;
3. HIDDEN start with prior error / staleness;
4. out-of-image loss;
5. no useful prior.

Interpretation:
- lost-after-valid = local reacquisition;
- no useful prior = broader acquisition/global search; a target-centered tangent plane may not be well-defined.

Save:
- full leaf geometry,
- target geometry,
- start state,
- target belief/history,
- initial deployable observation,
- frame/trajectory identifiers.

### 5.3 Reliable reacquisition gate

Freeze before qualification:
- live-detection condition,
- persistence window,
- target association,
- validity rules,
- false-reacquisition definition,
- timeout,
- hysteresis,
- transition/reset semantics.

Teacher, controls and future student must use the same reacquisition terminal gate.

## 6. HIDDEN teacher strategy

### 6.1 Preferred teacher

Build a **dedicated privileged recovery teacher** that:
- may use true target geometry,
- may use true leaf geometry,
- may use analytic visibility,
- may use feasible-motion information,
- emits the exact same `[a1, a2]` tangent action as the future student,
- runs through the same AP executor,
- terminates using the same reliable reacquisition gate as the student.

This teacher is not qualified yet.

### 6.2 v5-S role

v5-S remains an optional diagnostic, not the default teacher, because:
- it emits six normalized left-joint actions,
- it does not emit AP tangent actions,
- true target bearing does not tell it which way to move around an opaque leaf,
- important radial/orientation/null-space behavior may be lost in a 2-D conversion.

Only build a v5-S→tangent conversion if the native diagnostic gives a reason to do so.

### 6.3 Teacher needs persistence / lookahead

A greedy local visibility gradient can fail under deep occlusion if every local probe has zero immediate improvement.

Teacher should support:
- bounded rollout/lookahead, and/or
- persistent feasible tangent exploration,
- path scoring, not endpoint-only scoring.

### 6.4 Qualification rows

Compare on matched HIDDEN scenes:
- dedicated privileged tangent teacher,
- persistent tangent-search control,
- optional native v5-S diagnostic.

The matched tangent rows must share:
- action basis,
- amplitude semantics,
- executor,
- budget,
- perception/adapter version,
- reacquisition gate.

## 7. Behavior Cloning plan

BC starts only after teacher qualification.

### 7.1 Demonstration target

Train on:

```text
(student deployable observation/history,
 teacher requested [a1, a2])
```

Log separately:
- filtered/projected tangent command,
- realized camera displacement,
- active constraints,
- right-arm state,
- detection state.

Do not use filtered commands or realized motion as the default BC label.

### 7.2 Start simple

First HIDDEN learner:

```text
deployable belief + bounded history
        ↓
small MLP / simple BC
        ↓
[a1, a2]
```

Judge it by **closed-loop reacquisition**, not action MSE alone.

### 7.3 DAgger

Use DAgger only if:
- BC works on demonstration-distribution states,
- rollout failures are caused by student-visited OOD states.

DAgger does not fix missing actor information.

### 7.4 Teacher-label ambiguity audit

Before using ViA/Diffusion Policy:
- group near-identical deployable histories,
- inspect teacher-action spread,
- check whether more observable history resolves disagreement.

Interpretation:
- low spread → simple BC likely sufficient;
- disagreement resolved by history → improve observation;
- irreducible opposing labels → partial observability/information problem;
- do not expect a more expressive model to recover unavailable information.

## 8. ViA / Diffusion Policy status

ViA is **not baseline architecture**.

It is an escalation option only if simple BC shows a specific failure that justifies more complexity.

Potentially reusable ideas:
- episode-aware sequence sampling,
- observation windows,
- short action chunks,
- trajectory imitation,
- multimodal policy modeling.

Do not automatically adopt:
- ViA end-to-end robot control,
- its hardware stack,
- VR demonstration assumptions,
- a diffusion model before the simple BC baseline.

### Escalation triggers

Consider ViA only if simple BC shows:
- unstable direction switching,
- need for persistent multi-step commitment,
- genuinely multimodal *valid* recovery strategies.

### Chunking caveat

OSCBF may reshape actions, so long open-loop chunks are least trustworthy near active constraints.

If chunking is tested:
- use short chunks,
- replan aggressively,
- invalidate the remainder on:
  - strong CBF intervention,
  - HIDDEN↔PARTIAL transition,
  - reacquisition,
  - detection loss,
  - large belief update,
  - strong requested-vs-realized motion mismatch.

## 9. PARTIAL refinement

PARTIAL remains the main RL module.

Its objective becomes:

> improve and stabilize the current view until the reacher-facing usable-view contract can be accepted.

Do not train it simply to hit `true_vf >= 0.90`.

Desired behaviors may include:
- reaching useful views earlier,
- maintaining them stably,
- avoiding oscillation around the handover boundary,
- creating a view that survives verification.

`true_vf` remains diagnostic and may be used for privileged reward shaping, but it should not be the sole deployed transition signal.

Initial policy:

```text
observation + history
      ↓
RL
      ↓
[a1, a2]
      ↓
OSC / constraint layer
```

Frame stacking remains the first temporal representation before recurrence unless evidence says otherwise.

## 10. Shared tangent action interface

Both HIDDEN and PARTIAL initially use `[a1, a2]`.

Benefits:
- same controller,
- same units,
- same logs,
- same feasibility layer,
- easier comparison across scripted/BC/RL behaviors.

During HIDDEN, the tangent frame should eventually be referenced to a remembered target belief:
- store last valid target estimate in a stable frame,
- transform it through current FK,
- track age / uncertainty.

Do not keep using a stale camera-frame bearing after the camera moves.

If no useful prior exists, fall back to broader acquisition/search.

Current simulation may still use privileged target geometry; state this explicitly in claims.

## 11. Candidate HIDDEN observation

Deployable fields should include:
- last valid target estimate in a stable frame,
- current transformed target belief,
- time since last live detection,
- belief age,
- calibrated uncertainty/validity,
- current perception outputs,
- confidence,
- claim,
- LIVE/BRIDGE/PRIOR state,
- clipping/range validity,
- measured recent camera displacement from FK,
- previous requested tangent actions,
- projected-command/raw-command ratio,
- useful left joint state/margins,
- elapsed mode/episode budget,
- bounded history,
- later: right-arm state and inter-arm constraint state once the coupled executor is integrated.

A short frame stack alone cannot preserve a target seen before the stack began.

## 12. Coupled dual-arm OSCBF target architecture

### 12.1 Intended permanent structure

```text
SEARCH:
left nominal  = v5-S / acquisition
right nominal = HOLD
                 ↓
          coupled OSCBF

HIDDEN:
left nominal  = teacher / later BC
right nominal = HOLD
                 ↓
          coupled OSCBF

PARTIAL:
left nominal  = RL refinement
right nominal = HOLD
                 ↓
          coupled OSCBF

HANDOVER / VERIFY:
left nominal  = HOLD camera pose
right nominal = HOLD current/yielded posture
                 ↓
          coupled OSCBF

REACH:
left nominal  = HOLD camera pose
right nominal = v5-R
                 ↓
          coupled OSCBF
```

The coupled filter remains active during reach. Only nominal ownership changes.

### 12.2 Reactive right arm

The right arm is nominally HOLD, not mechanically frozen.

When no inter-arm constraint is active:
- right stays still.

When inter-arm geometry blocks requested left-camera motion:
- the coupled QP may move the right arm to preserve more useful left motion.

This is reactive cooperation, not mirroring.

### 12.3 Candidate weighted QP objective

\[
\min_{\dot q_L,\dot q_R}
w_L ||\dot q_L-\dot q_{L,nom}||^2 +
w_R ||\dot q_R-\dot q_{R,nom}||^2
\]

subject to:
- inter-arm collision constraints,
- self-collision constraints,
- joint/velocity limits,
- table/base/environment constraints,
- compatible AP task/range constraints.

Interpretation:
- `wL = wR`: equal preference;
- `wL > wR`: prioritize preserving left-camera nominal motion;
- `wR > wL`: prioritize preserving right HOLD.

Candidate experiment:
- `1:1` versus `10:1`.

This ratio is a hypothesis, not a validated setting.

If slack penalties or other objectives exist, absolute scaling matters relative to them.

### 12.4 HOLD after yielding

After yielding:
- latch HOLD to the yielded posture;
- do not immediately command the original anchor again.

Otherwise nominal HOLD will fight the safety layer and may create oscillation.

### 12.5 Safety integration warning

The existing dual-arm OSCBF implementation is only a starting point.

Need to reconcile:
- collision geometry,
- base transforms,
- joint conventions,
- position-vs-velocity command semantics,
- timestep,
- tracking error,
- latency,
- velocity limits,
- OSC internal command state,
- final executed command.

A velocity-level CBF constraint on an intermediate command is not automatically a physical collision guarantee.

## 13. Right-arm yielding validation order

Do not jump directly to unconstrained concurrent bimanual motion.

1. integrate coupled filter with right nominal HOLD;
2. validate left-only avoidance with right fixed/HOLD;
3. test left paused + right retreat;
4. validate retreat path safety;
5. verify retreat causally improves requested left-camera feasibility;
6. compare equal vs left-priority QP weights;
7. test concurrent reactive motion;
8. validate HOLD relatching after yield;
9. validate handover from yielded posture to v5-R;
10. verify camera HOLD remains valid during reach.

Keep matched right-fixed vs reactive-right controls.

Measure:
- recovery success,
- requested vs realized left motion,
- fraction of left command preserved,
- active inter-arm constraint time,
- right-arm displacement,
- minimum clearance,
- solver intervention/infeasibility,
- v5-R compatibility.

Do not claim yielding helped merely because minimum distance increased; it must increase **useful left-camera feasibility**.

## 14. Perception / dataset dependency

Before final BC/RL interpretation:
1. fix dataset generator,
2. add leaf occlusion,
3. preserve relevant sphere/clear controls,
4. cover actual AP range,
5. include near-boundary/clipping/self-occlusion cases,
6. run historical regression gate,
7. run new AP-design gate,
8. generate main set,
9. train/freeze final perception student,
10. rebuild scripted comparators under the final student.

Do not compare final learned policies against provisional baseline distributions if the final student changes the actor or stop behavior.

## 15. Execution order

### Phase A — contracts and instrumentation
**No optimization.**
1. Observation-contract repair.
2. Paired statistical-tool repair.
3. Add timeout/timing diagnostics where useful.
4. Specify candidate `usable_view_v2`.
5. Specify reliable HIDDEN reacquisition.
6. Specify state-machine transition/reset semantics.

### Phase B — common recovery environment
**No learning.**
7. Build common HIDDEN/PARTIAL wrapper.
8. Freeze tangent basis/units/amplitude semantics.
9. Implement persistent target belief.
10. Validate mode transitions.
11. Establish online/offline observation equivalence.
12. Build HIDDEN benchmark.

### Phase C — teacher qualification
13. Build persistent tangent-search control.
14. Build dedicated privileged tangent teacher.
15. Run matched qualification.
16. Audit teacher failures.
17. Audit label ambiguity.
18. Freeze teacher only if it passes predeclared criteria.

### Phase D — first HIDDEN learner
19. Collect grouped demonstration trajectories.
20. Train simple MLP/BC.
21. Evaluate closed-loop reacquisition.
22. Use DAgger only if rollout distribution shift is demonstrated.
23. Test ViA/short chunks only if a specific temporal/multimodal failure remains.

### Phase E — coupled executor / reactive right arm
24. Integrate 12-DOF coupled OSCBF into AP.
25. Validate right-HOLD coupled safety first.
26. Validate right-retreat cases.
27. Compare QP weight settings.
28. Add HOLD relatching after yield.
29. Validate concurrent reactive motion.
30. Re-run HIDDEN recovery under final coupled dynamics if the transition distribution materially changes.

### Phase F — usable view / PARTIAL RL
31. Validate `usable_view_v2` against downstream v5-R success.
32. Freeze usable-view/handover contract.
33. Build PARTIAL RL environment under that contract.
34. Rebuild scripted baselines under identical semantics.
35. Train/evaluate PARTIAL RL.

### Phase G — full integration
36. Integrate acquisition + HIDDEN BC + PARTIAL RL + usable-view verification + reactive right-arm HOLD/yield + v5-R + permanent coupled OSCBF.
37. Evaluate each mode independently.
38. Evaluate complete state-machine pipeline.
39. Attribute every failure to acquisition, HIDDEN recovery, PARTIAL refinement, perception, handover, controller/constraints, right-arm yielding, or reach.

## 16. Do-not-do list

Do not:
- edit/reinterpret `first_stop_v1`,
- call 62.5% D4 operational success,
- directly lower CLEAR and call it usable-view,
- start BC before teacher qualification,
- assume v5-S is a compatible tangent teacher,
- start with Diffusion Policy before simple BC,
- use DAgger as a fix for missing information,
- train BC on filtered commands by default,
- assume long action chunks survive CBF intervention,
- intentionally enable complex two-arm motion before coupled safety is validated,
- describe the reactive coupled executor as already validated,
- claim full deployability while pointing/tangent geometry remains privileged,
- change teacher, handover contract, right-arm dynamics and learner simultaneously in one experiment.

## 17. Research hypotheses

**H1 — HIDDEN reacquisition**  
A policy trained from a qualified privileged tangent teacher can recover reliable live perception from HIDDEN using deployable target belief/history.

**H2 — PARTIAL refinement**  
A learned viewpoint policy can improve accepted-handover performance by finding useful views earlier and/or holding them more stably.

**H3 — Reactive bimanual workspace**  
A coupled dual-arm safety filter with nominal right HOLD can preserve more useful left-camera motion by allowing reactive right-arm yielding under active inter-arm constraints.

**H4 — Usable-view contract**  
A reacher-facing localization/stability-based acceptance rule predicts downstream reaching better than a universal analytic `true_vf >= 0.90` threshold.

**H5 — ViA escalation**  
Sequence/diffusion imitation is only beneficial if simple BC exhibits a measured temporal/multimodal failure that cannot be resolved by better observable state/history.

## 18. Target final architecture

```text
                      PERCEPTION
                          +
                    TARGET BELIEF
                          |
                          v
                    SUPERVISOR
             _____________|______________
            |                            |
            v                            v
        HIDDEN                        PARTIAL
   BC reacquisition               RL refinement
            |                            |
            +-------- [a1,a2] -----------+
                         |
                  LEFT NOMINAL OSC
                         |
                         |       RIGHT NOMINAL
                         |          HOLD
                         |            |
                         +------v-----+
                                |
                       COUPLED 12-DOF OSCBF
                                |
                      SAFE BILATERAL MOTION
                                |
                                v
                    CANDIDATE USABLE VIEW
                                |
                          HOLD + VERIFY
                         /             \
                   rejected          accepted
                      |                  |
                      v                  v
                   PARTIAL       LEFT = HOLD
                                 RIGHT = v5-R
                                      |
                              same coupled OSCBF
                                      |
                                      v
                                    REACH
                                      |
                           perception invalid?
                                      |
                                      v
                              PAUSE / REASSESS
                                      |
                                      v
                                    HIDDEN
```

## 19. Immediate next task

The immediate next implementation work is:

> **observation/statistical repair + the specifications and scaffolding for the common recovery wrapper, reliable HIDDEN reacquisition, and teacher qualification.**

No PPO, no BC, no ViA training, and no unvalidated concurrent two-arm behavior should be launched before their prerequisites.

The next major empirical result wanted is:

> **a qualified privileged HIDDEN teacher operating through the real tangent executor on a properly defined HIDDEN benchmark.**

That result determines whether behavior cloning is a well-posed next step.
