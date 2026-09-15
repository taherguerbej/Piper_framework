# AP plateau: evidence, diagnosis, and useful related work

2026-09-14. Read-only review of the active experiment, plus a CPU checkpoint probe and primary-source web research. The running seed-2 trainer and its pinned files were not modified. Experiments below are proposals, not completed results.

**My recommendation is to test whether the actor can infer and execute an improving viewpoint before spending another full grid on PPO settings.** The leading hypothesis is insufficient task information and temporal context, interacting with the acceptance rule and fixed-speed action interface. There is no demonstrated single root cause yet.

**What the runs establish.** Seeds 0 and 1 completed without reported implementation-health flags and showed little training improvement. At this review, corrected-evaluator seed 2 had passed iteration 1600. Its eight completed 200-iteration blocks had correct-stop fractions of 36.58%, 36.04%, 35.85%, 35.69%, 36.45%, 36.29%, 37.58%, and 35.82%. This is further descriptive evidence of stagnation, not held-out validation. Seed 2 uses a corrected evaluator; it is not a third identical-source replicate of the earlier runs.

**1. The actor receives a compressed target estimate, not an explicit description of the occluder.**

`rl_ap_obs_spec_v1.py` exposes 17 values: target bearing/range, confidence/visibility estimates, source indicators, claim/latch/stop counters, previous action and wall-pass ratio. It exposes no image features, leaf layout, joint positions, camera displacement history, or explicit border/FK failure components. Some missing quantities might be inferred from existing inputs; their absence alone does not prove that the task is unlearnable.

However, a leaf on one side versus the opposite side can demand different tangent directions while producing similar target bearing and visibility. The intended action may therefore be ambiguous from the current compressed observations. A privileged critic does not provide the missing input to the deployed actor.

The four explicit frames span 0.10 seconds at 30 Hz. At the nominal tangent speed this covers approximately 1.4 mm of motion, before execution effects. Adapter range memory and counters do carry some older information, so it would be wrong to say the system has no memory. What remains untested is whether it retains enough action-conditioned history to infer which motion is improving the view.

**2. Seeing CLEAR and obtaining an accepted stop are different control objectives.**

The frozen acceptance rule needs a claim, a finite estimate in [0.90, 1.036], and ten consecutive acceptable decisions. Memory's 55 historical CLEAR-but-TIMEOUT episodes contained 7,650 true-clear decisions. Ordered first-failure attribution was: confidence 2,308; border 1,144; FK clearance 1,077; upper gate 2,285; lower gate 311; all conditions satisfied on that decision 525. These are conditional, correlated frame counts, not independent failure probabilities or estimates of recoverable success.

`ap_rl_action.py` normalizes nonzero actions; an action inside the dead zone preserves the previous direction. **Zero action is not a camera HOLD command.** The nominal tangent speed stays fixed. The actor must keep satisfying the gate while moving, or find a trajectory whose movement does not spoil the view. A dedicated left-camera HOLD option is therefore a worthwhile separate controller experiment, but it changes the action contract and has not been shown to improve outcomes. The OSC and any applicable safety constraints must remain active during such a test.

Do not lower true CLEAR or discard the upper gate just to improve the score. The earlier localization analysis supports investigating a deployable discriminator for good estimates rejected above 1.036; actual usefulness must include localization stability and downstream v5-R reach success.

**3. Exploration narrows, but it does not explain the plateau by itself.**

I ran `artifacts/session3_startup_2026-09-14/plateau_probe.py` on 1,024 fixed observations sampled strictly before the original first terminal decision of the F3 validation rollout at scene seed 22345. Each checkpoint generated 256 Gaussian samples per observation; the probe applied normalization and dead-zone semantics.

The statistic below is the median across observations of the 90th percentile angular deviation from the mapped mean action. It describes sampled commanded directions, not realized motion after OSC/wall constraints.

| Policy | Early model_0 | Later checkpoint | Fraction of later samples >15° from mean direction |
|---|---:|---:|---:|
| Seed 0 | 151.7° | 4.3° at model_2000 | 2.6% |
| Seed 1 | 157.9° | 6.2° at model_2000 | 5.3% |
| Seed 2, corrected evaluator | 156.6° | 24.5° at model_1600 | 27.6% |

These are observations from another policy, not the states these policies visited during training. `model_0` is an early saved checkpoint, not a verified untouched initialization. Even with those limits, seed 2's wider angular sampling undermines an explanation based solely on disappearing exploration.

Seed 2's raw standard deviations at model_1600 were approximately [0.708, 0.00670], showing why an average standard deviation hides the distribution's shape. Raw Gaussian entropy also describes two-dimensional samples, while execution discards their magnitude. This does not make PPO mathematically invalid: a deterministic action transformation can be part of the environment. It does mean raw entropy is an imperfect proxy for directional exploration.

Small bearing rotations and replacing old frames with the current frame changed the networks' headings. These are sensitivity probes that can move inputs off the data distribution. They do not establish useful bearing reasoning or memory, but they are incompatible with simply declaring that the networks ignore those inputs. Probe code, complete results, and checkpoint hashes are saved alongside this review.

**4. The reward is not exactly the evaluation objective.**

The code uses `r = w_dense * (vf_next - vf_prev) - w_time + 1[A]`, with gamma 0.99. Evaluation counts correct stops within 300 decisions without discounting their time in that rate. Training rewards earlier visibility progress and earlier successful termination. A 300-transition terminal bonus contributes approximately 0.05 at the initial state under discounting. This is an objective property, not proof that PPO cannot propagate useful value information.

For a trajectory of T transitions, the discounted dense term is:

`sum(gamma^t * (v[t+1] - v[t])) = -v[0] + (1-gamma)*sum(gamma^(t-1)*v[t], t=1..T-1) + gamma^(T-1)*v[T]`.

Thus it includes intermediate visibility and terminal visibility, not only successful acceptance. Dense reward is intentional in this experiment; it is not automatically harmless policy-preserving shaping. The classical discounted potential construction is `gamma*Phi(next)-Phi(current)`, with appropriate terminal handling. If we test this later, use a time-aware episodic potential that vanishes at every true terminal, and evaluate the unchanged task endpoint. The existing sparse-reward control is the simpler first way to test whether dense reward helps. [Ng, Harada and Russell, ICML 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).

**Related work worth using, in priority order.** These papers motivate experiments; their reported performance is not a forecast for this robot.

| Work | Relevant finding | Application here |
|---|---|---|
| [Real-World RL of Active Perception Behaviors / AAWR, NeurIPS 2025](https://arxiv.org/abs/2512.01188) · [official code](https://github.com/penn-pal-lab/aawr) | Learns a search/fixation helper before manipulation handoff, using demonstrations and privileged advantage estimates. Its search actor includes visual features, position history and coverage memory. | Closest architectural reference. Consider advantage-weighted learning from qualified trajectories after checking student observations. Its actions are six-dimensional, so it is not a drop-in tangent controller. |
| [Student-Informed Teacher Training, ICLR 2025](https://arxiv.org/abs/2412.09149) | A successful privileged teacher can be difficult to imitate when its actions require information unavailable to the student; teacher training can account for that mismatch. | Qualify the teacher both on task success and on whether its behavior is learnable from student-visible history. Same action space is necessary but insufficient. |
| [Privileged Sensing Scaffolds RL, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0b334c6419042e761051d82fc621679c-Abstract-Conference.html) · [official code](https://github.com/penn-pal-lab/scaffolder) | Privileged sensors can support critics, world models and auxiliary learning components, including tasks with occlusion and wrist cameras. | Supervise a deployable temporal representation using simulator truth. A full Dreamer-based replacement is a larger project than the diagnostic ablations proposed here. |
| [RL of Active Vision for Manipulating Objects under Occlusions, CoRL 2018](https://proceedings.mlr.press/v87/cheng18a.html) | Studies coordinated camera/manipulation behavior with object-centric attention and a curriculum over occlusion difficulty. | Start qualification on demonstrably reachable simple occlusions, then increase difficulty while keeping the evaluation pool fixed. |
| [Learning to Look Around, CVPR 2018](https://arxiv.org/abs/1709.00507) | Uses a recurrent policy and rewards reduction in uncertainty about unobserved scene content. | Test persistent action-conditioned memory; do not substitute generic information gain for our reacher-validated endpoint without testing it. |
| [Leveraging Mutual Information for Asymmetric Learning under Partial Observability, CoRL proceedings 2025](https://proceedings.mlr.press/v270/nguyen25b.html) | Uses state/observation and state/history information to improve memory and information-seeking via auxiliary learning and intrinsic reward. | A concrete research route if privilege helps the actor but a deployable history model remains weak. |

AAWR also reports a distillation failure in which an expert that already knows the target position does not demonstrate the scanning needed by the student. That makes the user's earlier teacher-qualification requirement particularly important: qualify an active-perception teacher, not merely an omniscient target-reaching policy. [AAWR, simulated active-perception comparison](https://arxiv.org/html/2512.01188v1).

**The next bounded experiments I recommend.**

1. Finish the already-running session. Keep historical and corrected-evaluator provenance explicit. Complete the required readout and confirmation/impact work before interpreting cross-version comparisons. Do not alter the current trainer based on these observations.
2. Build a fixed development set of approximately 32 accepted reset states, storing target/leaf/robot state so headings can be compared from matched starts. Include simple, demonstrably solvable cases and difficult cases. Probe a small tangent-heading library for 0.5–1 second under the same executor; record visibility change, each gate component, pointing/border errors and actual camera displacement. Short probes identify local action differences; they do not prove global unreachability when no improvement appears.
3. On that development set, compare the current actor with a diagnostic privileged actor that receives the true target and leaf geometry, joint state and episode time. Keep the tangent action interface, reward, horizon, executor and learning budget matched. First test overfitting simple reachable fixtures, then separate held-out development scenes. If privileged observations produce a large gain, observation/representation is implicated. If both fail, prioritize action/reward/execution and optimization checks; one failed privileged learner is not an impossibility proof.
4. Qualify a dedicated privileged tangent-action teacher only if it actually improves accepted-stop outcomes and stability. Check whether similar student-visible histories require conflicting teacher actions. For the deployable student, ablate a longer or recurrent history separately from richer visual inputs. Candidate inputs include RGB-D target/occluder features, measured camera/joint motion, and gate-cause indicators; simulator leaf coordinates remain privileged. A small supervised action-ranking probe can cheaply test which information predicts useful headings before launching long RL runs.
5. Separate acquisition from fixation experimentally. For episodes that find a suitable view but cannot sustain acceptance, compare continued tangent motion with a bounded left-camera HOLD/fixation controller under the same perception gate. Report true CLEAR, accepted stops, localization stability and reacher outcomes. This is a new action/controller contract; right-arm nominal HOLD and the separate coupled safety/yielding work retain their existing scope.
6. After the bottleneck is measured, run one change at a time: sparse versus dense reward, a direction-native policy distribution or categorical tangent headings, or the previously proposed paired horizon/speed changes. A discrete heading policy or circular distribution directly controls angular exploration but may change optimization and action resolution; compare them explicitly. AAWR is a later algorithm candidate once suitable data and a deployable observation representation exist.

**Decision rule:** a successful privileged actor with a weak student points toward observation/history and teacher-student transfer; strong CLEAR acquisition with weak accepted-stop rate points toward fixation/gate reliability; poor measured motion across commands points toward execution. More PPO iterations without these distinctions will not tell us which problem we are solving.

Local evidence: `../isaac_so_arm101/scripts/rsl_rl/{rl_ap_obs_spec_v1,ap_rl_action,ap_rl_episode,ap_rl_env}.py`; `../isaac_so_arm101/p3_results/phaseA/F1/REPORT.md`; STEP82 rev 2 and STEP83; current seed-2 training log; `artifacts/session3_startup_2026-09-14/plateau_probe.py` and `plateau_probe.json`. The checkpoint probe used only CPU and no new simulation rollout.
