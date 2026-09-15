# AP results and next experiments — 2026-09-15

Reviewed STEP85–88, completed-run markers and health reports, the gradient-readability script, the actual memory controller and perception adapter, and primary literature. No training or evaluation launched; no experiment sources changed.

**Recommendation: finish the corrected-evaluator seed-1 run and the required validation, then pause the broad reward grid through an explicit adaptive amendment. Prioritize controlled tests of action usefulness, deployable perception, and privileged learning. The plateau is repeatedly observed; its claimed information-theoretic cause is not established.**

## Results we actually have

| Evaluator | Training seed | Correct stops, whole training run | Last quarter | Status |
|---|---:|---:|---:|---|
| Original | 0 | 36.97% | 36.67% | Complete, historical |
| Original | 1 | 37.57% | 36.86% | Complete, historical |
| Corrected | 2 | 36.55% | 37.25% | Complete |
| Corrected | 0 | 35.55% | 35.40% | Complete |
| Corrected | 1 | — | — | Not started at this review |

The corrected seeds' COMPLETE hashes verify. Health reports show no implementation flags. The current root is `p3_results/phaseD/grid_e0_vfwindow_20260914`; the launcher says seed 1 is next and `wd1_wt0` is NOT_VALIDATED. The §6.1 readout is still outstanding according to STEP88.

There are four runs, not four independent training seeds: seed 0 appears under two evaluator versions. Different final heading summaries with similar training outcomes reinforce stagnation for this setup, but do not establish that outcomes are insensitive to every policy.

Do not compare these training rates directly against circle/random's benchmark rates as a win/loss test. The scenes, episode distributions, and stochastic/deterministic execution differ. The ±2.914-point A/A result belongs to a particular paired evaluation procedure; it is not a universal equivalence margin for independent training summaries. The registered evaluation reporting convention can remain intact without making that broader statistical claim.

Old/new seed-0 logs diverge early, but that does not identify the evaluator correction as the sole cause. Renderer/physics differences, floating-point effects, sample ordering and adaptive optimization can propagate small differences. Attribute a specific divergence to a specific changed evaluator output only with aligned transition evidence.

## Corrections needed before accepting STEP85–88's diagnosis

1. **“No policy on these observations can do better” is unsupported.** A noisy local gradient estimate and several unsuccessful PPO runs are evidence about those estimators and training runs. They are not a proof about all possible policies, nonlinear history representations or information-gathering strategies. Likewise, failure of two scripted drivers or one imitation learner cannot prove that useful information is absent.
2. **There is still no measured ceiling below 65%.** Oracle/memory failures are not optimal-reachability bounds. Policy changes can affect both clear-view acquisition and acceptance stability. STEP88 reintroduces a ceiling claim that STEP82 correctly retracted.
3. **The new gradient audit is not the deployed memory driver's rule.** In `phased_vfhat_gradient_readability.py`, `d1[j] = vf[j+1]-vf[j]`, but it is paired with `dop[j]`. Since both stored vf and dop rows are post-transition, that difference belongs with `dop[j+1]`. Additionally, the audit fits a three-dimensional world-space gradient; the real controller projects displacement onto the current two-dimensional tangent basis before fitting. Its LIVE mask omits the final observation used in each difference window, and it does not restrict all history rows to the first uninterrupted driving episode. These issues do not guarantee a better corrected result, but the reported 27.2% must not be treated as a faithful controller qualification.
4. **Four observations span three intervals.** The actual four-frame stack spans 0.10 seconds at 30 Hz, not the lag-4 audit's 0.133 seconds. The respective nominal motion spans are about 1.4 mm versus 1.9 mm. The ratio of median estimated/true changes is also not a measured signal-to-noise ratio; estimate changes include response, bias and quantization as well as noise. Report aligned residuals and repeated-view variability separately.
5. **A low bearing-lock statistic does not mean the actor ignores bearing.** It tests a particular angular relationship. Our previous finite-perturbation probe showed nonzero dependence on bearing and history; useful use of those inputs still requires rollout tests.

Repair the audit on a separate development artifact: correct transition alignment; use tangent-plane fits; enforce valid first-episode windows; include lag 3; report conditioning/rank and a matched shuffled-label baseline. Do not call either fitted gradient the globally optimal heading. Sign agreement at lag 30 is a reason to investigate temporal filtering, not to declare the information absent.

## What transfers from the research

**AAWR remains the closest architectural reference.** It learns a search/fixation helper before manipulation handoff and combines demonstration data with privileged advantage estimates. Its deployable actor has visual features, motion history and a coverage representation. The lesson is to improve the information and learning data available to our tangent controller, not to assume its six-dimensional action implementation can be copied unchanged. [Project and paper](https://penn-pal-lab.github.io/aawr/).

**Student-Informed Teacher Training supports the user's qualification requirement.** A successful privileged expert may choose actions that a partially observed student cannot infer. Qualify a teacher on accepted-view outcomes and student compatibility; matching tangent action coordinates alone is insufficient. A failed imitation attempt still does not establish impossibility. [ICLR 2025 paper](https://arxiv.org/abs/2412.09149).

**APPLE supports temporal representation and data reuse, not a categorical rejection of PPO.** The latest v6 appendix C.1 reports PPO-LSTM around 72% and PPO-transformer around 79% classification accuracy after 10M steps on CircleSquare. Off-policy learning was substantially more sample-efficient in that experiment. Those are different tasks and budgets from ours. [APPLE v6](https://arxiv.org/html/2505.06182v6).

**Cheng et al. support object-centric inputs, curriculum, and caution with visibility rewards.** Their auxiliary visibility reward experiment still used a visual camera actor; it did not test our 17-dimensional compressed observation. Therefore it cannot demonstrate that every remaining reward configuration here will fail. The PMLR version's Table 1 numbers differ from STEP85's quoted arXiv figures; cite the version used. [CoRL proceedings paper](https://proceedings.mlr.press/v87/cheng18a/cheng18a.pdf).

**Direction-native exploration is a useful ablation, not a prerequisite that invalidates the current experiment.** GAC separates direction and concentration, but its reported control benchmarks do not validate it for AP or supply a drop-in PPO likelihood implementation. A categorical tangent-heading policy is a simpler diagnostic option. Seed 2's substantial angular exploration also means exploration shrinkage cannot be the sole established explanation. [GAC preprint](https://arxiv.org/abs/2511.08234).

The papers motivate alternatives; they do not prove that explicit occluder inputs or demonstrations are necessary for every active-perception problem. A larger Dreamer/Scaffolder migration is premature while cheaper comparisons remain unresolved.

## Proposed execution order

**1. Close the current configuration.** Train corrected-evaluator seed 1, complete the §6.1 readout, and resolve the required evaluator/comparator confirmation work before the registered validation. Evaluate all three corrected policies with the same scorer and executor. Keep old runs historical. Do not edit pinned training or harness files while completing this stage; prepare new experiments in an isolated checkout or separate artifacts.

**2. Pause the full reward sweep explicitly.** If validation confirms weak performance, my recommendation is to record an adaptive halt and redirect compute. This is a budget judgment based on repeated stagnation, not a proof that the remaining configurations cannot learn. Keep sparse-versus-dense as an optional focused control.

**3. Run a small matched-state action experiment.** On fresh development fixtures, compare short tangent movements from identical robot/target/leaf states. Record measured camera displacement, visibility, border/FK/claim components and accepted-run duration. Include simple occlusions with demonstrated recoverability. Test both signs of the proposed occlusion-sector direction before hard-coding “opposite the mass”: image geometry, tangent frame and perspective must agree.

**4. Test cheap deployable drivers.** Compare circle, memory driven by estimated visibility, and an occlusion-sector driver. Specify behavior when the source is not LIVE, confidence is poor, or the estimated footprint is invalid. Measure cue availability and use-rate: a narrow 5–20-pixel gate may simply invoke circle most of the time. Use the same corrected evaluator and matched scenes for controls. Keep threshold selection on development data and reserve independent scenes for the final comparison. Report paired effect intervals and false stops; do not use the old A/A band as a universal success criterion.

If a driver succeeds, that establishes a useful deployable baseline. If both fail, inspect their geometry, coverage, filtering and controller assumptions; it does not rule out learned use of the underlying signals.

**5. Run the privileged-actor comparison independently of those heuristic results.** Give a diagnostic actor true target/leaf geometry and relevant robot state while retaining the same tangent actions, executor, reward and horizon. First verify learning on a small set of reachable fixtures, then compare held-out development performance at a matched budget. A gain implicates observation/representation; a failure points toward further action/reward/optimization checks but does not prove unreachability. This is also the start of a dedicated teacher-qualification experiment.

**6. Change one student component at a time.** Test extra deployable occlusion cues separately from longer history. Then test a heading-native action distribution if the evidence warrants it. Do not simultaneously add nine observation features, recurrent memory, a new distribution and a new gamma: that would hide which change helped. Teacher-based or advantage-weighted learning can follow once useful trajectories and an adequate student representation exist; there is no evidence-based requirement to exhaust another PPO grid first.

**7. Keep acquisition and fixation distinguishable.** If CLEAR acquisition improves but accepted stops do not, test a bounded left-camera HOLD/fixation controller with the existing gate. Zero tangent action currently preserves movement direction. Preserve true CLEAR and validate any new usable-view contract against localization stability and v5-R reaching. Right-arm yielding and coupled runtime safety remain a separate executor experiment.

**Concrete next deliverable:** the missing validation readout and a corrected, reproducible diagnostic specification. The next authorized training session would be corrected seed 1; the next new research experiment should be matched-state action/cue testing, followed by the privileged-actor comparison. No new run was launched by this assessment.
