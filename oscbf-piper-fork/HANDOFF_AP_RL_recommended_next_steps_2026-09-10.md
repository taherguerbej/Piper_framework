# AP RL — recommended next steps

Date: 2026-09-10.

Status: **assistant recommendation for discussion and task preparation**, not an adopted pre-registration or authorization to train. This records my opinion from the preceding conversation. It does not change operator decisions, frozen contracts, or experiment scope.

Evidence basis: the review at repository HEAD `d016a3bfd`, documented in [the assessment handoff](HANDOFF_AP_RL_assessment_2026-09-09.md). No new experimental results were collected for this recommendation.

## 1. My recommendation

Keep pursuing RL. Make the next milestone a **correct, trainable K=1 RECOVER environment**, followed by evidence that a policy learns on held-out scenes.

Do not spend the next budget resolving the small oracle-versus-D4 difference with approximately 18 scene seeds. That would refine a comparison between scripted drivers, while leaving the central learned-policy question unanswered.

The current evidence shows that visibility feedback helps: on the mixed pool, D4 reaches true CLEAR in 264/384 scenes, versus circle's 227/384. It does not show that D4 is optimal or that a learned policy cannot improve on it.

## 2. First settle the episode and success definitions

For the first learning experiment, I recommend:

- An episode ends at the **first `(p)` stop or after 300 control steps**.
- At a stop, classify SUCCESS versus FALSE STOP using ground truth aligned with the observation that triggered it.
- Report true CLEAR reached and correct-stop recovery separately, at 150 and 300 steps.
- Use **correct-stop@300 as the proposed operational primary endpoint**. True CLEAR@300 remains an essential diagnostic of viewpoint recovery.
- Evaluate hold/re-entry separately as part of the deployment route. Do not change the frozen stop/hold implementation silently; define the training wrapper's episode boundary explicitly.

This is a proposed amendment, not an already adopted decision. If the operator retains true CLEAR@300 as primary, state that the claim concerns visibility recovery rather than successful delivery of a stopped, usable view.

Why this comes first: existing baseline runs allow re-entry after a stop. In the mixed memory runs, 24 scenes first reached true CLEAR after their first false stop, within the budget. A first-stop-terminal policy environment therefore cannot inherit the existing D4 success figure unchanged.

The final baseline and learned-policy evaluations must use the same episode contract. Keep immutable first-stop and first-CLEAR records; later events must not overwrite them.

## 3. Build and validate the environment before the main-set student is ready

Use the existing frozen student for infrastructure development and scripted checks. **Do not start RL optimization in this step.** The standing requirement to wait for the main-set student before Stage-1 training remains in place.

The build should provide:

- Direct K=1 resets with the accepted scene delivered to the first AP action.
- Online observation assembly from the versioned contract.
- A 2-D policy action interface into the existing executor.
- Explicit episode termination, terminal reward timing and per-environment reset handling.
- A registered training task and algorithm configuration.
- Evaluation of scripted drivers and learned policies through the same environment interface.

Validate first at N=1, then with a small vectorised batch whose environments terminate at different times. Check:

1. Acceptance-frame identity, initial observation, and first-action ownership.
2. Correct timing of action, observation, reward, stop and terminal truth.
3. Isolation of reset state, counters, recurrent state and diagnostic history between environments.
4. Agreement of online and offline observations with their intended semantics.
5. No reward or reset-mask contamination from other environments.
6. Preservation of the relevant frozen controller and perception paths, using complementary checks rather than relying only on the deterministic sweep gate.

The deliverable is a verified training interface, not a successful learning curve yet.

## 4. Give the first policy temporal information

I recommend a **small recurrent policy** for the initial learning experiment, with its inputs and reset behavior explicitly versioned before training.

D4 uses a history of camera displacement and visibility changes. A memoryless policy observing one frame would have an avoidable information disadvantage. Recurrence is a reasonable starting hypothesis, not a guarantee of learnability or a reason to launch an architecture sweep immediately.

Before freezing the input contract:

- Resolve whether `vf_hat` is available on non-claim frames; documentation and implementation currently disagree.
- Distinguish the task command surviving wall projection from actual measured camera movement. Do not name the former as if it were the latter.
- Preserve validity and LIVE/BRIDGE/PRIOR source information.
- Decide which movement and feasibility signals the policy receives, using deployable sources.
- Specify previous-action timing and recurrent-state reset behavior.

Keep the existing privileged pointing controller for this first simulation experiment to limit scope. Describe the result accurately: deployable actor observations do not make the entire control loop deployable while pointing still uses true target geometry.

## 5. Progress the dataset track alongside the environment build

Amend Prompt B before the 150k generation:

- Include leaf occlusion explicitly; the currently named batched generator uses sphere occluders.
- Cover the actual AP range, including an explicit decision for the 0.15–0.20 m region. Extending coverage only to 0.20 m still leaves some accepted AP starts outside it.
- Require meaningful coverage of edge clipping, inside-cone/outside-image cases, robot self-occlusion, and near-CLEAR boundary cases.
- Preserve the pilot-design generator gate as a separate comparison.
- Verify the amended design in a small generation before committing to the large set.

Dataset generation and environment development can progress independently where their resource needs permit. Maintain the one-Isaac-process rule.

Then, in a separate task, train and accept the main-set student, evaluate it on fixed AP scenes/trajectories as well as pilot gates, and freeze the adapter.

Regenerate the comparator baselines with that student and the final episode contract **before** interpreting learned-policy performance. The stop depends on the student even when D4's steering does not.

## 6. Run a bounded first learning experiment

After the environment checks, student freeze and baseline alignment:

1. Establish that the policy improves held-out recovery relative to its initial policy.
2. Compare independently trained policies against D4 on matched held-out scenes.
3. Keep the initial reward sweep small and explicitly bounded. Include zero dense visibility shaping and a neutral false-stop-penalty condition as already proposed.
4. Select reward configurations and checkpoints using validation scenes, not the final test set.
5. Report unsuccessful configurations too; a sweep's winner alone is not the experiment.
6. Run expensive observation ablations after the basic learning pipeline works and the main comparison is interpretable.

The last point is a proposed change to Prompt A, which currently requests ablations even when the main result is inconclusive. My preference is to avoid multiplying expensive runs before confirming that the training system can learn at all.

A fixed-information control can help attribute a failure, but its conclusion must remain narrow. If both privileged and deployable-observation policies fail, inspect representation, memory, optimization, rewards and implementation before concluding that RL is unsuitable.

## 7. Correct the statistical instrument before making an adoption claim

Retain paired scene comparisons, but do not adopt the current confidence interval unchanged for non-inferiority. Use a validated interval for the paired difference in success probabilities. Preserve historical counts and p-values while allowing documented corrections to historical interval calculations.

Separate independent training seeds, evaluation scene seeds and repeated renders. More evaluation scenes do not substitute for independently trained policies.

Choose the primary endpoint, margin, final evaluation budget and any escalation rule before results. A precision approximation is not a guarantee of power, and zero observed A/A discordance is not proof of zero uncertainty.

This statistical repair can proceed during the environment build; it does not require another large simulation campaign first.

## 8. Proposed task order

| Order | Task | Completion evidence |
|---|---|---|
| 1 | Amend episode/metric definitions and resolve prompt contradictions | One coherent prospective contract; no training requested by a CPU-only preparation task |
| 2 | Build the trainable K=1 environment | N=1 and asynchronous vectorised correctness checks; scripted drivers use the training interface |
| Alongside 2 | Repair observation semantics and paired statistics | Versioned contract, timing/equivalence checks, validated statistical procedure |
| Alongside 2 where resources permit | Validate dataset coverage, then generate | Small-generation coverage check and pilot gate before the large set |
| 3 | Train/accept the main-set student and freeze its adapter | AP-specific acceptance evidence and recorded observation changes |
| 4 | Establish the final comparator baselines | Same student, scenes, executor, stop and episode semantics as RL |
| 5 | Run the bounded learning experiment | Held-out learning progress, independent training runs and matched evaluation |
| 6 | Attribute the result | Targeted controls/ablations justified by what the first experiment shows |

No numerical acceptance bars beyond existing operator decisions are adopted by this handoff. Proposed amendments must be resolved in the next task specifications before dependent experiments run.

The highest-value next result is evidence that a policy learns K=1 recovery through a verified interface. Whether it matches D4 comes after establishing that foundation.
