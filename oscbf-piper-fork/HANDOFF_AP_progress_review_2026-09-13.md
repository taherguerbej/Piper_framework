# AP progress review — 2026-09-13

The first RL experiment now has a built training environment, a working policy
evaluation path, frozen comparators and a measured training budget. There is still
no demonstrated learned-policy improvement. The latest main-repo decision is E0:
keep the existing executor for that experiment. Coupled right-arm yielding is a
separate prototype and has not been verified in live Isaac.

Reviewed STEP74–76, the frozen Phase-B preregistration, F3 summary, Phase-C smoke
results, relevant source and the fork's geometry/controller evidence. HEAD is
`3781c0232`; substantial new code and results remain uncommitted. This is a focused
progress review, not a line-by-line audit of the entire RL environment.

## What we have

| Track | Evidence | Practical meaning |
|---|---|---|
| Frozen benchmark | circle 149/384, random 131/384, memory 178/384, oracle 170/384 correct stops | RL must beat circle AND random independently for each registered training seed; memory/oracle are references |
| Student tangent-frame experiment | rejected: driving LIVE direction p95 12–36 degrees; correct-stop difference −2.87 pp, Tango [−5.78, −0.23] | True-target pointing and range remain privileged; do not describe the complete controller as deployable |
| RL environment | 68-D stacked actor observation, privileged critic, 2-D direction action, async resets, frozen stop rule | The implementation exists; it is no longer just a proposed prompt |
| F3 timing run | 100 iterations, 529.67 s, 0.94 GB reported peak VRAM | About 2.94 h per 2,000-iteration policy; 18 runs about 53 h before validation/confirmation overhead |
| Coupled execution | 91 CPU tests; six earlier passing PyBullet fixtures; two bounded fault-stop rehearsals | Evidence for the tested controller/plant path, not live Isaac qualification |
| Stored AP geometry | all nine benchmark cells have negative modeled inter-arm margins; 4.64% of driving samples in this fork's audit | Inter-arm proximity is relevant; surface-proxy violations are not themselves mesh-contact measurements |
| User's live runs | memory + existing OSC, right command constant; later single-env run drifted 0.09387 rad | The left motion is a useful visual reference; right motion was not commanded coupled yielding |
| New live-yield launcher | fixed close pair, separate CPU worker, 10:1 experimental weights, target readback protocol | Prototype only; does not use the AP memory driver and has no live Isaac result |

## Checks repeated during this review

- Controller and shared bridge suite: **91 passed**, one existing TorchScript
  deprecation warning, 7.77 s.
- Online episode rule against three A2 cells: **384/384** first-stop decisions and
  outcome buckets match the frozen scorer; synthetic boundary cases pass.
- Observation V1 on the saved F3 policy evaluation cell: live-loop and offline
  assembly equivalence pass, 360 × 128 rows, 17 fields.
- Scene fingerprints: benchmark 384, validation 384, sampled F3 starts 1,485;
  each unique and all pairwise intersections zero. This checks the recorded sample,
  not every future training reset.
- Live-yield worker: first command, final measured-state check and rejection of a
  deliberately wrong actuator acknowledgement pass. This is a CPU protocol check,
  not an Isaac articulation test or a yielding rollout.

## Findings to carry forward

1. **No learned superiority result yet.** STEP76's 42/128 F3-policy check versus
   circle's 43/128 was a path diagnostic. It is already recorded as benchmark
   exposure; use validation scenes for further development and model selection.
2. **Training/harness equivalence has a material limit.** Saved Phase-C results
   agree on exact first-stop decision and bucket for 110/128 first episodes.
   Seventeen change timing while retaining the bucket; one changes bucket. This
   differs from the exact offline episode-rule test above. Renderer/async-reset
   effects are the documented explanation; preserve this distinction in reports.
3. **F3 throughput is mislabeled.** `ap_rl_env.total_steps` increments once per
   vector step. `train_ap.py` reports 2,400 as `env_steps` and 4.53 as
   `env_steps_per_s`. At N=128 the run contains 307,200 individual transitions,
   approximately 580/s. The measured seconds/iteration and grid-cost estimate are
   unaffected. Correct the logging labels through an additive, documented change.
4. **Geometry reports use different right-camera models.** This fork's Isaac
   contract uses non-mirrored spheres on both arms; STEP75 F2b uses a mirrored
   right-camera proxy from deployment. Both find wrist/upper-arm violations, but
   exact aggregates should not be merged without harmonizing the model. Declare
   the chosen model in every E0 policy/comparator clearance report.
5. **The contact explanation is stronger than the measurement.** STEP75's temporal
   association and drift correlation support contact as a mechanism. No contact
   forces were recorded, sphere overlap does not prove mesh contact, and five
   larger-drift cases remain unexplained. Preserve those qualifications. For the
   user's uncompensated close-pose run, drift alone cannot separate gravity
   settling, contact and other tracking effects.
6. **The live-yield launcher needs completion before being called validated.**
   Its CPU worker handshake works, but real actuator behavior, scene initialization,
   whole-body geometry coverage and a full Isaac rollout remain untested. Its
   manifest currently comes from the older smoke helper and does not explicitly
   hash the new launcher or Isaac robot configuration. Physics pauses on failure;
   that is not a verified physical stopping controller. The earlier AP commands
   cannot exercise this new path.

## Recommended next steps

For the frozen E0 RL experiment, finish the reproducible grid/validation launcher
before spending the estimated 53 hours: fresh output directories, preserved configs
and checkpoints, failed-run detection, validation-only selection, and the registered
per-policy clearance/creep reports. Keep the reward grid, seeds and scoring rule
fixed. The latest handoff reserves the training-budget decision to the operator;
this review launches no training.

Keep the requested live-yield demonstration explicitly separate. Its next gate is
a bounded N=1 Isaac run with the fixed pair, actual target readback, measured
inter-arm margin and nominal-versus-filtered right command. Only after that passes
should the existing left memory/OSC motion be connected to the coupled path.
Do not quietly replace E0 in the registered RL experiment.

Preserve `p3_results/live_ap_close_20260912_230352` as the left-motion reference
the user liked. It is an aesthetic/behavioral reference, not a recovery success or
evidence of a learned AP policy.
