> Follow-up: see [v1.2 fresh-state fault handling and stop tests](HANDOFF_AP_coupled_executor_v1_2_2026-09-12.md). The v1.1 normal-replay evidence below is preserved.

# Handoff — AP position-command correction v1.1

2026-09-12. **Changes implemented: 88 CPU tests pass and all six unchanged
PyBullet fixtures complete, totaling 720 physics ticks without observed modeled
margin violations.** This supersedes the failed trial03 implementation assessment.
Actual Isaac validation and a hard real-time/physical tracking guarantee remain open.

## What changed

[Controller](oscbf/dual_arm/ap_coupled.py): the QP now accounts for accumulated
position-target lead, in addition to the original velocity constraints. Nonlinear
position barriers and target range are checked before writing the represented
actuator target. Unsafe targets fail explicitly. The shared D2 bridge and original
margins are preserved; no downstream clipping or fixed-right mask was introduced.

The numerical solve removes only constraints proved redundant throughout the
explicitly retained velocity box. Full original inequalities and KKT residuals are
still checked. Stable padded problem sizes and shared compiled solvers reduce the
constrained solves to 32/64 rows. This is not distance-based collision-pair removal.

[Isaac adapter and frozen source](oscbf/dual_arm/ap_isaac_bridge.py): solver and
range geometry warmup occurs before installing the physics callback. The frozen
policy graph and its unchanged link6-origin FK are warmed before handover. CPU tests
compare compiled observations to the existing builder and verify that warmup does
not touch estimator updates or policy history. The estimate provider must supply
world target, **normalized staleness**, and confidence in the existing v5-R convention.
Range providers must be pure evaluations of the supplied joint state, including
hypothetical actuator targets; they must not substitute an unrelated live pose.

[Smoke runner](oscbf/dual_arm/ap_coupled_smoke.py): records nonlinear target margins,
whole-callback timing and properly attributed accumulated-target constraint groups.
It can observe up to 20 extra physics ticks under a fault stop target; this branch
was not activated by the passing replays and is not a physical-stop qualification.

[Contract and revisions](AP_EXECUTION_CONTRACT_v1.md) and
[machine settings](oscbf/dual_arm/ap_execution_v1.json).

## Verified results

[Final report](artifacts/ap_coupled_v1_1_2026-09-12_trial06/REPORT.md),
[machine results](artifacts/ap_coupled_v1_1_2026-09-12_trial06/results/summary.json),
[verification](artifacts/ap_coupled_v1_1_2026-09-12_trial06/verification.json),
[CPU evidence and command](artifacts/ap_coupled_v1_1_2026-09-12_trial06/cpu_verification.json),
and [pre-run hashes](artifacts/ap_coupled_v1_1_2026-09-12_trial06/manifest.json).

- All six fixtures run 120 ticks. Fixture bytes exactly match trial03; starts,
  commands, range targets, 1:1/10:1 weights, margins and limits are unchanged.
- Previously failing inter-arm cases retain about **21 µm of measured margin** and
  **17–18 µm of target margin**, above the same 30 mm modeled separation allowance.
  This repairs the observed regression; it is not a proposed operational buffer.
- Median constrained solve time drops from **41–51 ms to roughly 1 ms**. Five fixtures
  have no callback over 16.67 ms in the final run. Handover still has **4/120 callback
  overruns**, with maximum **23.68 ms**. Full callback timing includes source work
  and target/range checks, not only the QP.
- Right nominal HOLD still permits coupled safety yielding. Left HOLD/right v5-R
  handover and subsequent view-loss pause retain the same final safety authority.
- Tests cover the old unsafe-accumulated-target failure, equivalence of reduced and
  full QPs, observation equivalence, failures, phases, float32 representation and
  asynchronous reset behavior. Existing controller/bridge regressions remain green.

The 1:1 and 10:1 tests still do not qualify an operational weight: range requirements
strongly constrain these trajectories. No teacher qualification or AP success claim
is made from these controller fixtures.

## Remaining gate

The Isaac environment has no accessible CUDA device and lacks JAX/CBFpy. The actual
Isaac articulation/renderer run remains unverified; legacy AP scripts do not enable
the new adapter automatically. Next validate that opt-in path with the real camera/
range provider, per-joint lead/effort bounds, float32 targets near the real Piper
barriers, and supervisor wiring when that runtime is available.

The current checks do not establish an invariant tracking-error bound or continuous
intersample safety. The handover fixture still reaches 0.150602 rad/s measured speed
under a 0.15 rad/s command cap. Physical stop response, timing deadlines and the
camera/mount/carried-object collision coverage remain unqualified. The measured
safety regression is fixed; the complete hardware/Isaac execution claim is not.

Historical failed trials and intermediate passing trials04/05 are preserved. Trial06
adds the range/Jacobian startup warmup identified from trial05 timing. No hardware,
CAN, training, dataset generation, teacher run, CLEAR change or legacy benchmark
rewrite occurred. No commits or branch changes were made by this task.
