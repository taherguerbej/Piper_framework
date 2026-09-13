# AP coupled execution v1 — implementation and verification contract

2026-09-10. New opt-in path; legacy default controller behavior and STEP68 data are preserved.
Machine-readable settings: `oscbf/dual_arm/ap_execution_v1.json`.

Nominal left acquisition/recovery and right HOLD feed one 12-variable QP every physics
tick. Joint order is left J1–J6 then right J1–J6, rad and rad/s. Accepted handover changes
left nominal to HOLD and right to v5-R; the filter instance and weights remain the same.
View invalidation during REACH enters PAUSED with both nominal HOLD. Acceptance and
validity are externally supplied supervisor events, not a newly validated usability gate.

The QP minimizes one-half weighted squared deviation from nominal velocity. Both P and
q carry the weights. Defaults are 1:1; the only experimental alternative is 10:1 left:right.
Installed CBFpy 0.0.1 uses `relax_cbf`, not the newer checkout's `relax_qp` option.
The new path sets relaxation false, preserves QPax convergence/dual/status outputs,
and rejects nonconvergence, nonfinite solutions or inequality residual above 1e-6.
Legacy `DualPiperFullConfig` defaults retain relaxation and identity weighting.

Numerical revision before trial03 (2026-09-12): select QPax's implicit backend with
the same 1e-7 solver tolerance, unchanged hard inequalities, objective and margins. Trial01's explicit
backend repeatedly hit its internal slack/dual floor and returned nonconvergence
despite small returned KKT residuals. Those commands were rejected. Also independently
check full KKT residuals at 1e-6; do not accept the old nonconverged solutions.
When the unconstrained minimizer is feasible in every row, use that exact QP solution
with zero duals; this check occurs before iteration and is not a failure fallback.
A 1e-9 implicit tolerance was checked on CPU and rejected because the backend also
has an internal floor at degenerate zero-motion boundaries. Trial02 contains only
static preparation, with no physics run. Failed CPU checks did not trigger simulation.

The nominal AP direction/amplitude/OSC solver is not redesigned. A caller supplies its
nominal velocity or a bridge-compatible absolute joint target. Final range constraints
must be recomputed from the current state and included in the same QP as collision,
joint and command-bridge bounds. The dedicated Isaac integration must not call both
the old independent actuator writers and the new coupled writer.

The reference integration uses the shared training `bridge_position_target` function,
K=5, velocity bound 0.15 rad/s, a 1/60 s physics tick and 1/30 s nominal policy period.
Inverse target is q_measured+u_filtered/K. The D2 bridge integrates the velocity from
the previous applied command. Inverse-target limits, integrated-target joint limits,
and a 0.05 rad reference lead leash are linear rows in the final QP. No downstream
clip is permitted to change the velocity silently. These fixture parameters are not
an assertion that every actuator in the full Isaac setup has that same lead bound.
For float32 actuators, represent the target at actuator precision before writing,
reconstruct the integrated velocity, and check all QP rows again. Reject incompatible
rounding instead of claiming exact equality with a float64 optimizer output.

HOLD retains its anchor under ordinary tracking error. When the filter changes a held
arm's nominal command above 1e-5 rad/s, the next measured state can update the anchor.
After two consecutive correction magnitudes below 2e-6 rad/s, the anchor becomes fixed
again. References never jump to an unexecuted predicted target. This is yielding HOLD,
not a requirement to return to the original posture.

State age must not exceed one physics tick; active nominal commands must be no older
than 0.05 s. Duplicate/backward ticks, invalid sources, unaccepted REACH and malformed
inputs fail explicitly. Failure latches until reset. With a valid measured state, the
sink is commanded to that position as a bounded stop response, not as a CBF certificate.
Without valid state, no stale command is substituted: the actuator backend must provide
an independent watchdog. Hardware operation is outside this milestone.

## Geometry and dependencies identified before simulation

The Isaac URDF places the left base at (0,+0.15,0), right at (0,-0.15,0). Deployment
defaults use the opposite signs. The new factory reads Isaac's fixed base transforms
and rejects unsupported rotated/nonzero-height bases. Whole-environment translation
does not change inter-arm distance, but table/world-frame assumptions must remain explicit.

The existing Piper collision implementation currently produces 17 dense spheres per
arm, despite historical comments saying 12. It includes a hand-fit camera proxy.
Do not assume this proves mesh coverage, mounting coverage or carried-object coverage.
Use the nonmirrored single-arm model for both arms in the initial Isaac-URDF audit;
the deployment fictive mirrored right camera is not silently imported into this scene.
Modeled margin is 0.03 m and table margin 0.05 m, both experimental configuration rather
than certified hardware allowances. Joint envelopes use the existing 0.9 soft factor.

CPU JAX/CBFpy/QPax, PyBullet and Torch are available in `/mnt/data/miniconda3/envs/oscbf`.
Isaac is installed in another environment; the current process cannot access CUDA.
PyBullet position-actuator smoke tests will distinguish actual measured response from
filtered velocity. They do not establish Isaac actuator parity or a hardware guarantee.

## Fixed verification scope

CPU: analytic weighted separation, unconstrained nominal identity, equal-weight defaults,
right limits, non-inter-arm blockage, yielding anchor timing, handover/pause, bridge
identity and clipping checks, source/state faults, infeasibility and reset isolation.

Simulation: N=1, at most 120 physics ticks per fixture: free, inter-arm blocked with
room to yield, right-limited, left joint wall, and handover/view loss. Compare only 1:1
and 10:1 on the inter-arm fixture. Initial scene selection may use CPU geometry checks
on archived starts; save the selected states before the first physics run. No scene
selection from recovery-success results. Save all failed smoke trials and their reason.

Log measured q, nominal sources, anchors, nominal/filtered/bridge motion, applied target,
constraint rows/residuals, model separation, solver status/latency and transitions.
Check both modeled separation and available simulator collision distances; report
tracking errors rather than equating a command with physical execution.

The full milestone cannot pass from CPU tests alone. Report the exact validated backend
and any unverified Isaac integration boundary. No teacher qualification, BC/PPO,
dataset generation, hardware motion, CLEAR change or operational margin decision.

## Position-command correction v1.1 — 2026-09-12, before trial04

The same six trial03 fixtures, margins, target/range bands, gains, amplitudes and
120-tick limits will be replayed. No selected weight is qualified by this revision.

In addition to the original velocity rows, constrain the accumulated position target.
For a barrier h(q), G=-dh/dq and command lead e=q_target_previous-q_measured, add
`G*u <= alpha(h)-G*e/dt`. This makes the first-order barrier prediction account for
the entire measured-to-next-target displacement. Apply equivalent lead correction to
the range rows. After shared D2 integration and actuator representation, recompute
nonlinear position barriers and target range before writing; reject violations below
−1e-9. Range providers must evaluate the supplied joint state, including hypothetical
targets, without reading an unrelated live pose or mutating history.

These additions do not assert a verified bound on tracking uncertainty or actuator
momentum. Endpoint admissibility alone does not prove safety of the plant trajectory.
Measured-state violations remain failures. On any fixture fault, register up to 20
additional physics ticks under the single measured-position stop target, with no new
policy commands, to observe stop behavior; terminate that observation on margin failure.

For performance, retain the original joint-velocity control box. Remove a QP row
from the numerical solve only when its maximum over that entire box is no larger
than its bound. This is exact redundant-constraint removal, independent of weights;
all original rows and their KKT/primal residuals are still checked and logged. Pad
reduced problems to stable powers-of-two sizes. Share compiled solvers across weight
instances and compile 32/64/128-row shapes before physics commands. Record actual
latencies; this is not a real-time certification or a deadline watchdog.

Before trial05, retain the same v1.1 control equations and fixtures and fix two
observability/startup issues: label accumulated-target rows by their actual barrier
group, and precompile the unchanged v5-R link6-origin FK plus warm the feed-forward
TorchScript graph before handover. Warmup does not call the estimate provider or
change last-action/episode history. Compare compiled observations to the existing
builder in CPU regression tests. Keep reporting whole-callback latency, including
nominal source and target/range checks, rather than solver time alone.

Before trial06, warm the range/camera Jacobian path as well, before the first physics
callback. Trial05 exposed approximately 164–176 ms of first-tick compilation there,
even after solver warmup. This changes startup placement, not controller equations,
fixtures or acceptance criteria. Continue reporting timing tails; no operating-system
deadline guarantee is inferred from median or percentile timings.

## Fresh-state fault handling — 2026-09-12

A stale/future/nonfinite input must not supply the stop target. The bridge may use
an independent backend reader returning `(joint_vector, measurement_timestamp)`;
validate that new timestamp before commanding a measured-position stop. PyBullet
reads joint state directly; the Isaac adapter reads its current articulation buffer
at the current simulation step. If no fresh state is available, latch the fault,
issue no invented/stale target and explicitly require the backend's independent
watchdog. This does not certify a stop when all measurement channels are unavailable.
Regression tests use a genuinely different old and fresh joint vector, not only an
expired timestamp attached to the current pose. Library classes do not change global
CPU-thread settings: the one-versus-20-thread experiment did not reproduce the earlier
latency spikes or establish a causal benefit from changing thread count.
