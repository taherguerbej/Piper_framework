# AP coupled executor — bounded smoke report

2026-09-12. **Milestone not passed.** The controller/bridge CPU checks pass, but the
position-controlled plant violates the modeled inter-arm clearance in three cases.
This is controller evidence, not an AP recovery score or a collision certificate.

## Results

The same fixed six fixtures were prepared before physics, with seed 20260910, source
and configuration hashes, initial states, commands and targets. Each case is N=1 and
capped at 120 physics ticks. Actual asset: the Isaac dual Piper URDF, loaded in
PyBullet DIRECT with position motors, gravity, and a 1/60 s physics period.

| Fixture | Completed ticks | Result | Minimum inter-arm barrier, m | Median filter time, ms |
|---|---:|---|---:|---:|
| free | 120/120 | fixture completed | 0.200659417 | 0.31 |
| inter_arm_equal | 101/120 | FAIL: measured margin crossed | -0.000001589 | 41.76 |
| inter_arm_left10 | 101/120 | FAIL: measured margin crossed | -0.000001587 | 40.87 |
| right_limited | 101/120 | FAIL: measured margin crossed | -0.000001700 | 47.84 |
| joint_wall | 120/120 | fixture completed | 0.104271830 | 51.14 |
| handover_and_view_loss | 120/120 | fixture completed | 0.200524914 | 0.45 |

Inter-arm barrier means sphere surface separation **minus the 0.03 m margin**.
A negative barrier is a margin violation; it is not, by itself, surface penetration.
The three failing cases reached approximately −1.59, −1.59 and −1.70 micrometres.
The minimum available PyBullet inter-arm surface distance in those runs remained
about 87.84 mm. This also shows that the sphere proxy and the simulator geometry
are different models; positive simulator distance does not excuse the model failure.

All issued QP/bridge velocities satisfied the recorded inequalities. Yet their
integrated position targets reached about −17.8 to −17.9 micrometres of inter-arm
barrier. Measured velocities differed from bridge velocities by as much as
0.08414 rad/s. The largest recorded measured-velocity inequality residual was
about 0.00553 (rows have different physical units). This establishes a command/plant
mismatch; it is not evidence that changing the collision margin would solve it.
See `results/tracking_diagnosis.json`.

The shared D2 bridge integrates from the previous applied target:

```text
q_des = q_measured + u_filtered / K
q_target_next = q_target_previous + dt * u_filtered
```

This preserves the filtered velocity as the **target integrator increment**. It does
not make measured joint velocity equal to that increment. The QP evaluated at
measured q does not bound the full displacement from measured q to the accumulated
position target. Checking `G @ u_filtered <= h` again cannot close that gap.
The smoke monitor stops on measured margin failure; the generic executor currently
does not provide a plant-aware invariant guarantee.

## HOLD, weights and handover

The CPU analytic fixture confirms the weight direction: for left nominal 0.1 rad/s
and separation constraint vL <= vR, equal weights give approximately (0.05, 0.05),
and 10:1 gives approximately (0.090909, 0.090909). Right nominal HOLD remains zero.
These are soft tracking priorities, not strict priority or mirroring.

In the physics comparison the range constraint dominates much of the trajectory;
inter-arm constraints are classified active for only five final ticks. Mean right
correction is 0.00010755 rad/s for 1:1 and 0.00010804 for 10:1. These runs do **not**
qualify 10:1 as an operational setting. With the diagnostic right limit of ±0.001
rad/s, the final left correction increases and the right limit becomes active.

Free motion has zero optimizer-induced right correction, but right measured
displacement is about 9.61e-6 rad: nominal HOLD is not mechanical freezing.
The joint-wall case completes without inter-arm activation; mean right optimizer
correction is only 2.92e-7 rad/s, below the intervention threshold.

The handover fixture uses the existing frozen TorchScript v5-R checkpoint with an
explicit synthetic diagnostic target estimate; this does not evaluate target
localization or reaching success. Its nominal sources change as follows:

| Tick | Left | Right |
|---:|---|---|
| 0 | acquisition | HOLD |
| 20 | partial recovery | HOLD |
| 40, accepted event | HOLD | v5-R |
| 80, view invalid | HOLD | HOLD / PAUSED |

The same coupled filter and weights remain in place. Frozen inference runs at
30 Hz while the filter/bridge runs every 60 Hz physics step. The handover case's
measured peak velocity is 0.150602 rad/s despite a 0.15 rad/s command bound, and
maximum target tracking error is 0.00619 rad. Physical speed enforcement is also
unproven. v5-R success from yielded postures has not been qualified.

## Geometry, solver and timing

The Isaac left base is at +0.15 m in Y and right at −0.15 m, opposite the legacy
deployment defaults. The new factory derives them from the asset. All 12 joint
origins/axes match the filter URDF. Maximum joint-origin FK disagreement with
PyBullet is below 4.0e-8 m. Finite-difference barrier-gradient error is below
2.3e-10 on the three selected states. All initial modeled barriers are positive.

The proxy has 17 spheres per arm and 289 inter-arm pairs. It includes a camera
proxy on both arms although the Isaac asset only has a left camera. Full camera,
mount and mesh enclosure is not established, and carried objects are unsupported.

Trial01 was retained: all six cases stopped before any physics tick because QPax's
explicit backend returned nonconvergence on the full matrix. Its internal slack/dual
floor prevents the convergence check from passing even when returned residuals are
small. A tighter implicit tolerance was rejected on CPU (degenerate zero-motion
case); trial02 is static preparation only. Trial03 uses the implicit backend at
1e-7, unchanged hard constraints, 1e-6 independent primal/KKT checks, and an exact
feasible unconstrained-minimizer check before numerical iteration. No failure
falls back to raw nominal commands; no margins or CLEAR thresholds were relaxed.

Constrained median filter time is about 41–51 ms on this CPU, above the 16.67 ms
physics budget. JIT startup can add roughly 0.8–0.9 s before the first command.
This offline simulator pauses while Python solves; it does not demonstrate real-time
execution. Warmup, deadline handling and solver performance are further gates.

## Verification boundary

**86 CPU tests pass**, including existing controller/action-space/bridge regressions,
analytic weighting, stale/invalid inputs, infeasibility, retained HOLD references,
all phases, duplicate-writer rejection, actual articulation-target readback using a
test double, float32 representability, asynchronous N=4 reset, frozen inference,
and injected view loss. See `cpu_tests.log`.

The Isaac environment reports Torch 2.7.0+cu128, no available CUDA device, and no
JAX or CBFpy in its venv. No Isaac SimulationApp smoke ran. The opt-in action-manager
adapter is tested with articulation doubles, not an actual Isaac articulation.
Legacy AP scripts do not automatically enable it. The real AP tangent source,
state-aligned camera/range provider, actual actuator caps and supervisor callbacks
still require validation in a live Isaac integration. No hardware was used.

## Reproduction and artifacts

From `/mnt/data/oscbf-piper-fork`:

```bash
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m pytest \
  oscbf/dual_arm/tests \
  /mnt/data/isaac_so_arm101/src/isaac_so_arm101/bridge/tests -q --tb=short

env -u PYTHONPATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m oscbf.dual_arm.ap_coupled_smoke \
  --prepare artifacts/ap_coupled_v1_reproduction

env -u PYTHONPATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m oscbf.dual_arm.ap_coupled_smoke \
  --run artifacts/ap_coupled_v1_reproduction
```

Use a fresh output directory. The runner rejects overwritten results or changed
sources/fixtures. Its process completing is not a pass indication: inspect every
`fault` in `results/summary.json`. Full NPZ traces include QP matrices/duals, nominal
and applied commands, measured motion, HOLD anchors, range and modeled separation;
event JSONs record sources and active rows. PyBullet's setter has no target getter;
its recorded target is the exact API argument, with physical response read separately.
The Isaac adapter instead reads the articulation's stored target back.

Next: resolve the position-actuator safety contract, including accumulated command
lead, sampled execution and a justified tracking bound, before rerunning these
unchanged fixtures. Preserve all failures and model margins. Then establish timing
and actual Isaac behavior. Teacher qualification, usable-view qualification and
learning remain downstream.
