# Handoff — stored AP poses reopen the coupled geometry gate

The latest Phase-A roadmap shelves coupled execution pending F2 evidence. STEP73
subsequently escalated F2 using origin distances and an assumed radius sum. This
continuation resolves that approximation using the saved measured joint poses and
the exact existing OSCBF sphere model. No historical cell or controller was changed.

**All nine k1_mixed benchmark cells contain negative inter-arm model margins.**
The worst driving-state margins range from −47.06 to −79.45 mm, with the unchanged
30 mm margin included. Each worst pair involves the left link6 wrist/gripper sphere
and a right link2/link3 sphere. The fictitious right-camera proxy does not explain
these particular minima. This is a sphere-model finding, not proof of mesh contact.

Implemented [offline audit](oscbf/dual_arm/ap_stored_geometry_audit.py), with fixed
nine-cell selection, array alignment/finite checks, exact Isaac base transforms,
512-pose CPU batches, saved per-row pair identities, and source/input hashes checked
unchanged at completion. It refuses an existing output directory. Full pair matrices
are compared with the production configuration; phase minima were independently
checked again. The existing controller and shared bridge suite remains **91 passed**.

Read the [result report](artifacts/ap_stored_geometry_2026-09-12/REPORT.md),
[summary with worst poses](artifacts/ap_stored_geometry_2026-09-12/summary.json),
and [verification](artifacts/ap_stored_geometry_2026-09-12/verification.json).

## How to proceed

1. Reopen geometry qualification using these saved worst poses. Compare the actual
   Isaac meshes, sphere centers and closest pairs, including the 72 mm wrist/gripper
   sphere. Do not infer a physical collision or tune radii simply to remove violations.
2. Check initial-state admissibility under the proposed coupled model. Historical
   post-step poses already outside its safe set cannot establish invariant safety;
   define explicit rejection/failure behavior before a replay. Do not relabel the
   existing pool or alter its historical scores.
3. Once the runtime is usable, validate the existing opt-in adapter at N=1: actual
   actuator limits, camera/range source, float32 target checks, ownership, physics
   cadence, right nominal HOLD and accepted frozen v5-R handover. Keep the margins
   and candidate weights unchanged. QP activity on AP trajectories is still unmeasured.
4. Under the Phase-A roadmap, any adopted executor change requires fresh comparator
   measurements before training. Keep CLEAR and first_stop_v1 unchanged. Teacher and
   usable-view experiments remain separate later work.

CUDA is unavailable from the current Isaac-venv process; JAX and CBFpy are absent
there. The shelving handoff observed CUDA from a different session, so this is not
a machine-wide claim. No dependency installs, hardware commands or live Isaac runs
were attempted.

The shelving handoff describes v1.1. Current fault handling is v1.2 with two bounded
stop rehearsals; see [v1.2 evidence](HANDOFF_AP_coupled_executor_v1_2_2026-09-12.md).
Those later changes do not alter the sphere geometry audited here. Preserve both
records as dated evidence; trial06's source manifest does not describe the entire
current v1.2 tree.

Reproduce in a fresh output directory:

```bash
env -u PYTHONPATH JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  /mnt/data/miniconda3/envs/oscbf/bin/python -m oscbf.dual_arm.ap_stored_geometry_audit \
  --pool /mnt/data/isaac_so_arm101/p3_results/stage0b/k1_mixed \
  --output artifacts/ap_stored_geometry_new
```
