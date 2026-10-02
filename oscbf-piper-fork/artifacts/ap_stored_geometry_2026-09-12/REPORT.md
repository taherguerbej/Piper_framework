# Stored AP geometry audit — 2026-09-12

All nine k1_mixed cells contain sampled poses outside the current coupled OSCBF sphere-model margin. This supports reopening the geometry/integration gate; it does not qualify a weight or prove actual collision.

Method: measured post-step q_left and q_right, all 17 × 17 sphere pairs, Isaac URDF base offsets, unchanged 0.03 m margin. The shared root rigid transform cancels in pair distances. Drive means same-row ap2 amp > 0; these cells have ctrl_start=0. All 360 stored rows per environment were audited, including rows beyond the scoring horizon. This is not a first_stop_v1 rescore.

| Cell | Driving rows | Negative-margin rows | Affected envs | Worst margin (mm) | Closest spheres |
|---|---:|---:|---:|---:|---|
| circle_seed12345 | 28855 | 1306 | 10 | -76.59 | link6/sphere1 → link3/sphere2 |
| circle_seed12346 | 26144 | 949 | 11 | -62.15 | link6/sphere1 → link2/sphere2 |
| circle_seed12347 | 25540 | 1338 | 10 | -47.06 | link6/sphere1 → link2/sphere1 |
| memory_seed12345 | 26536 | 1205 | 9 | -79.45 | link6/sphere1 → link3/sphere2 |
| memory_seed12346 | 24744 | 892 | 11 | -65.69 | link6/sphere1 → link2/sphere2 |
| memory_seed12347 | 24517 | 1071 | 8 | -76.84 | link6/sphere1 → link2/sphere2 |
| oracle_seed12345 | 25645 | 1266 | 9 | -78.37 | link6/sphere1 → link3/sphere2 |
| oracle_seed12346 | 25611 | 1423 | 13 | -55.04 | link6/sphere1 → link2/sphere2 |
| oracle_seed12347 | 24926 | 1335 | 10 | -76.94 | link6/sphere1 → link2/sphere2 |

10,785/232,518 driving env-steps (4.64%) have negative margins. This is a descriptive aggregate with repeated scenes across drivers, not independent samples or a confidence interval.

All nine worst driving pairs use left link6 sphere1 (zero-based local index, radius 72 mm), paired with right link2 or link3. These are not the five camera spheres (link6 local indices 2–6). The model still needs mesh/mount coverage validation: sphere overlap does not establish physical contact.

Verification: full pair matrices checked against DualPiperFullConfig on the first pose of every cell; all 27 reported phase minima and pair identities independently rechecked against the production config to <1e-12 m. Existing controller/bridge suite: 91 passed, one existing deprecation warning. Source and input SHA-256 hashes were checked unchanged at completion. Per-row minima and pair identities are preserved in NPZ files.

Limits: no solve was run on AP nominal actions, so neither intervention rate nor QP feasibility is measured. cbf_env in historical logs is joint-rate activity, not inter-arm activity. The audit samples post-step states; it does not establish initial-state admissibility or intersample safety. No new simulation, controller deployment, training or benchmark score change occurred.

Next: reproduce the saved worst poses in the actual Isaac articulation and inspect model-to-mesh geometry before enabling the coupled filter. Establish an admissible start-state gate and explicit failure behavior for model-invalid starts. Then test the opt-in coupled adapter at N=1 with unchanged margins and sources; preserve historical comparator results and remeasure comparators under any adopted executor change. Actual Isaac remains unavailable in this session (CUDA unavailable; JAX/CBFpy absent in its venv).
