# P0.5 — run 1 is INVALID. Cause found, fix identified, re-run owed.

HEAD at time of run: `c2f3e1e5e108137a52358beef781913b553c894c`

## What happened

The full sweep ran (14400 rows, 72 cells, N=100/cell, `p05_resolution_sweep.csv`,
2026-08-20 15:53) and **every single (resolution, distance) cell was FLAGGED** by the §6
pre-registration check — measured median 3-D error ~48–56 mm against a predicted floor of
0.17–4.8 mm, i.e. off by 12× to 280×. Per §6 that is a pipeline bug, not a perception
finding, and **no conclusion may be drawn from this data**.

Two signatures pinned it down:

1. `pix_err_px` **grows linearly with width** — 4.23 px at 98×70 to 19.36 px at 518×294 —
   i.e. a roughly *constant angular* offset, not a quantisation effect. Quantisation error
   in pixels is flat or falling with resolution; only a camera-pose error is constant in
   angle.
2. Binned by `pose_id` at 518×294, the detected-minus-true pixel offset is a **transient
   over the first ~100 poses and then stable**: `du` runs −8.29 → −13.80 across the first
   two 50-pose blocks and then holds near −12.4 (centre) for the rest of the run. The
   offset tracks *elapsed sim time*, not target distance and not resolution.

The saved frame `frames/518x294_nominal_mask.png` shows a single clean blob with no stray
red pixels, so detection is not at fault: the sphere really is rendered ~12.5 px left and
~11.6 px up from where the ground-truth projection says it should be.

## Cause

`main()` composes the optical frame **once**, from `body_pos_w[left_link6]` after only
**12 physics steps** (`p05_resolution_sweep.py:554-572`), and then holds `CAM_P` / `R_OPT`
fixed for all 1200 poses. Twelve steps is not enough for the arm to settle: it continues
to sag under gravity toward its PD equilibrium during the sweep. Solving the observed
centre-pose offsets at Z = 0.50 and Z = 0.75 for a rigid camera-pose error gives roughly
**13 mm of translation and ~2.4° of rotation** between the frozen frame and the frame the
renderer actually used.

Because targets are *placed* through the frozen frame and *scored* against it, that drift
enters as a pure additive error at every resolution — which is exactly why the sweep looks
almost flat (48.75 mm at 518×294 vs 56.85 mm at 98×70) and why the correction column moved
so little.

This also invalidates `p05_control_rot1deg.csv` and `p05_control_trans5mm.csv`: same code
path, same defect.

## Fix (identified, NOT yet applied)

1. **Pin the arm.** `robot.write_joint_state_to_sim(q0, zeros)` at the top of every sweep
   iteration, so each step starts from rest at `q0` and the rendered arm pose is constant
   and repeatable rather than drifting.
2. **Settle to convergence before planning**, not 12 steps — and *assert* it: record the
   link6 optical frame over the last ~50 settling steps and abort if it is still moving by
   more than a set tolerance. Also print the step-12-vs-converged delta, which is the
   direct evidence for this bug.
3. **Recompose the optical frame per pose, at render time.** Move the `CAM_P` / `R_OPT` /
   `RENDER_P` / `R_RENDER` / `T_base_optical` composition inside the loop, after
   `sim.step()` + `scene.update()`, so ground truth is derived from the state that actually
   produced the frame. Placement can keep using the settled frame (the §4.1 up-front
   validation depends on that); any residual difference then only nudges the target's image
   position, and ground truth stays exact either way.
4. Report `max |CAM_P_pose − CAM_P_plan|` over the sweep so the pinning is evidenced rather
   than assumed.

## Re-run owed after the fix

- main sweep (`--dump-frames`), both controls (`--nudge-deg 1.0`, `--nudge-mm 5.0`)
- `analyse_p05.py` must come back with **no §6 flags** before any conclusion is written

## Incidental fixes already applied

- `analyse_p05.py`: `patch_grid` / `rgb_shape` / `depth_shape` added to `STR_COLS`; the
  loader crashed trying to `float("7x5")` from the pre-registration CSV.
- `p05_results/p05_throughput.py`: new, measures render cost with a `TiledCamera` at
  `num_envs = 16` (the intended collection env count, per §10.2) rather than quoting
  single-env numbers. Not yet run.
