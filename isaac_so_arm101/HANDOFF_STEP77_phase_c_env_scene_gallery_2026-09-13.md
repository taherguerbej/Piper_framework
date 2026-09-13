# STEP77 — the Phase C environment, rendered: a picture gallery of `APRecoverVecEnv` (no measurement, nothing frozen touched)

**2026-09-13, `dev/hw-mainset`, on `3781c0232` + the uncommitted Phase A/B/C files.** Operator: "show in the sim env we are going to
use in the simulation." Two Isaac launches (N = 4, ~30 s each, one process at a time), the second only to tighten the camera framing.
**Nothing committed. No grid policy trained. No benchmark scene rendered** (validation seed 22345).

## 0. What was made

`scripts/rsl_rl/phasec_scene_gallery.py` builds the SAME `APRecoverVecEnv` that `train_ap.py` builds (same class, same constants,
`w_dense 0 / w_time 0` so the reward is exactly the A indicator), adds two extra `TiledCameraCfg` sensors per env (`third_cam` at
(0.80, −0.62, 0.55) → (0.20, −0.12, 0.28), `top_cam` at (−0.15, −0.12, 1.15) → (0.20, −0.12, 0.30), both 640×480, 18 mm ≈ 60° HFOV,
world-convention look-at quaternion) that nothing in the loop reads, drives the circle heading (phi = 0.3·k·dt, the smoke's D1) for
150 control steps, and captures every 25. Output `p3_results/phaseC/scene_gallery_seed22345/`: `sheet_start.png` (4 envs at k = 0:
third-person | top | wrist RGB ×2 | wrist depth ×2, with vf_true / vf_hat / c_hat / claim / latched / stop_run / range / in_cone /
direction printed), `sheet_timeline.png` (the lowest-start-vf env, env 3, at k = 0, 25, …, 150), `frames/` (112 PNGs),
`gallery.json` (the printed numbers), `log.txt`.

## 1. What the pictures show (validation seed 22345, envs 0–3, all stratum 2 = plain pool at N = 4)

| env | start vf | leaf centre (env frame, m) / radius | range | what you see |
|---|---|---|---|---|
| 0 | 0.556 | (0.256, −0.029, 0.332) / 0.042 | 23 cm | leaf at the left image edge, target behind it; student `vf_hat` NaN, `c_hat` 0.00 (no claim at o_0) |
| 1 | 0.696 | (0.246, −0.150, 0.320) / 0.045 | 35 cm | leaf below the target in the wrist view, `vf_hat` 0.74 / `c_hat` 0.74 |
| 2 | 0.620 | (0.161, −0.031, 0.417) / 0.030 | 35 cm | small leaf on the target, `vf_hat` 0.66; **this env reached a CORRECT_STOP at t = 76 under the circle and was async-reset** |
| 3 | 0.304 | (0.154, −0.118, 0.291) / 0.039 | 32 cm | target mostly hidden; under the circle its vf goes 0.30 → 0.05 → 0.03 → 0.13 → 0.27 → 0.18 → 0.10 over 150 steps — never recovers |

Scene facts printed once: env origins at ±1.25 m (spacing 2.5 m; neighbouring envs are visible in the background of the third-person
view), right arm static at REST `(−0.725, 2.494, −2.396, 1.089, 0.764, −0.208)`, ZED housing hidden (the wrist link renders without it),
the wrist camera 224×126 with the analytic depth 0.10–1.50 m.

## 2. Checks

- The two gallery cameras are inert: both launches (wide framing, then tight framing) gave the same start vf `[0.556, 0.696, 0.620,
  0.304]`, the same leaf placements, and the same single stop (env 2 at t = 76). This is a same-scene repeat, not a bit-identity claim
  against a camera-free run (the renderer churn on `vf_hat` is the known A2 mechanism).
- The `Unresolved reference prim path …/visuals` USD warnings at stage build are the usual ones (present in `phaseC/noop_check.log`).

## 3. Not done / caveats

- No numbers here feed any gate; the gallery is for looking at. The scene seed is the validation seed 22345 (PHASE_B §8 keeps the
  benchmark scenes unrendered before the confirmatory run).
- The frames are RGB from the RTX renderer at N = 4; the wrist view is the exact tensor the student consumes (`wrist_cam` output), the
  depth panel is the `distance_to_image_plane` channel normalised for display.
- Files: new `scripts/rsl_rl/phasec_scene_gallery.py`, `p3_results/phaseC/scene_gallery_seed22345/`, this handoff. Nothing else touched.

## 4. Retractions
None.
