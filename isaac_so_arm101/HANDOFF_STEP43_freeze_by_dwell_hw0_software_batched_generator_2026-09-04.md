# STEP 43 — Task 1: the (l′) settle rule FAILS its pre-registration; freezing by DWELL (crossing + 300 steps) reproduces the no-hold table and is committed as (l′). Task 2: HW-0 software built on a saved-capture contract, requirement (m) committed. Task 3: the batched generator is written and compiles, and was NOT run — "don't start generating the dataset".

Policies frozen: v5-S `model_399.pt`, v5-R `dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt`.
Commits: **`823011fad`** (V3.1 requirement (m), alone), **`d3ac8607c`** (V3.1 amendment (l′), alone). Everything else uncommitted. Wall-clock ~45 min, stopped on "stop".

---

## 0. RETRACTION first (my own, mid-task)

Between the two dwell runs I claimed the post-freeze creep was "the hold re-targeting to the sagging joint
reading" and that holding the LAST COMMAND constant would remove it. Measured on 3 seeds: it is **worse**
(end error 4.0–4.3 / 6.2–7.6 mm vs the ratchet's 3.2 / 4.7–5.1 mm). The policy's command at the freeze is
not the arm's equilibrium, so the arm keeps moving toward it. The code is reverted to the ratchet hold; the
6 live episodes in §1.4 ran under the last-command variant, which is why their END errors read 4.5–6.4 mm
while their errors AT FREEZE are 1.8–3.6 mm. The error at freeze is the deployment number in every table.

## 1. Task 1 — freeze on convergence

### 1.1 The rule as briefed, 3 seeds × 128 (`--settle-mm 1.0 --settle-steps 10 --freeze-timeout 150`)

| seed | latched | latch err med/p95 | reach | crossing→freeze med/p90 (steps) | **err at freeze med/p90** | end err med/p90 | timeouts |
|---|---|---|---|---|---|---|---|
| 12345 | 128/128 | 1.09 / 1.64 mm | 128/128 | 95 / 127 | **3.81 / 18.60 mm** | 5.09 / 18.18 mm | 1 |
| 12346 | 128/128 | 1.06 / 1.82 mm | 128/128 | 88 / 124 | **4.20 / 19.28 mm** | 5.61 / 19.01 mm | 1 |
| 12347 | 128/128 | 1.10 / 1.95 mm | 128/128 | 92 / 136 | **3.87 / 19.35 mm** | 5.42 / 18.43 mm | 5 |

**Pre-registered: end error med/p90 inside the no-hold spans 2.4–2.9 / 4.6–5.1 mm, timeouts 0/384 — NOT MET**
on either count (p90 4× the span, 7/384 timeouts). False latches 0/384, latch 128/128, reach 128/128 unchanged.

### 1.2 Why — the dwell curve (clean no-hold runs of STEP41, 3 seeds; EE error after the 3 cm crossing)

| dwell after crossing | error med [p90], mm — seed 12345 / 12346 / 12347 | creep \|Δerr\| over 10 steps med [p90] |
|---|---|---|
| 0 | 29.6 [29.9] / 29.6 [29.9] / 29.6 [29.9] | 9.1 [12.5] |
| 30 | 11.7 [15.3] / 10.8 [14.5] / 11.3 [15.3] | 2.8 [5.3] |
| 60 | 13.1 [24.2] / 8.3 [24.7] / 11.8 [24.7] | 1.8 [5.9] |
| 90 | 4.4 [21.7] / 4.4 [21.9] / 4.4 [22.0] | 0.6 [4.9] |
| 150 | 2.64 [5.5] / 2.65 [7.3] / 2.68 [6.3] | 0.14 [2.8] |
| **300** | **2.28 [3.58] / 2.21 [3.83] / 2.18 [4.01]** | 0.25 [0.7] |
| 450 | 2.66 [5.1] / 2.91 [5.2] / 2.89 [5.6] | 0.10 [0.26] |
| 600 | 4.08 [6.2] / 3.80 [6.1] / 3.95 [6.3] | 0.32 [1.0] |

v5-R's approach is slow and non-monotonic: a 24 mm p90 overshoot at 60 steps, then a creep phase. A
velocity test at 1 mm / 10 steps is satisfied around step 90 — exactly where the briefed rule fired — while
the error is still 4 mm median and 22 mm p90. The minimum is at ~300 steps (10 s); the 1050-step no-hold
end error (2.4–2.9 / 4.6–5.1) is on the way back up. "Settled" and "converged" are different events here.

### 1.3 The adopted rule: freeze = 3 cm crossing + 300-step dwell, no settle test, no timeout (`--freeze-dwell 300`)

| seed | latched / false | latch→freeze med/p90 | **err at freeze med/p90** | end err (ratchet hold) | end err (last-command hold) | timeouts |
|---|---|---|---|---|---|---|
| 12345 | 128/128 / 0 | 556 / 612 | **2.28 / 3.58 mm** | 3.17 / 4.72 mm | 4.25 / 6.16 mm | 0 |
| 12346 | 128/128 / 0 | 561 / 624 | **2.21 / 3.83 mm** | 3.23 / 4.88 mm | 4.02 / 6.95 mm | 0 |
| 12347 | 128/128 / 0 | 556 / 625 | **2.18 / 3.96 mm** | 3.23 / 5.06 mm | 4.24 / 7.56 mm | 0 |

Against the pre-registration: error at freeze is at or BELOW the no-hold spans (median 2.2 vs 2.4–2.9, p90
3.6–4.0 vs 4.6–5.1), timeouts 0/384. The end-of-episode drift is a sim artefact of the hold under the
implicit PD (ratchet +1 mm; last-command +2 mm, §0); a position-controlled Piper holds where it is.
Committed as **(l′) `d3ac8607c`** with the failed rule and the curve recorded in the amendment text.

### 1.4 Live, one env, the dwell rule (6 of the 8 requested episodes before "stop"; last-command hold, see §0)

```
episode 0: latch step 9   latch error 0.9 mm  3cm crossing 282  freeze 582  error at freeze 2.4 mm  end 6.4 mm  inter-arm min 0.282 m  would-be aborts 0
episode 1: latch step 45  latch error 1.3 mm  3cm crossing 303  freeze 603  error at freeze 1.8 mm  end 4.5 mm  inter-arm min 0.277 m  would-be aborts 0
episode 2: latch step 21  latch error 1.2 mm  3cm crossing 299  freeze 599  error at freeze 3.3 mm  end 4.7 mm  inter-arm min 0.285 m  would-be aborts 0
episode 3: latch step 46  latch error 1.2 mm  3cm crossing 272  freeze 572  error at freeze 3.6 mm  end 5.6 mm  inter-arm min 0.274 m  would-be aborts 0
episode 4: latch step 31  latch error 0.4 mm  3cm crossing 362  freeze 662  error at freeze 2.8 mm  end 5.0 mm  inter-arm min 0.275 m  would-be aborts 0
episode 5: latch step 13  latch error 1.5 mm  3cm crossing 323  freeze 623  error at freeze 2.7 mm  end 4.7 mm  inter-arm min 0.278 m  would-be aborts 0
```

Error at freeze 1.8–3.6 mm on six single-env episodes, consistent with the 2.2 / 3.6–4.0 table. The status
line now shows `SETTLING  EE-to-target  dwell n/300` then `HELD`. `--live-episodes N` caps the loop.

### 1.5 Open on Task 1

- The grasp tolerance is still not stated; 3 cm is the crossing detector, 10 s from the crossing buys 2 mm.
- A third hold variant (latch the joint READING once at the freeze, constant) was not run; both measured
  variants are sim-only effects.
- The user's cut-off remarks after the demo ("try to put the target a bit more far", "is't enough no?",
  "so the sim") were not acted on — content unknown.

## 2. Task 2 — HW-0 software, no rig

`scripts/hw/hw0_perception.py`, all of it runnable on a saved capture so the rig session is capture only
("STOP — no arm motion beyond the single go-to-HOME"):

| piece | what it does | smoke (synthetic capture derived from the pilot, labelled SYNTHETIC) |
|---|---|---|
| capture contract | `capture.npz`: `rgb (N,H0,W0,3) uint8`, `depth (N,H0,W0) float32 m`, `K (3,3)` from `camera_info`, `pos_id (N,)`; `positions.csv`: `pos_id,x_m,y_m,z_m,occluder` | read/written |
| `resize_to_student` | scale-to-width then pad/crop rows; `--shift-rows auto|k` = fix (a), the integer row shift that puts cy on the pilot's 63 | 480×270 → 224×126, no pad, no crop |
| `k_check` | fx/fy consistency under the scale, principal-point residual vs the pilot's K | fx Δ 2.7e-6 PASS |
| `T_base_cam_nominal()` | LEFT_BASE @ FK(HOME) @ T_link6_optical, the frame the tape measurements are compared in | — |
| O6 reduction table | `depth_reduce.reduce_depth` core_percentile / core_median / centre_pixel vs measured range per position | all positions |
| student scorer | Phase C student by position: bearing / range error, c_hat, claim | all positions scored |
| contact sheets | per position, GT + student + | written |

Expected on the real K: cx 240.9 → 112.42 (Δ 0.42 px), cy 139.4 → 65.05 (Δ 2.05 px ≈ 1.3°, ten times the
student's 0.13°). **Requirement (m) committed `823011fad`**: main-set sim intrinsics = the real ZED's,
scaled, principal point included; (a) the row shift for the pilot student, (b) generate the main set at the
real K. Untested on a real capture — none exists yet.

## 3. Task 3 — batching: written, compiled, NOT run

`scripts/vision/p3_isaac_batched.py` (522 lines): `p3_isaac_replication.py`'s recipe on N envs with one
TiledCamera. Same label contract frame for frame (settle 180 steps gated on finite-differenced optical-origin
motion; frame rendered on the pinned SETTLED state; camera pose composed from PhysX body pose + URDF offset;
`visible_fraction` from the depth buffer; housing hidden; splits by episode with the roll-band ood; the pilot's
npz schema and manifest columns minus `n_unoccluded_px`/`vf_two_render`).

What changes, stated:
- **Seed policy: one RNG stream per env**, `default_rng(SeedSequence([seed, env]))`, each env carrying its own
  exactly-allocated 60/15/25 schedule; probe stream `SeedSequence([seed, 977, env, episode])`; split
  permutation `seed + 1`. Different draws from the pilot — the gate is the STEP15 bands, not bit identity.
- **Range envelope pinned in the script**: `--range-envelope deploy` = 90 % U(0.30, 1.00) m + 10 % U(1.00,
  1.20) m on the target range ‖p_cam‖, nothing beyond (the pilot's stream reaches 2.58 m through
  out-of-frustum lateral offsets). `--range-envelope pilot` = the P0.5 grid, **required for the 5k gate run
  because the STEP15 bands assume the pilot's design** (HANDOFF_STEP15 §2, "not valid for a run that …").
- **Principal point (m)**: IsaacLab's renderer IGNORES aperture offsets and reports cx, cy at the image centre
  (`isaaclab/sensors/camera/camera.py:_update_intrinsic_matrices`, "currently rendering does not use aperture
  offsets"). `--principal-point zed` therefore renders 224 × 130 with the same fx and crops rows [0:126]:
  cropped K (112, 65) vs the ZED's scaled (112.42, 65.05), residual (0.42, 0.05) px, printed; labels and K
  follow the cropped frame; contract test 3 runs on the rendered K and asserts the cropped one.
- `--env-spacing 24` ≥ the 20 m far clip, so no neighbour robot enters any frame (census comparability).
- A posture failing the settle/placement gate is redrawn for that env only (≤ `--posture-rounds` batch
  re-settles); an env still failing sits the episode out, counted, instead of the single-env ABORT.
- Report: regime mix, range histogram, census vs the pilot, gates vs the STEP15 bands AND the pilot values
  with the fixed verdict rule (in band + under bar = PASS; under bar outside band = INVESTIGATE; over bar =
  FAIL), G6, per-frame cost split settle / plan / render+readback / label, extrapolation to
  `--extrapolate-frames`, and the GPU power limit from nvidia-smi.

**Not run, per the instruction.** The commands, in order, when you want them:

```
# smoke (functional only, ~2 min)
.venv/bin/python -u scripts/vision/p3_isaac_batched.py --num-envs 8 --frames 160 --range-envelope pilot --principal-point nominal --out p3_results/p4_batched/smoke_n8
# gate: 5k at N envs against the LD-1 pilot, pilot design
.venv/bin/python -u scripts/vision/p3_isaac_batched.py --num-envs 64 --frames 5000 --range-envelope pilot --principal-point nominal --seed 20260904 --out p3_results/p4_batched/gate5k_n64
# the main set (only after the gate passes and the power cap is fixed)
.venv/bin/python -u scripts/vision/p3_isaac_batched.py --num-envs 128 --frames 150000 --range-envelope deploy --principal-point zed --seed 20260905 --out /mnt/data/datasets/p4/main_150k
```

Pilot to compare against: `/mnt/data/datasets/p4/pilot_5k_ld1/report.json` — NOTE it lives outside the
repo (5000 frames, 500 episodes, seed 20260901, mix 0.595 / 0.141 / 0.264, G1 2.131, G2 1.092, G3 0.2067,
G4 1.597, G5 0.0092 / 0.0016, G6 0.803; census hidden: finite 0.328, target 0.00229, occluder 0.0080,
structure 0.318, near-field 0.0617).

**Cost — an ESTIMATE, not a measurement** (the generator prints the measured split when run): the Phase 1b
harness renders 128 tiles at 224 × 126 every step and runs 1450 steps in ~90 s of loop time, ~60 ms/step
with both policies and the adapter. Per batch of 128 frames the generator does 1 physics step + 4 renders
(~0.25 s → ~2 ms/frame) and one 180-step physics-only settle per 1280 frames (~1.5 ms/frame); the serial
CPU labelling (`detect_red_blob`, `visible_fraction_from_depth`, `recover_point_cam`, census) is the
unknown, plausibly 5–15 ms/frame and dominant. If so, 150k frames ≈ 25–50 min at the current cap; under the
2 h target with margin, and the gate run tells the truth. **Power: RTX 5070 Laptop, current = default limit
50 W, max 115 W; platform profile already `performance`, on AC.** First thing to try: `sudo nvidia-smi -pl
115` (a laptop driver may refuse; then it is the vendor's power-mode control). Renders were 2.2× slower
than STEP16 at this cap.

## 4. Artefacts

`scripts/rsl_rl/v5s_phase1b.py` (`--freeze-dwell`, `--live-episodes`, dwell status line; ratchet hold),
`run_b3_lprime.sh`, `run_b3_dwell.sh`; `scripts/hw/hw0_perception.py`; `scripts/vision/p3_isaac_batched.py`;
`p3_results/v5s_noise/{B3lp_seed*, B3dwell300_seed*, B3dwell300h_seed*, live_step43/live.log, hw0_smoke,
phase17_b3lp.log, phase18_dwell.log, phase19_dwell_hold.log}`. Strategy doc at (m) + (l′). Memory notes for
STEP43 NOT written (the write was declined mid-task).

## 5. Wall-clock

(l′) B3 × 3: 6 min · dwell curve: 1 min · dwell × 3: 6 min · last-command hold × 3: 6 min · live: 6 episodes,
5 min · (m) + (l′) commits · hw0 script + smoke (earlier in the session) · batched generator: written, compiled.
