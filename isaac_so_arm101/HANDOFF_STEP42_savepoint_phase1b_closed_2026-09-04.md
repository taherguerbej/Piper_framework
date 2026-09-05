# STEP 42 — SAVEPOINT 2026-09-04: Phase 1b closed, the configuration frozen, the live end-to-end demo running

Read this before STEP33–41. Two commits made here: **`33778124c`** (STEP33–41 tooling, handoffs,
result JSONs/tables; 168 files, 6.6 MB, 0 `.pt`/`.npz`/`datasets/`/frames/videos — verified on the
staged list; the five per-env CSVs over 2 MB stay on disk, regenerable) and **`dac1dc4e3`**
(V3.1 amendment (l) alone). Policies frozen throughout the day: v5-S `model_399.pt`, v5-R
`dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt`.

---

## 1. Phase 1b — the corrected table (STEP41; STEP40's §B3 numbers are RETRACTED as the step-678 episode-reset artefact)

Both policies live in one env (`scripts/rsl_rl/v5s_phase1b.py`), N = 128, 12 m spacing, from the
operator home through the V3.1 (i) transition; the searcher on the real Phase C student through
LIVE/BRIDGE/PRIOR, the reacher on its trained observation fed by the latched point.

| seed | latched | time to latch med/p90 (steps after enable) | false latches @10 / @20 mm | latch err med/p95 | reach success given latch | time to reach med/p90 | EE err at end med/p90 | inter-arm during reach q10/q50/min | contacts | (j′) would-be aborts | B2 max residual |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12345 | 128/128 | 9.5 / 39.3 | 0 / 0 | 1.09 / 1.65 mm | **128/128** | 285 / 341 | 2.4 / 4.8 mm | 0.279 / 0.295 / 0.238 m | 0 | 0 | 1.12e-6 m |
| 12346 | 128/128 | 9.5 / 37.3 | 0 / 0 | 1.06 / 1.82 mm | **128/128** | 290 / 352 | 2.9 / 5.1 mm | 0.279 / 0.295 / 0.234 m | 0 | 0 | 1.26e-6 m |
| 12347 | 128/128 | 9.0 / 37.6 | 0 / 0 | 1.10 / 2.00 mm | **128/128** | 285 / 354 | 2.8 / 4.6 mm | 0.278 / 0.294 / 0.233 m | 0 | 0 | 1.3e-6 m |

Baseline for the reach: v5-R's own `success_at_3cm` 0.9621 (Stage 1e acceptance, reproduced to
4 decimals in STEP40 B1; seed spread 0.002). Transition realised clearance 0.272 m, 0 holds, every
seed. Time to reach ≈ 9.5 s after the latch from REST at the 0.15 rad/s clamp.

## 2. The frozen configuration

| element | value | where measured |
|---|---|---|
| **HOME** (left, camera arm) | `[−1.4639, 0.2013, −0.2473, −1.2020, −0.7802, −0.3420]`; optical origin (0.145, 0.158, 0.302), axis (0.724, −0.597, 0.346); whole box inside the frustum (< 46°) | STEP33 §7, V3.1 (g) |
| **REST** (right, reacher) | `[−0.7249, 2.4940, −2.3962, 1.0888, 0.7642, −0.2077]`; link6 (0.460, −0.483, 0.252); clearance to HOME 0.4525 m cmd / 0.44–0.46 realised; 0.000 of 4,096 sightlines blocked | STEP36, V3.1 (g) |
| **operator home** | `HOME_POSE_OPEN = [0, 0.5, −0.5, 0, 0.1, −0.7282]` (`oscbf/robot_ops/homing.py:28`), PARKING ONLY on both arms | STEP38, V3.1 (i) |
| **transition** | operator home → (HOME, REST), straight joint lines at 0.15 rad/s, simultaneous, 400 steps = 13.3 s, planned min FK clearance 0.278 m, monitored on the readings, hold under 0.12 m (`v5s_transition.py`) | STEP38, V3.1 (i) |
| **exogenous anchors** (eval only) | rejection on right link6 y ≤ −0.05 from the same pool (0.66–0.67 retained); target once per episode | STEP34, V3.1 (e) |
| **student** | Phase C head, seed 20260902 val-selected checkpoint on the LD-1-fixed pilot; 224 × 126, K from the live camera (= `default_intrinsics`, 0.35 ulps) | STEP32, STEP36 |
| **source (searcher term 4/5)** | LIVE: c_hat ≥ 0.10 ∧ keypoint ≥ 20 px from the border → `normalize(K⁻¹[u,v,1])`; BRIDGE: last LIVE point lifted through the FK camera pose, re-projected, expires at 30° camera rotation or 60 steps; PRIOR: box centre from FK. Range: student when claimed, bridged point's range in BRIDGE, else last claimed, else box-centre distance | STEP37/38/40, V3.1 (e),(j′),(l) |
| **claim (release gate)** | c_hat ≥ `T_range` = 0.90 ∧ keypoint ≥ 20 px from the border ∧ FK self-occlusion mask clear (r = 0.04 m, links 3–6 + gripper, both arms) | STEP39, V3.1 (j′) |
| **latch** | 10 consecutive claims with the diameter of the FK-lifted base-frame points < 10 mm; latched point = window mean | STEP41, V3.1 (l) |
| **post-latch** | abort OFF; (j′) perception-abort (confident ∧ masks clear ∧ 10 sustained frames > 20 mm) computed and logged | STEP40 B2 |
| **reacher estimator** | v5-R's trained state machine with the detection replaced by the latch: never acquired → box centre, staleness 30, confidence 0; latched → the point, fresh, 1-step delay | STEP40 B2 |
| **success / hold** | right link6 origin within 3 cm of the true target for 30 consecutive steps, then the reacher is frozen (grasp entry) | V3.1 (l) |
| thresholds | `T_none` 0.10, `T_range` 0.90 (not the lever: 0.7–0.99 identical on live frames), border 20 px, FK r 0.04 m, ε 20 mm, N 10, |dp_base| 10 mm, success 3 cm / 30 steps | STEP39–41 |

What the measurements say at this configuration (all 3 seeds, N = 128): static in_view 1.000, tight
0.89–0.91; moving in_view 0.953–0.961, tight 0.54–0.57 (B0); release-gate precision on live moving
frames ≥ 0.988 in every range bin below 0.7 m (STEP39); latch 128/128 in ~9 steps; reach 128/128.

## 3. NOT measured — carry these

- **Hardware, all of it.** Hand-eye calibration has never been run (`scripts/hw/collect_handeye.py`);
  `T_link6_cam` is the URDF nominal; the world hold is flat to 20° of rotation error (STEP30) but
  translation error was never swept. The ZED's real fx (183.23 @ 480 × 270) feeds the student via
  the scale-to-width-then-pad convention, untested on live frames. The deployment bridge, CBF
  filter, CAN topology and the j6 re-zero are the deploy stack's; nothing here touched them.
- **Sim sag vs hardware hold.** The right arm sags 5–8 cm at link6 under the implicit PD at REST
  and at HOME_POSE_OPEN; the realised clearances above are sim numbers.
- **The main set.** Every student number is the 5k LD-1-fixed pilot's head. V3.1 (k) requires
  edge-clipped and inside-cone-outside-image frames; the release gate must be re-validated on
  live MOVING frames of the retrained student; the cone (55°) vs image-rectangle gap stays.
- **Reach tolerance.** 3 cm is v5-R's documented radius; no tighter grasp tolerance has been stated.
- **Occlusion that is a function of viewpoint** does not exist in this sim (STEP30 §3); BRIDGE was
  exercised only through the induced 60-step gap (STEP38 §B.4) and the 5–10 % of moving steps where
  the right arm crosses the view.
- **v5-R post-reach behaviour beyond the 30-step hold** is not characterised (the reacher is now
  frozen at that point by design).
- **One seed of everything live**: the demo runs one env; the measurements are 3 × 128.

## 4. The live demo (STEP42, running)

`scripts/rsl_rl/v5s_phase1b.py --live`: one env, Isaac viewer on `:0`, real-time paced, operator
home → transition → both policies; the wrist window shows GT + (white), student + (gold), c_hat,
range vs GT, source LIVE/BRIDGE/PRIOR, claim / MASKED-border / MASKED-FK, the claim-run counter
n/10, LATCHED with the privileged latch error, the reacher status WITHHELD / RELEASED / REACHING
(EE-to-target mm) / SUCCESS held n/30 / HELD, inter-arm clearance and the (j′) would-be-abort
count; base-frame latch and post-success hold ON; episodes of 900 steps loop with a new target;
ESC in the wrist window stops it. The only output is one summary line per episode on the terminal:
latch step, latch error, reach step (and steps after latch), end error, inter-arm minimum, would-be
aborts. Nothing is recorded.

## 5. Retractions made today (for the record)

STEP30/33 "kinematically limited from that anchor" (STEP33); STEP38 "LD-1 mechanism live / the
right arm crossing the view" (STEP39: image-border frames); amendment (j) as briefed (STEP39: FK
mask catches 15 %); STEP40 §B3's never-latched / false-latch / drift numbers (STEP41: episode reset).
