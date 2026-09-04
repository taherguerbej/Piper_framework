# STEP 39 — A: the release gate on live moving frames. **STOPPED before B: the FK self-occlusion mask catches 15 % of the bad claims, not ~all, and leaves precision at 0.72–0.97 (bar 0.98). The bad claims are IMAGE-BORDER frames, not occlusion — 21 % of them have the target outside the 224×126 image while still inside the 52.64° circular cone, and the student claims them at c_hat 1.000. A 20-px border margin on the student's own keypoint passes every bin (0.988–0.999). Amendment (j) as worded is falsified and was NOT committed; a corrected (j′) is drafted below for the decision.**

Policies frozen. A = three re-runs of P1a-student (N = 128, 12 m, both conditions) with per-step
logging of c_hat / claim / estimated point / camera pose / both arms' joints, then pure numpy.
B (Phase 1b) was not started, per the STOP rule. Wall-clock ~25 min.

---

## 0. RETRACTION first

STEP38 §B.3 attributed the moving-frame bad claims to "the right arm sweeping between camera and
target — the LD-1 mechanism live". **That attribution was a guess and it is wrong.** Measured here:
a link of either arm is within 4 cm of the sightline on 14.6 % of the bad claims (right 11.9 %,
left 2.9 %); the bad-claim rate is HIGHER when the right arm is not in the image at all (7.35 %)
than when it is (4.25 %); the right arm's proximity to the target (any side, 0.05–0.25 m), to the
extended sightline behind the target, to the keypoint in pixels (5–40 px), and its speed all fail to
separate bad from good claims. The memory note carrying the STEP38 sentence is corrected.

## 1. Attribution (moving, 3 seeds, claimed & in-frustum & > 10 mm: 19,459 frames; static: 0)

| test on the bad claims | fraction of bad | same on good claims |
|---|---|---|
| link within 0.04 m of the ray → estimated point (the (j) mask) | **0.146** (R 0.119, L 0.029) | 0.017 |
| right arm within 0.08 m of the sightline BEHIND the target | 0.115 | 0.074 |
| right arm within 0.15 m of the true target point | 0.170 | 0.121 |
| right arm within 20 px of the keypoint in the image | 0.160 | 0.118 |
| right arm anywhere in the image | 0.526 | 0.470 (static: 1.000, 0 bad) |
| camera rotating (lateral error vs speed) | corr 0.017; lateral err 0.9 mm at every speed | — |
| **true target within 20 px of the image border, or outside it** | **0.850** | 0.045 |

Error on the bad frames: lateral 13 mm median (q95 935 mm), depth 5 mm median; c_hat q10 = 1.000.
θ on bad frames 24 / 32 / 41° (q10/50/90) vs 4 / 12 / 24° on good. Error vs the TRUE target's distance
to the image border (all claimed in-frustum moving frames):

| GT border distance | n | bad rate | error q50 |
|---|---|---|---|
| **< 0 px (outside the image, inside the cone)** | 4,074 | **100 %** | 152 mm |
| 0–3 px | 2,599 | 100 % | 23 mm |
| 3–6 px | 2,853 | 69 % | 11.6 mm |
| 6–10 px | 4,763 | 1.1 % | 4.0 mm |
| 10–20 px | 16,181 | 48 % | 9.8 mm |
| 20–40 px | 66,316 | 2.2 % | 1.3 mm |
| > 40 px | 234,047 | 0.6 % | 1.4 mm |

**Mechanism.** "In frustum" is the 52.64° CIRCULAR cone; the image is 224 × 126 (36.4° vertical
half-field). 6.2 % of in-frustum moving frames have the target inside the cone but OUTSIDE the
image (the cone-vs-rectangle gap the memory already carries, "almost all vertical"); the student
was never shown a target leaving the frame (the pilot: 0 / 680 edge-clipped PARTIAL frames; HIDDEN
was a planted occluder) and it hallucinates an inward keypoint at full confidence. Accuracy also
degrades smoothly over the outer ~20 px. Static rollouts never reach θ > 15°, hence 0 bad claims;
moving rollouts are pushed to θ 25–45° by the right arm, which is the ONLY role the right arm plays.

## 2. Mask on vs off, T_range 0.90, precision @ 10 mm / recall of true-CLEAR (in frustum, FK sightline clear)

MOVING (n = in-frustum post-settle frames):

| bin (m) | n | unmasked precision (false) | recall | **FK-masked (j)** precision (false) | recall |
|---|---|---|---|---|---|
| 0.00–0.30 | 43,878 | 0.9959 (178) | 0.9985 | 0.9966 (146) | 0.9983 |
| 0.30–0.40 | 171,119 | 0.9644 (5,928) | 0.9794 | **0.9715** (4,670) | 0.9790 |
| 0.40–0.50 | 122,778 | 0.9014 (11,126) | 0.9310 | **0.9114** (9,686) | 0.9301 |
| 0.50–0.70 | 13,520 | 0.7124 (2,227) | 0.5844 | **0.7195** (2,125) | 0.5839 |

**Worst masked bin 0.7195 → FAIL (bar 0.98). STOP.** STATIC (control): 1.000 in every bin, 0 false
claims in 368,640, masked or not — as expected.

## 3. T_range sweep {0.7, 0.8, 0.9, 0.95, 0.99}, moving, masked | unmasked (precision / recall)

The threshold does nothing: c_hat is 1.000 on the bad frames, so every T from 0.7 to 0.99 gives the
same rows within 0.005 (e.g. 0.4–0.5 m: 0.911/0.930 masked at every T; 0.5–0.7 m: 0.717–0.723).
Full table in `gate_step39/tables.md`. **T_range is not the lever.**

## 4. Offline latch / abort (N = 10, ε = 20 mm, |ΔR| < 10 mm over the window), 384 envs per condition

| condition | claim rule | latched | time to latch med/p90 | latched-point err med | **false latches** | aborts, OLD rule (confident ∧ disagree) | aborts, MASKED ∧ sustained-10 |
|---|---|---|---|---|---|---|---|
| STATIC | FK mask (j) | 384/384 | 99 / 99 steps | 1.09 mm | **0 / 384** | 0 / 384 | **0 / 384** |
| STATIC | border 20 px | 384/384 | 99 / 99 | 1.09 | 0 / 384 | 0 / 384 | 0 / 384 |
| MOVING | FK mask (j) | 384/384 | 99 / 99 | 1.20 | 2 / 384 | **262 / 384** | **100 / 384** |
| MOVING | border 20 px | 384/384 | 99 / 99 | 1.21 | 7 / 384 | 264 / 384 | **7 / 384** |
| MOVING | border 20 px + FK mask | 384/384 | 99 / 99 | 1.20 | 1 / 384 | 262 / 384 | **1 / 384** |

Static pre-registration (false latches 0 / N) holds. The target is fixed, so every post-latch abort
is false: the OLD rule aborts 68 % of moving episodes, the (j) rule 26 %, the border rule 1.8 %,
both masks 0.3 %. None reaches the pre-registered 0.

## 5. The mask that does pass, measured (NOT the one specified)

Withhold when the student's own keypoint is within M px of the image border (deployable as-is,
no FK, no truth):

| M | worst-bin precision | 0.0–0.3 / 0.3–0.4 / 0.4–0.5 / 0.5–0.7 | good claims withheld | recall of clear-in-image frames per bin |
|---|---|---|---|---|
| 12 | 0.859 FAIL | 0.999 / 0.979 / 0.942 / 0.859 | 3.5 % | 0.99 / 0.97 / 0.91 / 0.72 |
| 16 | 0.944 FAIL | 0.999 / 0.990 / 0.975 / 0.944 | 4.2 % | 0.98 / 0.95 / 0.87 / 0.65 |
| **20** | **0.988 PASS** | **0.9994 / 0.9926 / 0.9902 / 0.9881** | 5.1 % | 0.97 / 0.93 / 0.85 / 0.62 |
| 24 | 0.988 PASS | 0.9994 / 0.9926 / 0.9904 / 0.9878 | 6.9 % | 0.96 / 0.92 / 0.83 / 0.58 |

A projected-target rule (the bridged point through the FK pose, upper bound using the true point)
does the same at 25 px (0.988) and worse at 20 px (0.970): the keypoint rule is as good and needs
nothing but the student. The 5.1 % of good claims withheld are the outer 13° of the field, where
the head's error is already 10 mm.

## 6. Amendment (j): NOT committed, and why

The brief's (j) says the mask is an FK self-occlusion mask motivated by "the LD-1 mechanism" and
expects it to explain ~all bad claims. A measured 14.6 %. Committing it would put a falsified
mechanism into the strategy. Drafted instead, for the decision, not applied:

> **(j′) Release-gate withhold on live frames.** A claim is withheld when the student's keypoint
> lies within 20 px of the image border (the outer ~13° of the 52.64° field; measured precision
> ≥ 0.988 in every range bin below 0.7 m on moving live frames, 5 % of good claims withheld),
> AND, secondarily, when any link segment of either arm (links 3–6 + gripper, from joint readings)
> passes within 0.04 m of the ray optical-origin → estimated point (catches a further 0.3 % of
> claims; on its own it caught 15 % of the bad ones and is not the mechanism). Post-latch abort =
> confident ∧ both masks clear ∧ 10 sustained frames disagreeing with the latched point by > 20 mm;
> never on view loss. Measured false aborts on fixed targets: 1 / 384 (both masks), 7 / 384 (border
> only), 100 / 384 (FK only), 262 / 384 (no mask). `T_range` is re-validated on live moving frames
> and is not the lever (0.7–0.99 identical). The `in_frustum` notion that gates availability must
> become the IMAGE RECTANGLE, not the 52.64° circle: 6.2 % of "in-frustum" moving frames have no
> target in the image. Training-side (main set): add edge-clipped and inside-cone-outside-image
> frames with the correct labels — the pilot has none.

## 7. B — not run

Per the rule. What was collected while A's runs were going, offered as input, not as the Phase 1b
deliverable: v5-R's observation is 26-D (`dual_piper_v5r_env_cfg.py:159–185`): `right_q_norm`,
`right_qdot_norm`, `right_last_action`, `target_pos_rightbase` (:175, the ESTIMATE in
`right_base_link`), `ee_to_target` (:176, estimate − link6 ORIGIN), `staleness` (:177,
min(s, 30)/30), `confidence` (:178); the estimator is `EstimateCfg.estimated_target_position`
(:134–152: noise 0.01, bias 0.01, `force_visible`, `BurstDropout(90, 45)`, 1-step delay), whose
semantics are: visible → fresh estimate, staleness 0; not visible & acquired → freeze the last
estimate, staleness += 1 to the cap 30; never acquired → box centre, staleness at cap
(`dual_piper_teacher_obs.py:188–345`). Its reach funnel is `position_command_error_tanh` at std
0.3 / 0.1 / **0.02 m** (weights 2/3/4); the documented success metric is `success_at_3cm`, 0.962
in Isaac at 12 s per target (HANDOFF_stage2 §5). The standard checkpoint is the Stage 1g j5-clip run
`logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/` (1050 iterations; the adopted file
was not pinned in any handoff I could find — to confirm before B).

## 8. Wall-clock and artefacts

Re-runs 3 × 2.8 min (20:22 → 20:31); analysis ~4 min; attribution hunt ~15 min; ~25 min total.
`scripts/analysis/release_gate_mask.py` (attribution, masks, sweep, latch sim);
`scripts/rsl_rl/v5s_student_adapter.py` (+ per-step point/pose/uv logging), `eval_v5s.py` (+ `q_right`
per step), `run_gate_step39.sh`; `p3_results/v5s_noise/{A_student_seed*, gate_step39/{tables.md,
gate_summary.json}}`. Uncommitted. Strategy doc untouched.
