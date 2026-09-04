# STEP 37 — DEMO: reference vs student, paired. **The student-fed searcher is indistinguishable from the privileged one on video: every per-env number agrees to the printed precision, steps-to-15° identical on all four envs in both conditions, the adapter passes its cross-check at 2e-16, and the only student event in 8,400 env-steps is a 70-step PRIOR interval in moving env 0 that the policy rides through.**

Policy frozen (`model_399.pt`), N = 4, seed 12345, 12 m spacing, frozen pair (HOME / REST, V3.1 (g)),
one fixed target per env, static then moving. 4 rollouts × 1,050 steps in 156 s of sim; composition
~90 s. This is the first time the Phase C student's output was FED to v5-S.

---

## 1. WHAT RAN (`scripts/rsl_rl/v5s_demo_student.py`, `v5s_demo_compose.py`)

One env, ONE observation-term class in two modes (`StudentLive`):
- **A (reference):** mode `priv` — the term calls the ORIGINAL `mdp.target_bearing_cam` /
  `mdp.target_range_norm`, so A's observation is the untouched env's; the student runs on every
  frame for the overlays and is not fed.
- **B (student):** term 4 = `normalize(K⁻¹ [u, v, 1])` from the student's keypoint when
  `c_hat ≥ 0.10`, else the bearing to the BOX CENTRE from the FK camera pose (PRIOR); term 5 =
  the student's range when `c_hat ≥ 0.90`, else the last such value, else the distance to the
  box centre. No BRIDGE. The privileged bearing appears nowhere in B's observation (asserted by
  construction: the only `camera_target_geometry` call in the term is inside the `priv` branch).
- Paired: same seed → same target per env, same right-arm stream (its own generator), same
  HOME start, same observation noise draws. Harness = STEP36's (TiledCamera 224×126 at the ZED
  offset, P3 sphere synced both ends of step, housing hidden, AA Off) + a fixed scene camera per
  env (336×252, 33° half-field, front-right-above) with the command box drawn as a wireframe.

## 2. THE CROSS-CHECK — before B ran

200 GT keypoints = the true target projected with the live K (`geometry.project`, the repo's one
projection) pushed through the adapter (`normalize(K⁻¹[u,v,1])`) vs the sim's true bearing:

| path | max \|Δ\| | note |
|---|---|---|
| float64 | **2.2e-16** (1.2e-6 deg) | **PASS ≤ 1e-6** |
| the term's own float32 torch path | 1.0e-7 | the deployed code path |
| control: v sign flipped about cy | 1.04 | the check has teeth — a frame/sign error is caught here |

**Actor sensitivity, measured at the start pose (not asked, needed to read the video):** rotating
the bearing input by 0.16° (the student's median error) moves the action by **0.0011**; by 5°,
**0.034** (actions in [−1, 1]). The policy's gain from bearing to action is ~0.007 per degree —
sub-degree student error cannot move the arm visibly. That is the mechanism behind §3.

## 3. THE PER-ENV PRINTOUT (print, not gate)

Steps at 30 Hz; θ = true bearing error; "first LIVE" = first step with c_hat ≥ 0.10 (for A, the
unfed student's c_hat — same frames, same meaning).

**STATIC**

| env | steps → θ<15°  A / B | mean θ after  A / B | max θ after first LIVE  A / B | B LIVE frac | inter-arm min  A / B |
|---|---|---|---|---|---|
| 0 | 11 / 11 | 6.96 / 6.96 | 20.8 / 20.8 | 1.000 | 0.448 / 0.448 |
| 1 | 0 / 0 | 9.39 / 9.39 | 18.1 / 18.1 | 1.000 | 0.451 / 0.451 |
| 2 | 20 / 20 | 6.41 / 6.41 | 27.1 / 27.1 | 1.000 | 0.445 / 0.445 |
| 3 | 27 / 27 | 6.46 / 6.46 | 35.6 / 35.6 | 1.000 | 0.443 / 0.443 |

**MOVING**

| env | steps → θ<15°  A / B | mean θ after  A / B | max θ after first LIVE  A / B | B LIVE frac | inter-arm min  A / B |
|---|---|---|---|---|---|
| 0 | 11 / 11 | 17.44 / 17.44 | 49.2 / 49.2 | **0.933** | 0.179 / 0.179 |
| 1 | 0 / 0 | 10.93 / 10.93 | 31.1 / 31.1 | 1.000 | 0.200 / 0.200 |
| 2 | 20 / 20 | 8.45 / 8.46 | 27.1 / 27.1 | 1.000 | 0.281 / 0.281 |
| 3 | 27 / 27 | 15.98 / 15.98 | 35.9 / 35.9 | 1.000 | 0.257 / 0.257 |

- **Divergence rule (B's steps-to-15° > A's + 30): fires on no env.** A and B differ by at most
  0.00014° in θ over the static rollouts (they are not bit-identical — B does switch; the 30-step
  smoke measured max \|θ_A − θ_B\| = 1.4e-4°, \|Δu\| = 0.15 px).
- B's adapter bearing error vs truth, median per env: static 0.12 / 0.09 / 0.15 / 0.22°, moving
  0.20 / 0.11 / 0.17 / 0.25°. Range claimed (c ≥ 0.90) on 100 % of steps except moving env 0 (93.2 %).
- **The one student event:** moving env 0, steps 496 → 566, `c_hat` < 0.10 → **70 steps of PRIOR**
  (bearing to the box centre, range held). θ during it stays inside the frustum (max 49.2° over the
  whole rollout; no env ever left the 52.64° frustum in either condition, so the "frustum exit /
  mid-gap / reacquisition" columns are empty on the moving sheet — replaced by "first PRIOR" and
  "back to LIVE"). A rides through the same steps on the true bearing; B on the prior; the θ traces
  do not separate at the printed precision because the target sits near the box centre's direction.
- Inter-arm minimum in the moving condition drops to 0.18–0.28 m (the reacher slews through the
  box); the static value is the REST clearance (0.44–0.45).

## 4. WHAT THE VIDEO SHOWS (and does not)

`demo_static.mp4`, `demo_moving.mp4` (3184 × 640, 15 fps, 70 s each): row 1 = A, row 2 = B, one
column per env, shared step counter; each tile = wrist frame ×2 with GT + (white) and student +
(gold), c_hat, true θ, range_hat vs GT, state (A: PRIV; B: LIVE / PRIOR with the range source),
beside the scene camera with both arms, the target sphere and the command box.

The two rows are visually identical in every env for the whole rollout — the white and gold crosses
sit on top of each other, the range readouts agree to the millimetre, B stays LIVE except the 70-step
interval in moving env 0 where the tile turns PRIOR. What the demo therefore demonstrates: **the
student's bearing is good enough that this policy cannot tell it from the privileged one**, and the
PRIOR fallback does not visibly disturb the arm. What it does not demonstrate: any hard case — no
frustum exit occurred (the pair + the 12 m spacing + these four targets never took the target out of
view), so BRIDGE-less reacquisition was not exercised. A stress demo would need a target placed near
the box's far edge or a right-arm slew that occludes for longer.

Contact sheets `contact_static.png` (columns: step 0, first c ≥ 0.90, tightest θ, first PRIOR, back
to LIVE — the last two empty for static) and `contact_moving.png` (+ frustum exit / mid-gap /
reacquisition, all empty — no exit), rows = env × {A, B} at the SAME steps.

## 5. WALL-CLOCK and artefacts

Rollouts 156 s (4 × 1,050 steps at ~37 ms incl. two cameras, student, drawing and JPEG); video
encode + sheets ~90 s; smoke/framing iterations ~10 min; session ~25 min.

`scripts/rsl_rl/v5s_demo_student.py` (the harness: `StudentLive` term, adapter, cross-check,
sensitivity probe, per-step tiles), `scripts/rsl_rl/v5s_demo_compose.py` (videos, sheets, printout,
divergence frames), `p3_results/v5s_noise/demo_step37/{demo_static.mp4, demo_moving.mp4,
contact_static.png, contact_moving.png, demo.json, compose_report.json, frames/*/metrics.npz,
frames/*/NNNN.jpg}`. Uncommitted.

Not done: no hard-case target, no BRIDGE, no metrics claim (N = 4, one seed — video only, as asked).
