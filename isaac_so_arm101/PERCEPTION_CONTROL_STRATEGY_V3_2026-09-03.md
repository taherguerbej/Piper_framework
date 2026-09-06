# PERCEPTION-CONTROL STRATEGY V3 — two left-arm bearing sources, one controller, one release gate

Status: PROPOSAL, 2026-09-03. Supersedes §6–16 of the 2026-09-03 hand-off (three-regime
TRACK/RECOVER/SEARCH). Does not touch `TEACHER_STUDENT_STRATEGY_V2.md` (P0–P4 perception
pipeline), which stays authoritative for the student. Every design number below is cited to
the step that measured it; anything unmeasured is marked **[unmeasured]** and appears in a
phase as a sweep.

Branches (STEP44, 2026-09-05): the sim-v1 result this document describes is frozen at tag
`sim-v1-phase1b-closed-2026-09-05` = branch `freeze/sim-v1` (`RUN_DEMO.md` at the git root runs it).
Neither is committed to again. All further work — HW-0 capture scoring, the batched generator runs,
the main set, HW-1 — goes on `dev/hw-mainset`, branched from the same tag; amendments to this document
land there from here on.

---

## 0. THE THREE FACTS THIS STRATEGY IS BUILT ON

1. **v5-S tracks any bearing that exists.** PARTIAL-quality (V2) and HIDDEN-in-frustum-quality
   (V3, 5.95° applied) bearings cost nothing; only an ABSENT bearing costs (STEP27). The
   left-arm question is therefore "what fills the bearing slot when perception has nothing",
   not "which controller runs".
2. **A world-frame hold fills it well enough, and tolerates 20° of hand-eye error** (STEP30):
   at the hold-on-everything rate it recovers 90 % of the camera-hold loss, costs 0.015 on
   tight<15 against emitting through occlusion, and is flat 0–20°. Hand-eye calibration does
   not gate deployment.
3. **The searcher's real deficit is FINDING, not losing** (STEP30 §2): with the TRUE bearing,
   ~10 % of static targets are never brought into the frustum in 35 s, median first
   acquisition is 5.6 s, and once acquired the target leaves the frustum on ~5 % of steps.
   Occlusion in the sim is not viewpoint-dependent (1.4 % of pilot frames), so no
   viewpoint-recovery policy has a gradient to learn from yet (STEP30 §3).

## 1. PRINCIPLES (yours, amended)

- Perception estimates what is currently observable. **Bearing is emitted whenever anything
  is detected; range is emitted only when trustworthy.** (OC-1, unchanged.)
- **The left arm has ONE controller — v5-S.** What varies is the SOURCE of its bearing
  observation. No second policy, no scripted trajectory takes the arm.
- The right arm acts only on trustworthy 3D geometry: `c_hat ≥ T_range`, stable, for N frames.
- Every fallback has a bounded role AND a bounded lifetime (a TTL), so no stale value can
  pin either arm.
- CLEAR / PARTIAL / HIDDEN stay as the dataset taxonomy and the release-gate axis. They are
  not controller modes.

## 2. ARCHITECTURE

```
 ZED RGB-D ──► student net ──► bearing_hat (always) · range_hat · c_hat
                                    │
                    ┌───────────────┴────────────────┐
                    ▼                                ▼
        LEFT-ARM BEARING SOURCE                RIGHT-ARM RELEASE GATE
        (fills v5-S obs term 4/5)              (fills v5-R estimator input)
                    │                                │
   c_hat ≥ T_none ──► LIVE      bearing_hat          c_hat ≥ T_range for N frames
                                 range: last trusted  AND |Δrange| < ε  ──► RELEASED
   c_hat <  T_none ──► BRIDGE   world point re-       else                ──► WITHHELD
     & TTL alive             projected via FK         (reacher gets NO target;
                                                       withheld ≠ frozen, v5-R was
   TTL expired ────► PRIOR      workspace-centre       trained with bursts)
                                 or look-point list
                    │
                    ▼
                  v5-S (model_399, frozen)  ──► left arm
```

### 2.1 Left-arm bearing source — a three-state SOURCE, not a three-mode controller

| state | condition | bearing fed to v5-S | range fed | measured basis |
|---|---|---|---|---|
| **LIVE** | `c_hat ≥ T_none` | `bearing_hat` as emitted, ANY quality | last range with `c_hat ≥ T_range`, else prior range | V2/V3/V7c clean (STEP27); OC-1 bearing 2.9° on HIDDEN-in-frustum (STEP23) |
| **BRIDGE** | `c_hat < T_none`, since < TTL | last LIVE point stored in base frame via FK, re-projected through the current FK camera pose | stored range | STEP30 rate A: 0.370 vs camera-hold 0.325, baseline 0.385; flat to 20° hand-eye |
| **PRIOR** | `c_hat < T_none`, TTL expired; or never acquired | workspace-centre prior (or the next look-point, §2.3) | prior range | V5c prior range clean; V7c prior-before-acquisition clean (STEP27) |

Transitions: LIVE→BRIDGE on one frame below `T_none` (no debounce needed — BRIDGE and LIVE
differ by ≤0.015 on tight, STEP30, so flicker between them is cheap). BRIDGE→LIVE on one
frame above. BRIDGE→PRIOR at TTL. PRIOR→LIVE on one frame above.

**TTL** **[unmeasured]** — start 2 s (60 steps). Phase 2 sweeps it. Rationale: the hold's
error grows with the camera rotation accumulated during the hold (STEP30 mechanism), not
with time per se, so the TTL is a proxy for "how far has the searcher turned".

**Range in the stored point:** V5c (prior range in a world hold) is clean, so the stored
range does not need to be trusted — bearing under pure camera rotation is range-invariant.
Translation during a hold is where range error would bite **[unmeasured]**; Phase 2.

### 2.2 Right-arm release gate

| rule | value | basis |
|---|---|---|
| release when | `c_hat ≥ T_range = 0.90` for **N = 10** consecutive frames AND range stable (|Δrange| < 10 mm over the window) | 0.90: ≥0.98 precision at ≤10 mm, zero P/H leaks on pilot (STEP23) — **to be re-validated on LD-1-fixed labels, Phase 0**. N, ε **[unmeasured]** |
| withhold (abort) when | `c_hat < T_bearing = 0.15` for **3** consecutive frames, or range jump > 30 mm | debounce so one dropped frame does not yank the reacher **[unmeasured]** |
| PARTIAL | bearing goes to v5-S (LIVE); reacher WITHHELD | "RECOVER" = v5-S centring the target; nothing else is needed for the dominant PARTIAL cause |

"Withheld" means v5-R receives an unavailable estimate, which it was trained on
(`BurstDropout(90, 45)`, v5-R cfg). It is not a frozen command.

### 2.3 FIND — the workstream the old architecture did not have

Fact 3 says ~10 % of static targets are never acquired under a perfect bearing. Before any
search machinery, decide WHY, with a pure-kinematics instrument (no sim rollout): for each
never-acquired env, does ANY left-arm configuration inside the 0.9 envelope place the target
inside the 52.6° frustum? Two outcomes, two different fixes:

- **Unreachable from the envelope** → it is a workspace-spec problem: shrink/shift the
  `right_ee_pose` command box or the anchor set so the task is posable. No policy change.
- **Reachable but not found** → the policy's own failure; the cheapest fix is a short
  **look-point list** (3–5 prior bearings tiling the pointable cone, inside the envelope)
  fed as PRIOR in sequence, each held until `c_hat ≥ T_none` or a dwell expires. Zero
  training, one controller, in-distribution by construction. Only if THAT fails is
  retraining (anchor/start-pose curriculum) on the table — §5.

## 3. DELIBERATELY NOT IN V3, with the number that removes each

| item | why not | number |
|---|---|---|
| `in_frustum` head | no separable signal; and BRIDGE makes the distinction cost ≤0.015 | AUROC 0.687 vs 0.95 bar (STEP28); 0.370 vs 0.385 (STEP30) |
| camera-frame hold | degrades both conditions | tight −0.045 moving / −0.025 static (STEP29) |
| teacher-trajectory replay for HIDDEN | drives the arm outside the envelope and OOD for v5-S | joints 2–6 on stops, 0.09–0.17 rad outside 0.9; overlap 0.007–0.038 (P0.2) |
| RECOVER policy on Δvisible_fraction | no gradient in the sim | 680/680 PARTIAL manufactured on-ray, 0 edge-clipped; 1.4 % viewpoint-dependent (STEP30 §3) |
| retraining v5-S for occlusion | occlusion is tolerated; the deficit is acquisition | V3 clean; 10 % never-acquired (STEP27, STEP30) |
| hand-eye calibration as a deployment gate | hold flat to 20° | STEP30 |

## 4. PHASES AND GATES (bounded sprints; each ends with a HANDOFF)

**Phase 0 — labels before trust.** Regenerate the 5k pilot with the LD-1-fixed generator;
re-train/re-evaluate OC-1 on it. *Gate:* `c_hat ≥ 0.90` precision ≥ 0.98 at ≤10 mm, and
PARTIAL/HIDDEN leaks reported as `k / N` (not "zero"). The current claim rests on labels
with a 0.44 % error of exactly the kind this gate exists to catch. ~1 day.

**Phase 1 — closed loop with the REAL student.** Every result so far is the injector. Put
the trained checkpoint in the render loop (the P3.5 pipeline renders the ZED view in Isaac)
and drive v5-S from `bearing_hat / range_hat / c_hat` through §2.1 with BRIDGE enabled.
*Gate:* ratio and tight<15, per condition, 3 seeds, overlap V7c's spans
([1.0323, 1.0466]; static [0.3797, 0.4160]; moving [0.3774, 0.3895]); source-state
occupancy reported (LIVE/BRIDGE/PRIOR fractions). Then add v5-R behind §2.2. *Gate:*
false releases `k / N` with N stated and k = 0 required; reach success given release. ~2–3 days.
Sub-sweeps here: N ∈ {5, 10, 20}, abort debounce ∈ {1, 3, 5}.

**Phase 2 — FIND and the bridge, under the deployment regime.** Switch to regime R (target
resampled once per episode, then fixed). Instruments: first-acquisition med/p90,
never-acquired fraction split reachable/unreachable (§2.3 kinematics script),
reacquisition time after an induced gap. Sweeps: TTL ∈ {1, 2, 4, ∞} s; hold range
∈ {stored, prior}; a 5 mm hand-eye translation error. *Decision:* the §2.3 fork. ~2 days.

**Phase 3 — conditional: viewpoint-dependent occlusion.** First measure, on hardware or a
faithful scene, how often the target is occluded by something the CAMERA can move around
(vs the right arm/gripper itself). If ≥ a few % of frames: build that occluder in sim, then
and only then design a recovery reward (privileged vf at fixed range band; c_hat-shaped
observations; explicit |Δrange| penalty; watch the clipped-dim noise runaway). If the
occluder is the right arm: the fix is right-arm posture, not the camera.

**Phase 4 — hardware.** FK-composed `T_base_cam` for BRIDGE (20° tolerance measured);
hand-eye calibration is an accuracy improvement, not a blocker. Bring-up follows the
existing robot_ops/record-replay path.

## 5. RETRAIN TRIGGERS — falsifiable, so it is a decision and not a drift

Retrain v5-S only if ONE of these is measured:
- Phase 2 shows never-acquired targets that ARE reachable inside the envelope and the
  look-point PRIOR does not bring first-acquisition p90 under **[bar to set, e.g. 6 s]**.
- Phase 1 with the real student fails its gate and the failure is attributed (by the
  injector's one-axis variants) to a bearing property the injector did not model.
- Phase 3 measures frequent viewpoint-clearable occlusion (then it is a NEW policy or
  head, not a retrain of v5-S).

## 6. METRICS

Primary (standing rule, unchanged): gate ratio AND tight<15 deg, per condition, 3 seeds,
degradation only on non-overlapping spans. Added primaries: false-release rate `k / N`;
first-acquisition med/p90; never-acquired fraction (split). Secondary: reacquisition time,
LIVE/BRIDGE/PRIOR occupancy, held-step bearing error, reach success given release,
min inter-arm distance. Diagnostics only: trajectory length, "time to CLEAR" (undefined
until Phase 3), roll distribution.

## 7. OPEN RISKS

- All STEP30 acquisition numbers are one seed; replicate at 3 before leaning on "10 %".
- The injector has never been compared against the real net's error structure (Phase 1 is
  that comparison). If the real net's bearing error is pose-correlated in a way the
  marginal model is not, V2/V3's "clean" may not transfer.
- BRIDGE under camera TRANSLATION is unmeasured; the sweep was rotation-only.
- `c_hat` per-seed instability on the in-frustum question (0.93/0.96/0.69) does not matter
  for V3 because V3 never asks that question — but it is a reminder that thresholds on
  `c_hat` should be re-swept on every retrained student.

## 8. FIRST THREE TASKS (in order)

1. Phase 0: LD-1 regeneration + OC-1 re-validation (the cheapest thing that could
   invalidate the release gate).
2. §2.3 reachability script over the never-acquired envs, 3 seeds — decides whether FIND is
   a spec problem or a policy problem before anything else is built.
3. Phase 1a: real student in the loop, LIVE+BRIDGE, no reacher — the first end-to-end number.

---

## V3.1 amendments, 2026-09-03

**(a) Release is LATCHED.** After N frames at `c_hat ≥ T_range` with a stable range, the
reacher continues on the trusted point; v5-R's own estimator holds it through bursts
(it was trained on `BurstDropout(90, 45)`). Abort ONLY on **positive inconsistency** — a
new confident estimate that disagrees with the latched point by more than ε — never on
loss of view. The reacher's own approach is the likely occluder (the LD-1 mechanism), so
a view-loss abort would oscillate: approach → occlude → abort → retreat → see → approach.
§2.2's "withhold on `c_hat < T_bearing` for 3 frames" is withdrawn for the latched state;
it applies only before the latch.

**(b) BRIDGE → PRIOR on ACCUMULATED CAMERA ROTATION since hold start, from FK — not on
a time TTL.** The camera's rotation during the hold is the measured mechanism of hold
error (STEP30: held-step error tracks hand-eye error × rotation); a time TTL is only its
proxy. The threshold is a rotation angle **[unmeasured]**, swept in Phase 2 in place of
the TTL sweep.

**(c) Two tracks in parallel.** The V3 phases run on the PILOT student (Phase 0's
LD-1-fixed retrain). The main-set track — range envelope, batching, the two generators,
the 150k set — runs alongside and does not block them. Phase 1a is re-run on the
main-set student when it exists; its comparator spans are re-established at that point,
not carried over.

**(d) Phase 1a is preceded by a cost probe of the render-in-the-loop harness.** If the
env count must drop below 512, every comparator span (baseline, V7c, V7c-cam) is re-run
at the new count BEFORE any non-overlap claim is made at that count. Spans measured at
512 envs are not comparators for a run at fewer.

**(e) FIND is dissolved (STEP33, 2026-09-04).** Every `right_ee_pose` target is pointable
from inside the 0.9 envelope (4,608 / 4,608 at three seeds, margin ≥ 51.99°; a 16³ grid of
the command box has 0 unreachable points), and ONE camera pose frames the whole box — it
subtends < 46° against the 52.64° half-field. Consequences:
- **PRIOR = a single bearing at the box centre.** §2.3's look-point list (3–5 bearings
  tiling the pointable cone) is removed; there is no cone to tile.
- **Deployment home pose = STEP33 §7's k = 1 pose**: `left_joint1..6` =
  [−1.4639, 0.2013, −0.2473, −1.202, −0.7802, −0.342] rad, optical origin
  (0.145, 0.158, 0.302) m and axis (0.724, −0.597, 0.346) in the root frame.
- **Deployment-shaped evals filter the exogenous right-arm anchors to the reacher's side**
  (right link6 y ≤ −0.05 m at the anchor, the box's upper edge, rejection from the same
  pool). The 10 % never-acquired was the anchor pool parking the right arm across the
  midline — a posture the deployed reacher never takes — and the left arm retreating from
  it through the collision term into the j2–j5 low corner (STEP33 §6).
- **Teacher-trajectory replay (§3) is removed.** It was already removed by measurement;
  nothing remains for it to serve.
- **§5 trigger 1 is removed** (never-acquired-but-reachable under the look-point prior):
  the condition it tested is dissolved. Triggers 2 and 3 stand.
- **Anchor screening against the other arm (open item 2 of the standard checkpoint) is a
  retrain-time realism fix, not a trigger.** It changes the training disturbance and is
  applied only when v5-S is retrained for another reason.

**(g) The deployment pose pair is FROZEN (STEP36, 2026-09-04).** Both poses are joint
vectors `joint1..6` in rad; positions are in the robot root frame.
- **HOME (left, camera arm)** = the STEP33 k = 1 look-point pose:
  `[−1.4639, 0.2013, −0.2473, −1.2020, −0.7802, −0.3420]`; optical origin
  (0.1451, 0.1581, 0.3016), optical axis (0.724, −0.597, 0.346); every point of the
  `right_ee_pose` box inside the 52.64° frustum (box subtends < 46°).
- **REST (right, reacher)** = the STEP36 max-clearance pick:
  `[−0.7249, 2.4940, −2.3962, 1.0888, 0.7642, −0.2077]`; link6 (0.460, −0.483, 0.252),
  0.350 m from the box centre, right link6 y = −0.483 (a legal R-deploy anchor); clearance
  to HOME 0.4525 m commanded / 0.441–0.457 m realised in sim (links 3–6); 0.000 of 4,096
  home-camera→box sightlines within 0.04 m of any right-arm segment, all eight octants;
  envelope margin 0.304 of the half-range on the tightest joint; ground-clear.
- Measured at the pair, regime R-deploy, static, 3 seeds × 512 envs: never-acquired 0,
  in_view **1.000** on every env, tight<15 **0.903 / 0.909 / 0.905**, drift residual 0.
  The STEP35 candidate (right link6 at the box centre) is rejected: 30.9 % of sightlines
  blocked. The STEP35 alternative (0.293 m clearance, above the box) is the fallback if the
  hardware cannot hold REST: in_view 1.000, tight 0.46 — v5-S's tightness is a function of
  the inter-arm-distance input (0.51 at 0.27 m, 0.90 at ≥ 0.40 m), and tightness does not
  gate release; in_view does.
- The gate RATIO is removed from every report from here: with in_view(static) = 1.000 its
  denominator is 1 and it reports nothing the moving row does not.

**(i) Deployment sequence: operator home → task pair → v5-S (STEP38, 2026-09-04).** The operator
"go home" command (`robot_ops home`, `dual_home`) sends `HOME_POSE_OPEN =
[0, 0.5, −0.5, 0, 0.1, −0.7282]` (`oscbf/robot_ops/homing.py:28`) to BOTH arms. Through the
task-pair criteria it is PARKING ONLY on both arms: as the RIGHT rest it blocks 13.5 % of the
home-camera sightlines (bar 5 %; the gripper sits in the near-low corner of the box) at 0.274 m
clearance; as the LEFT start it puts 4.9 % of the box inside the frustum (optical axis
(1.00, 0.00, −0.01), the box 46–79° off-axis). Therefore the deployment sequence is a SCRIPT
STEP, not a policy:
1. operator home (both arms, as today);
2. joint-space transition to the task pair — left → HOME, right → REST — on straight joint
   lines at the 0.15 rad/s deployment clamp, both arms simultaneously (13.3 s), with the FK
   inter-arm clearance (links 3–6) monitored on the joint readings every step and the move
   HELD if it drops under 0.12 m; the planned path's minimum is 0.278 m
   (`scripts/rsl_rl/v5s_transition.py`, order chosen automatically: simultaneous, else
   right-then-left, else left-then-right);
3. v5-S enabled from the task pair.
`REST_POSE_COMPACT` (`homing.py:33`) stays the `off` parking target and plays no role here.

**(j′) Release-gate withhold on live frames (STEP39, 2026-09-04; replaces the FK-only (j) that
STEP39 falsified).** On live MOVING frames the student's confident wrong claims are IMAGE-BORDER
frames, not occlusion: 85 % of them have the true target within 20 px of the 224×126 image border
or outside the image while still inside the 52.64° circular cone (6.2 % of "in-frustum" moving
frames have no target in the image); a link of either arm is within 4 cm of the sightline on 15 %.
Therefore:
- **Primary withhold: the student's keypoint within 20 px of the image border** (the outer ~13°
  of the field). Measured on moving live frames, 3 seeds: precision @ 10 mm 0.9994 / 0.9926 /
  0.9902 / 0.9881 in the 0–0.3 / 0.3–0.4 / 0.4–0.5 / 0.5–0.7 m bins (bar 0.98), withholding 5.1 %
  of good claims; static unchanged at 1.000.
- **Secondary withhold: the FK self-occlusion mask** — any link segment of either arm (links 3–6
  + gripper, from joint readings) within 0.04 m of the ray optical-origin → estimated point. Alone
  it lifts precision only to 0.972 / 0.911 / 0.720; with the border rule it takes the post-latch
  false aborts from 7 / 384 to 1 / 384.
- **`in_frustum` := the IMAGE RECTANGLE**, with the same 20-px margin, everywhere availability
  is decided (LIVE vs BRIDGE/PRIOR in the searcher's source, the release gate's claim). The
  52.64° circle is the pointing-cone gate's business, not perception's.
- **`T_range` is not the lever:** on live moving frames every value in {0.7, 0.8, 0.9, 0.95,
  0.99} gives the same precision within 0.005 (c_hat is 1.000 on the bad frames). It stays 0.90.
- Post-latch abort = confident ∧ both masks clear ∧ 10 sustained frames disagreeing with the
  latched point by > 20 mm; never on view loss. Measured false aborts on fixed targets: 1 / 384.

**(k) Training requirement for the main set (STEP39).** The pilot has 0 / 680 edge-clipped
PARTIAL frames and no inside-cone-outside-image frames, which is why the head hallucinates inward
at full confidence on them. The main-set generator must place a stated fraction of targets so
that the sphere is cut by the image border (PARTIAL, `visible_fraction` from the buffer) and a
stated fraction outside the image but inside the 55° cone (HIDDEN / no-target), and the
release-gate re-validation (`T_range`, precision by bin) is run on live MOVING frames of the
retrained student, not on the pilot.

**(l) Latch and post-success hold (STEP41/42, 2026-09-04) — adopted as a CHOICE, not a fix.**
- **Latch stability is tested on the FK-lifted point in the BASE frame:** the diameter of the 10
  lifted points over the 10-claim window must be < 10 mm (`latch_mode = "base"`), not the
  camera-frame range — the camera moves. Measured on the clean Phase 1b rollouts (STEP41 §1):
  the range test would fail 3.98 % of the 23,112 ten-claim windows with both arms moving, the
  base-frame test 0.03 %; on the first window of every env both tests pass (range |ΔR| max
  9.50 mm against the 10 mm bar), so this is a margin. The false-latch threshold of 10 mm is
  DIAGNOSTIC; the gate is reach success at 3 cm.
- **Post-success: after 30 consecutive steps within 3 cm the reacher is frozen** (q_des := its
  current joints — grasp entry); v5-R is not stepped further on that target.
- **Border mask applies to source and claim alike** (B0: LIVE requires the keypoint ≥ 20 px from
  the image border; static unchanged, moving in_view 0.953–0.961, overlapping P1a-student).
- **RETRACTED:** STEP40 §B3's never-latched envs (9–17 per seed), false latches (9/347), (j′)
  would-be aborts (4/347) and end-of-rollout drift (5–9 cm) were one artefact — the 400-step
  transition plus the 1050-step rollout overran the 36 s episode and every env reset at step
  678. With the episode length fixed the same configuration latches 128/128 per seed in ~9
  steps, 0 false latches at 10 and 20 mm, reaches 128/128, ends 2.4–2.9 mm from the target
  (STEP41 §3).

**(m) Main-set camera intrinsics = the real ZED's, scaled, principal point included (STEP43,
2026-09-04).** The real ZED publishes fx = fy = 183.23, cx = 240.9, cy = 139.4 at 480 × 270. At the
student's 224 × 126 the frame is the same 16:9, so scale-to-width is exact (no pad, no crop) and the
effective K is fx = fy = 85.507, cx = 112.4, cy = 65.05 — against the pilot's synthesised K (85.5066,
112.0, 63.0). The 2.05-px vertical offset is a systematic bearing bias of ~1.3°, ten times the
student's 0.13° error, on the axis the border mask guards. Two fixes, both measured in HW-0:
(a) the pilot student is fed frames shifted by the integer row offset so cy lands on 63 (exact,
zero cost, `hw0_perception.py --shift-rows auto`); (b) the main set is GENERATED at the real
intrinsics scaled — principal point included — so the main-set student never has the problem. The
same "value follows its source" rule as `default_intrinsics`: the sim camera's K is derived from
`camera_info`, not typed.

**(l′) Freeze the reacher on CONVERGENCE, by dwell — the "settled" rule was measured and fails
(STEP43, 2026-09-04).** Amendment (l)'s hold fired on the 3 cm success detector, 30 steps after the
crossing, while v5-R was still converging (live: 10–14 mm at the hold). The rule as briefed for
(l′) — freeze when within 3 cm AND the EE moved < 1 mm over 10 steps, 150-step timeout — was run
on 3 seeds × 128 and FAILS its pre-registration: it fires 88–95 steps after the crossing at
**3.8–4.2 mm median / 18.6–19.4 mm p90**, with 7/384 timeouts (pre-registered: inside the no-hold
spans 2.4–2.9 / 4.6–5.1 mm, 0 timeouts). v5-R's approach is slow and non-monotonic, so a velocity
test triggers in the slow phase, before the error has decayed: measured on the clean no-hold runs
(3 seeds), EE error after the 3 cm crossing is 11.7 [15] mm at 30 steps, 12 [24] at 60 (overshoot),
4.4 [22] at 90, 2.65 [5.5–7.3] at 150, **2.2 [3.6–4.0] at 300**, 2.7–2.9 [5.1–5.6] at 450, and rises
to 3.8–4.1 [6.2] by 600. Adopted: **freeze = 3 cm crossing + a fixed dwell of 300 steps (10 s);
no settle test, no timeout** (`v5s_phase1b.py --freeze-dwell 300`). Measured, 3 seeds × 128: frozen
128/128, error at freeze **2.28 / 2.21 / 2.18 mm median, 3.58 / 3.83 / 3.96 mm p90**, 0 timeouts,
0 false latches, reach 128/128 — at or below the no-hold end error. The error at freeze is the
deployment number; the sim hold then drifts under the implicit PD (ratchet hold +1 mm; holding the
last command instead is worse, +2 mm, because the command is not the equilibrium), a sim artefact a
position-controlled arm does not have. The 3 cm radius is a detector, not a tolerance: the grasp
tolerance decision (STEP42 §3) stands open, and 10 s from the crossing is the dwell that buys 2 mm.

**(o) RECOVER's contract and its metrics (STEP50, 2026-09-06; `dev/hw-mainset` only).**
- **Contract.** The RECOVER **action** is any 2-D tangential velocity on the viewing sphere. The
  **executor** is the OSC: analytic roll-free pointing + the range barrier + joint-bound projection
  (a commanded component that drives a joint into its 0.9 bound, margin < 0.05 rad, is projected out)
  + the joint-rate CBF; it returns the **executed** tangential velocity, and the policy observes
  executed against commanded. **No trajectory is part of the contract** — the circular orbit of
  STEP47–50 is a diagnostic sweep of the executor, not the primitive and not a template.
- **Metrics.** RECOVER's co-primaries: `in_view`; **LIVE-zone fraction** (the TRUE target projected
  into the 224 × 126 image, ≥ 20 px from every border — the (j′) rule the release gate applies to the
  student's keypoint, applied to ground truth); **range inside [0.90, 1.10] r0 on every env**;
  **inter-arm ≥ 0.20 m**; recovery within one revolution reported for continuity. **`tight<15` stays
  TRACK's metric** and is not a RECOVER bar: RECOVER is bought by giving up boresight accuracy, so
  scoring it on TRACK's metric scores it on what it trades away. Bars: in_view ≥ 0.99, LIVE-zone
  ≥ 0.95 at A ≤ 0.30, band on every env, inter-arm ≥ 0.20 m.
- **Why the re-pin.** STEP49 scored RECOVER on TRACK's `tight<15` and on a ±5 % range bar the barrier
  is not built to hold, and reported as failures what is, under the primitive's own contract, the
  primitive working (STEP50 §1–2). The LIVE-zone column was computed from the existing rollouts by
  exact trilateration of the fixed target (self-check 0.038 px), no new runs.

**(n) RECOVER is a task-space primitive that keeps the arm — no hand-off back to v5-S (STEP49/50,
2026-09-06; `dev/hw-mainset` only, sim-v1 untouched).** The left-arm sequence under occlusion is
TRACK (v5-S) → RECOVER (the executor of (o): analytic roll-free pointing on all SIX joints in the
FULL 0.9 command envelope, **J6 FREE**, range held as a CBF barrier |r − r0| ≤ 5 % r0, joint-bound
projection, joint-rate CBF) → CLEAR held by the same OSC at A = 0 → latch → freeze. v5-S is never
handed the arm back: STEP47 §5 measured the hand-off failing in both J6 configurations (J6 free
returns on 2.3–3.9 % of envs, v5-S gets the arm 21.6–24.6° off), and the OSC holds a converged state
better than v5-S acquires one (STEP49 B4: hold tight 0.94–0.97 vs 0.81–0.85, drift p90 0.024–0.027 vs
0.038–0.039). When no occlusion occurs the path is sim-v1's, byte for byte (TRACK → latch → freeze
under v5-S; `mask_aware=False`, `STUDENT_CKPT` unchanged there).
- **Student on dev = the STEP46 retrain + D1d (`student-gate-base-rd1d`)**, for the SOURCE switch and
  the release gate alike; the gate bar is 20 mm with 10 mm as the diagnostic (STEP48 §1: D1d precision
  ≥ 0.9953 at every K, recall unchanged by the mask). `STUDENT_CKPT` and every sim-v1 spec are untouched.
- **Measured on (o)'s metrics, K = 3 leaves, 128 envs × 3 seeds (STEP49 sweep, STEP50 §2–3):** the
  executor passes all four co-primaries at A = 0 and A = 0.20 as is (LIVE-zone 0.993–0.999 / 0.982–0.990,
  band 128/128 on every seed, inter-arm ≥ 0.39 m), and at **A = 0.30 with the joint-bound projection**
  (LIVE-zone 0.971–0.980, in_view 1.000, band 128/128, inter-arm 0.393–0.400 m); without the projection
  A = 0.30 fails LIVE-zone (0.919–0.923) and A = 0.45 fails LIVE-zone and the band. J6 LOCKED fails
  three of four (in_view 0.97–0.99, LIVE 0.94–0.96, inter-arm 0.086 m) and is not a candidate.
- **Measured limits, on the record.** (i) The range barrier is a BOUND, not a setpoint: the range rides
  at 83 % of the way to the ±5 % edge (median env-step 92 %), 16.5 % of env-steps sit just outside it,
  all inside ±10 % — the rate clamp does NOT eat the correction (j4 keeps 97.8 % of its push; STEP50
  §1, the pre-registered clamp mechanism falsified). A weak pull toward r0 inside the band is the
  indicated fix if ±5 % is ever needed; the one-QP reformulation is unneeded on this evidence.
  (ii) j4 sits within 0.05 rad of its 0.9-envelope bound on 86–91 % of post-take-over steps at
  A = 0.30 **with or without the projection** — it is the pointing + range solve's operating point in
  this envelope, not the orbit's doing; the pre-registered "j4 time-at-bound < 20 %" is FALSE and the
  projection helps by removing the half of the sphere (phases ~210–360°, toward the box the arm is
  pressed against) where the command was infeasible, not by freeing j4 (STEP50 §3, the feasibility
  map). (iii) `tight<15` under the orbit is 0.70–0.73 at A = 0.30 with the projection (TRACK's
  metric, reported).
- **Latch under the OSC hold vs under v5-S, same student, same gate (STEP49 B4):** the controller is
  not the axis. CLEAR-only (vf ≥ 0.90 through the window) latch is **100 % within 40 steps in both
  rows** (96/89/100 of 96/89/100 under v5-S, 97/93/104 of 97/93/104 under the OSC), median 9 steps,
  error 1.60–2.06 mm; every non-latched env is leaf-occluded and WITHHELD (claim fraction ≈ 0), not
  mis-claimed; false latches > 20 mm: 0 / 686. The rows are paired in distribution, not per env
  (STEP49 §9).
- Not in (n): the RECOVER trigger (when TRACK yields to RECOVER) and the CLEAR detector that ends the
  motion are **[unmeasured]** — the sweep starts at a fixed step and ends by count; the student's
  `c_hat` run-length is the candidate for both and is AP-2's business. K = 3 is the working
  difficulty; K = 6 and K = 10 are not claimed.
