# STEP 35 — A, the right arm's REST pose. **The operator's candidate is exactly what the proposal said (0.4 mm) and it FAILS the occlusion bar six-fold (30.9 % of sightlines blocked): a rest pose at the box centre sits in the camera's view.** D1r ran on the zero-occlusion alternative: drift residual 18 → 0, static in-view 1.000 on every env — and tight<15 drops to 0.46, for a reason the D1 data already contained.

Read-only on the policy. Pure kinematics for steps 1–3 (20 s), three D1r evals + one bit-identity
verify (3.5 min of sim). Left HOME frozen at the STEP33 k = 1 pose.

---

## 1. RIGHT-ARM FK through the repo chain, and the candidate's numbers

`find_reachability.py` gained `base_placement(arm)` — the `<arm>_base_joint` origin parsed
from the URDF the articulation cfg spawns (the `asset_path` f-string read by AST, then the
XML), asserted to be the mirror (0, ±0.15, 0) — and `fk_arm(q, arm)`. The chain itself is
the one `perception.fk` parses; the two arms are byte-identical in the URDF.

**Cross-check against the sim's realised right link6 pose, 50 states drawn from the D1r
rollouts (27 of them from the moving condition, so the arm is not at one posture):**

| states | position residual | rotation residual |
|---|---|---|
| **50 drawn** | **3.07e-6 m = 3.0 float32 ulps of the world coordinate** | **1.86e-6 rad** |
| all 322,560 sub-sampled states | 6.05e-6 m | 2.70e-6 rad |
| envs with \|origin\| < 3 m (n = 2,520) | 1.04e-6 m | 2.33e-6 rad |

Same floor as STEP33 §3 for the left arm (5.2e-6 m / 2.9e-6 rad; near-origin 7.1e-7 m): the
sim reports float32 world coordinates (ulp up to 3.8e-6 m) and float32 joint angles (2.4e-7
rad × six joints), and the residuals sit on that floor. The FK is not divergent.

**Candidate q_right_rest = [0, 1.3630, −1.0151, 1.1162, −0.2749, 0]:**

| quantity | measured | proposal | diff |
|---|---|---|---|
| EE = right link6 origin (root frame) | **(0.3149, −0.1721, 0.3518)** | (0.315, −0.172, 0.352) | **0.3 mm** |
| distance to box centre (0.325, −0.175, 0.35) | **0.0106 m** | 0.011 | 0.4 mm |
| min link-origin clearance from left HOME, links 3–6 (the penalty's links) | **0.3000 m** | 0.300 | 0.0 mm |
| same, all links 1–6 | 0.3000 m | — | — |
| finger-tip point (link6 + 0.1358 m along link6 z) | (0.4454, −0.2052, 0.3337); 0.125 m from the centre | — | — |
| min link-origin z / tip z / link6 y / inside envelope | 0.123 / 0.334 / −0.172 / yes | — | — |

Nothing disagrees by more than 1 cm; the proposal's derivation was right to the millimetre.

## 2. OCCLUSION METRIC (new) — 4,096 uniform box targets, ray from the HOME optical origin (0.1451, 0.1581, 0.3016) to each, blocked if it passes within 0.04 m of a right-arm link segment

Segments = consecutive link origins that are not coincident (base–l1, l2–l3, l3–l4, l5–l6;
link1/link2 and link4/link5 share an origin in this URDF), plus l6–fingertip, reported both
ways. Segment–segment distance (Ericson 5.1.9), ray = the segment origin→target, so an arm
behind the target does not count.

| candidate at REST | blocked, with gripper | links only |
|---|---|---|
| **all targets** | **0.3088** | 0.2744 |
| x− y− z− | 0.288 | 0.288 |
| **x− y− z+** | **0.790** | 0.790 |
| x− y+ z− | 0.092 | 0.092 |
| x− y+ z+ | 0.168 | 0.168 |
| x+ y− z− | 0.382 | 0.271 |
| **x+ y− z+** | **0.587** | 0.523 |
| x+ y+ z− | 0.072 | 0.017 |
| x+ y+ z+ | 0.080 | 0.040 |

(octants about the box centre; y+ = toward the left arm, the camera is at y = +0.158.)
**Bar < 5 %: FAILS, by 6×.** The blocked region is the far half of the box (y−, away from
the camera) and its upper half: an arm parked AT the centre shadows everything behind it
from a camera looking across the box. "EE near the box centre" and "out of the camera's
sightlines" are opposite requirements for this camera placement.

## 3. ALTERNATIVE — same script, coverage only

200,000 uniform right-arm draws in the 0.9 envelope (seed 0); constraints: clearance
(links 3–6 vs left HOME links 3–6) ≥ 0.20 m, link6 within 0.25 m of the box centre,
ground-clear (origins 1–6 ≥ 0.08 m = `ANCHOR_MIN_LINK_Z`, tip ≥ 0.02 m), and right link6
y ≤ −0.05 (the R-deploy filter, so the rest pose is itself a legal anchor). **13,548 feasible;
of the 4,165 scored on all 4,096 targets, 3,855 are blocked-0.0000** — the constraint set
admits a whole zero-occlusion family (below the box, above it, beside it), so "minimising
the occlusion fraction" is a tie. **Tie-break, stated:** among zero-blocked poses, maximise
the minimum normalised margin to the envelope walls (a rest pose on a joint wall is a bad
hardware rest and a bad start for the reacher), then clearance. The raw argmin without it
sat on the j6 wall (margin 0.05).

| | candidate | **alternative (tie-broken)** |
|---|---|---|
| q (rad) | [0, 1.3630, −1.0151, 1.1162, −0.2749, 0] | **[0.1534, 1.4531, −1.5924, −0.0974, −0.0904, 0.1442]** |
| EE = link6 (root) | (0.315, −0.172, 0.352) — at the centre | **(0.327, −0.099, 0.514) — 6 cm ABOVE the box top** |
| distance to box centre | 0.011 m | 0.181 m |
| clearance links 3–6 / all | 0.300 / 0.300 m | 0.293 / 0.293 m |
| blocked, with gripper (links only) | **0.309 (0.274)** | **0.000 (0.000), every octant 0.000** |
| min link z / tip z / link6 y | 0.123 / 0.334 / −0.172 | 0.123 / 0.60 / −0.099 |
| min envelope margin (normalised) | — | 0.796 |

Decision rule from the brief: candidate fails the bar → **D1r was run on the alternative.**

## 4. D1r — D1 with the STATIC anchor = the alternative rest pose, 3 seeds (both conditions ran; static is the reading)

Bit-identity first: the dump gained the right link6 quaternion; the old regime at seed 12345
reproduces `find_none_seed12345` on 137/137 fields and all 25 arrays (`_verify_none_rest_edit`).
D1r's targets are D1's targets (the fixed anchor consumes no generator draw; asserted equal).

| | never-acquired | in_view (static) | tight<15 (static) | envs in_view < 0.1 | envs in_view < 0.5 | realised inter-arm min per env q10 / q50 / q90 | global |
|---|---|---|---|---|---|---|---|
| **D1r** | 0 / 0 / 0 | **1.0000 / 1.0000 / 1.0000** (q05 over envs = 1.000) | **0.4599 / 0.4651 / 0.4648** | **0 / 0 / 0** | 0 | 0.273 / 0.275 / 0.280 | 0.270 |
| D1 (STEP34) | 0 / 0 / 0 | 0.9481 / 0.9501 / 0.9560 | 0.5451 / 0.5493 / 0.5682 | 4 / 9 / 5 | 59 | 0.183 / 0.298 / 0.473 | 0.105 |

Moving, for the record: D1r in_view 0.946 / 0.943 / 0.951 and tight 0.542 / 0.547 / 0.567
(D1: 0.949 / 0.943 / 0.957 and 0.530 / 0.532 / 0.547 — overlapping / slightly above); gate
ratio 0.9456 / 0.9431 / 0.9509 — two seeds under 0.95 only because the denominator is now
exactly 1.0; not comparable to anything earlier, as STEP34 already said of the regime.

**Pre-registered readings:**
1. **18-env drift residual → 0: confirmed.** Not one env below 0.5 in-view, let alone 0.1.
2. **in_view at or above D1's static span: confirmed**, and saturated — 512/512 envs at 1.000 on all three seeds. With the right arm out of the sightlines and 0.27 m away, the searcher never leaves the 55° cone.
3. **tight<15 at or above D1's span: NOT met** — 0.460–0.465 vs [0.545, 0.568], non-overlapping, 0.09 lower. Mechanism, from D1's own per-env data (seed 12345, static): tight<15 is a steep function of the episode's inter-arm minimum —

   | D1 per-env inter-arm min | < 0.15 | 0.15–0.22 | 0.22–0.26 | **0.26–0.30** | 0.30–0.40 | ≥ 0.40 |
   |---|---|---|---|---|---|---|
   | n envs | 25 | 66 | 67 | **101** | 132 | 121 |
   | tight<15 | 0.000 | 0.028 | 0.305 | **0.510** | 0.730 | 0.901 |
   | in_view | 0.447 | 0.809 | 0.998 | 1.000 | 1.000 | 1.000 |

   D1r pins every env at 0.270–0.292 m, where D1 itself tracks at 0.51; D1r measures 0.46.
   D1's 0.55 is the average of 0.90 on the far-apart anchors and 0 on the near ones. The
   actor sees only the distance scalar, and at 0.27 m the collision penalty is 5e-4 of its
   weight, so this is the INPUT: **the policy hovers wider (θ median 15.9° vs 13.8°, but q90
   28.8° vs 46.3°) at moderate clearance and points within 4° only when the arms are far
   apart.** The pre-registration compared a fixed-distance regime against a mixed-distance
   one; the matched-distance comparator is 0.51, not 0.55. A rest pose with ≥ 0.40 m clearance
   would be expected to recover ~0.9 — a re-pick with a max-clearance tie-break is the obvious
   next step and was not run (coverage only was in scope).

**Realised rest, static (sag / contact, STEP34 §1):** the arm holds 0.045 rad (j2), 0.083 rad
(j3) and 0.017 rad (j5) below the commanded pose under the implicit PD (stiffness 170 / 120),
so realised link6 sits **50.4 mm** (max 50.7) from the commanded FK point; the realised
clearance to the LEFT arm is 0.270–0.292 m (commanded 0.293 to HOME; the left arm moves). No
contact: global minimum 0.270 m on every seed. The hardware's holding behaviour is not the
sim's PD; the 5 cm is a sim number.

## 5. WALL-CLOCK

| step | time |
|---|---|
| FK extension + candidate + occlusion + alternative (`rest_pose_a.py search`) | 20 s |
| verify (old regime, seed 12345) | 50 s |
| D1r × 3 | 2 min 40 s (16:31:39 → 16:34:19) |
| cross-check + aggregation | seconds |
| session | ~12 min |

## 6. ARTEFACTS (uncommitted)

- `scripts/analysis/find_reachability.py` — `base_placement(arm)` from the cfg's URDF, `fk_arm`.
- `scripts/analysis/rest_pose_a.py` (+ `perception_fk_rest.py` shim) — steps 1–3 and the cross-check.
- `scripts/rsl_rl/v5s_regime.py` — `fixed_anchor` (cfg field + `reset` override); `eval_v5s.py --right-anchor-q`; dump gains `right_link6_quat_w_sub`.
- `scripts/rsl_rl/run_rest_step35.sh`; `p3_results/v5s_noise/{D1r_seed*,_verify_none_rest_edit}`,
  `rest_step35/{rest_search.json, rest_xcheck.json, targets.npy, agg/}`, `phase8_rest.log`.

NOT done, per scope: the candidate was not run in sim (it failed the bar); no max-clearance
re-pick; no policy change.
