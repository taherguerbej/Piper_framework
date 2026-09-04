# STEP 38 — A: the operator home is PARKING ONLY on both arms; the deployment sequence is a script step (V3.1 (i), `1c88f79c4`). B: **Phase 1a measured — the real student in the loop, with BRIDGE exercised: static and moving overlap the comparator (moving in-view even sits above it), the BRIDGE holds the arm exactly where an intact image would, and the release gate's precision on MOVING frames is 0.90–0.96 against a 0.98 bar — the right arm crossing the view produces confident claims 15 mm to 1.5 m off.**

Policy frozen (`model_399.pt`). N = 128, 12 m spacing, 3 seeds, comparator D1r2n128. All three
cross-checks pass before any result is read. Wall-clock ~52 min (the brief said ~35; §6).

---

## A.1 The operator home vectors, as SENT

| symbol | vector (rad, joint1..6) | source | who sends it |
|---|---|---|---|
| **`HOME_POSE_OPEN`** | **[0.0, 0.5, −0.5, 0.0, 0.1, −0.7282]** | `oscbf/robot_ops/homing.py:28` | `robot_ops home` (`robot_ops/__main__.py:109–117`, one arm) and `dual_home` (`oscbf/dual_arm/dual_home.py:231`, `concat(HOME_POSE_OPEN, HOME_POSE_OPEN)`, BOTH arms). This is the hardware path. |
| `REST_POSE_COMPACT` | [−0.1281, −0.0224, −0.0673, 0.0, 0.262, −0.5089] | `homing.py:33` | `robot_ops off` / `dual_off` PARKING target before power-off; not a home. |
| `home_snapshot` | left [0, 0.4999, −0.503, 0, 0.0982, −0.7277], right [−0.0003, 0.5006, −0.5005, 0, 0.0998, −0.6984] | `dual_policy_deploy.py:555–557` | a measured settled snapshot from before the 2026-07-23 right-j6 re-zero, kept for reproducing old runs only. |
| legacy `HOME_POSE` | [−0.1281, …] and [0, 1.5, −1.5, 0, 0, 0] | `oscbf/sim_to_real/run_filtered_*.py` | the stale runners memory already flags; not on the hardware path. |

j6 = −0.7282 puts the gripper axis horizontal and is valid for both arms since the right j6
re-zero (`homing.py:24–27`). The right bracket's 180° camera flip (`dual_home.py:226`) is a ZED
mount fact and does not touch the joint vector.

## A.2 RIGHT operator home through the REST criteria (`rest_pose_a.describe`, verified chain)

| | right operator home | REST (V3.1 (g)) |
|---|---|---|
| link6 (root) / distance to box centre | (0.110, −0.150, 0.335) / 0.217 m | (0.460, −0.483, 0.252) / 0.350 m |
| clearance links 3–6 vs left HOME | 0.274 m | **0.4525 m** |
| sightlines blocked (4,096 rays, r 0.04, with gripper / links only) | **0.135 / 0.000** | 0.000 / 0.000 |
| by octant | x−y−z− **0.543**, x−y−z+ **0.365**, x−y+z− 0.087, x+y−z− 0.044, x+y−z+ 0.038, x−y+z+ 0.032, x+y+z± 0.000 | all 0.000 |
| ground-clear (origins ≥ 0.08, tip ≥ 0.02) / min link z | yes / 0.123 | yes / 0.123 |
| envelope margin (normalised, tightest joint) | 0.243 (j2) | 0.304 |
| R-deploy legal (link6 y ≤ −0.05) / in envelope | yes (−0.150) / yes | yes / yes |

The links never block; the GRIPPER does — it stands in the near, low, far-side corner of the box.

## A.3 LEFT operator home through the HOME criterion

| | left operator home | HOME (STEP33 k = 1) |
|---|---|---|
| optical origin / axis (root) | (0.145, 0.207, 0.396) / (1.000, 0.000, −0.013) | (0.145, 0.158, 0.302) / (0.724, −0.597, 0.346) |
| box corners inside the 52.64° frustum | **2 / 8** (θ 46.0–78.6°) | 8 / 8 (θ 4.1–45.5°) |
| 4,096 box samples inside | **4.9 %**, max θ 78.0° | **100 %**, max θ 43.3° |

At the operator home the camera looks straight down +x; the box is 46–79° off-axis.

## A.4 Verdicts (pre-registered rule) and amendment (i)

- **RIGHT: occlusion 13.5 % ≥ 5 % → PARKING ONLY** (clearance 0.274 m would have been "usable").
- **LEFT: 4.9 % of the box in frustum → PARKING ONLY.**
- Both fire → **V3.1 amendment (i), committed alone as `1c88f79c4`**: deployment sequence =
  operator home → joint-space transition to (HOME, REST) with the FK inter-arm clearance
  monitored → v5-S enabled. **Written as a script step:** `scripts/rsl_rl/v5s_transition.py`
  (`plan()` — straight joint lines at the 0.15 rad/s clamp, clearance on links 3–6 at every step,
  order auto). Planned transition: **simultaneous, 400 steps = 13.3 s, minimum FK clearance
  0.278 m** (bar 0.12; right-then-left 0.292, left-then-right 0.264, all clear).

## A.5 Live, once, from the deployment start

`v5s_demo_student.py --live --start operator-home`: both arms teleported to `HOME_POSE_OPEN`,
the planned transition executed through the SAME D1/D2 action path the policy uses (left) and the
exogenous command (right), with the monitor on the joint readings: **realised minimum clearance
0.272 m, 0 held steps**, then v5-S enabled: θ 18.0° at enable → 7.6° by step 200, c_hat 1.00.
Nothing written; stopped after one episode to free the GPU for B.

## B.1 Harness and cross-checks

`eval_v5s.py --render` adds the wrist TiledCamera, the P3 target sphere (synced at both ends of
step and on reset) and the housing hide; `--variant student*` installs
`scripts/rsl_rl/v5s_student_adapter.py`: term 4 = **LIVE** (c_hat ≥ 0.10, `normalize(K⁻¹[u,v,1])`)
→ **BRIDGE** (the last LIVE point lifted to base through the FK camera pose at the time it was
seen, re-projected each step; expires at 30° of accumulated camera rotation or 60 steps) →
**PRIOR** (bearing to the box centre); term 5 = student range when claimed, the re-projected
point's range in BRIDGE, else the last claimed range, else the box-centre distance. The
privileged target is read for diagnostics only. Default eval path unchanged: the old-regime
seed 12345 still reproduces `find_none_seed12345` on every field and array.

| cross-check | result |
|---|---|
| (a) 200 GT keypoints through the adapter vs the true bearing | float64 **2.2e-16**, float32 term path 9.4e-8, v-sign-flip control 1.09 → **PASS** (re-run after the BRIDGE edit) |
| (b) render-on, unfed, N = 128 at the comparator's 2.5 m vs `D1r2n128_seed12345` | **bit-identical**: 0 of 28 dump arrays differ in either condition; only the new bookkeeping keys differ in the JSON. The scene additions are physics- and RNG-neutral. |
| (c) BRIDGE lift/re-project vs the privileged camera-frame target, 50 state pairs | position **9.7e-7 m in-app = 1.0 float32 ulp** of the world coordinate; recomputed offline with a stable angle: 2.6e-6 m / **4.0e-6 rad** (identical in float32 and float64 — the residual is the stored float32 poses). STEP33 floor. The in-app JSON's 6e-4 rad "bearing residual" is the float32-acos artefact STEP33 §3 documented; quote the offline number. |
| spacing 12 m vs 2.5 m (unfed, seed 12345) | static tight 0.90116 vs 0.90113; moving in_view 0.95203 vs 0.95201, tight 0.54722 vs 0.54692 — ≤ 3e-4, the ulp-chaos level; the 2.5 m comparator stands for the 12 m runs. |

## B.2 Phase 1a — per condition, 3 seeds, non-overlap vs D1r2n128

| variant | cond | in_view | vs cmp | tight<15 | vs cmp | never-acq | LIVE / BRIDGE / PRIOR occupancy |
|---|---|---|---|---|---|---|---|
| **P1a-student** | STATIC | 1.0000 / 1.0000 / 1.0000 | overlap | 0.9007 / 0.9087 / 0.8911 | overlap | 0 | 1.000 / 0 / 0 |
| **P1a-student** | MOVING | **0.9600 / 0.9592 / 0.9626** | **ABOVE** | 0.5499 / 0.5524 / 0.5694 | overlap | 0 | **0.900 / 0.051 / 0.049** |
| P1a-injector (V4b: CLEAR noise, bursts, world hold) | STATIC | 1.0000 ×3 | overlap | 0.9004 / 0.9096 / 0.8912 | overlap | 0 | 0.677 avail / 0.323 held |
| P1a-injector | MOVING | 0.9516 / 0.9575 / 0.9581 | overlap | 0.5461 / 0.5529 / 0.5678 | overlap | 0 | 0.677 / 0.323 |
| comparator D1r2n128 | STATIC | 1.000 | | [0.892, 0.909] | | | |
| comparator D1r2n128 | MOVING | [0.952, 0.958] | | [0.547, 0.567] | | | |

**Pre-registration "static and moving overlap": static holds; moving tight holds; moving
in_view is ABOVE the comparator by 0.002–0.005** — the student-fed policy keeps the target in the
cone slightly MORE often than the privileged one. Mechanism, from the occupancy: 10 % of moving
steps have no LIVE bearing (the right arm crosses the view); on them BRIDGE/PRIOR feed the
last point or the box centre, both of which sit inside the cone, whereas the privileged policy
chases the true bearing behind the arm. Small, non-overlapping, in the good direction. The
injector model (V4b) reproduces the student's spans on every cell — the STEP27 noise model was
adequate for the metrics.

## B.3 The student on live frames (P1a-student), by TRUE range bin, in-frustum, post-settle, 3 seeds pooled

| cond | bin (m) | n steps | bearing err ° q50 / q95 | range err mm q50 / q95 (claimed) | claim frac | **claim precision @ 10 mm** | claimed & > 10 mm |
|---|---|---|---|---|---|---|---|
| STATIC | 0.00–0.30 | 71,185 | 0.13 / 0.30 | 1.1 / 1.4 | 1.000 | **1.0000** | 0 |
| STATIC | 0.30–0.40 | 193,949 | 0.13 / 0.26 | 0.9 / 1.4 | 1.000 | 1.0000 | 0 |
| STATIC | 0.40–0.50 | 102,670 | 0.14 / 0.29 | 1.1 / 1.4 | 1.000 | 1.0000 | 0 |
| STATIC | 0.50–0.70 | 1,220 | 0.13 / 0.27 | 1.2 / 1.4 | 1.000 | 1.0000 | 0 |
| MOVING | 0.00–0.30 | 43,847 | 0.14 / 0.42 | 1.1 / 1.4 | 0.998 | 0.9960 | 176 |
| MOVING | 0.30–0.40 | 171,202 | 0.15 / 1.72 | 1.0 / 1.9 | 0.975 | **0.9638** | 6,041 |
| MOVING | 0.40–0.50 | 122,730 | 0.20 / **42.5** | 1.0 / 4.4 | 0.917 | **0.9012** | 11,129 |
| MOVING | 0.50–0.70 | 13,657 | 2.07 / **60.3** | 1.1 / 124 | 0.573 | **0.7097** | 2,272 |

Static: the injector's CLEAR row exactly (0.13° / 0.3°, 1 mm), precision 1.000, zero bad claims
in 369k steps. **Moving: the release gate's precision falls to 0.96 / 0.90 / 0.71 with range
(bar 0.98).** Seed 12345: 6,803 of 109,518 claimed in-frustum steps are > 10 mm off (5.5 % of all
post-settle steps), **point error q50 15 mm / q95 1.5 m at c_hat median 1.000**, 105 of 128 envs
touched, in runs of 13 (median) to 35 (p90) consecutive steps. That is the LD-1 mechanism live:
the right arm sweeping between camera and target. Phase 0 fixed it on the pilot's LABELS; the
head still claims through a robot link on live frames. Out of scope here (release gate,
thresholds); it is the first item for the release-gate work, and the `T_range` sweep should be
re-done on moving live frames, not the pilot.

## B.4 P1a-gap — STATIC, the wrist image blanked for 60 steps from step 300 (c_hat → 0 by construction); (a) BRIDGE vs (b) PRIOR-only, same targets; control = the same steps with the image intact

Per seed, median over 128 envs [p90]. "rise" = max over the gap of (θ − θ at gap start), the
drift-away component; convergence is negative.

| variant | seed | θ at gap start | max θ in gap | θ 30 steps after | steps to θ<15° after reacq. (p90) | source in gap L/B/P | **rise q50 / q95 (≤ 5°)** |
|---|---|---|---|---|---|---|---|
| **(a) BRIDGE** | 12345 | 10.5 [15.1] | 12.4 [15.7] | 9.3 [16.6] | 0 [0] | 0 / 1.00 / 0 | **+1.2 / +8.6 (78 %)** |
| (a) BRIDGE | 12346 | 10.2 [15.5] | 12.4 [15.8] | 9.8 [15.3] | 0 [0] | 0 / 1.00 / 0 | +1.6 / +9.5 (78 %) |
| (a) BRIDGE | 12347 | 10.1 [14.8] | 11.9 [15.9] | 9.4 [15.9] | 0 [0] | 0 / 1.00 / 0 | +1.0 / +7.8 (82 %) |
| **(b) PRIOR-only** | 12345 | 10.5 [15.1] | **15.9 [24.4]** | 10.8 [18.4] | 0 [**48**] | 0 / 0 / 1.00 | **+6.9 / +14.3 (35 %)** |
| (b) PRIOR-only | 12346 | 10.2 [15.5] | 16.7 [24.1] | 9.6 [15.3] | 0 [31] | 0 / 0 / 1.00 | +6.6 / +14.6 (37 %) |
| (b) PRIOR-only | 12347 | 10.1 [14.9] | 15.1 [24.1] | 10.4 [17.6] | 0 [44] | 0 / 0 / 1.00 | +6.2 / +17.6 (35 %) |
| control (no gap) | 12345 | 10.5 [15.1] | 12.5 [15.8] | 8.9 [16.3] | 0 [0] | 1.00 / 0 / 0 | +1.4 / +8.9 (78 %) |
| control (no gap) | 12346 | 10.4 [15.5] | 12.4 [15.8] | 9.9 [15.1] | 0 [0] | 1.00 / 0 / 0 | +1.5 / +9.6 (77 %) |
| control (no gap) | 12347 | 10.4 [14.8] | 11.9 [15.8] | 9.6 [15.8] | 0 [0] | 1.00 / 0 / 0 | +1.0 / +7.6 (81 %) |

**(a) holds, against the right comparator.** The pre-registration's premise "the arm is still at
step 300" is false — with the image intact, θ still moves by more than 5° in 22 % of envs over
those 60 steps (the policy hovers and converges). Against that control, BRIDGE is
indistinguishable: rise +1.0…+1.6 vs +1.0…+1.5, ≤ 5° in 78–82 % vs 77–81 %, max θ 11.9–12.4 vs
11.9–12.5, recovery 0 steps. The FK lift is right; nothing for cross-check (c) to have caught.
**(b) holds as predicted:** on the box-centre prior the arm swings away (rise +6.2…+6.9 median,
+14…+18 p90; max θ 15–17, p90 24°) and comes back (θ after 30 steps 9.6–10.8; reacquisition
p90 31–48 steps). The BRIDGE is worth 4–5° of median rise and the whole recovery tail, in a sim
where this induced gap is the only occlusion the static condition has.

## B.5 Verdict for Phase 1a

The real student, fed to the frozen searcher through LIVE/BRIDGE/PRIOR, changes nothing the
comparator measures in the good-or-neutral direction on both conditions; BRIDGE behaves as the
FK says it should; the injector was an adequate model. The one number that is NOT fine is the
release gate on moving live frames (§B.3), which is the reacher's side of V3 and out of scope
here.

## 6. Wall-clock

| step | time |
|---|---|
| A kinematics (`operator_home_check.py`, transition plan) | 1 min |
| A.5 live from the operator home | 2 min (transition 13 s + one episode) |
| eval edit + untouched-path verify | 1 min |
| Phase 1a driver, first attempt | 3 min lost to a wrong module path (every render run crashed at import) |
| Phase 1a driver, second attempt: 1 unfed@2.5 + 3 student + 6 gap (static) + 3 injector (kept) + 1 unfed@12 | **21 min** (18:23:41 → 18:44:34) |
| aggregation + checks | 2 min |
| session | ~52 min |

## 7. Artefacts (uncommitted except amendment (i))

`scripts/rsl_rl/v5s_transition.py` (the sequence step), `scripts/analysis/operator_home_check.py`,
`scripts/rsl_rl/v5s_student_adapter.py` (LIVE/BRIDGE/PRIOR + gap + cross-checks), `eval_v5s.py`
(`--render`, `--variant student*`, `--conditions`, `--env-spacing`), `aggregate_phase1a.py`,
`run_phase1a_step38.sh`, `v5s_demo_student.py --start operator-home`;
`p3_results/v5s_noise/{operator_home_step38, P1a_*_seed*, phase1a_step38/{tables.md, phase1a_summary.json}, phase12_p1a.log}`.

Not done, per scope: v5-R, the release gate, retraining, any threshold change.
