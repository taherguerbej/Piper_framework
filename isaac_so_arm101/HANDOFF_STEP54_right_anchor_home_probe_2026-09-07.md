# STEP 54 — the RIGHT arm's anchor at the operator HOME pose, tested (one cell, not adopted)

One question, one A/B cell, no code change: **does parking the right arm at the operator home pose
`HOME_POSE_OPEN = [0, 0.5, −0.5, 0, 0.1, −0.7282]` instead of the frozen `REST` anchor
`[−0.7249, 2.4940, −2.3962, 1.0888, 0.7642, −0.2077]` help the AP-2 memory driver?**

**Answer: no — it is worse on every mechanism metric, and the working tree is unchanged.** The right arm
at HOME sits ~0.19 m from the left arm instead of ~0.46 m, and the searcher's pointing and the executor's
freedom both degrade with that distance exactly as STEP35 measured.

Branch `dev/hw-mainset`, nothing committed, nothing edited. This is a *right-arm anchor* question and is
**not** STEP53 (d) — that one measured the LEFT arm's entry pose and stopped there.

---

## 1. What was run

Both cells are `scripts/rsl_rl/ap1_osc.py` at the STEP52 `$AP2` configuration, seed 12345, `--stop-rule
true_vf`, 128 envs, K=3 leaves, A=0.30, j6 free, wall-aware, `student-gate-base-rd1d-diag`. **The single
axis is `--right-anchor-q`.**

| | REST (reference) | HOME (this probe) |
|---|---|---|
| dir | `p3_results/ap3/stop/true_vf_seed12345` | `p3_results/ap3/probe_righthome/memory_seed12345` |
| `--right-anchor-q` | `−0.7249 2.4940 −2.3962 1.0888 0.7642 −0.2077` | `0.0 0.5 −0.5 0.0 0.1 −0.7282` |
| right link6 y (root) | — | **−0.150** (passes the `≤ −0.05` filter, so no cfg change was needed) |
| wall clock | 53.1 s | 51.3 s |

An earlier launch of this same cell (14:15) **died at scene creation** — its `log.txt` stops after
"Starting the simulation", it wrote no `ap1_osc.json`, and 4.9 GB free RAM was reported at its start. The
14:30 re-run above is the one that completed; it overwrote that log.

## 2. Result

| metric | REST | HOME | reading |
|---|---|---|---|
| `inter_arm_med_m` | 0.4572 | **0.2674** | the right arm moves INTO the left arm's workspace |
| `inter_arm_min_m` | 0.3991 | **0.1945** | |
| `tight_lt15_frac` | 0.9026 | **0.7036** | tracks inter-arm distance, as STEP35 found |
| `bearing_deg_p50` | 5.37 | **11.74** | |
| `frac_cbf_steps` | 0.3455 | **0.5166** | the executor is more constrained, not less |
| `frac_barrier_active` | 0.3230 | **0.6331** | |
| `walls_per_step_mean` | 0.986 | **1.215** | |
| `wall.frac_fully_blocked` | 0.0417 | **0.0822** | doubles |
| `wall.exec_over_cmd_mean` | 0.804 | **0.737** | |
| `wall.dir_err_deg_med` | 16.92 | **25.37** | |
| `success_true_within_horizon` | 0.250 (6/24) | 0.227 (5/22) | **noise at this n** |
| `success_within_full_drive` | 0.583 | 0.455 | same caveat |
| `stop_at_true_clear_frac` | 1.000 | 0.800 | 1 of 5 stops was not truly CLEAR |
| `clear_start_latch_frac` | 1.000 | 0.880 | |
| `in_view_frac` / `vf_mean` | 1.000 / 0.901 | 0.999 / 0.893 | unchanged |

The PARTIAL-start population itself moves (24 → 22, CLEAR 97 → 100): the right arm's pose changes what the
camera sees, so the two runs are not the same 24 episodes. That is why the **success columns are not
evidence here** — 5/22 vs 6/24 is one episode. The inter-arm, CBF/wall and tightness columns are large,
directional, and mechanistic, and they all point the same way.

## 3. Decision

**Keep `REST`.** The operator home pose is a *parking* pose for both arms (STEP38, V3.1 (i)); as a standing
anchor during a search it costs the searcher 0.20 of `tight<15`, doubles the fully-blocked fraction and
adds 8° of executor direction error. Nothing about it is adopted and nothing in the tree was modified.

Not claimed: that HOME is worse on AP-2 *success*. One seed cannot say that, and this probe was not run
for it.

## 4. If it is worth pursuing anyway

Two more seeds (12346, 12347) of the same cell, ~4 min of GPU, would settle whether the success columns
move together with the mechanism ones — but the mechanism result is already a reason not to spend it.

---

## 5. Live sim, and a second candidate: the `off` parking pose

Watched in the Isaac viewer on `:0` (`--viewer --viewer-slow 2.0`), two runs, sequential — the box holds
one Isaac process at a time and the first had to be `kill -9`'d (it ignores SIGTERM in the viewer loop).

| run | dir | envs |
|---|---|---|
| HOME anchor | `p3_results/ap3/probe_righthome/viewer_home_seed12345` | 16, `--viewer-env partial` |
| `off`-parking anchor | `p3_results/ap3/probe_righthome/viewer_offpark_n1_seed12345` | 1, `--viewer-env 0` |

**The third pose.** `REST_POSE_COMPACT = [−0.1281, −0.0224, −0.0673, 0.0, 0.262, −0.5089]`
(`oscbf/robot_ops/homing.py:33`) — the *measured bench-rest pose (compact)*, the parking target `off`
and `dual_off` drive to before the explicit `power_off`. Clears the anchor filter at link6 root y = **−0.156**.

**Its j2 is behind the sim's hard stop.** `right_joint2` is `lower="0"` in `dual_piper.urdf`; the pose asks
for **−0.0224** — the same 1.3° `dual_off.py:112` warns about on hardware ("that joint will NOT move").
Run as measured, not pre-clamped; PhysX holds j2 at 0 and link6 moves 2 mm
(`+0.0500,−0.1564,+0.2132` → `+0.0520,−0.1567,+0.2121`). Visually nothing, but it means **this anchor is
not exactly representable in the sim** and any adopted version should be the clamped vector.

**One env is not a measurement.** Env 0 at seed 12345 is a CLEAR start that stays CLEAR (`vf med 1.000`
across all 450 steps), so the AP-2 row came back `PARTIAL-start 0 (CLEAR 1)` with every column `nan`. The
pose scalars, indicative only:

| | REST (128 env) | HOME (128 env) | off-park (**1 env**) |
|---|---|---|---|
| `inter_arm_med_m` | 0.4572 | 0.2674 | 0.2884 |
| `inter_arm_min_m` | 0.3991 | 0.1945 | 0.2797 |
| `tight_lt15_frac` | 0.9026 | 0.7036 | 0.8694 |
| `frac_cbf_steps` | 0.3455 | 0.5166 | 0.5412 |
| `frac_barrier_active` | 0.3230 | 0.6331 | 0.7639 |

`tight` and `bearing` are not comparable across those columns (a CLEAR env is the easy case). The inter-arm
and barrier columns are: the off-parking pose sits **where HOME sits** (0.29 m vs 0.27 m, against REST's
0.46 m) with the barrier active at least as often. **Folding the arm compact at its own base does not buy
the clearance back, because the base is the near side.** Not adopted, not run at 128 envs — that is the
51 s cell that would make the column mean something.

---

## 6. ADOPTED (operator decision, 2026-09-07): the projected `off`-parking pose, AP-2/AP-3 scripts only

```
ANCHOR="-0.1281 0.1570 -0.1483 0.0 0.2620 -0.5089"
```

`REST_POSE_COMPACT` projected into the 0.9 envelope. Changed in `scripts/rsl_rl/run_ap3_step52.sh:31`
and `scripts/rsl_rl/run_ap2_step51.sh:18` (the variable was `REST`, now `ANCHOR` — the old name would
have been a lie). **Nothing else in the repo moved**: the `--right-anchor-q` defaults in `v5s_phase1b.py`,
`v5s_demo_student.py` and `v5s_render_probe.py`, and the frozen V3.1 (g) pair, are untouched.

Why projected and not as measured — the criteria run (`scripts/analysis/operator_home_check.py` code path,
4,096 box samples, `p3_results` not written, scratchpad only):

| pose | blocked | clearance m | min envelope margin | verdict |
|---|---|---|---|---|
| REST (frozen, V3.1 (g)) | 0.0000 | 0.4525 | +0.304 | CANDIDATE REST |
| `HOME_POSE_OPEN` | **0.1348** | 0.2744 | +0.243 | **PARKING ONLY** |
| `REST_POSE_COMPACT` as measured | 0.0000 | 0.2901 | **−0.127** | USABLE (tight) |
| `REST_POSE_COMPACT` projected | 0.0000 | 0.2856 | +0.000 | USABLE (tight) |

- **`HOME_POSE_OPEN` fails the 5 % occlusion bar at 13.5 %.** §2's 128-env degradation was therefore
  measuring a sightline-blocker, not only a close arm — a second reason it was never adoptable.
- The `off` park **passes occlusion at 0.0000**, which HOME does not. That is what makes it usable at all.
- As measured it is **outside the 0.9 envelope on j2 (−0.127) and j3 (−0.061)** — `right_q_norm` would
  leave [−1, 1] on a frozen policy, the P0 state-OOD shape. Projection (`j2 → +0.1570`, `j3 → −0.1483`)
  moves link6 **22 mm** and costs 4.5 mm of clearance. j2 also sat 0.0224 rad behind `right_joint2`'s URDF
  stop of 0, so the sim was clamping it silently either way.
- It is **"USABLE (tight)", not "CANDIDATE REST"**: clearance 0.2856 m against the 0.40 m bar. Per STEP35's
  curve that is the tight regime. Adopted on the operator's call with that on the record.

**TRAP for the next chain.** `run()` skips any cell that already has `ap1_osc.json`, and every existing
`p3_results/ap3/*` and `p3_results/ap2/*` cell was produced under the OLD anchor. Re-running either script
against the same `OUT` fills in only the missing cells and **silently mixes two anchors in one tree**. Point
`OUT` somewhere fresh, or move the old results aside, before the next run.

**Still unmeasured:** this anchor at 128 envs. Every number in §2 and §4 is the old REST or HOME.

---

## 7. The horizontal wrist camera (operator question) — measured, not adopted

**The question.** Why does the search not START with the wrist camera level, letting AP set the roll
afterwards from the target's status?

**Why it is the way it is: nobody ever chose it.** The ZED's optical frame is mounted at a fixed −45°
roll about link6 z (`URDF_OPTICAL_OFFSET_QUAT = (0.92388, 0, 0, −0.382683)`, matching
`geometry.LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ` — the two constants agree). And the pre-registered visibility
gate is `POINTING_CONE_HALF_FOV_DEG = 55.0`, a **circular** cone: rotating the camera about its own axis
changes NO number the pipeline computes. Roll is invisible to every criterion, so it was never compared.
`HOME_POSE_K1` was picked under that cone. **Roll is an inherited mount constant, not a decision.**

**It matters because the device is a rectangle**, `52.640°` horizontal half-field (`labels.py:87`) by
`36.38°` vertical, of which only ~75 % of the cone is inside, the gap almost all vertical
([[camera-fov-cone-vs-frustum]]).

**Roll vs j6 at HOME (offline, scratchpad only):**

| | j6 | horizon roll |
|---|---|---|
| `HOME_POSE_K1` as frozen | −0.3420 rad (−19.6°) | **−54.74°** |
| level-horizon solution | **+0.6136 rad (+35.2°)** | +0.006° |

Monotone over the whole j6 envelope (roll −143° to +73° over ±108° of j6), so a level horizon is
reachable on one joint, 54.7° from the frozen value, well inside the envelope.

**`ROLL_REF_DEG = 45.6` is NOT this pose.** `eval_v5s.py:490` reads as "the settled HOME posture's roll",
but the URDF/cfg default left pose `[−1.0, 0.8, −1.2, 0.0, −0.6, 0.0]` gives **+45.00°** — the P3
GENERATOR's home, not the searcher's `HOME_POSE_K1`. The two are ~100° apart and are different poses.
Worth knowing: the student's training set was generated around a +45° horizon, the searcher starts at −54.74°.

**RETRACTED, mid-session.** I first said levelling is "free under the current criterion" because j6 leaves
the optical AXIS exactly unchanged (verified: 0.00° over the whole sweep). That is wrong: the cone measures
the angle from the optical ORIGIN, and j6 moves the origin **77.0 mm**. Measured on the same target, same
seed, step 0: **theta 20.78° (frozen j6) vs 26.70° (level j6)**, +5.9° purely from the viewpoint shift.

**Live, 1 env, seed 12345** (`p3_results/ap3/probe_righthome/viewer_levelcam_n1_seed12345`, run with the
housing VISIBLE so the camera could be seen — vf/claims/AP-2 row are invalid there by construction; the
theta trend is ground-truth geometry and stands):

| step | 0 | 200 | 400 |
|---|---|---|---|
| frozen j6 | 20.78° | **3.90°** | 14.87° |
| level j6 | 26.70° | 27.57° | **32.84°** |

The frozen start centres the target; the level start **drifts away from it** while never losing sight of it
(`in_view 1.000`, `vf 1.000` throughout). Consistent with an OOD start for a frozen policy.

**n = 1. Not a result.** A 7× gap is unlikely to be noise but one episode cannot establish it.

**The standing blocker, unchanged by any of this:** AP cannot be asked to choose roll from target status
while the only visibility signal it is scored on is roll-invariant — there is no gradient. That is a
criterion/training question, not a pose question.

**Next, if pursued (cheap, offline, no GPU):** sweep j6 at HOME and, per angle, compute the fraction of box
samples inside the RECTANGLE rather than the cone, beside the horizon roll. It answers whether a level
horizon buys coverage at all, or whether the 36.38° vertical binds regardless of roll — before anyone
touches a reward. NOT RUN: the operator asked to see the live test first.

**Temporary edits made for the demo, both REVERTED and verified clean:** `v5s_regime.HOME_POSE_K1` j6, and a
`SHOW_ZED_HOUSING` opt-in in `v5s_student_adapter.RenderEnv.__init__`. The housing is hidden again as frozen.

---

## 8. Wrist-roll sweep — efficiency is FLAT, level is not an improvement, and one unexplained cell

`p3_results/ap3/j6_sweep_step54/`, 7 cells, `--mode sweep --j6 free --amplitude 0.30 --wall-aware`,
128 envs, seed 12345, the §6 anchor, ~80 s each. The ONE variable is `HOME_POSE_K1`'s j6 (edited per cell,
restored by an EXIT trap — verified restored).

```
      j6     roll  tight<15  bear p50  bear p95  vtan/cmd     cbf  exec/cmd  blocked
    -1.0    -92.4    0.6408     11.58     28.39    0.8654   0.471    0.8023   0.0146
    -0.6    -69.5    0.4389     16.42     32.09    0.8401   0.513    0.8225   0.0134
  -0.342    -54.7    0.4512     16.15     31.49    0.8388   0.512    0.8554   0.0110  FROZEN
     0.0    -35.1    0.5281     14.34     30.20    0.8527   0.465    0.8814   0.0088
     0.3    -18.0    0.5108     14.78     30.35    0.8581   0.464    0.8961   0.0071
  0.6136     +0.0    0.4382     16.99     35.81    0.8447   0.469    0.9066   0.0128  LEVEL
     1.0    +22.1    0.2973     23.41     39.22    0.7913   0.463    0.8593   0.0412
```

1. **EFFICIENCY IS FLAT.** `vtan/cmd` 0.79–0.87 and `exec/cmd` 0.80–0.91 over a 115° span of roll. Roll is
   not a lever on executor efficiency. `exec/cmd` is in fact highest at LEVEL (0.9066).
2. **LEVEL IS NOT AN IMPROVEMENT.** vs FROZEN: `tight<15` −0.0130 (noise), `bearing p50` +0.84°, but
   `bearing p95` **+4.32°** (31.49 → 35.81). The tail gets worse. No case for adopting it on these numbers.
3. **UNEXPLAINED: the best cell is the camera nearly ON ITS SIDE.** j6 −1.0 (roll −92.4°) gives
   `tight<15` **0.6408** vs the frozen 0.4512 (+0.19), best p50 (11.58°) and best tail (28.39°).

**Do NOT act on (3): this sweep cannot attribute it.** j6 moves THREE things together — the camera roll, the
optical origin (77.0 mm), and the policy's own j6 observation. The table is NON-MONOTONE (−1.0 best, −0.6
near-worst, 0.0 second) which is not the shape of a clean roll optimum; it reads as a confound. One seed.

**Do not cross-compare with §2/§4**: FROZEN reads `tight 0.4512` here and `0.9026` in the AP-2 runs — that
is `--mode sweep` vs `--mode ap2`, not a contradiction. Only within-table comparisons hold.

**Retraction ladder on the level camera, all in one session, for the record:**
| claim | evidence | status |
|---|---|---|
| "drifts away from the target" | 1 env, housing VISIBLE | **WRONG** — occluded lens, not the pose |
| "worse than frozen" | 1 env, step 200 | right answer, wrong evidence |
| "better than frozen" | 1 env, step 400 | **WRONG** — sampled two oscillating traces at a crossing |
| "modestly worse" | 1 env, full trace | superseded by §8 |
| **"level is not an improvement; efficiency is flat"** | **128 envs, 7 cells, 1 seed** | **stands** |

**Next, if pursued:** (i) 3 seeds before anything is claimed about j6 −1.0; (ii) a design that separates
roll from viewpoint and from the j6 observation, which this one does not; (iii) the offline
rectangle-vs-cone coverage sweep, still NOT RUN. Nothing adopted — the wrist angle stays frozen at −0.342.

---

## 9. SCOPE WIDENED (operator, 2026-09-07): the off-park pose is now the DEFAULT

Superseding §6's "AP-2/AP-3 run scripts only". `--right-anchor-q` now defaults to
`[-0.1281, 0.1570, -0.1483, 0.0, 0.2620, -0.5089]` in:

| file | line |
|---|---|
| `scripts/rsl_rl/v5s_phase1b.py` | 39 |
| `scripts/rsl_rl/v5s_demo_student.py` | 45 |
| `scripts/rsl_rl/v5s_render_probe.py` | 41–43 |

so `run_demo.sh` picks it up with no arguments. `ap1_osc.py`, `ap1_orbit.py` and `eval_v5s.py` keep
`default=None` (they take it from the run scripts, already updated in §6).

**LEFT ON REST DELIBERATELY** — these reproduce recorded results measured at REST, and following the new
default would break that reproduction: `run_phase1a_step38.sh:9`, `run_gate_step39.sh:6`, `run_b0_step40.sh:5`.

**TRAP.** `v5s_render_probe.py` and `v5s_demo_student.py` NO LONGER reproduce their own recorded numbers by
default — the STEP36/37 render-probe comparator (D1r2@128) and the STEP37 demo were taken at REST. Pass
`--right-anchor-q -0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077` explicitly to reproduce them.

### 9.1 `run_demo.sh` evidence (1 episode each, seed 4343, target box x 0.35–0.45)

Transition (offline, `v5s_transition.plan`) — the adopted park is BETTER than REST here:

| anchor | steps | duration | min FK clearance (bar 0.12) |
|---|---|---|---|
| REST (frozen) | 400 | 13.3 s | 0.2779 m CLEARS |
| off-park projected | **294** | **9.8 s** | **0.2856 m** CLEARS |

Shorter travel also buys headroom against the STEP41 trap (transition + rollout must fit `episode_length_s`).

Live episodes, `./run_demo.sh 1 --right-anchor-q <park>`:

| | park + frozen cam | park + LEVEL cam |
|---|---|---|
| latch step | 56 | 227 |
| latch error | 4.9 mm | 1.5 mm |
| 3 cm crossing | 320 | 320 |
| freeze | **never** | **never** |
| end error | 6.8 mm | 3.1 mm |
| inter-arm min | 0.252 m | 0.252 m |
| would-be aborts | 0 | 0 |

**What this establishes:** the 3 cm crossing (320) and inter-arm min (0.252 m) are IDENTICAL across the two,
and **the freeze fails to fire in BOTH** — so the no-freeze is NOT the wrist angle. Anchor or seed; undecided.

**What it does NOT establish:** that the level camera helps (latch 4x slower but 3x tighter, end error halved).
One episode per cell. The level camera LOST the 128-env pointing sweep (§8), so this needs real evidence.

**OPEN, and the gap under this default: the REST control at seed 4343 was never run.** `end error 6.8 mm`
(vs the ~2.7 mm this box is documented to give at N=32) and the missing freeze are unattributed. The offline
criteria for the pose are solid (0.0000 blocked, transition clears, envelope-legal); the TASK evidence is one
episode. **The 2x2 — {frozen cam, level cam} x {REST, off-park} on the 128-env Phase-1b harness — is the
measurement that would close it, and it has NOT been run.**
