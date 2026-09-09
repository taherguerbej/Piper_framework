# STEP63 — STAGE-0 item 0: the NO-OP GATE passes, and the reference choice is the test

**2026-09-09, `dev/hw-mainset`, HEAD `c89c7ca48`.** Stage-0 item 0 only. No Stage-0 code written yet:
the ray-band parameter, direct reset, right-arm logging and the N=1 reset fix are all still to come,
by the operator's sequencing.

---

## 1. Result: PASS

`ap31/radial/bitid_default_seed12345` (`--mode sweep`, 128 envs, seed 12345, A 0.30, wall-aware, K=3,
spec placement) re-run on today's code:

```
arrays + scalars compared: 84
PASS -- every array and scalar identical
```

Every element of `per_env.npz`, `radial.npz`, `wall_exec.npz` and every scalar of `ap1_osc.json` is
bit-identical to the frozen cell. The `--leaf-place` addition (STEP62 §10) perturbs nothing on its
default path, which is what the gate exists to establish.

## 2. The second reference, and why its two diffs are not perturbations

`ap1c/wall_j6free_A0.30_seed12345` — the STEP50 cell the brief names first — reports exactly two
differences, both ADDITIVE:

* `json[range_setpoint]` — absent in the reference, present now;
* `radial.npz` — written now, absent there.

Commit `14d932461` (STEP52/53, the 3-D action contract) touched `ap1_osc.py` on **2026-09-07 13:50**.
The STEP50 cell's `ap1_osc.json` was written **2026-09-06 18:36** — before it; the bitid cell
**2026-09-07 17:13** — after it. The reference simply predates the two output fields. **Every array
both directories contain is identical**, which is the substantive claim.

## 3. Why NOT the AP-3.4 D4 cell

The brief offers it as an alternative. It is `--mode ap2`, and `ap1_osc.py:533` installs the student
for `latch`/`ap2` and nothing else. With the student rendering in the loop the cell is **not
bit-reproducible**: the driver closes on the student's claims and a sub-percent render difference
compounds over 300 steps. Measured in this session, same config, same seed, twice: env 1's drive-vf max
**0.924 vs 0.859**, first frame ≥ 0.90 at **k+287 vs never**. Array-for-array on an ap2 cell measures
the renderer, not the code change.

A sweep cell has no student in the loop, which is precisely why it is the valid gate.

## 4. The tool

`scripts/rsl_rl/stage0_noop_gate.py REF NEW` — compares every array in every shared `.npz`
element-for-element (exact, NaN-aware) plus every `ap1_osc.json` scalar, skipping only `wall_clock_s`.
**It refuses a reference whose mode is not `sweep`**, so the ap2 trap of §3 cannot be walked into later.
UNCOMMITTED, with the two STEP62 files.

## 5. Sim shown alongside (N=1, one leaf on the ray, seed 12345, viewer)

`start_vf 0.288` (inside the pinned training band), true exit **k+137**, `(p)` stop **k+155**, held to
the end. Success@150 = 1 here.

**The same config headless earlier in the session gave true exit k+180 and success@150 = 0.** Same
seed, same flags — the ap2 non-reproducibility of §3, now visible on the metric the operator pinned.
It is the concrete argument for the operator's item-4 decision: `success@150` is a speed metric whose
per-episode value is not stable at N = 1, and only the 128 x 3 pooled figure carries a claim.

Also logged in that episode: a **false exit at k+147 at true vf 0.976** — the 3-claim diagnostic
detector firing 10 steps after the true exit, on a genuinely clear view. Per the operator's
clarification it terminates nothing; only `(p)` does. Recorded so the Stage-0 bucket definitions keep
the two apart.

## 6. Standing observation for item 1

Reset vf **0.853** vs take-over vf **0.288–0.296** on the same fixed leaf, across three seeds now. The
90-step settle moves the camera far enough to change the problem class between acceptance and start —
the uncontrolled sampler item 1 removes. Under direct reset the acceptance frame IS the start frame and
the band binds on the state the driver inherits.

## 7. Wall clock

Gate cells 115 s and 88 s (128 envs, 1050 steps). Viewer demo 41 s of rollout at real time x 2.
MemAvailable fell to **891 MiB** during the 128-env cells with a desktop session up — they fit, but
nothing else may run beside them.

## 8. Stage-0 build, after the gate (same day)

Committed at `4ff66a431` (item 0 + `--leaf-place`). Then, uncommitted as of this section:

* **item 12, N=1 reset fix** — `v5s_student_adapter.reset()` now clears `_acc` only when `env_ids is
  None`. Tested: N=1 `[adapter] arrays (360, 1) vs (360, 1) length PASS` (was 166/360 FAIL), N=8
  `(360, 8) PASS`. Note `_acc` is NOT purely diagnostic: `v5s_phase1b.py:262,279,425,434` read
  `_acc["fk_clear"][-1]` / `_acc["claim"][-1]` as live gate state — clearing it LESS often is safe there too.
* **item 1, ray band** — `RAY_BANDS = {train: [0.20, 0.90), stress: [0.10, 0.20), legacy: [0.10, 0.90)}`,
  half-open (0.90 IS the CLEAR threshold, so a closed interval would accept a solved start).
  `--ray-band` is REQUIRED with `--leaf-place ray` and rejected without it; both guards fire before Isaac
  boots. The accepted vf is recorded per env (`ap0_leaf_ray_vf`). Provenance (`leaf_place`, `ray_band`,
  `ray_band_lohi`) now lives at the TOP level of every cell's JSON, not only the ap2 block.
* **no-op gate re-run after these edits**: 84/84 identical against the bitid reference. The gate now
  reports fields the reference predates as ADDITIVE (not a failure) and a field the reference has
  but the new run lacks as a regression.

## 9. Item 2 — the right arm is NOT static in measured state, and why

Logged per step (`per_env.npz`: `q_right`, `q_right_cmd`, `root_pose`, `tau_right`, `inter_arm_min`)
and summarised in `ap1_osc.json["right_static"]` with the operator's 0.01 rad bar. N=8, K=1 ray/train,
seed 12345, twice (ap2 cells are not bit-reproducible; the right-arm numbers reproduced anyway).

**Command: bitwise constant.** `q_right_cmd` identical on every one of 450 steps x 8 envs, max|d| 0.

**Measured: 0.110 rad max drift from step 0 — 10x the bar, on 8/8 envs.** It decomposes into two things:

1. **A deterministic settle to the PD/gravity equilibrium, 0.094 rad, identical on every env** (same
   anchor). j2 +0.100, j3 +0.074, j1/j4/j5 < 0.004, j6 exactly 0. Monotone: 0.008 (step 1) → 0.059 (10)
   → 0.089 (30) → 0.0937 (60) → flat from ~90 (3 s). The reset TELEPORTS the arm to the anchor
   (`write_joint_state_to_sim`) and commands the anchor; an implicit PD with no integral term and no
   gravity compensation cannot hold a teleport pose against gravity — it settles where k_p·Δq balances
   the load. Hold torque at steady state: j2 −11.4 N·m, j3 −6.6 N·m (logged `applied_torque`).
   k_p·Δq predicts −17.0 / −8.9; the ~5.6 N·m shortfall on j2 is what a k_d = 60 damping term does on a
   stale velocity of ~0.09 rad/s — the frozen-`joint_vel`-at-rest artefact already on record
   (isaaclab-state-readback-traps). Not chased further: it is the plant, and the plant is frozen.
2. **A post-settle creep on 2 of 8 envs, 0.014–0.016 rad**, the other six at 0.0003 (30x under the
   bar). Smooth, not an impact: right-j2 |dq| ramps 3e-5 → 5e-4 rad/step over ~15 steps, hold torque
   rises −11.4 → −12.2 N·m, and it RECOVERS when the left arm stops (env 4: 2.594 → 2.605 → 2.594).
   It coincides with SUSTAINED FAST left-arm motion (0.017 rad/step vs 0.003 in quiet envs), not with
   the stop (env 4 never stops; env 6 creeps before its stop), not with a left-arm jerk (jerk proxy
   0.0003, under its own p99), not with base motion (`fix_base=True`; root pose 0.0000 mm / 0 quat
   drift on every env), and not with any link-origin approach (min inter-arm 0.42 m, flat through the
   creep). Two candidates remain, NOT separated: articulation-solver coupling through the fixed root
   (8 position / 0 velocity iterations, 12-DoF chain) or a self-collision between links OUTSIDE the
   clearance metric (`LEFT_LINKS`/`RIGHT_LINKS` start at link3; `enabled_self_collisions=True`).

**What this means for direct reset.** The 3-second settle transient lands INSIDE the AP episode: the
right arm visibly moves ~5.7 deg during the first ~90 steps of every direct-start episode, and the
band-accepted start state is not the state 3 s later. The bar as written (measured drift from reset
< 0.01) cannot be met by the plant as it is; the design intent (the arm does not intentionally move)
can. Options are in the terminal report; §10 below records the compensation experiment.

## 10. The compensation experiment (item 2, fix candidate) — measured, not proposed

No code change: `--right-anchor-q` was handed `COMP = 2·REST − q_settled` (q_settled from §9's env 0;
the anchor is identical on every env), i.e. `-0.7253 2.3940 -2.4699 1.0927 0.7608 -0.2077`. Same
N=8 K=1 ray/train ap2 cell, seed 12345.

| | value |
|---|---|
| settled q − REST, env 0 | j1 0.0003, j2 **0.0000**, j3 0.0046, j4 0.0008, j5 0.0020, j6 0 |
| max \|settled − REST\| over 8 envs | **0.0049 rad** — inside the 0.01 bar |
| teleport→settled transient, env 0 | j2 0.094, j3 0.075 — UNCHANGED |
| post-settle creep per env | 0.0004 ×6, 0.0016, **0.0162** (env 6 again) |

**Reading.** One first-order step of gravity compensation puts the equilibrium on REST to 5 mrad —
the sag is linear enough at this pose that no iteration is needed. The transient is unchanged because
today's `fixed_anchor` is used for BOTH the teleport and the command, so the arm is teleported to COMP
and sags to REST. Splitting them — teleport to REST, command COMP — makes the teleport pose the
equilibrium pose, and the arm should then be static from step 0 to the creep floor (~0.0004 rad on
most envs). That split is a small addition to the EVAL-SIDE subclass in `v5s_regime.py`
(`FilteredExogenousRightArmAction`), not to the frozen training term, and it goes in behind a flag with
the default unchanged, so no pinned rule is altered silently.

**What it changes about item 2's wording.** "Command exactly the initial q" becomes "command the vector
that HOLDS the initial q"; the arm itself then sits at the initial q, which is the stated intent. The
0.01 rad bar is then measured against a static arm, and the only thing left over it is the creep
(1.6 % of envs here at ~0.016 rad), which is a separate, still-open mechanism (§9 item 2).

The creep is stochastic across otherwise-identical runs (env 4: 0.0114, 0.0159, 0.0016 in three cells;
env 6: 0.0155, 0.0140, 0.0162) — consistent with being driven by the left arm's (non-reproducible)
path, not by anything about the right arm.

## 11. Item 2 CLOSED to the creep floor: teleport REST, hold the compensated command

Built behind flags with the default unchanged (`fixed_anchor_cmd` on the eval-side
`FilteredExogenousRightArmActionCfg`; `--right-anchor-cmd {six floats | auto}` in `ap1_osc.py`).
N=8, K=1 ray/train, seed 12345, `--right-anchor-cmd auto`:

```
[right-arm] CALIBRATED: under the plain anchor the arm settled 0.1005 rad off it;
            holding --right-anchor-cmd -0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077  (pin this)
[right-arm] q_cmd bitwise constant: True | MEASURED max drift 0.01514 rad (p50 0.00323, p90 0.00878);
            bar 0.01 -> 1 env over
```

| | plain anchor (§9) | compensated command |
|---|---|---|
| transient, step 0→90, every env | 0.094 | **0.0032** |
| \|q − REST\| settled | 0.100 (j2) | **0.0050** |
| whole-episode drift from step 0, 7 of 8 envs | 0.094–0.11 | **0.0032–0.0061** |
| whole-episode drift, the creep env | 0.11 | 0.0151 |
| envs over the 0.01 bar | 8 / 8 | **1 / 8** |

**Pinned hold command for REST** (explicit form, draw-2 comparable):
`--right-anchor-cmd -0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077`. The `auto` form re-derives it
in-process and prints it; use `auto` once per new anchor, then pin.

**What is left over the bar is the creep only** — 1 env in 8 here, 0.015–0.017 rad, driven by
sustained fast left-arm motion, mechanism not yet separated (solver coupling vs a self-collision outside
the clearance metric, §9). It is now the ENTIRE right-arm residual, so it is worth one more experiment
when Stage-0 baselines run at 128 envs: report its rate, and correlate with the left arm's speed and
with an all-links surface clearance. Not done here.

No-op gate after every item-2 edit: **84/84 identical**, the three new arrays (`q_right_cmd`,
`root_pose`, `tau_right`) reported as additive. The `N -> env.num_envs` fix that followed is inside the
`auto` branch, which the gate's cell never enters.

## 12. Item 13 — the ray reconstruction trap, CONFIRMED on real cells

`scripts/rsl_rl/stage0_ray_recon_check.py CELL...` regenerates a cell's leaves exactly as the spec
tools do (`ap3_map.leaf_discs_root`: stream `SeedSequence([seed, 4243, env])`, draw 2, first K, re-centred
on `target_root`), evaluates the label's vf at the logged take-over pose (adapter row 0, ×4 raster) and
compares with the cell's own `ap2.npz["vf"][ctrl_start]`.

| cell | placement | envs | max \|Δvf\| | median | envs > 1e-3 |
|---|---|---|---|---|---|
| `p3_results/ap34/d4/memory_deployable_seed12345` | spec, K=3 | 128 | **0.0000** | 0.0000 | **0 / 128** |
| `item2_right_v2` (K=1, train band) | ray | 8 | **1.0000** | 0.848 | **8 / 8** |

The spec tool reproduces a spec cell exactly and is wrong by up to the whole range on a ray cell — the
disc it regenerates was never placed. **Rule, permanent:** a `ray` cell must never enter
`ap3_map.py`, `aggregate_ap31_cue.py` or any other spec-reconstruction tool; every cell's JSON now
carries `leaf_place` at the top level so a tool can refuse. (Adding that refusal to the two tools is a
one-line guard each; not done here, on the "don't rewrite frozen AP measurements" rule — the tools are
part of the frozen AP-3 record.)

## 13. Item 1 — direct reset built; the first start distribution was 94 % unwatchable, by item 4's own rule

`--reset-mode direct` (default `v5s_handoff`, byte-identical): the env's `_reset_idx` draws the LEFT
pose from the ground-clear pool over the 0.9 envelope (`sample_ground_clear_anchors`, the exogenous
terms' own sampler; its own stream `SeedSequence([seed, 4244, env])` so the leaf stream 4243 is
untouched), teleports it, then plants the leaf on THAT camera's ray — one reset, one scene identity
(item 5). `ctrl_start = 0`; the driver owns step 0. The harness then applies the relaxed rules (item 4)
at the actual start state — vf in band, target in cone, inter-arm clearance ≥ 0.08 m, range in
[0.15, 0.80] m, ≥ 1 executable tangent direction, finite observation — re-resets ONLY the rejected envs
through the env's own `_reset_idx` (+ render + `observation_manager.compute`), up to 20 tries, and
keeps and FLAGS whatever is still invalid. Every metric is recorded per env in `start_state.npz`
(vf, range, in_fov, clearance, exec_frac, obs_finite, nearest-CLEAR on the episode's ACTUAL leaves via
`ap3_map.sphere_probe` at 1× raster, tries, reason, left q, vf at plan) and summarised in
`ap1_osc.json["start_state"]`.

**First run (unconditioned pool draw), N=8, seed 12345:**

```
accepted 3/8 within 20 tries; re-resets 111 (acceptance per draw 0.067)
reasons {vf_out_of_band: 115, no_ray_plan: 115, target_out_of_fov: 112, range_out_of_band: 24}
```

**112 of ~119 draws had the target outside the 52.64° cone.** A uniform pool pose points the wrist
anywhere and the command box subtends ~6 % of that. Item 4 says: under ~50 % acceptance, revisit the
band or the placement, not the filter. This is placement — so the pool draw is now CONDITIONED, by FK
alone (no render, no RNG cost to the leaf stream), on the target being inside the cone and inside the
range band, up to 64 draws per env; the harness's full rules still run after. The start distribution is
therefore "uniform over ground-clear 0.9-envelope poses that see the target", which is a definition,
not a filter artefact.

**Second run (conditioned), same seed:**

```
accepted 8/8; re-resets 2 (acceptance per draw 0.800)
start vf med 0.532 [0.206, 0.788] | range med 0.318 m | clearance min 0.230 m |
exec_frac med 1.00 | nearest-CLEAR med 5.0 cm (2 of 8 with none within 14 cm)
```

The two remaining rejections were planner misses (`no_ray_plan` → vf 0 → out of band), i.e. the
40-try ray plan failing at an in-cone pose; the re-reset handled them. Start vf now lands inside the
training band by construction and the band is checked AT the start, as the operator specified.
