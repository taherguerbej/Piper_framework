# STEP62 — the AP-3 stack run live, and what the viewer does and does not show

**2026-09-09, `dev/hw-mainset`, HEAD `c89c7ca48` (AP-3 closed).** No code changed. One rollout, on the
frozen AP-3 stack, with the Isaac viewer on. This is a DEMONSTRATION, not a cell.

---

## 1. What ran

`scripts/rsl_rl/ap1_osc.py --mode ap2`, the AP-3.4 D4 deployable configuration, 8 envs instead of 128:

```
--checkpoint logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt
--num-envs 8 --right-anchor-q -0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077
--kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05
--mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver memory
--ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint
--reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag
--stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat --seed 12345
--viewer --viewer-env partial --viewer-slow 2.0
```

Exit 0, 0 tracebacks, 76.7 s wall, 6.1 GB GPU peak. Artifacts in the session scratchpad
(`.../scratchpad/ap_viewer/`): `ap1_osc.json`, `ap2.npz`, `per_env.npz`, `adapter.npz`, `radial.npz`,
`wall_exec.npz`, `log.txt`. Nothing was written under `p3_results/`.

## 2. It is the same stack — checked, not asserted

The written config was diffed field-by-field against the real cell
`p3_results/ap34/d4/memory_deployable_seed12345/ap1_osc.json`:

**29 of 29 compared fields IDENTICAL** — `mode, amplitude, j6, V_MAX_mps, v_cmd_mps, seed, dt,
settle_steps, ctrl_start, gains, limits_lo, limits_hi, barrier_alpha, driver, leaf_k, drive_steps,
horizon, post_steps, exit_vf, exit_claims, stop_rule, stop_vf_hat, stop_vf_hat_max, stop_hold,
stop_gate, post_stop_hold, reenter_vf_hat, reenter_hold, wall_aware`. **0 different.** The only
deliberate departures are `num_envs` (8 vs 128) and the three viewer flags, which the executor does
not read.

The env's own internal gate passed on the way up: `[vf] batched evaluator vs
occluders.leaf_visible_fraction on 8 live configs: max|dvf| 0.000e+00, max pixel-count difference 0
PASS`.

## 3. The watched episode is the contact sheet's episode

The viewer selected env 1 (`PARTIAL-start envs [1]`, start vf 0.69) — the env of
`p3_results/ap2/watch_memory_seed12345/sheet_env001.png`. That the two are the SAME episode was
measured against that cell's `per_env.npz`, not inferred from the seed:

| | 8-env run | 128-env cell |
|---|---|---|
| `range_m[env1, 0]` | 0.379205 | 0.379203 |
| `theta_deg[env1, 0]` | 20.343 | 20.343 |
| `vf[env1, 0:6]` | 1.000, 0.7785, 0.0984, 0.1208, 1.000, 0.9961 | 1.000, 0.7785, 0.0963, 0.1208, 1.000, 0.9961 |
| `vf[env1, 90]` (take-over) | 0.687 | 0.687 |

`opt_pos` differs by the env-grid origin only (env 1 sits elsewhere in the world at 8 envs than at
128) — the local geometry is the same. The per-env leaf stream is `SeedSequence([seed, 4243, i])`,
so env i's leaves do not depend on `num_envs`; this shows the TARGET did not move either.

## 4. The outcome diverged, and that is the documented behaviour

Same start, different end:

| | 8-env run (this) | 128-env cell |
|---|---|---|
| vf at take-over | 0.687 | 0.687 |
| drive-phase vf median | 0.720 | 0.748 |
| drive-phase vf max | **0.859** | **0.924** |
| first frame ≥ 0.90 | never | **k+287** |
| frames ≥ 0.90 of 300 | 0 | 13 |

The cell's env 1 crosses the TRUE exit late in the budget; this run's peaks 4 points short and does
not. **This is not a regression.** ap2 cells are not bit-reproducible — a student renders in the loop
and the memory driver closes the loop on its claims, so a sub-percent render difference (visible above
at step 2: vf 0.0984 vs 0.0963) compounds over 300 steps. AP-3 CLOSE-OUT §5 states this and is why
every AP comparison is population-level against a measured A/A band, and why per-env comparison across
rows is not valid. An n = 1 env crossing or not crossing at k+287 is inside that noise by construction.

**Correction to what I said before the run:** I told the operator they were watching "the same
recovery." The EPISODE is the same (§3); the RECOVERY is not — this one never reached CLEAR. The
promise should have been the setup, not the ending.

## 5. What this run does NOT measure

`--num-envs 8` drew **1 PARTIAL start** (5 CLEAR, 2 HIDDEN). Every AP-2/AP-3 rate is defined on the
PARTIAL population, so this cell's `success_true_within_horizon 0.000 (0 of 1)`, `false_exit_frac
1.000 (1 of 1)` and `stop[vf_hat] 0.000` are **n = 1 and carry no information** about D4, the stop, or
the AP-3 decision. They are printed because the harness always prints them. Nothing here revises any
number in AP3_CLOSEOUT.

The one figure that is not population-shaped, and is consistent with the cells: `exec/cmd med 0.642`,
`WALL blocked 0.203`, `dir err med 33.67 deg` — the executor paying the walls, as in STEP51.

## 6. On "the framework before giving up on RL"

There is no RL recovery driver to have lost. The AP framework never contained one: **`--driver` has
always been scripted** (`circle, spiral, cue, cue_neg, memory, oracle, planner`), and the AP-3 NO-GO
was the decision **not to train** a Stage-1 policy to replace `memory`/`planner` — not the removal of
one that existed. `AP3_CLOSEOUT` §1.

The RL that IS in this loop, and that ran tonight, is **v5-S `model_399.pt`**: it holds the arm from
step 0 to step 89 (`[phase] control from step 90`), and the OSC takes over for the rest and never
hands back. That is unchanged from every AP cell.

## 7. Reproducing

```bash
cd /mnt/data/isaac_so_arm101
DISPLAY=:0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/ap1_osc.py --outdir <DIR> \
  --checkpoint logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt \
  --num-envs 8 --right-anchor-q -0.7249 2.4940 -2.3962 1.0888 0.7642 -0.2077 \
  --kp 1.0 --wmax 0.12 --leaf-k 3 --supersample 4 --range-barrier 0.05 \
  --mode ap2 --j6 free --amplitude 0.30 --wall-aware --driver memory \
  --ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint \
  --reenter-vf-hat 0.80 --reenter-hold 10 --student-spec student-gate-base-rd1d-diag \
  --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat --seed 12345 \
  --viewer --viewer-env partial --viewer-slow 2.0
```

Add `--dump-envs partial --dump-every 25` for annotated frames + a contact sheet per PARTIAL env; the
AP-3 cells dumped none. Machine note: this fits beside a desktop session (6.1 GB of 8.15 GB VRAM,
MemAvailable was 7.9 GB at launch) — a SECOND Isaac process would not.

## 8. Open, unchanged

The `+0.061` raw of stop headroom from AP3_CLOSEOUT §4. Nothing tonight bears on it.

## 9. The loop, as it actually runs (asked at the end of the session)

One control step, `ap1_osc.py` `--mode ap2`, in execution order:

1. **Read the privileged geometry.** `mdp.camera_target_geometry` gives the target in the camera frame;
   `p_tgt` is that point lifted to the base frame through the measured-q FK chain (:800). `vf_now`
   evaluates the label's own analytic leaf visible fraction on the rendered state (:809).
2. **Render + student.** The wrist camera renders; `v5s_student_adapter` runs the frozen student and
   produces `u, v, z, c_hat`, the LIVE/BRIDGE/PRIOR bearing, the CLAIM flag (c_hat ≥ 0.90 AND ≥ 20 px
   from the border AND FK-clear), the base-frame latch, and — with `vf_hat_diag` — `n_red`,
   `n_fp_hat` and `vf_hat = n_red / n_fp_hat`.
3. **Record the TRUE exit.** `vf_prev >= 0.90` sets `true_exit_step` on every row, always, whatever the
   stop rule is (:826). Success is therefore a statement about the world, not about the stop.
4. **Evaluate the STOP** (:833). `true_vf` = privileged vf ≥ 0.90. `vf_hat` = `vf_hat ∈ [0.90, 1.036]`,
   counted only on CLAIM frames under `--stop-gate claim`, held 10 consecutive steps. On firing:
   `exited = True`, the joint configuration is frozen into `q_hold`, and the latch clock restarts.
5. **Driver picks a heading** (:434). It emits a unit direction in the world tangent basis `(rt, up)`
   built from the target ray. `memory` (D4) solves a 2-D least squares for ∇vf over the last 30
   executed camera displacements and their vf changes, and steers up it, with a stuck rule that turns
   90° if 10 steps produced < 20 % of nominal travel. `planner` re-probes 16 directions × {2, 5} cm
   every 5 steps and reads the result as a gradient weighted by each direction's executable fraction.
6. **Re-enter check** (:870). A stopped env resumes driving if `vf_hat < 0.80` for 10 steps, no claim
   window is open, and budget remains.
7. **Executor** (:887). `amp = 0.30` while driving, `0` when stopped or out of budget. The OSC solves
   one weighted least squares for `qdot` — tangential + radial velocity, analytic pointing at ρ = 0.30
   — then the joint-limit CBF clamps it, and the wall projection removes any component driving a joint
   into its 0.9 bound. Under `--post-stop-hold joint`, a stopped env commands `q_hold` verbatim.

**What is privileged and what is deployable.** The pointing task aims at `p_tgt`, the PRIVILEGED
target, on every step — never at the student's claim. The driver's `vf_prev` is the PRIVILEGED analytic
vf. The only deployable signal in the loop is the STOP, and (for the deliverable) the latch. This is
AP3_CLOSEOUT §5 stated mechanically: "deployable" in the AP-3 tables means a deployable **stop**, not a
deployable driver, and a policy trained on the deployable observation fields is a strictly harder
problem whose ceiling is not any number in that document.

## 10. `--leaf-place ray`: one leaf, on the sightline (code change, UNCOMMITTED)

**Why.** At K = 1 the spec placement almost never occludes: one disc of radius 3–6 cm, 5–15 cm from
the target in a uniformly random direction with a random normal, only blocks when it happens to land
on the camera→target ray. A K = 1 run at 8 envs measured **0 of 8 PARTIAL starts** (`[viewer]
PARTIAL-start envs []`, vf median 1.000 for the whole rollout). Back-solving from K = 3's 3-of-8
affected gives ≈14 % per disc, so a NAMED env — the only env of a 1-env run — is occluded about 1 time
in 7. Asking for "one env, one leaf, target occluded" therefore needs the placement chosen, not drawn.

**What changed.** Two files, neither committed:

* `scripts/rsl_rl/v5s_student_adapter.py` — new `plan_leaf_on_ray(rng, p_cam, radius_m, K, image_size,
  tau_lo, tau_hi, tries=40)`, and `add_render_scene(..., leaf_place="spec"|"ray")`. The draw mirrors
  `occluders.plan_ray_sphere_partial` (z fraction U(0.45, 0.80) of the target's depth, lateral offset
  U(−1.6, 1.6) r on camera x or y, 40 tries) with two differences: acceptance runs the LEAF evaluator
  `occluders.leaf_visible_fraction` — the label's own rule — instead of the sphere's, and the radius is
  the SPEC draw's rather than a fresh one. Only **disc 0** is re-placed; discs 1..K−1 are the spec draw
  untouched. `occluders.py`, the frozen AP-0 spec, is NOT modified.
* `scripts/rsl_rl/ap1_osc.py` — `--leaf-place {spec,ray}`, default `spec`, threaded to
  `add_render_scene`, echoed in the `[ap2]` banner and recorded in `ap1_osc.json`.

**Not the pilot sphere.** That one is re-planted on the render pose's ray in EVERY frame, which is why
the pilot's vf has no viewpoint derivative (STEP30 §3). This is planted once, at reset, then frozen in
the world like every other leaf: only the STARTING configuration is chosen, and d(vf)/d(pose) stays
nonzero. The run below shows it moving.

**Validated before running Isaac.** The function's source was extracted from the file with `ast` and
exercised offline against the perception package (no SimulationApp): **60/60 plans found**, achieved vf
min 0.115 / median 0.560 / max 0.880, **all inside the PARTIAL band [0.10, 0.90]**, normals unit to
1e-12.

**The run** — 1 env, K = 1, `--leaf-place ray`, everything else the AP-3.4 deployable stack, seed 12345:

```
[ap2] driver memory ... K = 1 (ray)
[vf]  batched evaluator vs occluders.leaf_visible_fraction on 1 live configs:
      max|dvf| 0.000e+00, max pixel-count difference 0  PASS
  step   0/450  vf 0.853      <- PARTIAL at take-over, by construction
  step 200/450  vf 0.567      <- the leaf occludes MORE as the camera moves
  step 400/450  vf 0.990      <- driven out from behind it
```

The evaluator cross-check passing on a ray-placed disc is the end-to-end evidence that the placement
reaches the harness's analytic vf, the labels and the stop by the normal route: nothing special-cases
this disc downstream.

**TRAP for whoever uses this next.** A `--leaf-place ray` cell is **not offline-reconstructible**.
`ap3_map.py` and `aggregate_ap31_cue.py` regenerate leaves from `SeedSequence([seed, 4243, env])`
assuming the spec draw; the ray plan consumes extra draws and overrides disc 0, so those
reconstructions will silently disagree. Every existing AP cell is `spec` and unaffected — the branch is
not entered when `leaf_place == "spec"` — but that default has not been re-run and diffed against a
pre-change cell, so "byte-identical" is a reading of the code, not a measurement.

## 11. What the one-env, one-leaf run did

Artifacts: `.../scratchpad/ap_k1_ray/` (`ap1_osc.json`, `ap2.npz`, `per_env.npz`, `adapter.npz`).
102 s wall, exit through the summary path.

**The episode, step by step** (k = steps after take-over at sim step 90):

| k | what |
|---|---|
| reset | the plan puts the leaf on the ray at **vf 0.853** |
| 0 (take-over) | **start_vf 0.296** — the v5-S settle moved the camera and the FIXED leaf now covers 70 % of the target |
| 0–50 | vf falls to **0.236** — the memory driver's first heading is the wrong way |
| 50–175 | vf climbs 0.32 → 0.52 → 0.65 → 0.87 as the gradient estimate takes hold |
| **180** | `true_exit_step` — analytic vf ≥ 0.90, the TRUE exit |
| 193 | claim run reaches 10; **latch engages**, `latch_delay 9` steps after the exit |
| **194** | **the deployable stop fires** — 14 steps after the true exit, on a genuinely clear view |
| 194–359 | held (`amp` 0.0), vf median **0.991**, min 0.980 |

**The stop behaved correctly.** `false_exit_frac 0.0`, `n_false_exit 0`: it never fired on a PARTIAL
view, and when it did fire the view was truly CLEAR. That is the (p) gate doing its job on a single
env at K = 1.

**It is still scored a FAILURE, and correctly so.** The pre-registered horizon is 150 steps and the
recovery took 180, so `success_true_within_horizon 0.000` and `n_success_true 0`; within the full
300-step drive, `success_within_full_drive 1.000`. Deep starts cost time: start_vf 0.296 is a leaf over
70 % of the target, against the K = 3/K = 6 cells' start-vf median of ~0.647.

**`latch after exit 0.000` in the printed line is 0/0, not a failure.** `latch_after_exit_frac` is
`(lae & succ) / succ` (:1163) and `succ` counts in-horizon successes, of which this run has none. The
raw `latched` array shows the latch engaged at k = 193 and held 158 of 360 frames.

### The cross-check that FAILED, and why it is an N = 1 artifact

```
[adapter] arrays (166, 1) vs the ap2 log (360, 1): length FAIL, latched identical FAIL
```

`AdapterSpec`'s owner clears its diagnostic accumulator on a FULL reset, and the test for "full" is
`env_ids is None or env_ids.numel() == self.num_envs` (`v5s_student_adapter.py:511`). The stop calls
`ada.reset(env_ids=ids)` for the envs that stopped — with **`--num-envs 1` that per-env reset IS a full
reset**, so `self._acc = {}` wiped the log at the stop. 360 − 194 = **166**, exactly the rows that
survived.

* **What it cost:** the adapter-derived metrics only — `wouldbe_latch_err_mm_med` is nan and
  `adapter_aligned` is False. The harness noticed and refused to compute them, which is the guard
  working.
* **What it did NOT touch:** the control path. Claim, latch and stop state are indexed tensors
  (`_claim_run`, `latched`, `_hold_steps`), not `_acc`, and every timing in the table above comes from
  `AP2LOG`/`ap2.npz`, which the reset does not touch.
* **Scope:** N = 1 only, or any run where the stop fires for every env on the same step. All the
  128-env AP cells report `length PASS`.

Not fixed here. The fix, if wanted, is to make `_acc` clearing conditional on `env_ids is None` rather
than on the count — but that changes a frozen-adjacent path and no AP cell needs it.
