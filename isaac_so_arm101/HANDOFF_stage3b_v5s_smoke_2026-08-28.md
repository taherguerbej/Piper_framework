# STAGE 3b — `v5-S` wiring COMPLETE, smoke test **BLOCKED ON CHECK 2**

> **SUPERSEDED IN PART by `HANDOFF_stage3c_v5s_residual_2026-08-28.md`. Read that first.**
> Stage 3c isolated the "~9e-03 rad unexplained residual" of §3: it is the tail of the
> reset-teleport PD settling transient (`tau = k_d/k_p` = 0.583 s on `right_joint3`),
> predicted to within 3.0%, and it decays to exactly zero by t = 7 s. It is not a defect.
> **The "peak |q̇| 1.65 rad/s = 11x the deployment clamp" claim below is RETRACTED** — it
> came from `data.joint_vel`, which this repo already documents as reporting a frozen
> non-zero velocity on drive-held joints (`bridge_step_response.py:190`). The position
> measurements below stand. The fix is to start the measurement window at t >= 3 s.

2026-08-28. The searcher is fully wired and trains end-to-end. Check 1 passes cleanly.
**Check 2 fails: the gate's static denominator is not static.** Per the brief the full
run was NOT started and no fix was attempted.

Supersedes the "what remains" list in `HANDOFF_stage3_v5s_2026-08-26.md`; everything in
that document's §2 items 1-6 is now done. Its §3 (env cfg), §4 (cone vs rectangle), §5
(the deviation) and §6 (why hand-eye does not gate this) are unchanged and still
authoritative.

## 1. What landed

| file | status |
|---|---|
| `training/mdp/dual_piper_v5s_rewards.py` | NEW — `camera_align_coarse`, `camera_align_fine` |
| `training/mdp/dual_piper_v5s_obs.py` | EXTENDED — rectangular in-view, `abs_a_j6`, envelope margin / pinned fraction |
| `training/dual_piper_v5s_env_cfg.py` | NEW — `DualPiperV5SEnvCfg` + `_PLAY` |
| `training/mdp/__init__.py` | three new module imports |
| `training/__init__.py` | `Isaac-Dual-Piper-Search-v5S`, `Isaac-Dual-Piper-Search-Play-v5S` |
| `training/agents/rsl_rl_ppo_cfg.py` | `DualPiperV5SPPORunnerCfg` (v5-R's optimiser verbatim) |
| `scripts/analysis/v5s_smoke.py` | NEW — the two pre-registered checks |
| `contract/tests/test_stage0_contract.py` | `EXPECTED_THRESHOLD_SITES` + docstring only |

Verified: actor **23-D**, critic **29-D**, action **6-D**; all 7 reward terms active;
2 iterations x 64 envs completes in ~1 s/iter; **246 tests pass** (contract, perception,
teacher_compat, bridge).

### Deviations from `HANDOFF_stage3_v5s_2026-08-26.md`, both stated at their site

1. **The exogenous right arm slews at 1.5x the deployment clamp** — `RIGHT_MAX_STEP_RAD`
   = 0.0075 rad/step = 0.225 rad/s, per the task brief. This is faster than any right arm
   the deployed bridge can produce, so the disturbance is STRICTLY HARDER than the real
   one. Safe direction, and it does not affect the gate's validity (a ratio of two
   conditions that share the rate), but the gate is conservative rather than
   deployment-faithful. `dual_piper_v5s_env_cfg.py` records this.
2. **`contract/tests/test_stage0_contract.py` was edited**, which the 08-26 handoff asked
   to avoid. Only `EXPECTED_THRESHOLD_SITES` and its docstring, which is the update path
   the test's own failure message prescribes. `HALF_FOV_DEG` (already on disk from the
   paused build) plus `ZED_HALF_FOV_H_DEG` / `ZED_HALF_FOV_V_DEG` are now recorded, with
   a note that the first is the SAME gate hoisted to a constant and the latter two gate
   nothing (one log line in an obs term `obs_groups` never references).

`command_lead` (-1.0, hinge 0.10 rad) is included at v5-R parity. It is in the 08-26
handoff's reward table but not in the task brief's abbreviated list.

## 2. CHECK 1 — sign / direction consistency: **PASS**

Target placed at known bearings in the optical frame, 0.5 m, 256 envs.

| configuration | theta | cos | coarse | fine | cone | in_view | in_rect |
|---|---|---|---|---|---|---|---|
| dead_ahead | 0.00° | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000 | 1.000 |
| h_30deg_side | 30.00° | 0.8660 | 0.8333 | 0.0019 | 0.6858 | 1.000 | 1.000 |
| **v_45deg_down** | 45.00° | 0.7071 | 0.7500 | 0.0001 | 0.3131 | **1.000** | **0.000** |
| h_54deg_inside_cone | 54.00° | 0.5878 | 0.7000 | 0.0000 | 0.0333 | 1.000 | 0.000 |
| h_56deg_outside_cone | 56.00° | 0.5592 | 0.6889 | 0.0000 | 0.0000 | 0.000 | 0.000 |
| h_90deg_side | 90.00° | 0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.000 | 0.000 |
| v_90deg_below | 90.00° | -0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.000 | 0.000 |
| h_135deg_behind_side | 135.00° | -0.7071 | 0.2500 | 0.0000 | 0.0000 | 0.000 | 0.000 |
| behind_180deg | 180.00° | -1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000 | 0.000 |

* Recovered `theta` matches the requested bearing to < 0.01° with < 0.01° spread across
  envs, in both the horizontal and the vertical plane. **Same sign, same convention.**
* `align_coarse` equals `1 - theta/pi` to 1e-4 everywhere and is strictly decreasing in
  `theta`: 1.0000 dead ahead, 0.5000 at 90°, 0.0000 directly behind. It has a non-zero
  gradient at every one of these bearings — including 135° and 180°, where the cone term
  is identically zero. **That is the deviation doing its job, measured.**
* **The two INDEPENDENT geometries agree.** `left_camera_pointing_cone` (which builds
  `forward_w = R e_z` and dots it with the unit ray, and is what the contract test pins)
  versus `camera_target_geometry` (which rotates the ray into the optical frame and reads
  `p_cam[2]`): max absolute gap **3.9e-06** over 256 natural states, and < 1e-5 on every
  constructed configuration. Different arithmetic, same number.
* **The gate's in-view set is exactly a superlevel set of the reward.** Worst
  `align_coarse` in view = 0.7000 > best `align_coarse` out of view = 0.6889. No
  configuration can score higher on reward while failing the gate.

**The `v_45deg_down` row is the cone-vs-rectangle finding, reproduced empirically**: in
view by the pre-registered 55° definition, off the bottom of the real ZED image. It is
logged as `Metrics/v5s/in_rect_frac` and is not rewarded, exactly as decided on 08-26.

## 3. CHECK 2 — static right arm: **FAIL**

90 steps, 256 envs. `q_cmd` = the exogenous command, `q_measured` = the physical joints.

```
condition                           max|dq_cmd|      med      p95      max  >10mrad
STATIC   left a=0 (envelope centre)    0.000e+00   0.0657   0.1701   0.4442    0.996
STATIC   left a=q_norm (hold)          0.000e+00   0.0642   0.1124   0.4442    0.996
MOVING   left a=0 (envelope centre)    6.750e-01   0.6094   0.6835   1.2518    1.000

--- measured from the SETTLED pose at t = 1 s, 60-step window ---
condition                           settled med      p95      max  >10mrad  max|qdot|
STATIC   left a=0 (envelope centre)     1.07e-02 1.00e-01 4.80e-01    0.578   1.65e+00
STATIC   left a=q_norm (hold)           9.19e-03 1.51e-02 6.84e-02    0.418   1.05e+00
MOVING   left a=0 (envelope centre)     4.51e-01 5.44e-01 1.07e+00    1.000   5.00e+00
```

**What works.** `set_motion(False)` freezes the exogenous command **exactly** —
`max |dq_cmd| = 0.000e+00` across every env and every step, in both static conditions.
The evaluation seam itself is correct. `reseed()` also works: the two conditions draw
identical anchors.

**What fails.** The measured right arm keeps moving after it has settled: median
**1.07e-02 rad** over a 2 s window, **57.8% of envs exceed 10 mrad**, and peak joint
velocity reaches **1.65 rad/s** — 11x the 0.15 rad/s deployment clamp, and a settled PD
holding a frozen target should show zero velocity.

**Scale against the gate.** The static arm's settled motion is **2.4% of the moving
arm's at the median and 18.4% at p95**. The bar is >= 0.95, i.e. 5% of headroom, so a
denominator contaminated at that level can move the ratio by an amount comparable to the
thing being measured.

### Mechanism — partly identified, not fully

* **Inter-arm contact explains the TAIL.** Splitting by each env's own closest approach:
  clear envs (d > 0.12 m, 83.2%) drift 1.04e-02 at the median; close envs (16.8%) drift
  3.83e-02, 3.7x worse. Pearson(settled drift, min inter-arm distance) = **-0.317**.
  Commanding the left arm to HOLD instead of slewing to the envelope centre collapses the
  tail — p95 1.00e-01 -> 1.51e-02, max 4.80e-01 -> 6.84e-02, correlation -0.317 -> -0.112.
  This is the known, documented gap: `sample_ground_clear_anchors` screens ground
  clearance and same-arm self-collision and **never** clearance against the other arm.
* **Effort saturation is real but marginal.** Only 0.98% of joint-steps sit at the 25 N·m
  `effort_limit_sim` in the static condition (1.46% among joints that are actually
  moving), though `max |tau|` does reach exactly 25.00 N·m. Not the dominant cause.
* **The ~9e-03 rad median residual survives BOTH controls** and is not explained by
  either mechanism. It is present with the left arm held and with the arms far apart.
  **Unidentified. Do not assume it is contact.**

The drift measured from the RESET POSE (0.44-0.92 rad) is deliberately **not** the
criterion: reset teleports the arm to its anchor and the implicit PD then pulls it to
whatever pose balances gravity. That is a one-off pose offset, flat from step ~4 onward,
and it is not motion. `eval_v5r.py` excludes the first second for the same reason.

## 4. Where to resume

1. **Fix the denominator, then re-run `v5s_smoke.py`.** Ordered by evidence:
   * screen the anchor pool for inter-arm clearance (fixes the measured tail);
   * identify the ~9e-03 rad residual before assuming it is benign — one candidate not
     yet tested is the implicit actuator's behaviour across a `write_joint_state_to_sim`
     teleport with `velocity_limit_sim = 1.5`;
   * `settled_max_abs_vel_rad_s` is the sharpest single diagnostic: a frozen-command arm
     showing 1.65 rad/s is doing something the D2 model does not describe.
2. Then: full train (4096 envs / 1500 iterations / ONE seed, ~45 min) and
   `scripts/rsl_rl/eval_v5s.py`, which does **not exist yet** — deliberately, it is item 8
   of the 08-26 list and is not useful until there is a checkpoint.
3. `.venv/bin/python -u`, always. Raw output: `p05_results/v5s/v5s_smoke.json`.

**Still open from 08-26: the Claude-web feedback was referenced but never pasted.**
