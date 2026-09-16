# D2-1c PRE-REGISTRATION — the plant fix: left-arm `velocity_limit_sim` 0.15 → 1.5 (`Isaac-Dual-Piper-Search-v5S-vel15`), one field, D2-1b re-run into a new root

**Written 2026-09-16 after the d2-v1 freeze (tag `d2-usable-view-v2-closed-2026-09-16`), BEFORE any cell. Committed alone. The frozen
roots are read-only and are the comparators; nothing is re-run in place.**

## 1. The mechanism, and why it is a plant item
`DualPiperV5SEnvCfg` sets `robot.actuators["left_arm"].velocity_limit_sim = 0.15` (rad/s) on an IMPLICIT actuator. The env config's own
docstring (Stage 1g/3f) records the consequence: *the actuator cannot generate the corrective velocity a joint-limit violation needs, so the
limit stops being enforced — `left_joint4` creeping through its hard limit, PD error growing unbounded.* STEP101 §3 measured exactly that
in D2: joint 4 tracks at **0.0048 rad/decision = 0.15 rad/s ÷ 30 Hz** (the actuator clamp, not the bridge), leaves the envelope on 30/128
envs during the search, and beyond ~1.6 rad moves AWAY from an in-envelope command to ±2.6 rad. **STEP101's "gravity beats the PD" was the
right observation with the wrong cause; the cause is the velocity clamp on the corrective term.** Retracted here.
`DualPiperV5SVel15EnvCfg` (Stage 3f, registered as `Isaac-Dual-Piper-Search-v5S-vel15`) changes exactly that field to 1.5. The OSC's COMMAND
cap `QDOT_MAX = 0.15 rad/s` (= the deployment bridge's `qdot_max`) is untouched, so the commanded search rate is identical; only the plant's
ability to follow and to correct changes. Stage 3f (RL training, |a| = 1 pinned on the envelope) found the change halves violation depth
without removing it — a different regime; no prediction is borrowed from it.

## 2. Frozen design: ONE axis
D2-1b verbatim (`run_d2_1b.sh`: circle, `acceptance_v2` search stop with `--stop-vf-hat-max 1.2`, `--best-return {best,inplace}`, return 400
ramped 0.005, settle 30, verify 60, seeds 22345/22346/22347, 128 envs) with **`--task Isaac-Dual-Piper-Search-v5S-vel15`** and nothing else
changed. Harness = the frozen `ap1_osc.py` at `36b9d7917` (no stop-mask patch yet — that is item (2), applied afterwards on its own axis).
Root: `p3_results/d2_1c_vel15_2026-09-16`. Scenes are identical to the frozen D2-1b cells (same seeds, deterministic start states), so every
endpoint is **paired per scene against the frozen `d2_1b_2026-09-16`**.
Gate: the default-task sweep no-op gate is re-run first (the harness is unchanged, it must PASS); a vel15 sweep is NOT expected to be
bit-identical to the 0.15 reference (the plant changed) and is not a gate.

## 3. Endpoints (per arm; paired vs frozen D2-1b; Tango 95 % where binary)
- **Primary (plant): `return_reached`** on the TIMEOUT population (frozen: 104/175 best-arm). Paired on scenes that time out under BOTH plants.
- **Search-phase integrity:** joint-4 outside the envelope by > 0.05 rad at any search decision (frozen: 30/128 per cell); search A/B/C counts
  vs frozen (175 timeouts, 12–14 A of the timeouts' complement …) — the plant may change the search outcome itself; reported, and read against
  the ±1/128 floor.
- **Downstream:** verified-and-accurate under `acceptance_v2` (frozen 13 vs 6) and under `usable_view_v2` (frozen 79 vs 29; ≤ 20 mm); vetoes
  **max `e_ver` ≤ 30 mm, 0 inaccurate** on every population.
- **Mechanics descriptives:** |dq| at return end p50/p95; camera displacement; joint-4 residual dominance.

## 4. Decision rule, both directions
- **Adopt** (`vel15` becomes the D2 plant; task id written into the D2 contracts' `known_limits`): reached fraction rises with paired Tango
  lb > 0 and Δ ≥ +6/384 ∧ joint-4 excursions fall ∧ no new inaccurate verify ∧ the search A count moves by ≤ the floor (±3/384) — the plant
  fix must not silently change the search.
- **Do not adopt:** reached fraction does not rise, or a veto fails, or the search outcome moves by more than the floor (then the plant change
  is a new line, not a fix, and the joint-4 question moves to the PD gains / effort limit — a separate pre-registration).
- **Falsifier of the mechanism:** joint 4 still leaves the envelope on ≥ 20/128 envs under 1.5 → the velocity clamp was not the (only) cause;
  Stage 3f's "halves but does not remove" would then be the reading here too.

## 5. GPU
6 cells ≈ 13 min + the default no-op gate ≈ 80 s.
