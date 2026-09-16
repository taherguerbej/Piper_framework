# D2-2 PRE-REGISTRATION — REACH from the verified view: closing the pipeline (find → remember → return → verify → reach)

**Written 2026-09-16 ~20:00, BEFORE the reach phase is built and before any cell; while the new line's comparators (circle/random under vel15)
are still running and unread. Committed alone. Plant: `Isaac-Dual-Piper-Search-v5S-vel15` (STEP105). Harness: `ap1_osc.py` at `ee3183551`
(stop mask in) + the additions below, each behind a flag, sweep no-op gate after.**

## 0. What is being closed
Phase 1b (STEP40/41, sim-v1) proved the last verb in isolation: once the searcher's latch fires, v5-R (`model_1499.pt`) reaches the latched point
128/128 with 2.4–2.9 mm end error and `success_at_3cm` 0.96 on its own benchmark. D2 (STEP101/102) proved the middle verbs: timeouts return to
BEST and re-verify under `usable_view_v2` at ≤ 20 mm with 0 false accepts. **D2-2 connects them on one plant and measures the whole chain on
384 scenes: how many episodes end with the right gripper within 3 cm of the true target, with and without the D2 layer.**

## 1. Frozen mechanism (`ap1_osc.py`, `--d2-reach CKPT`, off by default)
- Env additions when the flag is set (before construction): v5-R's right-arm action term (`J5ClippedNormalisedJointPositionActionCfg`, verbatim
  from `v5s_phase1b.py`), v5-R's `reacher` observation group and the `estimate` group with `LatchedEstimator` (both verbatim from
  `v5s_phase1b.py`; `LatchedEstimator` reads `adapter.latched` / `adapter.latched_point_root`). The v5-S/OSC search path reads none of them.
- **Right arm** (all phases before the latch): held at REST through v5-R's term with `right.q_norm(REST)` — Phase 1b's own hold construction —
  so the search geometry is that of every D2 cell. **Gate 6.1 checks it** (§6).
- **Left arm**: D2 verbatim — circle search 300 under `acceptance_v2` (1.2), `--best-return best`: return 400 ramped 0.005 → settle 30 →
  verify 60 under `usable_view_v2` (`--d2-verify-vf-hat-lo 0.0`), stop mask on. Comparator arm `--best-return off`.
- **The latch = the D2 acceptance, written into the adapter's latch fields:** at a search STOP (acceptance_v2 fires at decision k) and at a
  VERIFY fire (usable_view_v2 completes 10 on the held pose), set `adapter.latched[i] = True` and `adapter.latched_point_root[i]` = the window
  mean of `p_est_root` over the 10 firing rows (the D2 delivered estimate). `LatchedEstimator` then feeds v5-R that point with staleness 0.
  Timeouts that do not verify (and, in the comparator arm, every timeout) never latch → the estimator stays at the box centre → v5-R's
  cold-start regime; their reach is scored as failure (Phase 1b's own rule: success only after the latch).
- **Reach phase (300 decisions after the verify window; total rows 300 + 400 + 30 + 60 + 300 = 1090, `--ap2-post` replaced):** the left arm holds
  its pose (stopped envs hold their stop pose, returned envs hold BEST); the right arm runs `a_right = v5r(obs["reacher"])` for latched envs, REST
  otherwise. Per decision: `err = ‖link6_origin − true target‖`; **success = 30 consecutive decisions with err < 0.03 m, only after the latch**
  (`success_at_3cm`, Phase 1b verbatim); `reached_at`, `err_at_reached`, end error, `inter_arm_min` over the reach, logged per env.
- Nothing else changes: same BASE/AP2 strings, seeds 22345/22346/22347, 128 envs, leaf K = 1, adapter spec `student-gate-base-rd1d-diag`.

## 2. Population and arms (one axis)
Validation pool 22345–7, 384 scenes. **Arm D2 = `--d2-reach --best-return best`; arm OFF = `--d2-reach --best-return off`.** The search phase
is identical between arms up to the perception floor; the axis is the D2 layer (return + re-verify → latch) on the timeouts.

## 3. Endpoints (per scene; paired D2 − OFF; Tango 95 %)
- **Primary: `reach_success`** over ALL 384 scenes (success_at_3cm as defined). Expected structure: stopped envs succeed in both arms; the
  difference is the timeouts D2 converts × v5-R's success rate on them.
- **Secondary:** latched count per arm (search stops + verified returns); **reach success conditional on latch** per arm (Phase 1b's own figure
  is 128/128 — a drop below ~0.95 on the D2 latches means the D2 estimate is not reacher-grade in a way `e_ver` did not show); `err_at_reached`
  and end error p50 / p95 / **max**; `e_lat` of the delivered estimate vs true (the D2 verify figure) beside the reach error — the two must
  agree in scale; **collisions**: `inter_arm_min` < 0.05 m during the reach, count; reach time p50.
- **Hard vetoes:** any reach that ends > 10 cm from the true target on a LATCHED env is reported as a first line (a confidently wrong estimate
  reached with confidence); `inter_arm_min` < 0.02 m during any reach (contact) is a first line.

## 4. Decision rule, both directions
- **Pipeline closed** iff paired `reach_success` D2 − OFF has Tango lb > 0 ∧ Δ ≥ +6/384 ∧ reach-success-given-latch ≥ 0.90 in the D2 arm ∧ no
  veto. Then the complete chain is demonstrated in sim on this plant; the D2 contracts' `governs` are extended to the reach handover, and the
  next document is the hardware plan.
- **Not closed:** (i) latches rise but reach-given-latch < 0.90 → the D2 estimate is not reacher-grade (return to Item 0's PRIMARY definition and
  the reacher's frame/latency); (ii) reach-given-latch ≥ 0.90 but Δ below the floor → the D2 layer converts too few timeouts on this plant (the
  store rule, STEP105 §1); (iii) a veto → stop and report.
- **Falsifier of the premise:** if OFF's reach-given-latch is itself < 0.90 on this plant, Phase 1b's reach does not transfer to vel15 and D2-2
  cannot be read until that is understood.

## 5. Gates before any cell (§6 of the D2 prereg pattern)
6.1 with `--d2-reach --best-return off` and the reach phase disabled (`--d2-reach-steps 0`), the LEFT arm's joint trajectory over the search
and the RIGHT arm's must equal the corresponding D2-1c cell's to the perception floor (left) and to ≤ 0.01 rad (right, the hold construction
changed) — the flag must not alter the search. 6.2 the sweep no-op gate PASS. 6.3 the search-phase stops == replay on own arrays (as before).
6.4 smoke N = 8 with a short schedule: at least one env latches and v5-R moves.

## 6. GPU
Smoke ≈ 1 min; gate 6.1 one cell ≈ 2 min; 6 cells × ~1090 rows ≈ 3 min each ≈ 20 min. Promotion to a claim (later): fresh pool 62345/62346/62348.

## 7. Not in scope of the task that writes this
The build; any cell; U-stop (kept ready, not run); the hardware plan.
