# STEP84 — Session 3 did NOT run: `wd1_wt0_seed2` refused by the env's own start-up check; nothing changed, the scene seed exposed a latent evaluator window defect

**2026-09-14 15:50, `dev/hw-mainset`, plan pins `951ff45a8`, HEAD `31879e43c` + uncommitted STEP82 rev 2 / STEP83 / this. The operator's
`next --execute` at 10:16:36 (`p3_results/phaseD/session_20260914-1016.log`) crashed 22 s after Isaac loaded, before any training iteration.
Grid state: `wd1_wt0 seed2: INCOMPLETE`, `next` blocked until an explicit `restart`. GPU free, nothing running. NO GPU run was launched for this
analysis; everything below is from the logs, the pins, and a CPU reproduction.**

## 1. What changed between Session 2 (ran 3.54 h) and Session 3 (crashed): NOTHING but the seed

| check | result |
|---|---|
| the plan's 337 `source_sha256` pins, re-hashed now | 0 changed (`next` also re-verifies them and ran, so they matched at 10:16 too) |
| any `.py` under `scripts/rsl_rl`, the fork's `tools/`, `oscbf/` newer than Session 2's start (09-13 20:27) | none |
| `git status` on pinned trees | clean (only PROJECT_STATE, `dual_config.py` from 09-12, and untracked handoffs/results) |
| stage-log header diff seed1 vs seed2 (timestamps and Kit log name stripped) | ONLY: `Setting seed: 30007` → `30014`, free RAM 10.4 → 8.6 GB (not a limit), scene-creation 2.2 → 2.7 s |
| `[xcheck a]` FK / Jacobian cross-check | identical to seeds 0/1: `3.886e-16 / 1.876e-10 / 2.869e-10 PASS` |
| kernel log | no OOM, no Xid; the `SIGKILL` in the launcher traceback is the launcher killing its child after the Python exception (the STEP51 no-`os._exit` Isaac hang), not an external kill |

So the failure is deterministic in the training seed: `training_seed 2` → `scene_seed 30000 + 7·2 = 30014`, and the initial 128-scene draw is
seed-determined (STEP78: 128/128 identical). **A plain `restart wd1_wt0_seed2` reproduces the crash.**

## 2. Why it does not start: `_validate_vf_evaluator` (`ap_rl_env.py:188-202`) raised `vf evaluator mismatch 0.0 26706`

The check runs once in `APRecoverVecEnv.__init__`, on the first draw, and compares on every env the batched torch evaluator
(`ap1_common.vf_perenv` / `_vf_core`, the one the reward and the stop score with) against the label's numpy reference
(`occluders.leaf_visible_fraction` → `synthetic.visible_fraction_from_depth` / `_footprint_px`), demanding `|Δvf| < 1e-12` AND exact pixel
counts. `dmax = 0.0` = the visible FRACTIONS agree exactly on all 128 envs; `nmax = 26706` = one env's pixel COUNT (n_visible or
n_footprint; which one is not in the log) differs by 26,706 px. Which env it is needs a 30-s Isaac construction on seed 30014 and was NOT run.

**Mechanism (verified on CPU, `ap1_common` vs `occluders` with no leaves):**

- numpy `_footprint_px` counts on a grid anchored on the IMAGE: `[min(0, u0−ru−2), max(W, u0+ru+2))` clamped to `[−512, 224+512)` (same in v).
- torch `_vf_core` counts on a window anchored on the PROJECTED CUBE CORNER: start `floor(min cu) − 1`, side = the corner span, then
  **capped at `2·PAD + max(W, H) = 1248` px** (`S = min(S, ...)`, `ap1_common.py:186`). The footprint / image masks inside are the numpy box, but
  a pixel the window never visits is never counted.
- When the corner span exceeds 1248 px AND the min corner sits far left/above the numpy box, the truncated window misses part or all of the
  box, and the torch counts are LOWER (never higher) than the reference. The span exceeds the cap only with the target within ~3 cm of the
  lens (on-axis: z < 0.030 m, i.e. 5 mm from the sphere surface) or a few cm off-axis at that range: a cube corner at cz ≈ 5 mm projects
  thousands of px out.

CPU table (camera-frame target, metres; `torch` = `vf_perenv(CAM1, float64)`, `numpy` = `leaf_visible_fraction`):

| pose | corner span px | window start | torch (vf, nv, nf) | numpy (vf, nv, nf) |
|---|---|---|---|---|
| (0, 0, 0.50) | 13 | 106 | 1.0, 52, 52 | same |
| (0, 0, 0.04) | 289 | −32 | 0.9739, 14320, 14704 | same |
| (0.05, 0.02, 0.035) | 610 | 146 | 0.085, 3805, 44765 | same |
| (0.10, 0, 0.03) | 2025 (> cap) | 227 | 0.0, 0, 82016 | same — window still covers the box |
| **(−0.08, 0.03, 0.03)** | **1714 (> cap)** | **−1685** | **0.0, 0, 19923** | **0.0001, 9, 103632 — MISMATCH** |
| (0.02, 0.01, 0.028) | 1429 (> cap) | −32 | 0.0744, 13675, 183829 | same |

So the STEP49 tiling fixed the OOM in this regime, not the window ANCHORING; the mismatch is the anchoring, and it needs both the cap and an
off-box start. Seeds 30000 / 30007 and the validation seeds 22345–7 (the confirm chain, the STEP78/79 smokes) never drew such a start; 30014 does.

**Is it new to seed 2? No.** The registered k1_mixed rows already record the regime: `vf_window_max_px 4992` (= the cap at x4 supersampling) in
3 of the 9 circle/memory/oracle `ap1_osc.json` rows, 1766 in 3 more. Those rows, and seeds 0/1's 29 k episodes each, drove through it with the
same evaluator; only the START-UP check is strict, and it only sees the first draw. In the regime the torch evaluator can only UNDER-count, at
poses where the target is ≲ 3 cm from the lens and mostly outside the image (vf ≈ 0), where no stop can satisfy `vf_hat ∈ [0.90, 1.036]`. My
reading is that no registered bucket is affected; that is an argument from the geometry, NOT a measurement (see §4).

## 3. Why the fix is a protocol decision, not a patch

`ap1_common.py` and `ap_rl_env.py` are both in the plan's `source_sha256`. The launcher "re-verifies every pinned file before touching anything;
a change is a hard refusal" and `prepare` "refuses an existing root or a dirty pinned tree". So ANY route (fix the window, or relax the check)
means: edit → `run_phasec_confirm.sh` + `test_ap_rl_action.py` on the validation seeds → commit → the plan at `951ff45a8` is invalid → re-prepare
into a NEW root, and how the two COMPLETE stages (`wd1_wt0_seed0/1`, trained under the old pins) carry over is not something the launcher
does — it is the operator's call (carry them with the amendment recorded, or retrain them under the new pins, ≈ 7.6 h).

Routes, with my recommendation first:

1. **Fix the window anchoring in `_vf_core`** (recommended): clip the torch window to the numpy grid, start `max(floor(min cu)−1, −PAD)`, end
   `min(ceil(max cu)+1, W+PAD)` (same in v). The clipped window is at most 1248 wide, so the cap never truncates again, and it is bit-identical
   wherever the old window was not truncated (pixels below −PAD were never inside `in_fp`/`in_img`). The check stays strict. Verification
   before re-pinning: the CPU table above (mismatch row → equal), the confirm chain, AND a re-score of the registered circle/memory/oracle rows
   with the fixed evaluator to show the registered numbers are unchanged (if the rows carry the per-decision poses; else the no-op gate
   `stage0_noop_gate.py` vs `ap31/radial/bitid_default_seed12345` is the available bit-identity check).
2. **Relax the check** to skip poses whose corner span exceeds the cap: smaller diff, but it leaves a known under-count on the reward/stop path
   and weakens the only self-check that caught it. Not recommended.
3. **Skip seed 2** / re-map to another training seed: forbidden by PHASE_B §1.2 + §8 (seeds fixed, order fixed) without an amendment; and the
   regime would still be in the pool for every other seed at some draw.

## 4. Retractions / precision on the earlier reading (10:11 session, not in a handoff until now)

- "In the crashed draw the fractions agreed (both ≈ 0) and only the footprint count differed" — `dmax = 0.0` says the fractions agreed EXACTLY;
  whether the 26,706 is `n_visible` or `n_footprint` is NOT in the log (the check takes the max over both). Left open.
- "no registered bucket is affected" is a geometric argument, not measured. Route 1's re-score is the measurement.
- STEP83's "Next = Session 3, `next` → wd1_wt0_seed2" stands as the protocol, but it cannot run until the decision in §3 is taken.

## 5. State

- Grid `p3_results/phaseD/grid_e0`: `wd1_wt0` seed0 COMPLETE, seed1 COMPLETE, **seed2 INCOMPLETE**, all else NOT_STARTED; `next` blocked.
- Uncommitted: STEP82 rev 2, STEP83, this handoff, PROJECT_STATE; the 09-12 Phase E fork files (`ap_coupled.py` etc., `dual_config.py`) predate the
  grid and are unrelated.
- Owed unchanged: the §6.1 readout before the first `validate`.
- **Next action (operator):** choose route 1 / 2 and how seeds 0/1 carry over; then I implement, run the CPU repro + confirm chain, and hand back
  the commit + `prepare` commands. Optional diagnostic first (30 s, GPU): construct the env on seed 30014 and print the offending env's
  `(vf, nv, nf)` pairs — I can write that script; it is not needed for the fix.
