# USABLE_VIEW_V2 PRE-REGISTRATION — is the `claim`-gated hold, without a visibility band, the right acceptance criterion for reaching?

**Written 2026-09-16 after D2-1a, BEFORE any number it governs is computed (the D2-1a verify-window numbers that motivate it are
descriptive, post-hoc, and cited as such). Branch `dev/hw-mainset`. Committed ALONE; sha256 recorded in the handoff.**

## 0. What motivates this, and what is and is not already known
- **Item 0 rev 3** (`item0_rev3_distinct_scenes.txt`): a `claim`-gated latched estimate is ≤ 20 mm on **99.5–99.8 % of decisions at every
  range**, on 344 distinct scenes — and 70 % of those claim frames are NOT true-clear (vf < 0.90). Accuracy depends on the student's gate,
  not on visibility.
- **D2-1a verify windows** (held pose, exact offline; `d2_1a_2026-09-16/verify_rules_offline.txt`; registered population = 175 contract
  timeouts per arm): `acceptance_v2` verifies 13 (BEST) / 6 (in-place); **`claim`-only hold verifies 79 / 29, with 0 false in 108 fires,
  max `e_ver` 19 mm**; paired BEST − in-place under the claim-only rule Δ +50 scenes, Tango [+0.205, +0.367]. These numbers are POST-HOC
  (the rule was chosen after seeing D2-1a) and on the dev pool; **they motivate this document and do not count as its evidence.**
- Under `first_stop_v1` / `acceptance_v2` a stop at a partial view is a FALSE stop by the 0.90 convention even when the estimate is
  accurate, so the contract's `correct_stop` endpoint **cannot** score this rule. The endpoint here is the estimate's accuracy.

## 1. The candidate (frozen): `usable_view_v2`
`accept = claim ∧ isfinite(vf_hat) ∧ vf_hat ≤ 1.2`, **10 consecutive**; `claim = c_hat ≥ 0.90 ∧ border_px ≥ 20 ∧ fk_clear` unchanged;
delivered estimate = the window mean of `p_est_root` over the 10 firing rows (the latch). It is `acceptance_v2` with the lower visibility
bound removed and the upper (physical-plausibility) bound kept — a **superset** of `acceptance_v2`. (D2-1a showed the upper bound never
binds on a held window; it is kept as the guard the `d_hi∞` lesson demands.)

## 2. Two uses, two tests, one criterion
- **U-verify:** as the D2 verify rule on the held window. Exact offline on any D2 cell (the pose is static). Evidence base: D2-1b (running
  when this was written; its verify windows were not yet examined) and a **confirmation on a fresh pool** (§5).
- **U-stop:** as the SEARCH stop rule in place of `acceptance_v2`. Superset → **offline-exact on the four claim-independent rows** (circle,
  random, hat_W3, hat_W30; the RL rows reported as approximate), by the Sprint 1 §1.2 argument; the superset constraint kept as a checked
  assertion. It fires earlier and at partial views; whether that is good is exactly the question.

## 3. Endpoints (all reported; per row; paired per scene)
- **Primary: `accurate_stop_at_300`** = the rule fires by decision 300 ∧ delivered estimate error `e_stop = ‖P̂ − target_root‖ ≤ 20 mm`
  (v5-R's bar; 30 mm reported beside it). For U-stop this is computed for BOTH `acceptance_v2` and `usable_view_v2` on the same cells, paired.
- **Secondary:** fires; `e_stop` p50 / p95 / **max**; **inaccurate stops** = fires with `e_stop > 30 mm` (count and their `e_stop`,
  `vf_hat`, `c_hat`, true vf); true vf at the stop (privileged, descriptive); stop decision shift vs `acceptance_v2`; for U-verify the same
  on the held windows, both arms.
- **Hard veto (the Sprint 1 lesson, from the start):** inaccurate stops **max ≤ 30 mm and n(> 30 mm) = 0** on every population reported.
  Any candidate that fails it is out regardless of the gain.
- **Regime split (reported):** accurate stops by true-vf band {< 0.5, 0.5–0.7, 0.7–0.9, ≥ 0.9} — what the rule is buying, and where.

## 4. Decision rule, both directions
- U-stop **wins** iff `Δaccurate_stop ≥ 0` on the four exact rows ∧ circle-row Tango lower bound > 0 ∧ pooled Δ ≥ +6/384 (standing rule 7)
  ∧ veto. U-verify **wins** iff on the fresh-pool D2 cells BEST − in-place under the rule has Tango lb > 0 ∧ Δ ≥ +6/384 ∧ veto.
- **Both win** → `usable_view_v2` becomes the acceptance contract for SEARCH and VERIFY (`AP_EPISODE_CONTRACT_usable_view_v2.json`,
  committed alone); `acceptance_v2` remains the registered comparator; the 0.90 convention is retired for the system objective.
- **U-verify wins, U-stop does not** → the rule is adopted for the D2 verify step only; the search keeps `acceptance_v2`; recorded as a result.
- **Neither / veto** → the 0.90 bound is doing real work as a search guard; the D2-1a verify-window numbers were a dev-pool artefact; recorded.
- **Falsifier of the premise:** any inaccurate stop > 100 mm under `usable_view_v2` on a fresh pool — a `claim` frame that is confidently
  wrong is admitted by the rule and only the visibility band would have caught it; reported as the first line.

## 5. Pools and GPU
Sizing: the seven dev rows (U-stop, offline) and the D2-1a/1b dev cells (U-verify, offline) — **0 GPU**. Confirmation: fresh pool
**62345, 62346, 62348** (D2 amendment 1; verify unused, run `test_ap_scene_disjoint.py` first): 3 circle cells with `--best-return best`
and 3 with `inplace` (≈ 15 min) scored under both rules; U-stop additionally needs the live rule check (harness stops == replay on own arrays
except hot-from-row-0) with a `--stop-vf-hat 0` run, 3 cells (≈ 5 min).

## 6. Not in scope of the task that writes this
Any number governed above; the confirmation cells; any change to the live harness beyond the existing `--stop-vf-hat` argument.
