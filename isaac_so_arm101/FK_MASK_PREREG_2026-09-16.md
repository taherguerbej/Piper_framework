# FK SIGHTLINE MASK PRE-REGISTRATION — is the self-occlusion guard over-inclusive at `fk_mask_r = 0.04`?

**Written 2026-09-16, BEFORE any radius is evaluated. Branch `dev/hw-mainset`. Committed ALONE; sha256 recorded in the handoff
before any number it governs is computed. The computations are the next task and read this file.**

> **This experiment relaxes a guard that was installed because of a measured failure.** LD-1 (STEP22–24, 2026-09-02): the visibility
> label was blind to the robot's own links and the student learned to claim confidently through its own arm — up to **913 mm** off
> (STEP25). The FK sightline mask (Phase 1b, STEP40, the (j′) secondary withhold) is the inference-time correction. **The primary
> question is whether the guard is over-inclusive; re-admitting the original failure class is a disqualifying outcome regardless of
> the aggregate gain.**

## Authority and scope
- Contract under which everything here is scored: **`acceptance_v2`** (`AP_EPISODE_CONTRACT_acceptance_v2.json`, sha
  `fd7c75cf…26bd`, commit `e0a2b9f13`): `claim ∧ isfinite(vf_hat) ∧ 0.90 ≤ vf_hat ≤ 1.2`, 10 consecutive; `claim = c_hat ≥ 0.90 ∧
  border_px ≥ 20 ∧ fk_clear`; truth in float64. The mask is a conjunct of `claim`, so a changed radius is a **contract revision**
  (`acceptance_v2.1`), adopted only by the path in §6. `first_stop_v1` and `acceptance_v2` results are untouched.
- Standing rules apply (PHASE_B §1, STEP71, STEP95 §4, STEP100): pre-registration before computation; one axis; paired per-scene
  Tango; never pool repeats or pools; report every candidate incl. losers; **the single-run perception floor (≈ ±1 correct stop per
  128 scenes, STEP100) is a minimum effect size, not a rounding note.**
- Evidence base this rests on (cited, not re-derived): STEP99 §2(a) and `followup_reviewers.txt` §2 — true-clear, `c_hat ≥ 0.90`,
  in-band decisions refused **only** by FK: **7,167 decisions / 160 episodes, `e_lat` p50 2.9 / p95 7.3 mm, P(≤ 20) 0.998**
  (accepted frames 6.3 mm); C3 — of refused true-clear frames, FK-only 34 %, border-only 20 %, both 7.6 %; `critic_checks.txt` —
  under `d_hi∞`, a perfect FK gate converts 22 of 129 held-clear timeouts; the critic's r = 0 sizing: **+20 A / +18 B pooled, false-stop
  `e_lat` max 1017 mm, 6 > 30 mm** — the tail exists.

## 1. Why this is OFFLINE-EXACT for four rows, and only approximate for three (verified 2026-09-16)
- **The mask reconstructs bit-exactly** from stored arrays: `release_gate_mask.segments_both_arms(q_left, q_right)` +
  `ray_min_dist(opt_pos_root, opt_pos_root + qapply(opt_quat_w, point_cam), segs).min(1) ≥ r` reproduces the stored `fk_clear` on
  **46,080 / 46,080** rows of `phaseC/validation/circle_seed22345` (`artifacts/sprint1_2026-09-16/fk_reconstruct_check.py`). Any radius
  is therefore computable on every stored decision, and **`ray_min_dist(...).min(1)` is the link-to-sightline distance itself.**
- **`claim` does not enter the pre-stop trajectory of the circle, random, hat_W3 and hat_W30 rows.** The OSC targets the TRUE
  target (`p_tgt` from `p_cam_pre = camera_target_geometry`, `ap1_osc.py:862–867`), the radial gain is 0 (`--range-setpoint` default),
  the circle and random drivers are open-loop, the memory driver reads `vf_hat`/`src`/`dop` (none depends on `claim`). A smaller
  radius refuses less → the rule fires at or before → the trajectory up to the stop is the real one: **exact**, the Item 1 argument.
- **The three RL rows are NOT exact:** the policy observation reads the adapter's fed range `r_out`, which `claim` updates through
  `_last_range` (`v5s_student_adapter.py:724`). They are **reported as approximate and never gated on.**
- The re-enter path reads `_claim_run` but only after a stop; the contract scores the first stop. Post-stop rows are excluded everywhere.

## 2. Family (frozen; 7 candidates + control)
`fk_mask_r ∈ {0.04 (= acceptance_v2, CONTROL), 0.035, 0.030, 0.025, 0.020, 0.015, 0.010, 0 (mask off)}`; everything else
`acceptance_v2` verbatim. Every candidate is a superset of the control (fewer refusals); the superset constraint is kept as a
**checked assertion** relative to the control's own replay (amendment 2 logic; the 12 reset-edge residuals are known).

## 3. Data and reconstruction
The seven validation rows (22345–7; dev pool, already demoted) as in `SPRINT1_PREREG_2026-09-16.md` §Data; per-decision
`fk_clear(r)` recomputed from `per_env.q_left/q_right`, `adapter.opt_pos_root/opt_quat_w/point_cam`; `d_link = ray_min_dist(...).min(1)`
stored per decision. Pre-stop rows only. Truth in float64. The reconstruction check (bit-exact at r = 0.04) is re-run on every cell
before anything else; any mismatch stops the task.

## 4. Endpoints, splits and vetoes (all per candidate, all reported)
- **Primary:** `correct_stop_at_300` under `acceptance_v2` with the candidate mask; ΔA vs the control per row; paired Tango 95 % on
  the circle row.
- **Mandatory splits:**
  (i) **recovered true-clear decisions** (refused at 0.04, admitted at r) by `d_link` regime: **margin-only [0.03, 0.04)**, **near
  [0.02, 0.03)**, **grazing [0.005, 0.02)**, **through-link < 0.005 m** — with `e_lat` p50/p95/max in each;
  (ii) **the failure class** — decisions with `c_hat ≥ 0.90 ∧ border_px ≥ 20` (the student claims) ∧ **true vf < 0.90** ∧ `d_link < 0.04`
  ("the student claims through its own arm"; since STEP24 the AP label `vf` counts links, so this IS the LD-1 class on these cells):
  how many become claimable at r, whether any becomes a STOP, and their `e_lat` p50/p95/max. *The 22 LD-1 dataset frames cannot be
  scored directly — `datasets/p4/pilot_5k_ld1/manifest.csv` carries no joint states — so this class is the operational check.*
- **Hard vetoes (any one fails the candidate):** false-stop `e_lat` **max ≤ 30 mm and n(> 30 mm) = 0** (the `d_hi∞` lesson, amendment
  3 §3); **zero stops re-admitted from the failure class with `e_lat` > 30 mm**; p50/p95 reported beside the max.
- **Every-row criterion:** ΔA ≥ 0 on the **four exact rows** ∧ circle Tango lower bound > 0 ∧ both vetoes ∧ 0 real superset violations.
  If several win, the **largest radius** among them (the smallest relaxation) — not the largest gain — is the candidate; ties by fewer B.
- **Border overlap, reported:** the fraction of each candidate's recovered decisions that are also `border_px < 20` (expected small:
  FK∩border = 7.6 % of refusals; those rows have NaN `vf_hat` and cannot fire anyway).

## 5. Effect floor and confirmation
- **Confirmation pool: 52345, 52346, 52347** (verified 2026-09-16: no occurrence in scripts/tools/artifacts/plans/handoffs; residues
  1/2/3 mod 7 → outside the training family `30000 + 7·i`; disjoint from 12345–7, 22345–7, 42345–7). `test_ap_scene_disjoint.py`
  against the benchmark and against every prior pool before use.
- **Design:** 3 live circle cells at the winning radius (one additive `AdapterSpec` entry, e.g. `student-gate-base-rd1d-diag-fk025`,
  existing specs untouched, no-op gate after). On those cells' OWN arrays: (a) the **live rule check** — live stops == replay of the
  winning rule except hot-from-row-0, 0 label flips; (b) the **paired comparison** — replay the control (r = 0.04) and the winner on
  the same arrays (both exact on the circle row), Tango 95 %.
- **Support = Tango lower bound > 0 AND pooled ΔA ≥ +6 / 384** (twice the ±3/384 single-run perception floor; the offline sizing came
  from different runs than the confirmation) **AND both vetoes on the live cells.**

## 6. Decision rule, both directions
- **A winner confirms** → `acceptance_v2.1` = `acceptance_v2` with the new radius, written as its own contract JSON, committed alone
  with sha; v2 rows may be re-scored under it as a labelled robustness read.
- **No candidate wins, or the winner fails confirmation or a veto** → **the mask is correctly sized at 0.04 on this evidence**; the 22
  FK-recoverable held-clear timeouts are not recoverable without re-admitting self-occlusion; recorded as a result. The border margin
  (live-only) becomes the next geometric lever.
- **Disqualifier, stated again:** a candidate that re-admits any failure-class decision as a stop with `e_lat` > 30 mm is out,
  whatever its ΔA. If the recovered population at the winning radius is dominated by the grazing/through-link regimes rather than
  margin-only, the report says so in the first line — that is a real self-occlusion risk bought for the gain, and it is the
  operator's call, not the rule's.

## 7. Not in scope of the task that writes this
Evaluating any radius; the confirmation cells; the spec entry; any change to the live harness; any change to `acceptance_v2`.

## 8. GPU needed later
Offline sweep: **0**. Confirmation: ≈ 3 min (3 circle cells) + the live rule check on the same cells. Nothing else.
