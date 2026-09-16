# STEP97 — Sprint 1 pre-registration written and committed ALONE; nothing it governs has been computed

**2026-09-16. Branch `dev/hw-mainset`. Two commits, in this order:**
- **`c05ff1171`** — records: STEP95 + STEP96 handoffs, PROJECT_STATE, the cross-tab scripts and report, the Tier 1 runner
  files (corrected gate, original, logs, `run_truevf.sh`), and the Item 3 calibration extraction. Committed first so the
  prereg's citations resolve.
- **`10dbd0e5e`** — **`isaac_so_arm101/SPRINT1_PREREG_2026-09-16.md`, alone.**
  **sha256 `24e69bc98a19c421f0a3b706d8b86bd28ed0d7910063c8f6812cc9f80077f9f3`** (identical on disk and in `HEAD`).
`oscbf-piper-fork/oscbf/dual_arm/dual_config.py` carries a pre-existing modification that is not mine; excluded from both.
No GPU cell, no sweep, no Item 0/1/2 number computed. CPU only.

## 1. What is in the document (five items, each with objective, frozen procedure, decision rule both ways, falsifier)

**Data block (shared):** the seven validation rows; every field named with its file; **pre-stop rows only** (`--post-stop-hold
joint` otherwise floods a bin with one pose); a mandatory same-row alignment check; the latched point reconstructed from
`v5s_student_adapter.py` (`latch_n = 10`, `latch_dr_mm = 10`, base mode; `P_lat(k) = mean(p_est_root[k−9..k])`) with a
mandatory reconstruction check on every latched env.

**Item 0** — minimum usable visibility. e_pos curve (latched PRIMARY, instantaneous SECONDARY), e_max 20 / 30 mm cited from
v5-R, tail reported (p95 governs), 7 vf × 4 range bins, min-count **200 decisions AND 20 episodes with episodes binding**,
every decision not claimed ones, deployable counterpart on vf_hat with the padding read off (bias file cited, not refit),
sub-question (a) upper-gate rejects in the decision rule, (b) inflection with a frozen OLS method labelled exploratory.
Sizing replaces the guess with a computable bound read from the STEP96 records. Cross-pool trap avoided: **41–48 %** never-clear
(validation) cited, not STEP82's 26–37 % (benchmark).

**Item 1** — acceptance-v2. Sweep on **`c_hat`**, not the boolean. **38 candidates**: (a) m-of-10 on the frozen accept, m ∈ 5..9;
(b) window-mean c_hat ≥ {0.70, 0.80, 0.90}; (c) instantaneous T′ ∈ {0.70, 0.80, 0.85}; (d) upper gate ∈ {1.10, 1.20, ∞};
(e) (a)×(d) + (c)×(d). All supersets of v1 by construction, with the superset constraint kept as a **checked assertion**.
**Veto X = false-stop `e_lat` p95 ≤ 30 mm** (pooled across rows) — where Items 0 and 1 couple. Every-row criterion:
ΔA ≥ 0 on all seven rows ∧ circle-row Tango lower bound > 0 ∧ veto. **22345–7 demoted to dev.** Confirmation on
**42345–7** (3 circle cells). Both decision directions, including "no winner → the flicker is upstream in the student, a
retrain question, recorded as a result".

**Item 2** — BEST signal: five deployable candidates, regret = max true vf − true vf at the deployable argmax, freeze rule with
the every-row clause, **falsifier at p90 regret > 0.20**, top-3 store between 0.10 and 0.20; the sim-milestone caveat stated.

**Item 3** — budget rule for DIAGNOSTIC runs only (claims keep 2000). Two-window rule, **K = 3, δ = 0.015**, floor 600,
ceiling 2000; **recorded-not-enforced on Item 4's run** (the first curve it did not calibrate on).

**Item 4** — Tier 2 re-posed: privileged actor (true vf, true bearing, occluder sector; critic unchanged; training seed 30021),
scored on **max true vf** (primary) and **time-in-clear** (secondary), paired vs circle; `correct_stop_at_300` reported and
labelled gate-limited. Both directions: lower bound > 0 licenses Phase D′; ≤ 0 makes the executor/budget the object.

## 2. Hand-back items

**Item 0 bin table:** true vf {0.5–0.6, 0.6–0.7, 0.7–0.8, 0.8–0.85, 0.85–0.9, 0.9–0.95, ≥ 0.95} × `r_true` {0.20–0.30,
0.30–0.40, 0.40–0.50, 0.50–0.65} m = 28 cells; min-count 200 decisions / 20 episodes (episodes binding); fields
`adapter.point_err_mm` (secondary; verified ≡ `‖p_est_root − target_root‖` to 0.04 mm on ALL 24 132 pre-stop rows of one
cell, `src ≠ 0` included — the student runs every decision, `src` is the policy's source, not estimate freshness),
`e_lat = ‖mean(p_est_root[k−9..k]) − target_root‖` (primary), `ap2.vf` (true), `adapter.r_true` (range), `ap2.exited` (stop).

**Item 1 candidate list:** 38, enumerated in §1.4 with the superset proof per family.

**Item 3 calibration table:** `artifacts/sprint1_prereg_2026-09-16/item3_calibration_v2.txt`. Block SE 0.0127 (observed
0.0135–0.0151, = binomial); SE of the two-window difference at K = 3: 0.0104; every (K ≥ 2, δ ≥ 0.010) fires at its floor on
all five flat curves (K = 3 → 600 on all five, forgone gain −0.017 … +0.037); slope blindness at K = 3, δ = 0.015 is
+0.075 over the remaining run. **Five** curves exist now (old-root 0/1, new-root 2/0/1), not four.

**Confirmation seeds 42345–7, evidence unused:** no occurrence in `scripts/`, `tools/`, `artifacts/`, plans or handoffs;
no result directory; none ≡ 30000 (mod 7) — **32345 = 30000 + 7·335 is in the training family**, which is why the brief's
32345–7 were rejected; disjoint from 12345–7 and 22345–7. Still to run before use: `test_ap_scene_disjoint.py` against them.

**GPU needed later, per item:** 0: none. 1 dev: none. 1 confirmation: ≈ 3 min (3 circle cells). 2: none. 3: none.
4: ≈ 3.5 h (one run to 2000 + 3 validation cells). Independently owed: the three true-vf cells (≈ 3 min, `run_truevf.sh`).

## 3. Deviations from the brief, all stated in my review and accepted by "start the work"
Pre-stop rows only (post-stop hold would flood bins); episodes binding in the min-count; **veto X made numeric** as a
localisation bound, not a B count (B is a mandatory report); 41–48 % validation figure replaces the cross-pool 26–37 %;
0.1's "lowering the stop bound changes nothing" written conditionally; latch pinned from code with line numbers; 0.10(b)
given a frozen method and kept out of the decision rule; Item 3 recorded-not-enforced on its first uncalibrated run;
records commit before the prereg commit; 42345–7 instead of 32345–7. One correction to my own review: the `src`-conditioning
concern was **wrong** — verified the estimate is fresh at every decision, so Item 0 conditions on nothing (§Data).

## 4. Next task
Reads `SPRINT1_PREREG_2026-09-16.md` (sha above). Runs, in order: the alignment check and the latch reconstruction check;
Item 0's sizing bound and surface; Item 2 (independent of Items 0/1, zero GPU); Item 1's 38-candidate sweep on the dev pool.
Then STOP and hand back the winner (or "no winner") for the operator's confirmation-cell decision. Nothing in that task
touches the live harness, the benchmark pool, or `first_stop_v1`.
