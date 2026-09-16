# D2-2 amendment 5 — written 2026-09-16 21:25 AFTER the dev-pool veto fired; APPROVED by the operator 22:10 with one edit (clause d); in force for the confirmation only

**Status.** D2-2a (reach window 600, dev pool 22345/6/7) is scored under the registered rule as **NOT closed — veto** (§4 (iii): stop and
report); that decision line stands as printed. This amendment governs the promotion run on the registered pool 62345/62346/62348 (§7) only.
It was written after the veto fired and approved by the operator before the confirmation was launched; the operator's reading: the original
veto conflated two failures under one symptom — a confidently wrong estimate reached with confidence, and a good estimate the arm did not
reach — and the amendment makes the veto test what it names.

## What fired and what it is
The registered veto reads: *"any reach that ends > 10 cm from the true target on a LATCHED env is reported as a first line (a confidently
wrong estimate reached with confidence)"*. It fired on 4 of 293 latched D2 envs (1 of 199 in OFF). Its stated intent did not occur on any
of them — the latch estimate is within 17 mm of the true target on all four (p50 2.7 mm over all latched envs):
- **1 schedule leak** (seed 22345 env 0): the verify counter is not bounded to the 60-row verify window; it fired at k = 1169, inside the
  reach window, and v5-R started with 220 decisions left (446 mm away, 153 mm at the end, still closing at 1.2 mm/decision). Sibling of
  amendment 4. Patch (one line, `ap1_osc.py` verify-fire block): `nf = returning & ~verify_fire & (vfh_run >= stop_hold)` gains
  `& (k <= ap2_steps + D2_RET + D2_SET + D2_VER)` when `--d2-reach` is set. The frozen D2 cells had 790 rows, so the leak could not occur there.
- **3 v5-R failures** (22346 env 105, 22346 env 119, 22347 env 49): targets inside v5-R's training box with 5–20 successful targets within
  5 cm; on all three v5-R commands joint 2 to its lower limit (0.157 rad) while the measured joint stays at 1.9–2.4 rad and moves ≤ 0.1 rad
  per 100 decisions (a blocked joint or a saturated policy mode; the stored arm–arm distance is ≥ 0.05 m, so not the left arm). Env 119 fails
  identically in OFF (same latch, same trajectory). This is v5-R's own failure mode: 3/292 = 1.0 % here vs its in-env 1 − 0.9621 = 3.8 %.

## Proposed re-specification (both directions, before the confirmation)
- (a) **Wrong-estimate veto** (the registered intent, now measurable): a LATCHED env ending > 100 mm whose latch estimate is > 20 mm from
  the true target. Must be 0.
- (b) **Reacher-failure budget:** latched envs with an accurate estimate (≤ 20 mm) ending > 100 mm may not exceed v5-R's own in-env failure
  rate, 3.79 % of the latched envs. Above it, the pipeline's handover degrades the reacher and D2-2 is NOT closed.
- (c) Contact veto (`inter_arm_min` < 0.02 m during any reach) unchanged. Primary, floor, reach-given-latch ≥ 0.90 and the premise falsifier
  unchanged.
- (d) **Operator's edit — hard clause, independent of the budget:** no reacher failure (a latched env with an accurate estimate ending
  > 100 mm) may involve inter-arm contact (`inter_arm_min` < 0.02 m) or a clearance violation (`inter_arm_min` < 0.05 m, the §3 readout
  threshold) during its reach. Must be 0. A budget expressed as a rate would otherwise silently permit a collision while the rate stayed
  under it, and that is not what "v5-R sometimes fails" means.
- **Provenance of the budget:** 3.79 % = 1 − `success_at_3cm` 0.9621, v5-R's documented figure in its own training env (Phase 1b, B1
  reproduction). The allowance inherits that measurement's scope — it is borrowed from a different evaluation, not measured on this
  pipeline; the observed 1.0 % on the dev pool is read against it as comfortable, not as confirmed.
- Scorer: `artifacts/d2_2026-09-16/reach_score_a5.py` (registered scorer + these three lines; the registered `reach_score.py` is also run
  and printed first). Offline reading of D2-2a under (a)–(d): wrong-estimate 0, reacher failures 4 ≤ 11.1, reacher failures with clearance < 0.05 m: 0, contacts 0 → would read CLOSED.
  That reading is NOT a decision; it says only that the confirmation is worth running.

## Order (operator, 22:10)
1. Commit this file alone, then the one-line fire bound (it must land BEFORE the confirmation: it is amendment 4's sibling and caused one of
   the four fires); the runner re-runs the sweep no-op gate, smoke and gate 6.1; 2. `run_d2_2b_confirm.sh` on 62345/62346/62348 (~25 min GPU, ~1.3 GB per cell on disk); 3. the decision is the
   confirmation's registered-scorer line if it passes without a veto, else the a5 line, each labelled as such.
