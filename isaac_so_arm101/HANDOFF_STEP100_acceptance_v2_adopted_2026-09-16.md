# STEP100 — `acceptance_v2` ADOPTED: `stop_vf_hat_max` 1.036 → 1.2, everything else `first_stop_v1`. Operator chose 1.2 over the registered tie-break's ∞ (post-hoc, recorded); the live harness reproduces the offline rule exactly; the perception path — not the physics — is the source of run-to-run noise

**2026-09-16 15:40. Two commits follow this file: records, then `AP_EPISODE_CONTRACT_acceptance_v2.json` ALONE (sha in the commit
message and below). GPU: six circle cells on 42345–7 (`run_live_v2_42345.sh`, 15:33–15:40), launched at the operator's instruction.**

## 1. The adopted rule
`accept = claim ∧ isfinite(vf_hat) ∧ 0.90 ≤ vf_hat ≤ 1.2`, 10 consecutive decisions; `claim = c_hat ≥ 0.90 ∧ border_px ≥ 20 ∧ fk_clear`;
budget 300; truth `s_0 = start_state.vf`, `s_k = ap2.vf[k−1]` compared in **float64**; correct stop iff `s_k ≥ 0.90`.
Governs every future cell and the D2 `usable?` box. **Does not touch any registered `first_stop_v1` result**; the Q1 claim does not transfer.

## 2. Evidence chain (all in the contract JSON)
- Dev pool 22345–7 (demoted): `d_hi1.2` ΔA +11/+10/+13/+15/+11/+13/+12 on the seven rows; circle Tango [+1.25, +5.16]; false-stop `e_lat` max 13 mm (∞: 907).
- **Confirmation** 42345–7 (registered, `d_hi∞`): 162 → 184, [+3.61, +8.60]. Post-hoc `d_hi1.2`: 182, [+3.18, +7.99], B 25, p95 8.4 mm.
- **Live rule check** (`sprint1_live_v2_42345/circle_hi1.2_seed*`): live first-exited == replay of the rule on the live cell's own
  arrays, mismatches 1+2+1 all hot-from-row-0 (live 9 / replay 10), **0 label flips** → REPRODUCED (both 1.2 and ∞). Live A/B/C 181/26/177.
- **Run-to-run noise, localised:** confirmation run vs live run of the same scenes — start states identical, **joint trajectories
  bit-identical (max |Δq| = 0), true vf bit-identical**; student outputs differ (|Δc_hat| ≤ 0.26, |Δvf_hat| ≤ 19.5) → 2–5 stop shifts
  per 128 scenes, 1 label flip in 384. **The render → student path is not bit-reproducible on this GPU; the physics is.** This is the
  A/A floor for any single-run read: ≈ ±1 correct stop per 128 scenes. (Explains memory's "ap2 cells not bit-reproducible".)

## 3. Why 1.2 and not the tie-break's ∞ (operator decision, post-hoc, amendment 3 §3)
Same gain within noise on both pools; ∞'s two dev-pool catastrophic false stops (804/907 mm) fired at `vf_hat` 6.3–9.7 with
`c_hat` ≥ 0.995 — a confidently wrong student that only the `vf_hat` bound catches. 1.2 keeps that guard for ≈ 2 episodes/384.

## 4. What comes next (from STEP99 §4, unchanged)
FK sightline mask `fk_mask_r` (7,167 well-localised true-clear decisions refused; live cells; pre-register); border 20 → 10 px (live);
D2 BEST store = recency-weighted top-3 by `c_hat`; Item 0 re-tabulated on distinct scenes with P(≤ 20) as the far-cell statistic;
the three true-vf memory cells still owed.

## 5. Files
Adopted: `AP_EPISODE_CONTRACT_acceptance_v2.json`. Records: this file, HANDOFF_STEP99, `SPRINT1_PREREG_AMENDMENT_3_2026-09-16.md`,
`artifacts/sprint1_2026-09-16/` (all scripts, logs, outputs incl. `live_v2_compare.py` = rule-vs-noise split; the earlier cross-run
version kept as `live_v2_compare.v1_crossrun.py`), PROJECT_STATE. Results (untracked by convention): `p3_results/sprint1_confirm_42345/`,
`p3_results/sprint1_live_v2_42345/`.
