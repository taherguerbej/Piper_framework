# STEP109 — PIPELINE CLOSED on the vel15 plant: find → remember → return → verify → reach, confirmed on the promotion pool (290 vs 193, +97 scenes [+0.212, +0.298]; the verified return is reacher-grade at 0.970)

**2026-09-16 22:12–22:38. `p3_results/d2_2b_confirm_62345/` (pool 62345/62346/62348, never used for D2-2 before; `ap1_osc.py` sha `a64e8b50…`
= `7664403e4` with the amendment-5 fire bound; sweep no-op gate PASS bit-identical, smoke OK, gate 6.1 PASS). Governed by
`D2_2_REACH_PREREG_2026-09-16.md` (`b60354cc8`) + amendments 1–5; amendment 5 (`15fa081f3`, sha `a9567535…`) approved by the operator at
22:10 with clause (d) and committed before the launch. Runner `run_d2_2b_confirm.sh` (identical to 2a apart from pool and root, diffed);
both scorers run: the registered `reach_score.py` prints VETOED on its old letter, as expected; the governing `reach_score_a5.py` decides.**

## 1. The result
| | latched | reach_success | given latch | by latch type | latch est err p50/max | end err p50 | far (> 100 mm) |
|---|---:|---:|---:|---|---:|---:|---:|
| **D2** | 298/384 (101 via verify) | **290/384** | **0.973** | stop 192/197 = 0.975, **verify 98/101 = 0.970** | 3.0 / 21.5 mm | 5.3 mm | 6 |
| OFF | 198/384 (0 late) | 193/384 | 0.975 | stop 193/198 | 2.3 / 13.8 mm | 4.5 mm | 4 |

- **PRIMARY reach_success paired D2 − OFF: 290 vs 193, Δ +0.253 (+97 scenes), Tango95 [+0.212, +0.298]; discordant 97 = D2-only 97, OFF-only 0.**
- Premise holds (OFF 0.975); D2 given-latch 0.973 ≥ 0.90; Δ ≥ +6; lb > 0.
- **Amendment-5 vetoes: wrong-estimate reaches 0 | reacher failures with an accurate estimate 6 ≤ 11.3 (3.79 % of 298) | reacher failures with
  clearance < 0.05 m 0 | contacts 0.** Late verify fires: 0 (the bound works).
- **DECISION (§4): PIPELINE CLOSED on this plant.** The dev-pool result (D2-2a, 288 vs 197, NOT closed on the old veto's letter) stands as printed.
- The 6 far envs: estimates 0.8–15.4 mm (all accurate); 4 are stop-latched and end at the same error in OFF (v5-R's own failure, arm-independent),
  2 are verify-latched scenes OFF never latched. 6/298 = 2.0 % against v5-R's in-env 3.8 %.

## 2. The three statements for the write-up (operator, 22:10)
1. **The verify-latched rate closes `usable_view_v2`'s original question.** A returned-and-verified partial view delivers a reacher-grade
   estimate at 98/101 = 0.970 (dev pool 92/94 = 0.979) against 0.975 for a full search stop. This is the reach-validated evidence Item 0 could
   only approximate with a localisation proxy, and the number that justifies the D2 module existing.
2. **The decomposition is the useful statement, not the 75 %.** Of the 94 scenes that do not complete (384 − 290), 86 never produced a latch
   and 8 latched but did not reach (dev pool: 91 / 5). The loss is upstream — search, store, return, verify — and the reacher contributes ~2 %.
3. **Two lines, stated once.** The end-to-end number is on the vel15 line (left arm 1.5 rad/s; right arm 0.15, v5-R's training plant; comparators
   circle 168 / random 140). Everything from the AP negative result is on the 0.15 line, frozen at `d2-usable-view-v2-closed-2026-09-16`. Both
   are valid; they are not the same experiment; no number crosses the line.

## 3. What changed in the records
- `AP_EPISODE_CONTRACT_acceptance_v2.json` / `_usable_view_v2.json`: `governs` extended to the reach handover, amendment `reach-handover-d2-2b`
  (`7792627f4`; shas `ab3fcd9d…` / `4200550e…`).
- `HARDWARE_PLAN_AP_PIPELINE_DRAFT_2026-09-16.md` (v0): the event-driven deployment schedule (the sim clock was an experimental control), the
  sim→hardware component map, pre-conditions, gates, measurements, and the experiments still owed before it is final.
- The dev roots `d2_2_reach_2026-09-16`, `d2_2a_reach600_2026-09-16`, `d2_2b_confirm_62345`, `d2_2_live_2026-09-16` are kept as run; nothing
  re-scored. Not yet frozen (tag + manifest + read-only) — the operator's call, as for `d2-v1`.

## 4. Next, in the agreed order
1. **The 25 %** (86 never-latched scenes on the promotion pool): the store rule (single-claim peaks that do not repeat at rest, STEP105 §1) and the
   FK mask over-refusal (42 % of refused true-clear frames, prereg `537ead341` paused) — both measured, both unrun, pre-register next.
2. Parked: right-arm velocity limit 0.15 → 1.5 (own pre-registration: clamp-binds check, primary reach success, overshoot readout; do it before
   the hardware plan's §2 caps are final); U-stop confirmation under vel15; the V-HALT replication question.

## 5. Recordings
`video/d2_2_reach_seed22347_third_and_wrist.mp4` (46 s): timeout → BEST return → verify 4.2 mm → v5-R reach 5.8 mm, one env (STEP108 §6).
