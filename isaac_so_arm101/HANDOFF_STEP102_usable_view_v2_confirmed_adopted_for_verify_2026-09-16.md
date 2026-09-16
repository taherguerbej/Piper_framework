# STEP102 — `usable_view_v2` CONFIRMED on the fresh pool (BEST 83 vs in-place 35 accurate ≤ 20 mm, 0 inaccurate, Tango lb +0.186) and ADOPTED for the D2 verify step

**2026-09-16 17:11–17:27, at the operator's instruction ("run the U-verify confirmation on the fresh pool"). 6 cells on 62345 / 62346 / 62348
(`artifacts/d2_2026-09-16/run_d2_confirm.sh`), sweep no-op gate PASS, smoke OK, all cells exit 0. Results `p3_results/d2_confirm_62345/`.**

- Disjointness PASS ×3 (vs benchmark 12345–7, dev pool 22345–7, 42345–7); best/inplace share scenes per seed; §6.2/§6.3 gates PASS (4 reset-edge).
- **`usable_view_v2` (pre-registered `c63c200d8`): BEST 83 / in-place 35 accurate ≤ 20 mm of 181 timeouts each; 0 inaccurate > 30 mm in 118
  fires; max 18.9 / 15.4 mm; Δ +48, Tango [+0.186, +0.345], 66 discordant; veto OK → criterion (lb > 0 ∧ Δ ≥ +6 ∧ veto) SATISFIED.** Effect
  replicates the dev-pool sizing (79 vs 29, +50, lb +0.205) — no winner's-curse shrinkage. Accurate stops by true-vf band (BEST): 12 / 25 / 37 / 9
  — 74 of 83 below the 0.90 convention. The > 100 mm premise falsifier did not fire.
- Registered `acceptance_v2` on the same cells: 12 vs 8, [−0.023, +0.071] — not supported, as on the dev pool.
- Reached BEST 113/181 (62 %) — the joint-4 plant cap (STEP101 §3), unchanged.
- **Adopted per the decision rule (U-verify wins; U-stop untested): `AP_EPISODE_CONTRACT_usable_view_v2.json`, scope = the D2 verify step;
  the search keeps `acceptance_v2`.** Committed alone; sha in the commit.

**Next:** U-stop offline sizing on the seven dev rows (CPU); if it wins, its fresh-pool confirmation (live rule check with `--stop-vf-hat 0`);
D2-2 = reach from the verified views (`v5s_phase1b.py`, `LatchedEstimator` fed the delivered estimate), endpoint `success_at_3cm`;
joint-4 plant fix. The scorer's final label "on the dev pool (sizing)" is hard-coded and wrong on this run — cosmetic, noted.
