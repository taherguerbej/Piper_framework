# vel15 A/A floor — pre-registration (2026-09-16 23:05, committed alone before the cells)

**Question.** What is the run-to-run noise of a comparator row on the vel15 line? The ±1 stop / 128 scenes (standing rule 7) and the
±2.914 pp / 128 A/A band were measured on 0.15 trajectories; the floor is a property of the render→student path under a trajectory
distribution, and vel15 changes the trajectories. The vel15-RL pre-registration and every later vel15 comparison reference this floor.

**Cells (6, ~8 min GPU, new root `p3_results/vel15_aa_2026-09-16`).** Exact repeats of the six registered vel15 comparator cells (STEP107,
frozen root `vel15_comparators_2026-09-16`): circle and random × seeds 22345/22346/22347, args identical to `run_vel15_comparators.sh`
(`acceptance_v2` live, `--task Isaac-Dual-Piper-Search-v5S-vel15`, no D2). Harness = the current `ap1_osc.py` (`a64e8b50…`); the D2/reach
edits since the originals (`9d9d5164…` and earlier) are all under `if D2:` / `if REACH:` guards, so the search-only path is the same code;
the sweep no-op gate runs first as usual. Physics is bit-identical between repeats; only the perception path differs.

**Readout (fixed now).** Per driver, paired on the same 384 scenes, repeat − original, primary metric A = correct stop at 300 under the live
rule: Δ (count), the 95 % Tango interval, discordant scenes (A flips either way), and stop-timing shifts (k1 differs). Reported as:
- **the vel15 A/A band per driver = the Tango95 half-width in pp** (the analogue of Phase A's ±2.914 pp / 128, here on 384);
- **the single-cell floor = max over the six cells of |ΔA| per 128 scenes** (the analogue of rule 7's ±1 / 128);
- a pooled band over both drivers (12 cell-pairs) as the number a criterion cites when the driver is not the axis.
No decision rule: the band is whatever it is. If either driver's Δ has Tango lb > 0 or ub < 0, that is a drift, not noise — reported as
such, and the vel15-RL comparators are then re-pinned on the repeat AND the original (both kept).

**Not in scope.** No re-scoring of the frozen originals (read only); no third repeat unless the band exceeds ±5 pp.
