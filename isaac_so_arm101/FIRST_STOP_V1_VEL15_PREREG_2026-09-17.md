# `first_stop_v1` comparator rows on the vel15 line — pre-registration (2026-09-17 00:40, committed alone before the cells)

**Purpose (two, one measurement).** (a) The training comparators for the vel15-RL experiment: `ap_rl_episode.py` pins the Phase-D stop rule
(`0.90 ≤ vf_hat ≤ 1.036`, 10 consecutive = `first_stop_v1`), and its comparators must be measured under the same rule on the same plant.
(b) The replication half of the V-HALT question: the Phase-D negative result (`wd1_wt0` = circle on the validation pool, 156/161/153 vs
161, STEP94) was read against 0.15-plant comparators; these rows are the same comparators on the faithful plant, scene for scene.

**Cells (6, ~8 min GPU, new root `p3_results/first_stop_v1_vel15_2026-09-17`).** circle and random × 22345/22346/22347 — the Phase-D
validation pool — with the args of the frozen validation rows (`phaseC/validation/circle_seed*`, `phaseD/validation_random_support_20260915/
random_seed*`: `--stop-vf-hat-max 1.036`, `--stop-gate claim --stop-rule vf_hat`, hold 10, `reenter 0.80/10`, joint post-stop hold, spec
`student-gate-base-rd1d-diag`) and `--task Isaac-Dual-Piper-Search-v5S-vel15`. Sweep no-op gate first. Harness `a64e8b50…` (STEP111 changed
no code). The `acceptance_v2` rows cannot stand in: the stricter 1.036 gate fires at-or-after, the wrong direction for an exact replay.

**Readout (fixed now).** Per driver: A = correct stop at 300 under the live rule (true vf ≥ 0.90 at `k1−1`, float64), B, C, ever-clear;
paired per-scene Tango 95 % of vel15 − 0.15 under `first_stop_v1` (the plant axis, descriptive); circle − random on vel15 under v1 with its
Tango interval (the driver gap the RL policy must beat); the four registered numbers on one line beside the `acceptance_v2` pair (168 / 140).
The A/A band that applies is STEP110's (±0.99 pp per driver; the rule differs from the band's, stated as a caveat, not re-measured).

**No decision rule** — these are comparators. Two pre-recorded readings: if circle-on-vel15 under v1 lands within the band of 161, the
0.15 negative result's comparator was not plant-limited; if it lands above, the RL policy's bar on the faithful plant is higher than the one
it failed to clear on 0.15, and the replication is read against the new bar, never the old.

**Not in scope.** No RL policy is evaluated here; no re-scoring of any frozen row; the 0.15 rows are read only.
