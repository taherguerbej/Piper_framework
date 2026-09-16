# FK mask pre-registration — amendment 1 (2026-09-17 00:05, before any radius is evaluated): the sweep moves to the vel15 line

The pre-registration (`FK_MASK_PREREG_2026-09-16.md`, `537ead341`) was written on the 0.15 line and paused (operator, 09-16) before any
radius was computed. The line has since moved to the vel15 plant (STEP105) and the pipeline closed on it (STEP109). Everything in the
pre-registration stands except the following, each stated before any number is computed.

1. **Rows.** The offline sweep runs on the **vel15 line's registered comparator rows**: circle and random × 22345/22346/22347
   (`p3_results/vel15_comparators_2026-09-16`, frozen, `acceptance_v2` live, 168 / 140). Both drivers are open-loop and the §1 argument
   holds unchanged: a smaller radius refuses less → the rule fires at or before → the pre-stop trajectory is the real one → **exact on both
   rows**. The 0.15 rows (circle, random, hat_W3, hat_W30, three RL rows) are out of scope; the "approximate RL rows" clause is moot.
   **Replication set:** the six STEP110 A/A repeats (`p3_results/vel15_aa_2026-09-16`, same scenes, independent perception-path draw) are
   replayed under every candidate as well; the winner must satisfy the every-row criterion on the repeats too. Primary paired Tango on the
   ORIGINAL circle row (the pinned comparator).
2. **Effect floor.** The single-run floor cited in §Authority is now the vel15 figure (STEP110): **0 correct-stop flips / 768 scene-pairs,
   band ±0.50 pp pooled, ±0.99 pp per driver on 384, single-cell floor 0 / 128.** The support rule keeps **pooled ΔA ≥ +6 / 384** as the
   minimum effect (a convention stated in advance; it is now ≥ 3× the pooled band rather than 2× the old floor) — not lowered.
3. **Reconstruction check** re-run first on a vel15 cell (`circle_seed22345` original and its repeat): `fk_clear` must reconstruct bit-exactly
   at r = 0.04 from `per_env.q_left/q_right` and `adapter.opt_pos_root/opt_quat_w/point_cam`; any mismatch stops the task.
4. **Confirmation (§5).** Pool 52345/52346/52347 unchanged (disjointness re-checked before use). **Six live cells, not three: circle ×3 AND
   random ×3** at the winning radius under vel15 (one additive `AdapterSpec` entry `student-gate-base-rd1d-diag-fkNNN` = the diag spec with
   `fk_mask_r` changed, existing specs untouched, sweep no-op gate after). Support = on the circle cells' own arrays, live stops == replay of
   the winning rule except hot-from-row-0, 0 label flips; paired control-vs-winner replay Tango lb > 0 ∧ pooled ΔA ≥ +6 / 384; both vetoes on
   all six live cells; the random cells' winner-vs-control ΔA ≥ 0 (a relaxation that helps circle and hurts random is not adopted).
5. **Consequence of adoption (the RL-experiment clause).** If `acceptance_v2.1` is adopted, the vel15 comparators are **re-pinned under it by
   offline-exact replay on the stored rows** (the allowed direction) and recorded beside 168 / 140; every comparator run after the decision
   (`first_stop_v1`-on-vel15 rows, the vel15-RL comparators) uses the adopted mask. This is why the sweep precedes the RL experiment.
6. **Not changed:** the family (§2), the splits and vetoes (§4), the disqualifier (§6), the "largest radius among winners" tie rule, the
   first-line reporting of the recovered population's `d_link` regime.
