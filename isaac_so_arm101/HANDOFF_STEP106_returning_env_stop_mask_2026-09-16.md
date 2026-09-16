# STEP106 — Item (2): the search-stop counter is masked for RETURNING envs; one-cell check on the vel15 plant — spurious mid-return `exited` 13/58 → 0/58, everything else bit-identical apart from the perception floor

**2026-09-16 19:41–19:46. Patch: 4 lines in `ap1_osc.py` (`new_exit &= ~returning` inside `if D2:`), no-op gate PASS (sweep path), smoke OK.
Check: `d2_1d_stopmask_2026-09-16/best_seed22345` (vel15) vs `d2_1c_vel15_2026-09-16/best_seed22345` (`stopmask_compare.py`).**

| quantity | unmasked (D2-1c) | masked (D2-1d) |
|---|---|---|
| returning envs with a spurious `exited` after decision 300 | **13/58** | **0/58** |
| returning set / reached / `best_k` / `q_best` | — | identical / 57 = 57 / identical / bit-identical |
| verify fires (harness counter) | 7 | 7, 0 envs differ |
| search stops | 4 timing shifts on STOPPED envs (127→136, 273→274, 219→220, 66→65), no stop↔timeout flip | |
| joint trajectories | bit-identical on all envs except those 4 (max 0.06 rad there) | |
| `c_hat` before any stop differs | max |Δ| 0.033 with `q_left` identical → the STEP100 perception floor, not the patch | |

The mask cannot reach the search phase (`returning` is False before decision 300) and the check shows it did not. It removes the side
effects STEP103 §4 named (`exited`/`q_hold` set and the adapter's latch clock reset mid-return). No registered number depends on it.
**Every D2 cell from here runs with the mask**; the frozen 0.15 cells and D2-1c are unaffected and are not re-run.

Next: item (3) U-stop — offline on the seven frozen dev rows (read-only reads; exact on circle/random/hat), then, under the adopted vel15
plant, the new line's own comparators (circle + random, 6 cells) before any new claim; then D2-2 (reach) with its pre-registration.
