# STEP107 — The new line's comparators under the adopted plant: circle 168/384, random 140/384 (vel15, `acceptance_v2`); the jerky driver loses on a plant that follows it

**2026-09-16 19:51–19:59. `p3_results/vel15_comparators_2026-09-16/` (six cells; default-task sweep no-op gate PASS; args identical to the frozen
comparator rows except `--task Isaac-Dual-Piper-Search-v5S-vel15`). Scorer `vel15_comparators_score.py` (one bug fixed before recording: the
0.15 rows were first replayed under 1.036; corrected to 1.2 so both plants are read under `acceptance_v2`).**

| row | plant | A (correct stop @300) | B | C | ever-clear | paired vs 0.15, same scenes, both under `acceptance_v2` |
|---|---|---:|---:|---:|---:|---|
| circle | 0.15 (frozen, replayed under 1.2) | 172 | — | — | 224 | |
| **circle** | **vel15** | **168** | 30 | 186 | 216 | Δ −4, Tango [−0.060, +0.039] — noise |
| random | 0.15 (frozen, replayed under 1.2) | 158 | — | — | 200 | |
| **random** | **vel15** | **140** | 27 | 217 | 174 | **Δ −18, Tango [−0.091, −0.004]** |

- **New-line registered comparator rows (vel15, `acceptance_v2`): circle 168/384, random 140/384; circle − random +7.3 pp [+3.5, +11.4].**
- The random driver (heading resampled every decision) is **worse on vel15**: the 0.15 clamp low-pass-filtered its jerk; the faithful plant
  follows it and the camera sees less (ever-clear 200 → 174). The smooth circle is unchanged within the floor. A plant-faithfulness effect
  worth remembering when a driver is judged: comparators must be re-measured on the plant they are compared on.
- Every 0.15 figure stays frozen; these six cells are the first of the new line and are read only against each other and against future
  vel15 cells.
