# Pre-registration of the Phase A cells — written BEFORE any cell ran

2026-09-13, `dev/hw-mainset`, before `run_phasea_cells.sh` was first invoked. Fixes the bars of
`AP_PHASE_A_DESIGN_2026-09-12.md` §3.3 / §4 and the operator decisions the cells need. Values marked
"recommended, not confirmed" were proposed in HANDOFF_STEP73 §7 and not objected to when the operator said
to keep going; if the operator overrides one, the override applies only to cells not yet scored.

## A4 — deployable tangent frame (circle × seeds 12345/12346/12347, `--target-source student`)

| bar | statistic | rule |
|---|---|---|
| 1 direction | angle between `dir_true_w` and `dir_student_w` (frame.npz) on driving rows, **LIVE rows only** (`src == 0`) | p95 ≤ 6.0° |
| 1b | the same on BRIDGE and PRIOR rows | reported (p50, p95), not gated |
| 2 displacement | median ‖`dop`‖ per driving row, student cells / true cells | reported |
| 3 activity | mean `cbf_env`, mean `wall_exec ratio`, mean `n_walls`, student − true | reported |
| 4 outcome | paired correct-stop@300 and true-CLEAR@300, student − true, 384 scenes, Tango 95 % | **non-inferiority margin M = 3 pp** (recommended, not confirmed; ≈ the k1_direct A/A band ±2.91 pp) |

**Adopt iff** bar 1 passes AND bar 4's Tango lower limit on correct-stop@300 is above −M. If adopted, memory and
oracle are re-run under the student frame (`a4adopt`) and become the comparators; A2 and A5 then run under the
student frame. If not adopted, A2 and A5 run under the true frame and the privileged-pointing caveat stays.

## A2 — A/A on `k1_mixed` (memory, seed 12345, 3 repeats)

Read-out: the three pairwise Tango intervals on correct-stop@300 (never pooled; `--allow-repeats` prints the
pooling check), the per-scene flip probability upper bound (`zero_event_upper_bound` if 0 flips), and the
array-level differences (`vf`, `p_cam`, `true_exit_step`) as STEP71 §4.1 reported them. No bar: this is the
band every later comparison on this pool is read against.

## A5 — random-direction driver (seeds 12345/12346/12347)

Read-out: paired Tango on correct-stop@300 and true-CLEAR@300 against circle (same seeds, same frame) and
against memory; the row is the convention comparator (LITERATURE_AP §3A). Pre-declared expectation, not a bar:
random-direction scores at or below the circle (a persistent sweep). If it scores above the circle, G1
("RL must beat BOTH") already covers it; nothing is re-chosen.

## Live-loop equivalence of RL_AP_OBS_SPEC_V1

The first `--log-obs-v1` cell is the acceptance run for A1: `test_obs_v1_equivalence.py` on that cell must
report `obs_v1.npz present: live-loop equivalence PASS` and `stop_run_mismatch == 0`, `stop_run_checked == True`.

## Not decided here

O1 (`FRAME_STACK` 4 vs 1), O3 (`--r-sum` for F2), and the F2 escalation are the operator's; none is needed by
these cells.
