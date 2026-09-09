# STAGE-0 PRE-REGISTRATION — RL Active Perception, direct-start RECOVER baselines

**Written 2026-09-09 BEFORE any baseline cell ran** (standing rule). Operator decisions verbatim; cell
list and readouts fixed here. `dev/hw-mainset`. NO RL training.

## Pinned by the operator

```
ray training band:      0.20 <= vf < 0.90
ray stress band:        0.10 <= vf < 0.20           evaluation only, kept not discarded
episode horizon:        300 RECOVER steps
report:                 success@150 (speed), success@300 (recovery), time-to-CLEAR med/p90
right arm:              q_right_cmd bitwise constant; q_right measured logged;
                        max drift > 0.01 rad -> Stage-0 failure / investigate
official baseline:      128 envs x 3 seeds (12345, 12346, 12347)
debug/demo:             N = 1
terminating stop:       the frozen (p) rule ONLY; the 3-claim detector is logged, never terminates
```

## The stack (every cell)

`ap1_osc.py --mode ap2 --reset-mode direct --leaf-k 1 --leaf-place ray --ray-band train`
`--right-anchor-q REST --right-anchor-cmd -0.7253 2.3935 -2.4704 1.0927 0.7608 -0.2077`
`--kp 1.0 --wmax 0.12 --supersample 4 --range-barrier 0.05 --j6 free --amplitude 0.30 --wall-aware`
`--ap2-steps 300 --ap2-horizon 150 --ap2-post 60 --post-stop-hold joint --reenter-vf-hat 0.80 --reenter-hold 10`
`--student-spec student-gate-base-rd1d-diag --stop-gate claim --stop-vf-hat-max 1.036 --stop-rule vf_hat`
Validity (item 4): clearance ≥ 0.08 m, range ∈ [0.15, 0.80] m, exec bar 0.5, max 20 re-resets.

## Cells — ONE axis: the driver

| cell | `--driver` | seeds | information it reads |
|---|---|---|---|
| `circle` | circle | 3 | nothing (blind orbit) |
| `memory` | memory | 3 | privileged vf + executed displacement (D4) |
| `oracle` | oracle | 3 | the EPISODE'S ACTUAL leaves through the label evaluator at probe poses (D5) |
| `aa_memory` | memory, seed 12345 repeated | 2 extra | the A/A band: the same cell run three times |

Per-cell launch dirs under `p3_results/stage0/k1_direct/<cell>_seed<S>`; the A/A repeats under
`aa_memory_seed12345_rep{1,2}`. One Isaac process at a time.

## Readouts per driver (pooled over 3 seeds, PARTIAL starts only = every accepted start by construction)

success@150 · success@300 · time-to-CLEAR med/p90 · stops-at-truly-CLEAR · false stops (bucket B) ·
never-stopped · STALL count (bucket D) · CLEAR-reached-but-stop-delayed / -never-fired · exec/cmd med ·
blocked fraction · min inter-arm clearance · right-arm max drift (bar 0.01) and creep-env count.

**The A/A band** = the max absolute difference in each readout across the three `aa_memory` repeats,
in ENVS, on this pool. A driver difference smaller than the band is noise, whatever its sign.

## Termination buckets (item 8), scored at [k-1] for everything stop-related

A SUCCESS: (p) fires AND vf_aligned ≥ 0.90. B FALSE STOP: (p) fires AND vf_aligned < 0.90 (terminal,
counted, Stage-0 logs only). C TIMEOUT: 300 steps, no stop. D STALL: commanded tangential speed
> 20 mm/s AND executed < 2 mm/s for 20 consecutive control steps — diagnostic definition v0, reported,
never merged into C.

## Start-distribution readouts (items 3, 14), from `start_state.npz` of every cell

Acceptance per draw and the reason histogram; vf / range / exec_frac / nearest-CLEAR p10/p50/p90;
the 2-D table nearest-CLEAR {<3, 3–7, 7–14, none within 14 cm} × exec_frac {<0.5, 0.5–0.9, ≥0.9}
with success@300 per cell of that table. Stress band [0.10, 0.20): ONE extra cell per driver at seed
12345, reported in its own table, never pooled.

## What would falsify what

* If `oracle − memory` at success@300 is inside the A/A band on this distribution, the AP-3 finding
  ("no room for a learned driver over D4") transfers to direct starts; if outside, it does not, and that
  is the Stage-1 case.
* If success@150 is near zero for every driver while success@300 is not, @150 is a speed statistic
  the horizon cannot separate — read it as such, not as failure (operator, item 4 of the reply).
* If the right-arm creep count at 128 envs exceeds ~5 % of envs, item 2's residual needs its own cell
  before Stage-1.
