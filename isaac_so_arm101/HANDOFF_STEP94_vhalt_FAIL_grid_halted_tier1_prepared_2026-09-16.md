# STEP94 — V-HALT = FAIL on all six comparisons: `wd1_wt0` × 3 seeds sits exactly on the blind circle on the validation pool; the reward grid is halted (adaptive, recorded); Tier 1 (memory window on estimated visibility) is built in an isolated worktree with its gates, NOT launched

**2026-09-16 01:55, HEAD `283f41e1a` (the other session committed its preparation + the seed-1 launch record). The other session
launched the validation supervisor at 01:17 and hit its usage limit mid-run; the supervisor is detached (`setsid`, parent = systemd
--user) and finished on its own at 01:36. I took over at 01:30, watched it to the readout, and own everything after. No GPU job
launched by me. Nothing committed by me.**

## 1. The registered result (frozen readout `artifacts/validation_vhalt_2026-09-16/readout.json`, sha `215e08fe…`)

Validation pool 22345–7, 384 scenes per row, deterministic policy actions, `first_stop_v1`, paired per scene (Tango 95 %):

| row | correct stop @300 | per scene seed | A / B / C | true-clear @300 | stall envs |
|---|---:|---|---|---:|---:|
| circle (pinned) | **161** | 52 / 57 / 52 | 161 / 32 / 191 | 207 | 29 |
| random (new, stream verified) | 148 | 55 / 52 / 41 | 148 / 30 / 206 | 184 | 142 |
| `wd1_wt0` seed 0 | 156 | 50 / 55 / 51 | 156 / 28 / 200 | 194 | 58 |
| `wd1_wt0` seed 1 | 161 | 54 / 55 / 52 | 161 / 28 / 195 | 214 | 23 |
| `wd1_wt0` seed 2 | 153 | 58 / 51 / 44 | 153 / 34 / 197 | 202 | 53 |

| seed | Δ vs circle | Tango 95 % | Δ vs random | Tango 95 % |
|---|---:|---|---:|---|
| 0 | −1.3 pp | [−5.3, +2.6] | +2.1 pp | [−1.6, +5.9] |
| 1 | 0.0 pp | [−4.2, +4.2] (33/33 discordant) | +3.4 pp | [−0.8, +7.6] |
| 2 | −2.1 pp | [−6.2, +2.0] | +1.3 pp | [−2.4, +5.1] |

All six lower bounds ≤ 0 → **V-HALT FAIL** (`decision.json`). Descriptive extras: localisation at the first stop p50 2.5–2.6 mm
(circle 2.4); no penetration flag; wall-pass p50 1.0 everywhere; random − circle on this pool −3.4 pp [−7.4, +0.6] (on the
benchmark it was −4.7 pp). Health: no flags on any seed; training 3.46 / 3.54 / 3.60 h.

## 2. What it means and what it does not

- The deterministic policies score 0.398–0.419, ABOVE their own training-time bucket fractions (0.354–0.373). The review's warning
  was right: training fractions were never comparable to comparator rows. On like-for-like scenes the policies are the circle.
- FAIL is the outcome test only. It says nothing about the cause (STEP89 §5.3); the mechanism tests are Tier 1 and Tier 2.
- Not G1 (benchmark untouched, seen by nobody). Not inferiority. The reward-weight question is unanswered by design: the five
  other configurations (15 policies) are NOT RUN — ADAPTIVE HALT, recorded in `ADAPTIVE_HALT_RECORD.json` (artifacts) and an
  additive copy `ADAPTIVE_HALT_2026-09-16.json` in the grid root. **The pinned launcher does not enforce the halt: `next` on this
  root would train `wd0_wt0_seed0`. Do not run it.**
- Seed 1 hits the circle's count exactly with 33 scenes won and 33 lost: the policies re-shuffle which scenes succeed without
  changing how many. Consistent with STEP81/87 (confidence-keyed rules, no bearing use).

## 3. Tier 1 is built (CPU), gated, and waiting for the GPU

Isolated checkout: `git worktree add --detach /mnt/data/oscbf-piper-fork.worktrees/tier1_memory_hat HEAD` (the `.gitignore` already
reserves that directory), the other session's `estimated_memory_harness.patch` applied there (clean; `ap1_osc.py` sha `bb0fa9a5…`,
`ap_estimated_memory.py` `a8774518…`), `logs` and the result subtrees the harness resolves relative to its root (`p3_results/ap0,
stage0b, ap2, phaseC, phaseD`, the old student ckpt) symlinked in, both files compile, the controller's 2 CPU tests pass in place.
The pinned tree is untouched (`verify_pins` OK after everything above).

Runner `oscbf-piper-fork/artifacts/tier1_memory_hat_2026-09-16/run_tier1.sh` (≈ 15 min GPU total, refuses if any Isaac process runs):
1. no-op gate: sweep reference `ap31/radial/bitid_default_seed12345` re-run from the worktree → `stage0_noop_gate.py` must PASS, else stop;
2. hat-mode smoke: N = 8, W = 30, seed 22346, 40 steps → `estimated_memory.npz` present, gradients finite, else stop;
3. six cells `--driver memory --vf-source hat --mem-window {3,30} --seed {22345,22346,22347}`, the validation AP2 args verbatim;
4. `tier1_readout.py`: per arm correct-stop/384, A/B/C, paired Tango vs the pinned circle, long − short, controller availability /
   floor-pass / conditioning / heading-change diagnostics → `p3_results/tier1_memory_hat_2026-09-16/tier1_readout.{json,txt}`.

Pre-registered (AP_DIAGNOSTICS_PREREG §Tier 1, unchanged): support = BOTH long − short AND long − circle Tango lower bounds > 0;
otherwise "no demonstrated gain", never "no information". My prediction on record (STEP90/92): long recovers a real fraction of the
memory driver's +7.6 pp; short ≈ circle. Known property: the estimated gradient passes the 1.0 /m floor on ~100 % of rows, so
the long arm follows noise on about half its rows by construction (no hysteresis in this cell, by design).

Not bit-testable: the legacy memory path in `ap2` mode (renderer, AP3_CLOSEOUT §5) — the sweep no-op gate plus the diff (the legacy
branch is the untouched `else`) is the evidence the prereg's "replay identity" clause can get.

## 4. Hand-back (I will not launch it)

```
setsid nohup bash /mnt/data/oscbf-piper-fork/artifacts/tier1_memory_hat_2026-09-16/run_tier1.sh > /mnt/data/oscbf-piper-fork/artifacts/tier1_memory_hat_2026-09-16/run_tier1.log 2>&1 &
```
then read `run_tier1.log` (stage lines) and `p3_results/tier1_memory_hat_2026-09-16/tier1_readout.txt`. After Tier 1: Tier 2 needs its
own env/obs edit (76-D actor, critic untouched), root and plan — not built.

## 5. Files (all untracked)

This file; `artifacts/validation_vhalt_2026-09-16/{readout.json, decision.json, ADAPTIVE_HALT_RECORD.json, summarise_readout.py}`
(the other session's `run.py`, logs, `random_*.done.json` beside them); grid root `ADAPTIVE_HALT_2026-09-16.json`;
`artifacts/tier1_memory_hat_2026-09-16/{run_tier1.sh, tier1_readout.py}`; worktree `/mnt/data/oscbf-piper-fork.worktrees/tier1_memory_hat`
(remove with `git worktree remove` when Tier 1 is done and its sources are hashed into the result). Project state + memory updated.
