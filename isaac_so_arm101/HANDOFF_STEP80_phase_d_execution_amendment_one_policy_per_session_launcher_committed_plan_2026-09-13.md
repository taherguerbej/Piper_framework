# STEP80 — Phase D execution frozen: one policy per session, the order, the one-time validation; launcher v2 committed; plan prepared from `951ff45a8`

**2026-09-13, `dev/hw-mainset`. Commit `951ff45a8` (STEP73–79 + launcher v2, 98 files). No Phase-D policy has been trained.** Operator's
brief (approved after two rounds): PHASE_B §8 amendment → launcher control commands + tests → CPU suite → commit → prepare from that
commit → Session 1 command. The dense grid stays `{0, 1, 5}`; the 5 → 3 proposal was withdrawn (STEP79 §3c) and nothing of it remains.

## 0. What is now frozen (PHASE_B §8, "Phase D EXECUTION", appended before Session 1)

| item | value |
|---|---|
| grid | `w_dense {0, 1, 5} × w_time {0, 1/300} × seeds {0, 1, 2}` = 18 policies, I = 2000, N = 128, PPO §4 verbatim, E0 |
| **training order** | `wd1_wt0` s0/1/2 → `wd0_wt0` → `wd5_wt0` → `wd1_wt1` → `wd0_wt1` → `wd5_wt1` (the operator's original order had `wd0_wt0` fifth; the swap puts the unshaped control second and finishes §5.3's irreducible core first — chosen by the operator) |
| cadence | exactly one policy per operator session (`next`); ≈ 2.9–3 h each |
| validation | one-time per configuration after its three seeds are COMPLETE (`validate CONFIG`); the stored cells ARE the §5.4 validation; never re-run; interim median = descriptive only |
| restart | explicit `restart NAME` only, INCOMPLETE only, moves the partial run to `_restarted/`; `next` never resumes or wipes |
| selection | after all six configurations are VALIDATED, §5.4's median rule from the stored cells; no benchmark result before that |
| readout | the §6.1 readout is committed BEFORE the first `validate` (not built yet — it is the CPU work of Sessions 1–3) |
| code state | plan.json records the commit SHA + 337 pinned hashes; `prepare` refuses a dirty pinned tree |
| accident | `wd0_wt0_seed0` ran 95 iterations at 14:41 and was destroyed unread (STEP79 §3b); it trains from scratch as policy 4 |

## 1. Launcher v2 — `/mnt/data/oscbf-piper-fork/tools/ap_phase_d_grid.py` (11 tests, all PASS)

| command | does | refuses |
|---|---|---|
| `prepare --root R` | plan.json v2 (order, commit, pins), plan.sha256 | existing root; dirty pinned tree; missing pinned checkpoint |
| `status --root R` | per policy COMPLETE / INCOMPLETE / NOT_STARTED, per config VALIDATED / INCOMPLETE / NOT_VALIDATED, next policy | — |
| `next --root R --execute` | first NOT_STARTED policy in order: `train` (2000 it) → `disjoint` check → `COMPLETE.json`; exits, GPU free | any INCOMPLETE policy; a live Isaac process; changed plan or pinned file |
| `validate --root R --execute CFG` | `circle_geometry` if absent, then per seed 3 validation cells → `score` → `geometry`; writes `validation/CFG.json` with the interim median | seeds not COMPLETE; already VALIDATED; partial validation (→ `restart CFG`); live process |
| `restart --root R --execute NAME` | moves an INCOMPLETE policy's dir (or a config's partial validation cells) + its stage markers to `R/_restarted/NAME_<ts>/` | COMPLETE / VALIDATED / NOT_STARTED; unknown name; live process |
| `select --root R` | §5.4 rule from the stored scores; `selection.json` | any config not VALIDATED |

Removed: the continuous full-grid `run --execute`. There is no command that trains more than one policy.
Every command re-verifies `plan.sha256` and all 337 pins first. Stage bookkeeping is unchanged (`stages/<job>.{started,done}.json`, `.log`,
done-markers carry output hashes and are re-verified on every `status`). The 54 validation commands are still token-identical to
`run_phasec_confirm.sh`'s policy command (re-checked after the rewrite); the scorer is unchanged from STEP79.

Tests cover: the frozen order and grid; `next` runs exactly one policy (2 stages) and stops; a failed stage leaves INCOMPLETE, blocks
`next`, is never wiped or resumed; `next` refuses a live process; `restart` only on INCOMPLETE and moves (never deletes); `validate`
needs three COMPLETE seeds, is one-time, reuses `circle_geometry`, and a partial validation needs an explicit `restart`; `select`
needs all six VALIDATED, median + tie-break, reads only marker-verified stored cells; modified plan / changed source refused;
`prepare` refuses a dirty tree; a missing pinned checkpoint is an error.

## 2. The health readout — `tools/ap_phase_d_health.py` (CPU, after each session)

Reads `summary.json`, `episodes.csv`, the tensorboard events and the final checkpoint; prints throughput / VRAM / reset retries,
A/B/C fractions and episode length (whole run and last quarter), the per-dim std trajectory, the mean reward, and **the actor's raw
mean-action norm on 46,208 stored VALIDATION observation rows (seed 22345) with its ratio to the std** — the normalise-raw analogue of
the clipped-noise runaway. Flags (implementation only): non-finite values, std runaway (> 3× init or rising > 0.05/100 it in the last
quarter), mean runaway (|μ| median > 20× std), > 20 % dead-zone actions, exhausted resets, throughput > 50 % off F3. Writes to
`p3_results/phaseD/health/<policy>.json`, OUTSIDE the grid root. Smoke on F3's 100-iteration run: std 0.99 → 0.58 / 0.89, |μ| p50 1.06,
|μ|/σ 1.2, 0.3 % dead-zone, no flags — what "healthy" looks like at 100 iterations.

## 3. The prepared plan

`p3_results/phaseD/grid_e0/{plan.json, plan.sha256}` — version 2, commit `951ff45a8`, prepared 15:11:30, 127 stages, 337 pins, next policy
`wd1_wt0_seed0`, everything NOT_STARTED. Nothing else in the root. **The root is never edited by hand and never deleted by me** (STEP79 §3b).

## 4. Session protocol (operator)

Session k (≈ 3 h; the laptop must stay on; nothing else on the GPU):
```
cd /mnt/data/isaac_so_arm101 && env -u PYTHONPATH .venv/bin/python /mnt/data/oscbf-piper-fork/tools/ap_phase_d_grid.py status --root p3_results/phaseD/grid_e0
setsid nohup env -u PYTHONPATH .venv/bin/python -u /mnt/data/oscbf-piper-fork/tools/ap_phase_d_grid.py next --root p3_results/phaseD/grid_e0 --execute \
  > p3_results/phaseD/session_$(date +%Y%m%d-%H%M).log 2>&1 &
```
Progress: `tail -2 p3_results/phaseD/grid_e0/stages/<policy>_train.log`. End of session: the log ends `COMPLETE <policy> in X.XX h`; then
```
env -u PYTHONPATH .venv/bin/python /mnt/data/oscbf-piper-fork/tools/ap_phase_d_health.py p3_results/phaseD/grid_e0/<policy>
```
A crash leaves the policy INCOMPLETE: read `stages/<policy>_train.log`, then `restart --execute <policy>` and `next` again in a later session.
After Sessions 1–3 (`wd1_wt0` ×3 COMPLETE) and after the readout commit: `validate --root … --execute wd1_wt0` (≈ 15 min GPU), then continue with
`next` regardless of the interim number. Same after each later configuration. `select` only when all six are VALIDATED.

## 5. Not done / owed

- The §6.1 readout (paired Tango/Nam vs circle and random per seed, the five readings, localisation bins, F2b, obs-shift flags, the
  18-policy table): to build and COMMIT during Sessions 1–3, before `validate wd1_wt0`. Not started.
- The benchmark confirmatory stage (winner's three seeds on 12345–7 + the policy A/A on 12345): not built; comes after `select`.
- The budget line in PROJECT_STATE §5 is closed by the per-session protocol (no continuous run exists).

## 6. Retractions
None. STEP79 §0's "not run" line was retracted in STEP79 itself.

## 7. Files
- Committed in `951ff45a8`: STEP45–51/54/73–79 handoffs, `PHASE_B_PREREG_2026-09-13.md` (with the Phase D EXECUTION amendment), `PROJECT_STATE_AP`,
  `AP_PHASE_A_DESIGN`, `PREREG_phaseA_cells`, `REVIEW_AP3_*`, all `scripts/rsl_rl/` + `scripts/vision/` AP scripts, the fork's `tools/ap_phase_d_grid.py`
  + tests and its AP design/review documents. Not committed (unchanged policy): `p3_results/`, `logs/`, `AIOS/`, the fork's `dual_arm/dual_config.py` edit.
- After the commit (not pinned, so the plan stays valid): `tools/ap_phase_d_health.py`, this handoff, the PROJECT_STATE update — committed separately.

## 8. Session 1 record (appended 2026-09-13 19:25)

`wd1_wt0_seed0`: launched 15:19:24, COMPLETE 19:21 (4.03 h, 7.24 s/it — slower than F3's 5.30 because a VS Code extension host grew to
3–4.5 GB and pinned a CPU core for most of the run; three restarts of it each helped for ~1 h; the culprit extension is NOT identified —
my Copilot-index theory was wrong; the workspace file now carries watcher/search exclusions for `p3_results`, `logs/rsl_rl`, `datasets`,
`.venv`, which cut inotify watches 112k → 11k). Disjointness PASS (0 ∩ benchmark, 0 ∩ validation, 29,020 starts).
Health readout (`p3_results/phaseD/health/wd1_wt0_seed0.json`): **no implementation flags.** std 0.99 → 0.24 (dim 0) / 0.039 (dim 1); actor
|μ| median 3.46 on the 46,208 validation observation rows, |μ|/σ 14.4 (flag at 20 — the number to compare across seeds); 0 % dead-zone;
lr median 2.6e-4 mid-run, 1e-4 at the end; VRAM 0.94 GB; reset tries max 4; 0 flagged starts.
Descriptive only (PHASE_B §8 item 5): 28,892 training episodes, A 0.370 / B 0.082 / C 0.548 / length 212 over the whole run; last quarter
A 0.367 / B 0.081 / C 0.552 — no movement from the first 100 iterations to the last. Not a result; the wd1_wt0 validation median after
Session 3 is the first quotable number. Mid-run I wrongly read the learning rate as collapsed (print rounding) — retracted the same hour.
Next: Session 2 = `next` → `wd1_wt0_seed1`. Before it: restart the extension host (or identify and disable the offender) so the run keeps F3's pace.
