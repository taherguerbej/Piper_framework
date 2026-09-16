# STEP95 — Tier 1 run: the memory WINDOW is a real effect (W=30 − W=3 = +3.7 pp, lower bound above zero) but the long window does NOT beat the blind circle (+0.3 pp); pre-registered support = FALSE. My registered prediction is falsified. The headline "does the advantage survive estimation?" question is NOT answerable from existing data — the true-vf memory row does not exist on the validation pool

**2026-09-16 13:19, HEAD `d385148de`. Launched by me at the operator's explicit instruction ("launch tier 1"). 15 min wall clock,
all four stages passed, six cells exit 0 / 0 tracebacks. Nothing committed. The pinned tree is untouched; the run executed from the
isolated worktree `oscbf-piper-fork.worktrees/tier1_memory_hat` (`verify_pins` OK before and after).**

## 1. The registered result (`p3_results/tier1_memory_hat_2026-09-16/tier1_readout.{json,txt}`)

Validation pool 22345–7, 384 scenes per row, `first_stop_v1`, paired per scene (Tango 95 %). Circle row = the pinned
`phaseC/validation/circle_seed*` cells (STEP92 proved them bit-compatible with the corrected evaluator; not re-run).

| row | correct stop @300 | per scene seed | A / B / C | true-clear @300 | stall envs |
|---|---:|---|---|---:|---:|
| circle (pinned) | **161** | 52 / 57 / 52 | 161 / 32 / 191 | 207 | 29 |
| hat memory W=3 (short) | 148 | 58 / 51 / 39 | 148 / 30 / 206 | 192 | 103 |
| hat memory W=30 (long) | **162** | 65 / 50 / 47 | 162 / 25 / 197 | 202 | 72 |

| comparison | Δ | Tango 95 % | discordant | verdict |
|---|---:|---|---:|---|
| long − circle | +0.26 pp | [−3.74, +4.27] | 59 | lower bound ≤ 0 → **fails** |
| short − circle | −3.39 pp | [−7.37, +0.48] | 57 | below circle, not significant |
| **long − short** | **+3.65 pp** | **[+0.27, +7.21]** | 44 | lower bound > 0 → **passes** |

Pre-registered support (AP_DIAGNOSTICS_PREREG §Tier 1) = BOTH lower bounds > 0. One passes, one fails →
**`prereg_support: false`**. In the prereg's own language this is **"no demonstrated gain", never "no information"**.

## 2. What the window does — the mechanism is clean and explains long − short

From `estimated_memory.npz`, per arm, over driving rows:

| diagnostic | W=3 | W=30 |
|---|---:|---:|
| eligible fraction of driving rows | 0.60 / 0.65 / 0.61 | 0.43 / 0.49 / 0.48 |
| floor pass fraction of eligible | 0.996 | 0.996 |
| raw eigenvalue ratio, median | **0.0007** | **0.037** |
| abs heading change per decision, p50 | **60.4–61.0°** | **11.8–12.2°** |
| stuck turns per env | 0.72 / 0.98 / 1.26 | 0.15 / 0.23 / 0.30 |

The short window's gradient fit is **effectively rank-1** (eigenvalue ratio 7e-4): three transitions cannot determine a 2-D
gradient, so the driver fits a line and the heading thrashes by ~61° per decision (median). The long window conditions the fit
**50× better** and moves smoothly at ~12°. That is a real, mechanistically explained effect, and it is the half of the
pre-registration that passed. The long window also halves the stuck-turn rate.

**The floor is inert, as predicted.** Floor pass is 0.996 of eligible rows on both arms — the 1.0 /m floor rejects essentially
nothing, so both drivers act on every eligible row including noise, with no hysteresis in this cell by design (STEP94 §3).

**Both arms stall far more than the circle** (103 and 72 envs vs 29; predicate = preterminal command > 10 mm/s with
wall-projected command < 2 mm/s). The hat-memory driver commands into walls 2.5× more often than a blind circle does. This
echoes STEP51's oracle 13 % wall-blocked finding and is a candidate reason it cannot beat the circle: its chosen directions are
more often infeasible, independent of whether they point the right way.

## 3. My registered prediction is FALSIFIED — recorded explicitly

On record (STEP90 / STEP92, made before the run): *"long recovers a real fraction of the memory driver's +7.6 pp; short ≈ circle."*

- **Long vs circle: +0.26 pp [−3.74, +4.27].** Not a fraction of +7.6 pp. **Falsified.**
- **Short ≈ circle: −3.39 pp [−7.37, +0.48].** Point estimate below circle. **Not supported.**
- Only the *direction* long > short was right, and I did not register that as the prediction.

## 4. The question this run was meant to answer is still NOT answerable — and why

The natural headline — *"the memory driver's +7.6 pp advantage does not survive the switch from privileged vf to the student's
vf_hat"* — **is not supported by any matched data, and I nearly asserted it.** Checked before claiming:

- `--mem-window` defaults to **30**, so the true-vf memory row and this W=30 hat arm share the same window. Single axis on that count.
- But the **+7.55 pp memory − circle figure is a k1_mixed (benchmark, seeds 12345–7) result**, not a validation-pool one.
  `analysis_freeze.json` records the STEP92 dry run verbatim: *"reproduced 161/384 and memory−circle +0.0755 [0.037,0.117];
  **cross-pool pairing refused**"* — the 161/384 is the validation circle, the +0.0755 is k1_mixed.
- Confirmed by inventory: the validation pool holds **only** `circle_seed2234*` and `random_seed2234*`. **No true-vf memory row
  on validation seeds exists.** (Consistent with PROJECT_STATE §5 "memory/random rows on the validation pool: Not built";
  random was built in STEP94, memory was not.)

Comparing +0.26 pp (validation) against +7.55 pp (k1_mixed) is exactly the cross-pool comparison the tooling refuses and the
standing rules forbid. **The hat-vs-true question needs a true-vf memory row on the validation pool.**

**The fix is cheap.** Three cells, `--driver memory --vf-source true --mem-window 30 --seed {22345,22346,22347}`, AP2 args
verbatim — at the observed 50–82 s per cell that is **≈ 3 minutes of GPU**. It makes hat-vs-true paired and single-axis on the
same 384 scenes, and it is the single highest-value-per-second experiment currently available.

## 5. Two defects of mine during the run

1. **The stage-2 smoke gate was wrong and halted a correct run.** It asserted `eligible.shape[0] == 40` (drive steps) when the
   ap2 loop emits `drive + post` = 50 rows (`ap1_osc.py:590-591`). The harness and patch were correct: gradients all finite,
   `vf_source=hat`, `window_transitions=30`, and the eligibility profile exactly right (rows 0–29 empty while the W=30 window
   fills, 30–39 live, 40–49 inert under the `k < ap2_steps` driving mask). Gate rewritten to derive the count from
   `ap2.drive_steps + ap2.post_steps` and to assert the two wiring properties the profile justifies — **stricter, not looser**.
   Original preserved as `run_tier1.sh.orig_step94`. No GPU was re-spent: both computed cells were skipped by the `EXISTS` guard.
2. **Pre-flight `pgrep` self-matched my own tool shell** (its command line contained the literal `run_tier1.sh`), printing
   "STILL RUNNING - ABORT" — and I had joined it with `;` instead of `&&`, so the relaunch proceeded anyway. This is the trap
   already in memory, twice over. Verified after the fact: exactly one runner (PID 17451), one `ap1_osc.py` child, MemAvailable
   10.0 GB, GPU 916 MiB; the script's own internal guard would have refused a genuine double-launch. No harm, but the guard was
   mine to write and I wrote it wrong.

## 6. Where this leaves the line

Seven rows now exist on the validation pool, and they span **148–162 correct stops (0.385–0.422)**: circle 161, random 148,
RL seeds 156 / 161 / 153, hat-memory W=3 148, hat-memory W=30 162. Privileged-trained RL, blind geometry, random, and two
estimated-visibility memory drivers all land inside a ~14-stop spread. **The contract and budget bound the outcome far more
tightly than the driver does** — STEP51's "the BUDGET bounds success, not the cue", now on a second pool with four more rows.

Conversion (stops / true-clear) across all seven: circle 0.778, random 0.804, RL 0.804 / 0.752 / 0.757, W=3 0.771, W=30 0.802.
W=30 converts slightly better than circle but acquires less (202 vs 207); RL seed 1 acquires most (214) and converts worst (0.752).

## 7. Next (operator's call; nothing launched)

1. **True-vf memory row on validation, 3 cells ≈ 3 min GPU** — makes §4's question answerable. Recommended first.
2. **Acquisition→conversion cross-tab (CPU, free)** — per scene, paired vs circle, with the reason each acquired-clear episode
   failed to convert. Reuse the frozen scorer: `rescore_ap_first_stop_v1.py:171` already computes
   `clear_without_correct_stop`, and `ap_phase_d_readout.py:188` already exposes `true_clear_at_300` as a paired endpoint.
   Separates fixation failure (found a view, kept moving, broke the 10-frame dwell) from acceptance failure (stayed in a good
   region, the claim/vf_hat gate refused it). Note the contract already runs `--post-stop-hold joint --reenter-vf-hat 0.80
   --reenter-hold 10`, so post-stop hold and re-entry hysteresis exist; **the 10-frame pre-stop dwell is unprotected**.
3. `occmap` / `occ_sector` build — worth making **conditional** on (2): `occ_sector` is a driving cue and cannot help if the
   loss is at the acceptance layer.
4. Tier 2 privileged actor — its interpretation is only clean if the action contract is not itself preventing fixation, so (2)
   should precede it.

Not answerable by any of the above: the budget ceiling (26–37 % of scenes never reach a clear view in the window) and the
stop layer.

## 8. Files (all untracked)

This file; `p3_results/tier1_memory_hat_2026-09-16/` (6 cells + `noop_check` + `smoke_hat_W30_seed22346` + `noop_gate.txt`,
`source_sha256.txt`, `tier1_readout.{json,txt}`); `oscbf-piper-fork/artifacts/tier1_memory_hat_2026-09-16/`
(`run_tier1.sh` corrected, `run_tier1.sh.orig_step94`, `run_tier1.log`, `run_tier1.attempt1_smokegate.log`).
Worktree `oscbf-piper-fork.worktrees/tier1_memory_hat` still present — remove with `git worktree remove` once its sources are
hashed into the result (they are, in `source_sha256.txt`).
