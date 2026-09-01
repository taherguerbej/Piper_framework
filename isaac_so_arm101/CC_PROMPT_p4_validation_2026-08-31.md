# P4-prep validation — TEST EVERYTHING BEFORE ANY PERMANENT CHANGE

Context: `HANDOFF_P4_prep_and_target_sizing_2026-08-31.md` proposes a plan (§7) built entirely
on ANALYTIC reasoning — nothing rendered, nothing checked against the real Isaac path. P3.5
already proved this project's analytic predictions can be wrong: the `core_percentile` vs
`core_median` verdict was *reversed* by the real renderer. **Nothing in that plan is approved.**
This task tests each claim empirically. Only after results do we decide whether to proceed.

**No training. No main dataset generation. No permanent edit to any training config, the FOV
constants, the estimator default, `v5-R`, `v5-S`, or any checkpoint.** Every test below is
short and targeted. Run tests in the order given: TEST 0 is cheapest and prices the rest.

Run everything with `env -u PYTHONPATH .venv/bin/python`. Use `python -u` for anything that
launches Isaac, or the logs truncate silently.

---

## TEST 0 — What does it actually cost to regenerate a dataset? (~20 min, do this first)

The plan's core argument is *"generate at 5 cm now, extend to other sizes later, because with
`radius_m` in the schema an extension is a data change rather than a contract change."* That
argument is **unpriced**: `p05_results/p05_throughput.py` exists and has **never been run**
(there is no `p05_throughput.csv`). If regeneration is cheap, the whole "decide later" posture
is safe almost regardless of TESTs 1–4. If it is expensive, the calculus changes before
anything has been spent.

1. Run `p05_results/p05_throughput.py` at **154×112** at the env count the main set would
   actually use. Read its own docstring first — it warns that `num_envs = 1` does not
   extrapolate, because tiling amortises differently.
2. Report `images/s`, `k frames/hour`, and **hours per 100k frames**.
3. State plainly: at that rate, what does regenerating a main set cost in wall-clock hours?

**Report: a number, not a verdict.** This one has no PASS/FAIL — it is the price tag the other
four tests get weighed against.

---

## TEST 1 — Does the resolution fix (98×70 → 154×112) break anything?

`training/dual_piper_vision_env_cfg.py:88-89` is at 98×70 while `perception/labels.py:68-69` is
at 154×112. The handoff claims the blast radius is two constants with one call site, and that
`v5-R`/`v5-S` are structurally unaffected. **Test it; do not re-read the grep.**

1. **Establish an A/A baseline FIRST.** Run the full offline suite (23 test files across
   `perception`, `contract`, `bridge`, `teacher_compat`, `rsl_rl_patches`) on the UNCHANGED
   tree and record exactly which tests pass and which already fail. A pre-existing unrelated
   failure must not be read as damage from this change. The verdict is a **before/after diff**,
   never an absolute green.
2. Apply the resolution change in a **branch or copy**, not the live file.
3. Re-run the full suite and diff against the baseline from step 1.
4. **The decisive check is structural, not the suite.** Use the existing instrument:
   `scripts/analysis/v5r_a05_config_diff.py` — it walks two fully instantiated config trees and
   prints every differing path, and needs **no Isaac app**. Adapt it to instantiate
   `DualPiperV5SEnvCfg` (and the `v5-R` cfg) before and after the change, and assert the set of
   differing paths is **empty**. This is seconds of work and it is *conclusive*, where a green
   test suite is only suggestive.
   **Do NOT attempt to verify checkpoint bit-determinism by re-running training** — that is 400
   iterations and is forbidden by this task's constraints. The config diff is the correct proxy:
   if the instantiated config is identical, the training input is identical.
5. Two test files import the vision env cfg — `perception/tests/test_p05_resolution_geometry.py`
   and `perception/tests/test_labels.py`. Report their status explicitly rather than folding
   them into the suite total.
6. Render a handful of frames at the new resolution through the live camera and confirm
   `max|ΔK| = 0.00000` against `labels.default_intrinsics()` — the same check P3.5 used — and
   that `focal_length` is still *solved* by `_focal_length_for_half_fov`, not hand-set.

**PASS** = the suite diff is empty AND the config diff is empty AND `max|ΔK| = 0`.
If anything fails, **stop and report** — do not attempt a fix in this task.

---

## TEST 2 — The FOV question. NO RENDERING REQUIRED.

Two separate questions live here and they differ by an order of magnitude. **Rank them
accordingly and do not treat them as equals:**

* **The big one:** sim vertical half-FOV **46.09°** vs real ZED **~37°** — a **8.79°** gap.
* **The small one (O4):** whether the real value is **37.3°** (`dual_piper_v5s_obs.py:94`) or
  **36.4°** (`STRATEGY_V2 §P0.6`) — a **0.9°** ambiguity sitting *inside* the 8.79° gap.

1. **Provenance.** Trace both in-repo numbers to their source. Is either DERIVED from the real
   ZED's published `camera_info` or a measurement, or are both typed constants that drifted
   independently? `TEACHER_STUDENT_STRATEGY_V2.md:853` cites
   `CLAUDE_CODE_TERMINAL_2026-07-09.md:107-115` and a measured `fx = 183.23 @ 480×270` — follow
   that chain. **This is the most valuable part of this test.** Report the provenance of each.
2. **Quantify in closed form — no renderer.** Projecting a known 3-D point through `K_sim`,
   `K(37.3°)` and `K(36.4°)` is arithmetic. Spinning up Isaac for it buys nothing.
3. **Frame the error correctly, or you will measure zero.** The sim dataset's labels are
   self-consistent — `make_label` uses the sim's own `K` — so ground-truth error *within the
   dataset* is **zero by construction**. The error appears only at **deployment**: a real image
   resized to 154×112 and fed to a network trained on sim rays means the same pixel now
   corresponds to a different ray. Compute **that**: for a target at a representative pixel and
   range, how many mm of 3-D error does the sim↔real `fy` mismatch produce? Report it in mm,
   not degrees.
4. Report which in-repo number should be authoritative and why, how large the consequence is if
   O4 stays unreconciled, and — separately — whether the 8.79° gap is a **P4** problem (it lands
   before generation, if the fix is re-rendering the sim at the real camera's FOV) or a **P6**
   one. **Fix nothing.**

---

## TEST 3 — Is the label/baseline decoupling claim (Q3) true?

Claim: switching `core_median` → `core_percentile` cannot invalidate any stored label, because
`make_label` never touches the depth-reduction path.

1. **Check the existing data first — this may already be answered.** `p3_results/*/report.json`
   carries a `methods` block with all four reductions computed against **one** label set in a
   single pass. If all four were evaluated against the same labels in one run, that *is* the
   demonstration. Confirm it from the artefacts before running anything new.
2. **Static trace: use an AST / import-graph scan, NOT grep.** This repo has already been burnt
   by this — a docstring explaining why a module does *not* import something trips a substring
   check, which is exactly how the P0.6 tripwire misfired. Precedent to follow: the existing
   import-graph scan of `training/` in the perception tests. Confirm `make_label`'s reachable
   call graph has **zero** dependency on `depth_reduce` / `baseline_estimate`.
3. If step 1 is inconclusive, generate a small set of frames and run both reductions against
   them. **Same seed, same frames, stated explicitly** — otherwise render nondeterminism could
   be misread as a coupling. Confirm the stored labels are **bit-identical** and only the
   estimator's own reported accuracy differs.
4. If the claim does NOT hold, report exactly where the coupling is — that would be a real
   defect independent of this decision, and it would move the depth-reduction choice from
   "deferrable to O6" to "blocking".

---

## TEST 4 — Does target size behave the way §4.1 predicts?

The handoff flagged this as the claim most in need of checking, given P3.5's precedent. **It
needs a specific design; a naive version will produce an uninterpretable number.**

### 4a. Test the load-bearing claim, not the weak corollary

§4.1's real claim is an **equivalence**: sphere size and resolution are the same knob, because
footprint depends on `(R/Z)·f_px`. Concretely: **a 3 cm sphere at 154×112 should behave like a
5 cm sphere at 92×67.** Test that directly — render both configurations and compare footprints
and errors. One test validates the whole size↔resolution framework. "Is smaller worse" is a
weak consequence of it and is not worth a run on its own.

### 4b. The design constraints — read these before writing code

* **PAIRED, not two independent samples.** Render the *same placements* at both sizes, the way
  P3.5's run 1 ran its housing A/B on identical poses. Placement variance dominates the error
  distribution; unpaired, tens of frames cannot resolve a predicted 2.00 → 2.89 mm difference
  (P3.5 needed n=86/301 for its gates, on a distribution with p95/median 1.4–2.4). Paired, tens
  of frames is genuinely sufficient.
* **A spawned USD sphere's radius is BAKED AT SPAWN.** You cannot change the diameter mid-run.
  P3.5 hit this exact constraint and recorded it as deviation #2 — it is why the occluder radius
  was fixed at 0.045 instead of drawn per frame. Spawn **two sphere prims** (5 cm and 3 cm) and
  park one while the other is placed, mirroring how the script already parks the occluder.
* **Log `n_core` per frame.** §4.1's counterintuitive result — that the *range* term also
  worsens for a smaller sphere — depends entirely on the core radius hitting its 1.0 px floor,
  so that ρ is identical across sizes. If that assumption does not hold in the render, a
  divergence cannot be attributed to anything. Log it or the test is unfalsifiable.
* Use at least two distances where both sizes are comfortably detectable — 0.30 m and 0.50 m.

### 4c. Report

Print the measured bearing error, range error and total, **directly beside §4.1's analytic
prediction table**, so the comparison is explicit:

| diameter | n_mask | bearing | range | total |
|---|---|---|---|---|
| 5 cm | 24 | 1.89 mm | 0.64 mm | **2.00 mm** |
| 3 cm | 12 | 2.68 mm | 1.10 mm | **2.89 mm** |

State whether reality **CONFIRMS** or **DIVERGES**, and if it diverges, whether the divergence
is in the bearing term, the range term, or both.

---

## Out of scope

Any permanent edit to `dual_piper_vision_env_cfg.py` or any training config. Any change to the
FOV constants, the estimator default, `v5-R`, `v5-S`, or any checkpoint. Any main dataset
generation. `radius_m` schema changes. The URDF housing-geometry fix. Re-running any training.

## Hand back

Five results — TEST 0 plus four — each with **the actual measured numbers, not just a verdict**.
For each of TESTs 1–4, state clearly whether §7's plan should **proceed as written**, **needs a
correction** (say which), or **needs further investigation** (say what). Weigh each against
TEST 0's price tag: a cheap regeneration makes several of these decisions reversible, an
expensive one does not.

Then **STOP.** Do not act on the results in this same task.
