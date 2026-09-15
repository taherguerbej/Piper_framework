# Session 5 — corrected seed 1 running; CPU preparation complete and frozen

Operator authorized “ok start then” and “continue”. Training launched 2026-09-15 21:24 Paris (19:24 UTC), supervisor PID 20044, trainer PID 20048. Only wd1_wt0_seed1 is running in `isaac_so_arm101/p3_results/phaseD/grid_e0_vfwindow_20260914`. No pinned training source or training-plan hash was changed. Supervisor automatically performs scene-disjointness, writes COMPLETE, runs health_seed1.json, then exits. It does not validate or advance the grid.

Last observed before this handoff: iteration 691/2000, elapsed 1h18; estimated remaining time fluctuates. Training is incomplete. STEP92 reports full swap and CPU contention; use nice -n15 and single-thread short CPU jobs. Do not launch another Isaac process.

## Completed preparation

* `AP_VHALT_AMENDMENT_2026-09-15.md`: prospective outcome-dependent supplement to pinned Phase B §8. All three policies must have Tango95 lower bounds >0 against both validation circle and random to continue the original grid. Otherwise stop the remaining 15 policies. Missing/invalid evidence is not FAIL. G1 stays benchmark-only. On halt no winner exists under the original six-config selection rule. The original launcher does not enforce this amendment.
* `AP_READOUT_SPEC_2026-09-15.md` and `tools/ap_phase_d_readout.py`: paired endpoints, first-stop localization, geometry linkage, observation shifts, A/A hooks, completeness and provenance checks. Reads existing evidence only. Reproduced existing validation-circle counts 52/57/52; self-pair returns an interval containing zero. STEP92 additionally reproduced historical memory-circle paired values and rejected cross-pool pairing.
* `AP_DIAGNOSTICS_PREREG_2026-09-15.md`: primary memory comparison W=3 versus W=30 transitions with otherwise matched estimated-vf controller; privileged actor's exact 76-D input schema and unchanged critic input; bounded interpretations and separate D-prime decision. This is a scientific specification, not a qualified privileged-actor implementation.
* `tools/ap_estimated_memory.py`: CPU-tested finite/LIVE history handling, per-env clearing after stop, 2-D ridge fit and common stuck rule. No true-vf argument. `prepared/estimated_memory_harness.patch` is UNAPPLIED and passes git apply --check. Memory only; no cue-driver extension or new action distribution. Legacy mode remains in the patch's default branch. Live no-op and hat-mode checks are still required on isolated sources.
* `AP_BEST_RETURN_DRAFT_2026-09-15.md`: separate supervisor/return preparation. Fixture identities, thresholds and return budgets remain to be frozen before live testing. No operational usable-view gate is claimed.
* Three random validation-support commands and a validation-readout manifest prepared under `artifacts/session5_seed1_2026-09-15/prepared/`. No support or policy validation cells generated.

## Repaired readability audit

`tools/ap_readability_audit.py` → `artifacts/session5_seed1_2026-09-15/readability_first_episode.json`.
Fully valid windows only in the first uninterrupted driving episode; correct displacement alignment; current causal tangent basis; raw conditioning and shuffled reference; W=3 and W=30. Mean across nine comparator cells:

| history | fraction within 45 degrees | time shuffled | eligible truth-gradient-floor windows |
|---|---:|---:|---:|
| 3 transitions / 100 ms | 0.380 | 0.261 | 22,354 |
| 30 transitions / 1 s | 0.487 | 0.238 | 17,705 |

Different window populations, dependent overlapping rows, measured motion and privileged tangent frame; raw vf_hat differs from the actor's clipped field. These are supporting offline diagnostics, not a causal memory-length result. Both windows carry more fitted-direction agreement than the shuffled control. Three samples can identify a 2-D gradient; motion excitation, not row count alone, determines rank.

## STEP92 compatibility evidence adopted with an s0 supplement

Reviewed STEP92's scripts, evaluator implementation, outputs and hashes. Its no-leaf upper bound is valid: the dummy disc is behind the lens and cannot hide visible pixels, and adding leaves cannot increase visible fraction. Unchanged nontruncated windows preserve counts. Its 82 affected benchmark post-transition poses have fixed bare-target vf=stored vf=0.

Added `evaluator_compat/check_accepted_starts.py`: reconstruct accepted s0 optical coordinates from stored left_q and target_root, checking FK against a logged post-step pose. All 1536 accepted starts across validation circle and nine benchmark comparator cells are below the cap; maximum side 411px against 4992px. Initial 2um frame sanity threshold rejected a 2.89um float32 discrepancy; 10um sanity check passed. No start label was retuned or recomputed to alter a result.

Promoted `prepared/evaluator_comparator_confirmation.json` to PASS with the additional source, output and comparator input hashes. Specifically accepted exhaustive offline compatibility evidence in place of the earlier wording requiring live evidence for this question. This does not waive future modified-harness qualification. Preserve existing circle cells; do not rerun pinned comparators.

STEP92's freeze is retained as `analysis_freeze.STEP92.json`; revised `analysis_freeze.json` records the evidence-method clarification and expanded pins before any new random or policy validation. `finalize_freeze.py` records the operation and refuses repeat execution. §6.1 sources/specifications are committed separately from the ongoing training's pinned source commit 62c772abd.

## Verification

18 CPU tests passed (11 existing launcher tests using mocked stages; seven new memory/audit/readout tests). No tests launched training or validation; simulated “COMPLETE” lines belong to temporary mock fixtures. Readout smoke used existing circle only. Patch apply-check passed. Training pins reverified unchanged. No web research or new scientific outcome measurement was needed this session.

## Resume after training

1. Read `artifacts/session5_seed1_2026-09-15/result.json` and root `health_seed1.json`; verify all three COMPLETE markers and source/output hashes. Preserve any failure; no silent restart.
2. Verify current analysis freeze and compatibility evidence; run the prepared three random-support cells serially using the original pinned harness. Record commands/source pins/completion hashes; compare all 384 scene fingerprints against validation circle. Do not apply the diagnostic patch yet.
3. Run the original launcher's one-time `validate wd1_wt0`; it includes existing circle geometry and each policy's geometry. Then run `tools/ap_phase_d_readout.py --manifest artifacts/session5_seed1_2026-09-15/prepared/validation_readout_manifest.json --out <new V-HALT readout path>`. No validation reruns or checkpoint selection.
4. PASS continues the old grid in frozen order. FAIL stops it and enters the registered memory diagnostic, then privileged actor. Do not call the original launcher's next command blindly after validation.
5. For diagnostics: isolated checkout/source plan, apply prepared patch and its new module, live no-op plus hat-mode smoke, source freeze, then W=3/W=30 cells. No diagnostic patch enters the historical root. No D-prime, HOLD, CLEAR change, new action distribution, right-arm yielding or v5-R launch automatically follows this session.

Artifacts: `/mnt/data/oscbf-piper-fork/artifacts/session5_seed1_2026-09-15/`. Training progress: `.../grid_e0_vfwindow_20260914/stages/wd1_wt0_seed1_train.log`. Supervisor output: artifact directory `session.log`; only read its actual root's markers for real run status.
