# W2 commit plan — proposed, for the operator's approval (2026-09-30)

Rule: git holds code, docs, handoffs, preregs, manifests and SMALL readouts; results roots, checkpoints, datasets, `*.npz`, `*.pt`, `*.mp4`
stay out (gitignore already excludes `*.npz`/`*.pt`/`logs/`; they live in the hashed Windows backup + OneDrive kit). Three commits, in order,
each reviewable on its own. Nothing here is executed until the operator says "commit W2".

## Commit A — the wrap-up record (isaac_so_arm101 root + artifacts/wrapup)
- `PROJECT_STATE_FINAL_2026-09-30.md`, `HANDOFF_W0_state_audit_2026-09-30.md`, `HANDOFF_W0b_backup_2026-09-30.md`,
  `HANDOFF_W1_prep_2026-09-30.md`, `RESULTS_REGISTER.md`, `FREEZE_WRAPUP_2026-09-30_manifest.json` (1.06 MB), `W2_COMMIT_PLAN_2026-09-30.md`
- `PROJECT_STATE_AP_2026-09-13.md` (modified: W0 pointer line)
- `oscbf-piper-fork/artifacts/wrapup_2026-09-30/make_wrapup_manifest.py`
- (after W1 completes) `HANDOFF_W1_*.md`, the seed-0 readout, and a re-generated manifest.

## Commit B — artifact records of 09-12 … 09-17 never committed (scripts, logs, JSON; npz excluded by gitignore)
- `artifacts/ap_coupled_v1_2026-09-12_trial01..03/`, `ap_coupled_v1_1_2026-09-12_trial04..06/` (run scripts, manifests, logs — the shelved
  coupled-executor trials; their `results/*.npz` are ignored)
- `artifacts/ap_cpu_threads1_2026-09-12/`, `ap_cpu_threads20_2026-09-12/`, `ap_cpu_threads_comparison_2026-09-12.json`,
  `ap_fault_stop_comparison_2026-09-12.json`, `ap_stop_interarm_2026-09-12{,_v2}/`, `ap_stop_reach_2026-09-12{,_v2}/`,
  `ap_stored_geometry_2026-09-12/`, `ap_phase_d_grid_2026-09-13/` (plan + sha), `phase_c_design_review_2026-09-13/`,
  `phase_c_followup_2026-09-13/`, `session3_startup_2026-09-14/`
- `artifacts/d2_2026-09-16/ap1_osc.py.pre_reach` + the ten `run_d2_2_reach.attempt*.log` (the D2-2 launch attempts — part of the record)
- `artifacts/validation_vhalt_2026-09-16/random_2234{5,6,7}.log` (the random-support cells' logs; the readout is already committed)
- `artifacts/d2_live_2026-09-17/run_d2_2_live_fresh.sh`
- NOT in B: `artifacts/vel15_rl_2026-09-17/run_vel15_rl_seed0.log` — it is the LIVE run's log; committed with the W1 record.

## Commit C — the shelved coupled executor (judgement call)
- `oscbf/dual_arm/dual_config.py` (+12/−5: `arm_weights`, `relax_cbf`, `solver_tol`; defaults reproduce the identity objective)
- `oscbf/dual_arm/ap_coupled.py`, `ap_coupled_smoke.py`, `ap_execution_v1.json`, `ap_isaac_bridge.py`, `ap_live_yield.py`,
  `ap_stored_geometry_audit.py`, `tests/test_ap_coupled.py`, `tests/test_ap_isaac_bridge.py`
- Options: (C1) commit as "coupled executor v1/v1.1 — SHELVED 2026-09-12, not part of any registered number" (recommended: the record shows
  what was tried; HANDOFF_AP_COUPLED_EXECUTION_v1_shelved already describes it); (C2) leave uncommitted and note it in QUEUE.md — the
  files then exist only in the backup. **Recommendation: C1.**

## Tags after the commits (annotated, one message each listing the roots + dependency hashes, as sim-v1 did)
- `wrapup-manifest-2026-09-30` → Commit A (names every root in `FREEZE_WRAPUP_2026-09-30_manifest.json`; the vel15 comparator roots,
  Sprint 1 roots, Phase A/C/D roots, AP-0…AP-3 roots)
- `vel15-rl-seed0-2026-09-30` → the W1 record commit (only if the run completes)
- `project-wrapup-2026-09-30` → the final commit of W5
Roots `chmod -R a-w` only after W1 finishes (the runner reads `first_stop_v1_vel15_2026-09-17` cells during validation) and only with no
Isaac process — same gate as a delete.

## Excluded from git, where they live
`isaac_so_arm101/p3_results/*` (8.4 G), `isaac_so_arm101/logs/*` (1.2 G), `datasets/p4/*`, every `*.npz`/`*.pt`/`*.mp4` under artifacts
→ `C:\PiperBackup_2026-09-30\mnt_data\` (hash-verified) and, for the five dependencies + bundle, `C:\Users\guerb\OneDrive\Documents\PiperBackup_2026-09-30_critical_kit\`.
`/mnt/data/tmp/`, `/mnt/data/AIOS/` → not project record.
