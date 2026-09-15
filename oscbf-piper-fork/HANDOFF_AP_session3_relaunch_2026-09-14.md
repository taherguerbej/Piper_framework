# Session 3 relaunched — corrected evaluator, seed 2 only

Operator instruction: “ok just relaunch the session”. Started 2026-09-14 at 16:18 Europe/Paris. Training reached iteration 1/2000 and 6,144 individual environment transitions; the original startup failure is cleared. This is a running session, not a completed result.

- Commit: `62c772abd` — existing evaluator-window repair and its regression test, committed after verification. No PPO/reward/seed/action/stop settings changed.
- New root: `/mnt/data/isaac_so_arm101/p3_results/phaseD/grid_e0_vfwindow_20260914`.
- Policy: `wd1_wt0_seed2`, training seed 2, scene seed 30014, N=128, 2,000 iterations.
- Training command matches the original plan except for the output directory.
- Supervisor PID at launch: 42435. Detached session survives this conversation turn.
- Session log: `<new root>/session.log`.
- Training log: `<new root>/stages/wd1_wt0_seed2_train.log`.
- After successful training, the normal launcher runs scene-disjointness and writes COMPLETE; the supervisor then writes `<new root>/health_seed2.json` and exits. It does not launch validation or another policy.

The old `grid_e0` root remains unchanged, with seeds 0/1 COMPLETE and the original failed seed 2 INCOMPLETE. Do not restart that root or overwrite its pins. No completed stages were imported into the new root. Its explicit `AMENDMENT.json` schedules seed 2 first; other policies remain NOT_STARTED. Source pins include the amendment and supervisor, and the standard launcher still verifies them.

Verification already performed: all four CPU evaluator regression functions passed, including the failing near-camera case, random leaf geometries, supersampling and tiling. The live isolation diagnostic on the exact failed scene seed 30014 passed 19/19 checks at N=128. Evidence: `artifacts/session3_startup_2026-09-14/verification.json` and `isolation_seed30014/summary.json` in this fork.

Remaining before confirmatory use: full confirmation/comparator impact audit and the required §6.1 readout. Historical seeds 0/1 used the old evaluator; equivalence across their training trajectories has not been established. Do not report them together with this run as an unchanged three-seed experiment. Further training or validation requires the next operator instruction; none is automatically scheduled.
