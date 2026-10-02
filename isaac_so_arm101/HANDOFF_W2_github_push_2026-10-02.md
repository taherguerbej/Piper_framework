# HANDOFF W2 — all internship work committed and pushed to GitHub (2026-10-02)

Operator's word: "I want to push all the work we do have on github" → "all work concerning my internship with dual arm robot".
Taken as the go for W2_COMMIT_PLAN_2026-09-30 (commits A, B, C1) plus the results readouts, then a push.

## 1. Commits on `dev/hw-mainset` (on top of `0357fa609`)
| commit | content |
|---|---|
| `128408bc2` A | wrap-up record: PROJECT_STATE_FINAL, HANDOFF_W0/W0b/W1_prep, RESULTS_REGISTER, CONTRIBUTIONS, LIMITATIONS, W2 plan, freeze manifest + generator, PROJECT_STATE_AP pointer line |
| `a6a749f7d` B | `oscbf-piper-fork/artifacts/` records of 09-12…09-17 (158 files), incl. the vel15-RL seed-0 log of the ABORTED 09-17 launch |
| `4e7a625b5` C1 | shelved coupled executor v1/v1.1 + `dual_config.py` (+arm_weights/relax_cbf/solver_tol, identity defaults) |
| `b0746f044` D | `p3_results/` readouts never committed (1,427 files: logs, JSON, CSV, overlays, tfevents) + a `.gitignore` rule for `p3_results/**/frames/` |

## 2. Pushed (`git@github.com:taherguerbej/Piper_framework.git`)
`dev/hw-mainset` afeb5daa2→b0746f044 and `main` a02eb5695→2898193b0 (fast-forward; the one commit main had never pushed).
After a fetch, all six branches equal their `origin/` counterparts; `push --tags --dry-run` = up to date (3 tags).

## 3. Deliberately NOT pushed
- **Raw frame dumps** `p3_results/**/frames/` (~220 MB, 3,686 PNGs: ap2, ap3, phaseC, D2 live). D2 ones are in the committed mp4s; all are in the backup.
- Gitignored as before: checkpoints (`*.pt`), `*.npz`, `logs/`, `datasets/p4/*` — in `C:\PiperBackup_2026-09-30` + critical kit.
- `/mnt/data/tmp/`, `/mnt/data/AIOS/` (not the internship).
- Third-party clones with no own work: `agx_arm_urdf`, `cbfpy`, `zed_ros2_ws`. `piper_control` (Reimagine-Robotics) has a
  small local tweak to `scripts/simple_move.py` (+ a copy and a prompt note) — early HW test, left in place, not pushed.

## 4. Still open (unchanged)
W1 (vel15-RL seed 0) never ran; the planned tags `wrapup-manifest-2026-09-30` / `vel15-rl-seed0-*` / `project-wrapup-*` were not made.
`.git` still 19.8 GB of unreachable packs — `git gc` is safe now that everything is on GitHub (operator call).
