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
~~W1 (vel15-RL seed 0) never ran~~ **RETRACTED in §6: it was launched twice and never completed;** the planned tags `wrapup-manifest-2026-09-30` / `vel15-rl-seed0-*` / `project-wrapup-*` were not made.
`.git` still 19.8 GB of unreachable packs. **RETRACTED (same day): "`git gc` is safe now" was wrong.** Unreachable objects are the only
copy of anything committed and later discarded. Hold `gc` until (1) a fresh clone is verified [done, §5], (2) the Windows backup is
re-checked against its sha256 manifest [NOT done: the partition was not mounted on 10-02], (3) the wrap-up tags exist [1 of 3, §5].

## 5. Follow-up the same day (external review of this push)
- **Visibility: PRIVATE.** Anonymous `api.github.com/repos/taherguerbej/Piper_framework` and the web page both return 404 (pushes succeed).
  `gh` is not installed on this machine.
- **Fresh clone verified.** `git clone --mirror` from GitHub into the session scratchpad: 6 branches + 3 tags, every ref equal to the local
  one, `git fsck --full` clean.
- **Secret scan of the whole history: clean.** Official gitleaks v8.30.1 (release tarball, checksum verified; the `gitleaks-py` pip package
  in the review was NOT used) over `--all`: 110 commits, ~657 MB, **no leaks found**. A pattern scan of every text object (keys, tokens,
  password assignments, sshpass) found 0, after a planted canary confirmed it fires. Personal data present, none of it a credential:
  the Jetson `frlagx@10.42.0.63` (private address) in `Dual_arm_deployment/HANDOFF_sim2real_deployment.md`, the author's school email in
  commit metadata, `/home/guerbej` and `C:\Users\guerb` in a few handoffs, third-party authors' emails in upstream files.
- **`START_HERE.md` at the git root** (`df57ff10d`): one page, links to CONTRIBUTIONS / LIMITATIONS / RESULTS_REGISTER / PROJECT_STATE_FINAL,
  folder map, frozen tags, the four checkpoints with full sha256 (recomputed 10-02, all match) and the two datasets, open items.
  It lives on `dev/hw-mainset`; **GitHub's default branch is still `main` (07-31)**, so a visitor does not see it until the default
  branch is switched (Settings → General → Default branch) or `main` is fast-forwarded (it is an ancestor; 108 commits behind).
- **Tag `wrapup-manifest-2026-09-30`** (annotated) → `128408bc2` (commit A), pushed; message carries the manifest sha256, the dependency
  hashes and all 68 roots. The manifest's own `git_tag` field says `project-wrapup-2026-09-30 (pending)`; the W2 plan reserves that
  name for the W5 final commit, and the tag message says so. `vel15-rl-seed0-*` and `project-wrapup-*` not made (W1 not run, W5 not done).
- **Not done, operator's:** add the supervisor as a read-only collaborator (needs their GitHub username; Settings → Collaborators);
  choose a private Release of the checkpoints vs the note already in START_HERE; re-verify the Windows backup; decide on W1.

## 6. Seed-0 status corrected; limitations closed out; `main` fast-forwarded (2026-10-02, later)
Operator decision (via the external review): skip the seed-0 run, close it in LIMITATIONS, fast-forward `main`.
- **RETRACTION (mine):** §4 and my 10-02 report said W1 "never ran". It ran. `p3_results/vel15_rl_2026-09-17/wd1_wt0_seed0/` was
  relaunched 2026-09-30 16:10:10 (runner log: gates OK, "1. train seed 0 16:10:11") and trained to **iteration 194/2000** (`train.log`,
  `model_0.pt`, `model_100.pt`, last write 16:34). journald: `systemd-logind: System is powering down` at **16:34:20** from the desktop
  session's end-session dialog → the run was killed by the power-off, not by an error. No validation cell, no readout.
- The review's suggested wording "never launched" was also wrong (two launches: 09-17 died at iteration 0; 09-30 above), and "all §5 gates
  passed" is only true with STEP113's disclosure that gate (b)'s numeric bar was set after its value was seen. The committed wording keeps
  the review's key sentence verbatim in substance: *whether the Phase-D negative result holds on the vel15 plant is untested.*
- Edited: LIMITATIONS item 3; CONTRIBUTIONS (iii) bound + "What is NOT claimed"; RESULTS_REGISTER F10 (status running → **not completed —
  untested**) and H10; START_HERE open items.
- **Commit-message error on the record:** commit B (`a6a749f7d`) calls `artifacts/vel15_rl_2026-09-17/run_vel15_rl_seed0.log` "the
  aborted 09-17 launch, zero iterations". That file was overwritten on 09-30 16:10 and records the 09-30 launch. Pushed history is not
  rewritten; this line is the correction.
- `main` fast-forwarded to `dev/hw-mainset` (it was an ancestor, 108+ commits behind) so the GitHub landing page shows START_HERE.md.
- **Supervisor added as a collaborator by the operator (2026-10-02).** The repository is now the hand-over. Still open: verify the Windows
  backup against its sha256 manifest, then decide on `git gc`.
