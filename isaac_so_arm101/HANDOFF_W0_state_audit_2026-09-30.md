# HANDOFF W0 — state audit for the project wrap-up (2026-09-30)

Read-only audit of both repos, the results roots, the process table and the five out-of-repo dependencies. Nothing was launched,
moved, deleted, chmod'd or committed. The deliverable is `PROJECT_STATE_FINAL_2026-09-30.md` (same directory); this note is the summary.

## 1. What the audit established
1. **No work happened between 2026-09-17 10:26 and today.** One commit after STEP113 (`afeb5daa2`, 09-17 01:25); zero file changes since
   09-17 morning in either repo. Machine rebooted today 15:19; nothing is running.
2. **vel15-RL seed 0 was launched at 01:25:52 on 09-17 and killed within a minute** — zero iterations, no checkpoint, no cells, no readout.
   W1 is live. Prereg sha and all six pinned source hashes match HEAD.
3. **The runner will not relaunch as-is:** the aborted `wd1_wt0_seed0/train/` makes `train_ap.py` refuse (`--overwrite` not passed) →
   `exit 5`. Move the dir aside (keep it as the launch record); do not wipe it.
4. **Prereg §3 halt branch = single-seed as written; the non-halt branch is an amendment** (seeds 1–2 dropped) that must be committed
   before the launch line goes out.
5. **Five out-of-repo dependencies, not four** — `datasets/p4/ap0b_leafmix_5k` (the retrained AP student's training set) is missing from
   the plan. All five present, sha256 matches the recorded values. Nothing is backed up off this disk.
6. **Uncommitted tracked change** `oscbf/dual_arm/dual_config.py` = the shelved coupled executor (09-12) with 8 untracked siblings — a
   W2.3 decision, never a sweep. Tier 1 worktree still mounted with its own uncommitted diff.
7. **Frozen vs not:** the ten D2 roots + `vel15_comparators` are RO + manifested; `first_stop_v1_vel15`, `vel15_aa`, `vel15_rl`, `phaseD`,
   `sprint1_*` and every AP root are writable. No tag names the vel15 dependencies or any D2 root.
8. `MEMORY.md` was over its load limit (26.2 KB / 24.4 KB); the three newest entries were being cut. Archived + rewritten this pass.

## 2. Retractions / corrections of my own earlier statements
- In the plan review I wrote "if §3 genuinely registers seed 0 as a standalone diagnostic … there's no amendment." Read today: that holds
  only for the HALT branch. The non-halt branch continues to seeds 1–2, so the wrap-up's "no seeds 1–2 regardless" IS an amendment.
- The user's dependency list of four is one short (item 5 above).

## 3. Operator decisions before anything else moves (from PROJECT_STATE_FINAL §9)
backup destination → approve the ABORTED rename → approve the non-halt amendment text → launch W1 or not.

## 4. Not done in W0 (by design)
No backup copied (needs a destination), no rename, no chmod, no commit, no tag, no memory-index content changed beyond the index format.
