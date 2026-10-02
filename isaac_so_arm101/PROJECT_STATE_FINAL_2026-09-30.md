# PROJECT_STATE_FINAL — 2026-09-30 (W0 state audit; read-only; nothing launched, nothing moved)

Audited from the tree, the roots and the process table on 2026-09-30, not from memory. Last recorded state before this
was STEP113 (2026-09-17 01:35, `HANDOFF_STEP113_vel15_rl_build_gates_2026-09-17.md`). Branch `dev/hw-mainset`, git root `/mnt/data`.

## 0. Headline

- **Nothing has happened since the morning of 2026-09-17.** One commit after STEP113 (`afeb5daa2`, 01:25:52, the seed-0 runner's
  gate-(b) relaxation); three files touched after that, all before 10:30 the same morning (two operator live-viewer attempts, ESC'd,
  nothing summarised). Zero files modified in either repo in the 13 days since.
- **vel15-RL seed 0 was LAUNCHED at 01:25:52 and died within ~60 s.** `wd1_wt0_seed0/train/` holds `env_cfg.json`, `runner_cfg.json`,
  a 6-row `episodes.csv`, an 88-byte (empty) tfevents file and no checkpoint; `train.log` ends after "env built 15 s … iters 2000" with no
  traceback and no exit line; the outer `run_vel15_rl_seed0.log` stops at "=== 1. train seed 0". Killed, not crashed. **W1 is live.**
- **The runner will not relaunch as-is** (§3). The aborted `train/` dir must be moved aside first — that is the one W1 precondition the
  prereg does not cover.
- **The machine rebooted today at 15:19.** No Isaac, training, monitor, tensorboard or tmux/screen process exists; GPU 971 MiB / 8151 MiB
  used by the desktop, no compute apps. MemAvailable 7.6 GB (below the 8 GB gate for an Isaac launch — close the VS Code python LSPs
  or check again before W1).
- **All five out-of-repo dependencies are present and hash-match their recorded values** (§5). The wrap-up plan lists four; there are five.
- **Nothing is backed up anywhere but this disk.** `/mnt/data` is one NVMe (938 G, 96 G used).

## 1. Timeline since STEP113 (from mtimes and git)

| when (09-17) | what | evidence |
|---|---|---|
| 01:20–01:21 | seed-0 gates run (smoke default/vel15, starts 30000, DISJOINT PASS) | `p3_results/vel15_rl_2026-09-17/gates/*` |
| 01:25:52 | commit `afeb5daa2` (gate (b) = hard clauses only); runner launched the same second | `git log`; `artifacts/vel15_rl_2026-09-17/run_vel15_rl_seed0.log` |
| 01:26 | training process gone; 6 episodes logged, no iteration completed | `wd1_wt0_seed0/train.log`, `train/episodes.csv` (215 B) |
| 10:20–10:26 | operator live D2 viewer runs, seeds 22347 (replay) and 121939 (fresh), both stopped with ESC | `p3_results/d2_live_replay_2026-09-17/`, `d2_live_2026-09-17/`, `artifacts/d2_live_2026-09-17/run_d2_2_live_fresh.sh` |
| 09-18 → 09-30 | nothing | `find -newermt` over both repos: 0 files |

## 2. Git

- `dev/hw-mainset` = `afeb5daa2` (2026-09-17 01:25). `main` = `2898193b0` (07-31, stale); `origin/main` = `a02eb5695` (06-27, stale — the
  remote has none of this project).
- Frozen branches (never committed to again): `freeze/sim-v1` `8cc0f5481`, `freeze/d2-v1` `36b9d7917`, `freeze/d2-2-v1` `c0d95e80b`.
- Tags (3): `sim-v1-phase1b-closed-2026-09-05` → `efef490f0` (annotated; lists the 4 sim-v1 dependencies with sha256);
  `d2-usable-view-v2-closed-2026-09-16` → `36b9d7917` (annotated; covers HANDOFF_STEP95..103);
  `pipeline-closed-vel15-2026-09-16` → `c0d95e80b` (annotated, one line; covers HANDOFF_STEP109). **No tag lists the vel15 dependencies
  or the D2 roots by name/hash** — that is W2.1.
- Worktree `oscbf-piper-fork.worktrees/tier1_memory_hat` at detached `283f41e1a` (09-15): `ap1_osc.py` +18/−1 uncommitted, untracked
  `ap_estimated_memory.py`, symlinked `p3_results/*` and `logs`. Tier 1 (W=3 vs W=30 memory on vf_hat) built, never launched (STEP94).
- **One tracked modification:** `oscbf-piper-fork/oscbf/dual_arm/dual_config.py` (+12/−5: `arm_weights`, `relax_cbf`, `solver_tol` on
  `DualPiperFullConfig`; defaults reproduce the identity objective). It belongs with 8 untracked files in `oscbf/dual_arm/` (`ap_coupled.py`,
  `ap_coupled_smoke.py`, `ap_execution_v1.json`, `ap_isaac_bridge.py`, `ap_live_yield.py`, `ap_stored_geometry_audit.py`, two tests) =
  the **coupled executor v1/v1.1, SHELVED 2026-09-12** (`HANDOFF_AP_COUPLED_EXECUTION_v1_shelved_2026-09-12.md`). Not part of any registered
  number. W2.3 decision: commit as an explicitly shelved unit, or leave out with a pointer — never silently swept in.
- Untracked, by class: `isaac_so_arm101/p3_results/*` (61 roots, 8.4 G — the evidence, gitignored by design); `oscbf-piper-fork/artifacts/*`
  (190 M, run scripts + manifests + JSON readouts, ~30 dirs untracked); `/mnt/data/tmp/` (27 M fixture npz + a review dir, scratch);
  `/mnt/data/AIOS/` (Nexus, unrelated project).

## 3. vel15-RL seed 0 — status and W1 preconditions

Status: **launched 09-17 01:25:52, killed ≤ 60 s later, zero iterations. NOT RUN. No validation cells, no readout, no decision line.**

The prereg is intact: `VEL15_RL_PREREG_2026-09-17.md` sha256 `2a4d2a51…94d3d77` = the recorded value, commit `422f0e85b`.
The six source files the runner pins (`train_ap.py`, `ap_rl_env.py`, `ap_rl_episode.py`, `ap_rl_action.py`, `ap_osc.py`, `ap1_osc.py`)
hash-match `p3_results/vel15_rl_2026-09-17/source_sha256_seed0.txt` at HEAD — no drift. Every path the runner references exists
(`model_399.pt`, the three `first_stop_v1_vel15_2026-09-17/circle_seed2234{5,6,7}` cells, `ap31/radial/bitid_default_seed12345`,
`test_ap_scene_disjoint.py`, `stage0_noop_gate.py`).

Preconditions the operator must settle before launching (none of them is a prereg change):
1. **Stale aborted dir.** Runner stage 1 tests `train/summary.json` (absent) → re-runs `train_ap.py`, which REFUSES a non-empty `--outdir`
   (`train_ap.py:47-49`) and the runner does not pass `--overwrite` → falls through to `exit 5`. Fix = move
   `p3_results/vel15_rl_2026-09-17/wd1_wt0_seed0/` to `wd1_wt0_seed0_ABORTED_20260917_0126/` (keep it — it is the record of the launch),
   conditioned on no Isaac process. Do not pass `--overwrite` (it would delete the record).
2. **MemAvailable ≥ 8 GB** at launch (7.6 GB now with the VS Code LSPs up).
3. **≈ 3.5 h training + 6 validation cells + readout**, GPU exclusive; the runner is `setsid`/nohup-style — watch it in the foreground.

What §3 of the prereg actually says, read today:
- **Halt (seed 0)** is single-seed by construction: lb vs circle 145 ≤ 0 → "stop the branch and report: the negative result replicates
  on the faithful plant. Seeds 1 and 2 are not trained." → **the wrap-up's halt branch is the prereg as written, no amendment.**
- **Non-halt branch:** the prereg continues to seeds 1–2 and the "learnable" claim needs *beats both* on every seed. The wrap-up trains no
  further seeds regardless → **this branch IS an amendment** and must be written and committed before the launch: "if seed 0 does not halt,
  the result is reported as a single-seed diagnostic (three-way reading applied to seed 0 alone), no claim, seeds 1–2 queued (QUEUE.md)."
  The pre-recorded readings (a)/(b)/(c) and the mechanism readout still apply unchanged.
- The **plateau rule** on seed 0 is "recorded, not enforced" (§4) → seed 0 trains the full 2000 iterations; the forgone-gain number is
  reported with its "blind to a later gain of up to 7.5 pp" caveat and nothing is enforced on it (there are no seeds 1–2 to enforce on).

## 4. Running now

Nothing. Uptime since 2026-09-30 15:19:58. No process matches isaac / train_ap / ap1_osc / run_vel15 / tensorboard / monitor;
tmux and screen are not installed. GPU: 971 MiB used, 0 compute apps, 19 % util (desktop).

## 5. Out-of-repo dependencies (verified 2026-09-30, sha256 recomputed)

| # | what | path | bytes | sha256 (recorded → matches) | belongs to |
|---|---|---|---|---|---|
| 1 | v5-S searcher | `isaac_so_arm101/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt` | 982,331 | `fce2dd83…4ab5113a` ✓ (sim-v1 tag, RUN_DEMO) | sim-v1, d2-v1, d2-2-v1, vel15-RL runner |
| 2 | v5-R reacher (j5clip) | `isaac_so_arm101/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt` | 1,022,325 | `cd57bc42…100cb346` ✓ (sim-v1 tag, RUN_DEMO) | sim-v1, D2-2 reach |
| 3 | sim-v1 student (Phase C, seed 20260902) | `isaac_so_arm101/p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt` | 1,637,501 | `b729da9e…9b564a08` ✓ (sim-v1 tag) — **hard-coded path, no flag** (`v5s_student_adapter.py:50`), symlinked into worktrees | sim-v1 |
| 4 | AP student (retrained on leaves, seed 20260901) | `isaac_so_arm101/p3_results/ap0/student_retrain/phasec_seed20260901/phaseC_seed20260901_selected.pt` | 1,637,501 | `c6dec4dc…18b81de5` ✓ (PERCEPTION_SPEC_V1.md) | every AP/D2/vel15 line; the "student-gate-base-rd1d(-diag)" in STEP49–56 is this configuration's run LABEL, not a separate file |
| 5 | pilot dataset (sim-v1 student's training set) | `/mnt/data/datasets/p4/pilot_5k_ld1` | 72 M, 17 files | per-file list: `isaac_smoke.npz` `5a917c41…`, `manifest.csv` `c8861879…`, `report.json` `674f1a44…`, `identity.txt` `fb2dbdbc…` | sim-v1 (provenance only) |
| 6 | **leaf-mix dataset (AP student's training set) — NOT in the plan's list** | `/mnt/data/datasets/p4/ap0b_leafmix_5k` | 49 M, 15 files | `isaac_smoke.npz` `88ab1960…`, `manifest.csv` `d6c0ba6a…` | PERCEPTION_SPEC_V1 provenance (STEP46) |

Also on disk and worth the same backup pass: the whole `logs/rsl_rl` tree (903 M — every v5-S/v5-R variant incl. the 3j/3l ablations),
`datasets/p4/pilot_5k` (72 M, pre-LD-1), and the three retrained-student seeds (`ap0/student_retrain/phasec_seed2026090{1,2,3}`).
Full per-file manifests are W2.2's job; the numbers above are the audit's spot-check.

## 6. Results roots — what is frozen, what is not

61 roots under `isaac_so_arm101/p3_results` (8.4 G). Read-only (chmod'd) + `source_sha256.txt`: the ten D2 roots of 09-16
(`d2_1a/1b/1c/1d`, `d2_2026-09-16`, `d2_confirm_62345`, `d2_2_reach`, `d2_2a_reach600`, `d2_2b_confirm_62345`, `tier1_memory_hat`) and
`vel15_comparators_2026-09-16`. Read-only without a manifest: `d2_live*`, `d2_2_live`, `sprint1_confirm_42345`, `sprint1_live_v2_42345`.
**Writable and un-manifested, but carrying registered numbers:** `vel15_aa_2026-09-16` (manifest yes, still rw),
`first_stop_v1_vel15_2026-09-17` (manifest yes, rw — the W1 comparator cells live here), `vel15_rl_2026-09-17` (rw, gates manifest only),
`phaseD` (334 M, rw, the halted grid + V-HALT record), `phaseA`, `phaseC`, `ap0`…`ap37`, `stage0*`, `v5s_noise` (2.9 G).
No root is under any git tag by name except through the handoffs that cite it. → W2.1 list = the rw roots above, at minimum
`first_stop_v1_vel15`, `vel15_aa`, `vel15_rl` (+ seed 0 if run), `phaseD`, `sprint1_*`.

Backup sizing for W2.2: p3_results 8.4 G + logs/rsl_rl 0.9 G + artifacts 0.19 G + datasets/p4 0.19 G ≈ **9.7 G**; the registered subset
(D2 + vel15 + sprint1 + phaseD + ap0 + the two students + two datasets + two policies) ≈ 3 G.

## 7. Half-done / shelved / never run

- Coupled executor v1/v1.1 (`dual_config.py` mod + 8 files): shelved 09-12, uncommitted (§2).
- Tier 1 memory-on-vf_hat: built in the worktree, never launched (STEP94).
- Phase-D grid `grid_e0`: halted by V-HALT FAIL (STEP94); launcher `next` must never be run there.
- FK-mask sweep: closed as a non-lever (STEP111); prereg `537ead341` stands as the record.
- Store rule (Item 2 top-3 c_hat), U-stop under vel15, right-arm velocity limit, HIDDEN, main set, hardware: never started (→ QUEUE.md).
- vel15-RL seed 0: aborted launch (§3).
- Live D2 demo 09-17 morning: two viewer sessions, no summary; the committed videos from STEP103 remain the D2 stills source for W4.3.

## 8. Memory-index defect (session tooling, not the project)

`~/.claude/projects/-mnt-data/memory/MEMORY.md` is 26.2 KB against a 24.4 KB load limit: the three newest entries (D2-2 pipeline closed,
FK-mask non-lever, VS Code wedge) were cut from recall this session. 52 of 59 lines exceed 220 chars. Fixed in this W0 pass by
archiving the verbose index to a topic file and rewriting the index as one-line hooks (see HANDOFF_W0).

## 9. Decisions the operator owes before W1 (in order)

1. Backup destination for §5 (+ the roots in §6) — I recommended this moves ahead of W1; nothing here changes that.
2. Approve moving `wd1_wt0_seed0/` → `wd1_wt0_seed0_ABORTED_20260917_0126/` (§3.1). I do not do it in W0.
3. Approve the one-paragraph prereg amendment for the non-halt branch (§3), to be committed before the launch line is handed back.
4. Whether to launch W1 at all — the thesis stands without it as "negative result on the 0.15 plant; plant-independence untested".

## 10. Update 2026-09-30 16:00 — §9 item 1 RESOLVED
Off-disk backup made and hash-verified on the Windows NTFS partition (other physical NVMe): `C:\PiperBackup_2026-09-30\` — 19,067 files / 12.49 GB + git bundle (9 refs, complete) + 223 MB critical kit; 19067/19067 hashes match. Cloud leg prepared (GitHub key not yet authorised; OneDrive folder available) — operator decision. Details: `HANDOFF_W0b_backup_2026-09-30.md`. Also found: `.git` holds 19.5 GB of unreachable pack garbage; `/` is 97 % full.

## 11. Update 2026-09-30 16:25 — cloud leg CLOSED, §9 items 2–3 prepared
- GitHub: 5 branches + 3 tags pushed (SHAs identical). OneDrive: `critical_kit/` (223 MB) in `C:\Users\guerb\OneDrive\Documents\PiperBackup_2026-09-30_critical_kit\`, hash-verified; syncs on next Windows boot.
- §9.3: `VEL15_RL_PREREG_AMENDMENT_1_2026-09-30.md` written (sha `a1fdb931…`), **not committed** — operator commits before launch.
- §9.2: the rename was refused by the session's permission classifier; **operator runs it** (exact line in `HANDOFF_W1_prep_2026-09-30.md` §2). Until then the runner exits 5.
- §9.4 still open. Launch sequence in HANDOFF_W1_prep §3. `git gc --prune=now` now safe (push landed) — operator's call.

## 12. Update 16:12 — accidental relaunch at 16:05 (plain-terminal paste): refused as predicted, exit 5, nothing trained, two 09-17 logs overwritten and restored from the backup; amendment still NOT committed; MemAvailable 6 GB with swap FULL (VS Code extension host 2.7 GB + Firefox) → free RAM before the real launch. See HANDOFF_W1_prep §5.

## 13. Update 16:25 — W3 thin pass written; W2 plan awaiting approval
`RESULTS_REGISTER.md` (130 rows, A–H); 13 headline rows TRACED against their score files today (E5, E14, E17, E20, E24, E25, F1, F3–F7, F9 — every number matched the handoff). `W2_COMMIT_PLAN_2026-09-30.md` = three commits (A record / B artifacts / C shelved executor, C1 recommended) + tag names; nothing committed. vel15-RL seed 0 RUNNING since 16:10:10 (it ~107 at 16:23, ~7 s/it, RAM 3.2 GB after the operator killed the extension host; monitor armed).

## 14. Update 16:32 — W4 drafts
`CONTRIBUTIONS.md` (six, each bounded by a named limitation) and `LIMITATIONS.md` (11 items) drafted from the register; PROPOSALS, not adopted. Register: 25 rows TRACED today (+1 partial), 32 ROOT-NAMED mentions left (mostly A/B searcher rows in `v5s_noise/`).
