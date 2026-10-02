# HANDOFF W1-prep — cloud leg closed, seed-0 relaunch prepared (2026-09-30)

## 1. Done
- **GitHub push** (16:10): `dev/hw-mainset` `afeb5daa2`, `freeze/sim-v1`, `freeze/d2-v1`, `freeze/d2-2-v1`, `version-deployment-package`
  and the 3 tags are on `github.com/taherguerbej/Piper_framework`, SHAs identical to local. `git gc --prune=now` on `/mnt/data` is now safe
  (reclaims ~19 GB of unreachable packs; also drops the `refs/claude/checkpoint-*` refs, which are not part of the record) — operator's call.
- **OneDrive** (16:20): `critical_kit/` (4 checkpoints, 2 datasets, git bundle, README, 39 files, 223 MB) copied to
  `C:\Users\guerb\OneDrive\Documents\PiperBackup_2026-09-30_critical_kit\` and hash-verified in place (`critical_kit_sha256.txt`, all match).
  It uploads on the next Windows boot with OneDrive signed in. The OneDrive root itself carries Windows' read-only attribute, hence `Documents`.
- **Amendment written, NOT committed:** `VEL15_RL_PREREG_AMENDMENT_1_2026-09-30.md` (sha256 `a1fdb931df53a658fe5d6db76b0e0593d1887e62881ebdded2f162b970cad158`):
  seeds 1–2 withdrawn under every outcome; non-halt branch = single-seed diagnostic under the three-way reading, no claim; halt clause
  unchanged; plateau rule recorded only. Must be committed BEFORE the launch.

## 2. Not done — the rename needs the operator
Moving the aborted launch directory was refused by the session's permission classifier (rename classed as destructive). Nothing was moved.
The runner still cannot start until it is done (train_ap.py refuses the non-empty dir). Operator runs, from a plain shell:
```
cd /mnt/data/isaac_so_arm101 && pgrep -f '[i]saac_so_arm101/.venv/bin/python.*scripts/rsl_rl' >/dev/null && echo "Isaac running - stop" || { mv p3_results/vel15_rl_2026-09-17/wd1_wt0_seed0 p3_results/vel15_rl_2026-09-17/wd1_wt0_seed0_ABORTED_20260917_0126 && mv /mnt/data/oscbf-piper-fork/artifacts/vel15_rl_2026-09-17/run_vel15_rl_seed0.log p3_results/vel15_rl_2026-09-17/wd1_wt0_seed0_ABORTED_20260917_0126/run_vel15_rl_seed0_ABORTED.log && echo RENAMED; }
```

## 3. Launch sequence (operator, in this order)
1. the rename above → prints `RENAMED`;
2. `cd /mnt/data && git add isaac_so_arm101/VEL15_RL_PREREG_AMENDMENT_1_2026-09-30.md && git commit -m "VEL15_RL_PREREG amendment 1: seeds 1-2 withdrawn, non-halt branch reported single-seed (wrap-up W1)"`;
3. `free -g | awk '/Mem:/{print $7}'` must print ≥ 8;
4. `cd /mnt/data/oscbf-piper-fork/artifacts/vel15_rl_2026-09-17 && setsid nohup bash run_vel15_rl_seed0.sh > run_vel15_rl_seed0.log 2>&1 < /dev/null &`
   (≈ 3 h 50 min; GPU exclusive; progress in `p3_results/vel15_rl_2026-09-17/wd1_wt0_seed0/train.log`; finished when the runner log shows `=== done`).

## 4. Backup currency
The Windows copy is a 15:52 snapshot. After W1 (and again after W2's tags) re-run the same rsync line from HANDOFF_W0b — it is resumable
and only moves what changed. The amendment file and this handoff are not yet in it.

Retractions: none.

## 5. Incident 16:05 — accidental relaunch, no damage to results
The operator pasted §3's block into a PLAIN terminal (my lines were written for the `!` prefix inside the Claude session): the `!`-prefixed
commit line did not commit (HEAD still `afeb5daa2`), `free -g` printed **5** (swap full: a VS Code extension host at 2.7 GB / 100 % CPU +
Firefox 3.8 GB), and the launch line ran with the aborted dir still in place → `train_ap.py` REFUSED the non-empty outdir after a 10 s
Isaac start → runner `exit 5` at 16:05:06, no process left, nothing trained. Collateral: the runner's `>` redirects overwrote the 09-17
`run_vel15_rl_seed0.log` and `wd1_wt0_seed0/train.log`; both restored from the hash-verified Windows backup as
`wd1_wt0_seed0/run_vel15_rl_seed0_20260917_ORIGINAL.log` and `wd1_wt0_seed0/train_20260917_0126_ORIGINAL.log` (sha `03674bf0…`, 2001 lines).
`source_sha256_seed0.txt` re-written 16:05 with identical hashes. Lesson (mine): hand the operator ONE plain-terminal block, no `!` prefixes,
no prose between commands.
