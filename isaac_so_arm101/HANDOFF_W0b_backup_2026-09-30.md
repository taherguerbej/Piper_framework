# HANDOFF W0b — off-disk backup made and verified (2026-09-30)

Operator's word: "use the disk we have from windows … or cloud too". Done on the Windows partition; cloud prepared, not executed (§4).

## 1. Where
`/media/guerbej/Windows/PiperBackup_2026-09-30/` = `C:\PiperBackup_2026-09-30\` on the WD SN5000S NVMe (`/dev/nvme0n1p3`, NTFS) —
a different physical disk from `/mnt/data` (EMTEC X300). Volume was clean (`hiberfil.sys` header zeroed = full shutdown, no Fast-Startup
state), mounted rw with `windows_names`, no NTFS-illegal names in the copy set. 26 GB left on it afterwards (91 % used).

## 2. What (README.txt in the backup root carries the same, plus restore/verify commands)
- `mnt_data/`: rsync of `/mnt/data` minus .git, Isaac Sim, miniconda, IsaacLab, caches, tmp, AIOS, venvs, `__pycache__`. **19,067 files,
  12,490,536,261 bytes, 28 s at 454 MB/s, exit 0.** 8 symlinks skipped (tier1 worktree links; targets inside the copy).
- `piper_framework_git_2026-09-30.bundle`: 9 refs (dev/hw-mainset `afeb5daa2`, main, 3 freeze branches, version-deployment-package, 3 tags).
  `git bundle verify` → okay, complete history. **102 MB.**
- `critical_kit/` (223 MB): the 4 checkpoints + 2 datasets + bundle + README, own hash list — the drag-to-cloud unit.
- `MANIFEST_sha256_source.txt` (19,067 hashes computed at the SOURCE) and `VERIFY_2026-09-30.txt`: `sha256sum -c` at the destination
  **19067/19067 match, exit 0.** The five dependencies' hashes in the manifest equal the tag/spec-recorded values.

## 3. Two findings on the way
- **`.git` is 19.8 GB of packs but only 0.29 GB is reachable from the real refs** (0.82 GB from all refs incl. `refs/claude/checkpoint-*`
  rate-limit checkpoints, which hold committed scratchpad files under `tmp/claude-1000/`). Not touched. `git gc --prune=now` would reclaim
  ~19 GB — an operator decision (the checkpoint refs would go with it; they are not part of the record).
- **Root filesystem `/` is 97 % full (3.3 GB free).** Not a backup target; worth clearing before any long run writes logs there.

## 4. Cloud — prepared, needs the operator
- **GitHub** (`git@github.com:taherguerbej/Piper_framework.git`): the laptop's key `SHA256:t3v3EhBT…` is loaded but **not authorised on
  GitHub** ("Permission denied (publickey)"). Register `~/.ssh/id_ed25519.pub` at github.com/settings/keys, then from `/mnt/data`:
  `git push origin dev/hw-mainset freeze/sim-v1 freeze/d2-v1 freeze/d2-2-v1 version-deployment-package --tags`
  (largest tracked blob 23.6 MB; origin/main is an ancestor; ~100 MB total). I do not push.
- **OneDrive**: `C:\Users\guerb\OneDrive\` exists (personal, 68 KB). Copying `critical_kit/` into it would sync on the next Windows boot —
  not done without your say-so.
- No rclone/gdrive/aws on this machine; the session's Google Drive connector is unauthenticated and not suited to 12 GB.

## 5. Not done / caveats
- The copy is a snapshot at 15:52; anything written to `/mnt/data` later (W1, W2 tags) needs a re-run of the same rsync line (resumable).
- Fast Startup: if Windows is later shut down with Fast Startup on, do not write to C: from Linux until a full shutdown — reads are fine.
- Same laptop: theft/fire/PSU takes both disks. The cloud leg (§4) is the answer to that.

Retractions: none. The state file's §9 item 1 (backup destination) is resolved by this handoff; §5's "nothing backed up" no longer holds.

## Addendum 16:10 — GitHub push DONE
Key authorised; `git push origin dev/hw-mainset freeze/sim-v1 freeze/d2-v1 freeze/d2-2-v1 version-deployment-package --tags` exit 0. Remote `github.com/taherguerbej/Piper_framework` now holds all 5 branches + 3 tags (SHAs identical to local). `git gc --prune=now` is now safe whenever the operator wants it.
