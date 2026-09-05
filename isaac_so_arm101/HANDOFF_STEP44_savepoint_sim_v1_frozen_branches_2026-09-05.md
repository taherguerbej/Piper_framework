# STEP 44 — SAVEPOINT 2026-09-05: sim-v1 frozen at a tag, `freeze/sim-v1` and `dev/hw-mainset` opened, RUN_DEMO.md written and smoke-verified from a worktree of the tag. No experiments.

Read this before STEP42/43. Nothing was measured today except one smoke episode of the live demo (§4).
Policies unchanged: v5-S `model_399.pt`, v5-R `dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt`,
student `phasec_seed20260902/phaseC_seed20260902_selected.pt`.

---

## 0. What exists now

| object | value |
|---|---|
| commit 1 — STEP43 artefacts | **`db8282bae`** on `version-deployment-package`: 27 files, 349 KB, 0 `.pt`/`.npz`/`datasets/`/videos (verified on the staged list, §1) |
| commit 2 — this savepoint | **`efef490f0`** = the tagged commit: HANDOFF_STEP44, `RUN_DEMO.md` at the git root, the strategy doc's header paragraph |
| commit 3 — the closing commit | the tip of `freeze/sim-v1` (`git log -1 freeze/sim-v1`), cherry-picked onto `dev/hw-mainset`: the §4 smoke record into RUN_DEMO.md §(a)/§(e) and this file. Nothing else ever lands on `freeze/sim-v1` |
| tag | **`sim-v1-phase1b-closed-2026-09-05`**, annotated; message = STEP42 §1 table + §2 configuration + the three checkpoint paths + the pilot dataset path (outside the repo) |
| `freeze/sim-v1` | created at the tag. Receives ONE closing commit (the §4 smoke record into RUN_DEMO.md and this file), then **is never committed to again** |
| `dev/hw-mainset` | created at the tag. **All future work goes here**: HW-0 capture scoring (`scripts/hw/hw0_perception.py` on a real capture), the batched generator runs (smoke → 5k gate → main set, STEP43 §3), the main set, HW-1. Strategy amendments land here too |
| `version-deployment-package` | left where it was after commit 2; nothing further lands on it |

## 1. Commit 1: what went in, what stayed out, and why

In (STEP43 §4's list, complete): `scripts/rsl_rl/v5s_phase1b.py` (`--freeze-dwell`, the failed settle-rule flags,
`--live-episodes`, the dwell status line, the ratchet hold, the `freeze_rule` result block), `run_b3_lprime.sh`,
`run_b3_dwell.sh`, `scripts/hw/hw0_perception.py`, `scripts/vision/p3_isaac_batched.py`, the nine
`B3{lp,dwell300,dwell300h}_seed*/phase1b.json`, `phase17/18/19*.log`, `hw0_smoke/` (hw0.json + six contact PNGs;
`capture.npz` is ignored as it should be), HANDOFF_STEP42 and STEP43, and `live_step43/live.log` — **force-added**
past `**/*.log*` because it is the only record of the six §1.4 live episodes (100 KB).

Out, deliberately, and still on disk:
- the five per-env CSVs over 2 MB (`find_step33/{acquisition_per_env,reachability_per_target}.csv`,
  `regime_step34/per_env.csv`, `rest_step35/agg/per_env.csv`, `rest_step36/agg/per_env.csv`; 19 MB) — the STEP42
  savepoint's rule ("stay on disk, regenerable"), kept;
- `demo_step37_smoke/`, `demo_step37_smoke2/` (STEP37 smoke runs, 2 MB of contact PNGs, cited by no handoff) and
  `p4_smoke_p2/20260902_1650{58,123}_*` (P4 smoke part 2 re-runs, cited by no handoff);
- `AIOS/` (its own git repository) and `tmp/` (session scratchpads).
If any of these should be in the frozen state, it goes on `dev/hw-mainset`; the tag is not moved.

Every `*.npz` (16 MB per B3 seed) and every `log.txt` (540 KB of Isaac stdout per seed) under `p3_results/v5s_noise`
is ignored by rule and was not staged.

## 2. The freeze

The tag points at the state that produced HANDOFF_STEP42 §1 (latch 128/128 in ~9 steps, 0 false latches, reach
128/128, end error 2.4–2.9 mm) and STEP43 §1.3 (freeze by dwell, error at freeze 2.2 / 3.6–4.0 mm, 0 timeouts),
plus the three documents of commit 2. The result depends on three files git does not carry — the two policy
checkpoints under `logs/` and the student checkpoint under `p3_results/p4_pilot_ld1/` — and on the pilot dataset at
`/mnt/data/datasets/p4/pilot_5k_ld1`, which is outside the repository. Their paths and sha256 prefixes are in
`RUN_DEMO.md` §(a) and the tag message. **Back those four up with the tag; the tag alone cannot reproduce the demo.**

## 3. RUN_DEMO.md

At the **git root** (`/mnt/data/RUN_DEMO.md`, beside `WORKSPACE_GROUND_TRUTH.md`), not under `isaac_so_arm101/`.
It holds (a) the prerequisites by path and version, (b) the STEP43 §1.4 shell line verbatim — recovered from the
previous session's transcript, not from `~/.bash_history` (empty for it) — with every flag explained, (c) the
explanation, the windows, the six status lines and the summary-line format with the STEP41/43 expected values, (d)
what the demo does not show, (e) the smoke record.

Two things to know about it:
- **The brief asked for "the explanation below, verbatim" and no explanation was attached to the brief.** §(c)'s
  opening paragraph is mine, drawn from STEP42 §2/§4 and the strategy doc, and says so in a call-out. Replace it if
  the intended text exists.
- `--live` already forces `--latch-mode base` and `--post-success-hold` in code (`v5s_phase1b.py:58-59`); the
  command spells both out anyway, as asked, so the configuration reads off the command line.

## 4. Verification from a fresh worktree of the tag — PASS

`git worktree add --detach <scratch>/wt-sim-v1 sim-v1-phase1b-closed-2026-09-05` (HEAD `efef490f0`, exact-match
tag; 1,543 files; removed afterwards). Supplied to the bare checkout, nothing else: the two policy checkpoints by
absolute `--v5s-ckpt` / `--v5r-ckpt` (`logs/` is ignored), the student checkpoint symlinked at its hard-coded relative
path (no flag exists — `v5s_student_adapter.py:50`), and the working checkout's `.venv/bin/python` by absolute path.
The documented command with `--live-episodes 1`, foreground, `DISPLAY=:0`, seed 4343:

```
[live] episode 0: latch step 9  latch error 0.9 mm  3cm crossing 282  freeze step 582  error at freeze 2.4 mm  end error 4.0 mm  inter-arm min 0.282 m  would-be aborts 0
```

Exit 0 by itself after `[live] stopped`, 105 s wall (15:24:58–15:26:43, ~60 s of it Isaac start-up), 0 tracebacks,
`--outdir` empty (nothing recorded, as documented). **Identical to STEP43 §1.4 episode 0 on all seven printed fields
except the end error (4.0 vs 6.4 mm)** — the §1.4 episodes ran the last-command hold that STEP43 §0 retracted; the
frozen code holds by ratchet, and the smaller post-freeze drift (+1.6 vs +4.0 mm) is the direction STEP43 §0 measured.
So the tag reproduces the live result from a fresh checkout, not merely launches.

**GPU memory, N = 1 live run: 4,943 MiB peak for the python process, 6,018 MiB total on the card** (nvidia-smi, 51
samples 2 s apart, desktop baseline ~0.9 GB). Recorded in RUN_DEMO.md §(a).

## 5. Where work continues

`git checkout dev/hw-mainset`. In order, from STEP43 §3 and §2 — none of it run:

1. `sudo nvidia-smi -pl 115` (the 50 W cap is why renders are 2.2× slower than STEP16; a laptop driver may refuse).
2. Batched generator smoke: `.venv/bin/python -u scripts/vision/p3_isaac_batched.py --num-envs 8 --frames 160 --range-envelope pilot --principal-point nominal --out p3_results/p4_batched/smoke_n8`.
3. The 5k gate at N = 64 against `/mnt/data/datasets/p4/pilot_5k_ld1/report.json` (pilot design, STEP15 bands).
4. Only after the gate: the main set at the real K (`--principal-point zed`, `--range-envelope deploy`), 150k frames to `/mnt/data/datasets/p4/main_150k`.
5. HW-0: a capture-only rig session (`capture.npz` + `positions.csv` per the contract in STEP43 §2), then `hw0_perception.py` on it.

STEP42 §3's not-measured list is unchanged and carries: hardware entirely, sim sag vs hardware hold, the main set,
the grasp tolerance, viewpoint-dependent occlusion, v5-R post-reach behaviour, one-seed-live.

## 6. Retractions

None today. For the record, STEP43 §4 said "memory notes for STEP43 NOT written"; a memory note covering STEP43–44
is written with this savepoint.
