# STEP70 — what is ready to SHOW, today, and what the CLEAR situation looks like

2026-09-10, `dev/hw-mainset`, HEAD `ebc642330`. **Inventory only — nothing ran, nothing changed,
nothing committed.** No Isaac, renderer, CUDA or hardware was launched; the only computation was
CPU-side reading of stored arrays under `p3_results/`. Prompted by "what ready-to-show sim do we
have", then narrowed to "the CLEAR situation" (the latest AP work).

---

## 0. The answer in one table

| # | what | how long | state |
|---|---|---|---|
| 1 | **sim-v1 Phase 1b live end-to-end** — search → latch → reach → freeze, two windows | ~2 min start + 43 s/episode | **frozen, polished, prerequisites verified on disk today** |
| 2 | the same demo **with leaf occluders** | same | works; the flag is **uncommitted**; N = 2 episodes of evidence |
| 3 | **AP-3 stack under the viewer** (recovery from occlusion) | ~77 s | runs, config verified identical to a real cell; **not reproducible, and the watched episode failed** |
| 4 | **STEP37 paired videos** (reference vs student), 4 mp4 | instant | on disk, no GPU |
| 5 | **AP-2 contact sheets** — 24 PARTIAL episodes, 12 panels each | instant | on disk, no GPU; **§3 is the caveat** |
| 6 | legacy Genesis CBF clips (June 2026) | instant | `/mnt/data/genesis_videos/*.mp4`, pre-Isaac work |

**The one thing to show if there is time for one thing: #1.** It is the only asset that is frozen,
tagged, documented end to end (`/mnt/data/RUN_DEMO.md`), and reproduces its published numbers.

---

## 1. The live demo (#1) — checked ready today

```
/mnt/data/run_demo.sh 3                       # 3 episodes, then exits by itself
TARGET_X="0.25 0.40" /mnt/data/run_demo.sh 3  # the frozen sim-v1 box exactly
```

Preflight run by hand at 2026-09-10 — every item the frozen checkout does NOT carry is present:

| item | state |
|---|---|
| `.venv/bin/python` | OK |
| v5-S `model_399.pt`, v5-R `model_1499.pt` | OK |
| student `phaseC_seed20260902_selected.pt` (hard-coded, no flag) | OK |
| `oscbf/robot_ops/homing.py` at the absolute path | OK |
| pilot dataset `/mnt/data/datasets/p4/pilot_5k_ld1` (provenance only) | OK |
| X on `:0` | OK |
| GPU | 942 MiB used of 8151 — the run peaks at 4.9 GB, fits |
| RAM | MemAvailable 7.6 GB (bar 6.0) |
| a competing Isaac process | none running |

Expected per-episode line (STEP43 §1.4, six episodes): latch at step 9–46, latch error 0.4–1.5 mm,
error at freeze ~2.2 mm, 0 would-be aborts. **This is itself a CLEAR-situation demo**: the sim-v1
scene has no occluders, so the target is fully visible and the student claims it within ~10 frames.

## 2. What the latest work (STEP68/69) can and cannot show

The last part — the `first_stop_v1` episode contract — is **offline rescoring of stored
trajectories**. Its result is a number, not a picture:

| driver | correct stop @300 (primary) | true CLEAR @300 |
|---|---:|---:|
| circle | 149/384 (38.80 %) | 210/384 (54.69 %) |
| D4 memory | **178/384 (46.35 %)** | 240/384 (62.50 %) |
| oracle | 170/384 (44.27 %) | 233/384 (60.68 %) |

Independently reproduced in STEP69 from a scorer written off the contract prose. **The cells those
numbers come from — `p3_results/stage0b/k1_mixed/*/` — contain ZERO images.** Arrays only
(`ap2.npz`, `per_env.npz`, `adapter.npz`, `start_state.npz`, …). There is nothing to project from
the primary endpoint.

## 3. The nearest pictures of a CLEAR situation, and their caveat

`p3_results/ap2/watch_memory_seed12345/` — the AP-2 memory-driver cell, K = 3, seed 12345, 24 PARTIAL
episodes dumped as 12-panel contact sheets (`sheet_envNNN.png`) plus 888 annotated frames. Each panel
carries the regime, true `vf`, `c_hat`, the claim count, the commanded vs executed direction, the
yellow ring (true target) and the cyan cross (student keypoint).

Scored from that cell's own arrays (CPU, today):

| | count |
|---|---:|
| dumped PARTIAL episodes | 24 |
| reached **true CLEAR** within the 300-step budget | **14** |
| never reached CLEAR (max vf 0.51–0.87) | 10 |
| carried an **earlier false stop** | **20 of 24** |

**The caveat, and it is the whole point.** In this cell `exited` / `exit_step` records the **TRUE
visibility crossing** (`vf ≥ 0.90`), not the deployable stop — `false_exit_step` is the separate
array for a stop that fired while not CLEAR. So a sheet whose last panels read `EXIT at k=234
(vf>=0.90), holding` is showing **the target becoming visible**, not the policy correctly deciding to
stop. Under `first_stop_v1` the episode would have **ended at the first (p) stop**, and 20 of these 24
episodes have one — most at k+2. *Most of these sheets tell a recovery story that the current
contract scores as a terminal false stop.* Do not narrate them as successes.

**One episode survives both readings: `sheet_env110.png`.** Start vf **0.19** (target behind a leaf,
two panels read HIDDEN at vf 0.00), recovering to **0.99**, true CLEAR at k+234, **and no false stop
at any point** — the only dumped env that both recovers and never falsely stops. The panel sequence
reads HIDDEN → PARTIAL → CLEAR with the student's cross snapping onto the sphere. That is the honest
picture of the CLEAR situation.

The honest counterpart, if a failure is wanted beside it: `sheet_env024.png` (0.28 → max 0.51, never
recovers, no false stop) or `sheet_env094.png` (0.21 → 0.64).

## 4. Recovery depth, all 24 dumped episodes

Reached CLEAR — `start_vf → max vf, CLEAR at k+n`:
110 `0.19→0.99 @234` · 46 `0.30→0.90 @264` · 57 `0.37→0.98 @215` · 107 `0.40→0.94 @259` ·
13 `0.62→1.00 @153` · 117 `0.67→1.00 @217` · 1 `0.69→0.93 @288` · 99 `0.78→0.91 @255` ·
92 `0.78→0.95 @146` · 98 `0.82→1.00 @14` · 55 `0.84→1.00 @11` · 66 `0.87→0.97 @12` ·
90 `0.88→1.00 @130` · 32 `0.90→0.96 @4`. All but env 110 carry an earlier false stop.

Never reached CLEAR: 94 `0.21→0.64` · 24 `0.28→0.51` · 121 `0.42→0.59` · 29 `0.46→0.58` ·
65 `0.61→0.71` · 20 `0.75→0.81` · 73 `0.76→0.77` · 119 `0.81→0.81` · 111 `0.84→0.87` · 71 `0.86→0.86`.

## 5. If a live CLEAR recovery is wanted

The AP stack runs under the viewer (STEP62, verified 29/29 config fields identical to the real D4
cell; 8 envs, 77 s, 6.1 GB GPU). Adding `--dump-envs partial --dump-every 25` regenerates sheets like
env 110's. **Two things must be said before it is shown:**

1. **ap2 cells are not bit-reproducible** — a student renders in the loop and the memory driver closes
   on its claims, so a sub-percent render difference compounds over 300 steps. STEP62 ran the same
   episode as `sheet_env001.png` (start vf 0.687, matched to 4 decimals at step 0) and it **never
   reached CLEAR**, where the 128-env cell's crossed at k+287. That is documented behaviour, not a
   regression, and it is why AP comparisons are population-level.
2. `--num-envs 8` draws roughly **one PARTIAL start**. Every AP rate is defined on the PARTIAL
   population, so the printed rates from a viewer run are n = 1 and carry no information.

So: a live AP viewer run is a demonstration of the *mechanism*, and it may well fail on the night. The
sheets are the evidence; the live run is the illustration. Do not promise an ending.

## 6. Gap, if a showable CLEAR situation on the CURRENT contract is wanted

Nothing on disk pictures the primary endpoint. Closing that gap means re-running one `stage0b/k1_mixed`
configuration with `--dump-envs partial --dump-every 25` and annotating the panels with the **(p) stop**
rather than the true crossing. Because of §5.1 the re-run's episode may not land where the scored one
did, so the sheet would have to be scored on its own arrays and captioned as its own episode — not
presented as a picture of the 46.35 %. Not started; not proposed as necessary.

## 7. Trap recorded

`exited` in an ap2 cell is the **true** visibility crossing, and reads as a clean 0.900–0.903 at the
stop on every row — which is exactly what a threshold crossing on the scored signal looks like, and
exactly what a correct deployable stop does **not** look like. Anyone scoring these arrays as if
`exited` were the (p) stop will read this cell as 14/14 correct stops. It is not; §3.
