# RUN_DEMO — sim-v1: the Phase 1b live end-to-end demo, frozen

**Tag** `sim-v1-phase1b-closed-2026-09-05` · **branch** `freeze/sim-v1` (created at the tag).
Neither the tag nor `freeze/sim-v1` is ever committed to again. All new work — HW-0 capture
scoring, the batched generator runs, the main set, HW-1 — lives on `dev/hw-mainset`, branched from
the same tag. This file documents the ONE command that runs the frozen result and what it shows.
The result itself is HANDOFF_STEP42 §1–2 (`isaac_so_arm101/HANDOFF_STEP42_*.md`); the freeze rule is
HANDOFF_STEP43 §1.3 and strategy amendment (l′).

---

## (a) Prerequisites

| item | value |
|---|---|
| checkout | this repository at the tag; the command runs from `isaac_so_arm101/` (git root is `/mnt/data`) |
| venv | `isaac_so_arm101/.venv` — uv-managed, Python 3.11.15, from `isaac_so_arm101/pyproject.toml` + `uv.lock`; gitignored, so it exists only in the working checkout at `/mnt/data/isaac_so_arm101/.venv`. Always run `.venv/bin/python -u` (never conda; without `-u` the terminal summary lines can be lost) |
| Isaac | Isaac Sim **5.1.0** (`5.1.0-rc.19+release.26219.9c81211b.gl`), IsaacLab **2.3.0**, isaaclab_tasks 0.11.6, rsl-rl-lib 3.0.1, torch 2.7.0+cu128, NVIDIA driver 580.173.02; experience file `isaaclab.python.rendering.kit` |
| GPU | RTX 5070 Laptop, 8 GB. **The N = 1 live run peaks at 4.9 GB for the python process (4,943 MiB, nvidia-smi per-process, 2 s polling over the whole run) and 6.0 GB total on the card with the desktop's ~0.9 GB** — measured on the §(e) smoke run. ~2 GB headroom: one Isaac process only, a second does not fit beside it on this 15 GB / 8 GB machine |
| v5-S searcher checkpoint | `isaac_so_arm101/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt` — the `--v5s-ckpt` default (`v5s_phase1b.py:32`); sha256 `fce2dd83…4ab5113a`; gitignored (`logs/`), on disk only |
| v5-R reacher checkpoint | `isaac_so_arm101/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt` — passed as `--v5r-ckpt` (required); sha256 `cd57bc42…100cb346`; gitignored, on disk only |
| student checkpoint | `isaac_so_arm101/p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt` — the Phase C head, seed 20260902, val-selected on the LD-1-fixed pilot; sha256 `b729da9e…9b564a08`; **hard-coded, no flag**: `scripts/rsl_rl/v5s_student_adapter.py:50` resolves it relative to the checkout the script runs from; gitignored (`p3_results/p4_pilot_ld1/**/*.pt`) |
| pilot dataset | `/mnt/data/datasets/p4/pilot_5k_ld1` — **OUTSIDE the repo**, never committed. The student's training set (5,000 frames, 500 episodes, seed 20260901, LD-1-fixed labels; `report.json`, `manifest.csv`, `identity.txt` there). Provenance only: nothing reads it at run time |
| operator home | read at run time by AST from the **absolute** path `/mnt/data/oscbf-piper-fork/oscbf/robot_ops/homing.py` (`scripts/analysis/operator_home_check.py:36`), so the deploy-stack checkout must sit at that path |
| display | X11 on `:0`. Two windows: the Isaac Sim viewer and a matplotlib/TkAgg wrist window (fonts from `/usr/share/fonts/truetype/dejavu/`) |
| RAM | ≥ ~8 GB `MemAvailable` before launch (15 GB machine) |

## (b) THE COMMAND

Verbatim, the shell line that ran STEP43 §1.4 (six episodes, 2026-09-04 22:38; its output is committed at
`isaac_so_arm101/p3_results/v5s_noise/live_step43/live.log`):

```
cd /mnt/data/isaac_so_arm101 && V5R=logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt; OUT=p3_results/v5s_noise/live_step43; mkdir -p $OUT; DISPLAY=:0 nohup .venv/bin/python -u scripts/rsl_rl/v5s_phase1b.py --v5r-ckpt $V5R --seed 4343 --outdir $OUT --latch-mode base --post-success-hold --freeze-dwell 300 --live --live-episodes 8 > $OUT/live.log 2>&1 &
```

The same thing in the foreground, so the summary lines print to the terminal (this is the form §(e) ran):

```
cd /mnt/data/isaac_so_arm101 && DISPLAY=:0 .venv/bin/python -u scripts/rsl_rl/v5s_phase1b.py \
    --v5r-ckpt logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt \
    --seed 4343 --outdir p3_results/v5s_noise/live_step43 \
    --latch-mode base --post-success-hold --freeze-dwell 300 \
    --live --live-episodes 1
```

| flag | meaning |
|---|---|
| `--live` | ONE env, Isaac viewer on `$DISPLAY`, real-time paced (sleeps to `step_dt` = 1/30 s), wrist window with the gate overlays, episodes loop with a new target each. In code `--live` also forces `num_envs = 1`, `latch_mode = "base"` and `post_success_hold = True`; the two flags below are spelled out anyway so the configuration reads off the command line |
| `--latch-mode base` | **the base-frame latch flag** (V3.1 (l)): the 10-claim stability window is taken on the FK-lifted base-frame points (diameter < 10 mm), not on the range |
| `--post-success-hold` | the reacher is frozen (grasp entry) once the freeze rule fires; hold = re-target to the current joint reading each step (ratchet hold) |
| `--freeze-dwell 300` | **the adopted (l′) rule**: freeze exactly 300 steps (10 s) after the first step inside 3 cm; no settle test, no timeout |
| `--live-episodes N` | stop after N episodes (0 = loop until ESC). `--live-episode-steps` is 900 by default |
| `--seed 4343` | episode k seeds `torch.manual_seed(4343 + k)`; the target draw follows |
| `--v5r-ckpt` | required; `--v5s-ckpt` defaults to the searcher path above |
| `--outdir` | required by the parser; **nothing is written in live mode** |
| `--target-x LO HI`, `--target-y`, `--target-z` | (dev/hw-mainset only, 2026-09-05) override the target command box in the root frame, m. Default = v5-R's trained box x 0.25–0.40, y −0.30 to −0.05, z 0.25–0.45. **`run_demo.sh` defaults to `--target-x 0.35 0.45`** (5 cm farther from the arms and the camera, same reacher precision: 2.7 / 3.6 mm at the freeze, N = 32); x 0.40–0.48 doubles it (4.4 / 7.8 mm). See HANDOFF_STEP44 §8. **The reacher's reachable band ends at x ≈ 0.56**: x 0.48–0.56 still reaches 32/32 at 12 mm, x 0.55–0.62 reaches 19/32, x 0.70 reaches 0/32 and stalls 130 mm short. The searcher latches fine at every distance |

**One command** (dev/hw-mainset): `/mnt/data/run_demo.sh [N_EPISODES]` runs the line above with a preflight; `TARGET_X="0.25 0.40" ./run_demo.sh` reproduces the frozen box exactly.

**Stopping: press ESC with the wrist window focused** (closing that window also stops). The process ends
by itself after `--live-episodes` episodes, printing `[live] stopped`. Isaac start-up with the viewer takes
1–2 min before the first `[p1b]` line; each episode is 13.3 s of transition + 30 s of policy rollout at real time.

## (c) What the demo shows

> The brief for this file asked for an explanation to be pasted verbatim; no text was attached to the brief.
> The paragraph below is drawn from HANDOFF_STEP42 §2/§4 and the strategy document. Replace it if the intended
> text exists.

Two Piper arms share one base plate, 0.32 m apart. The **left** arm carries the wrist camera (rendered at
224 × 126 with the ZED's scaled intrinsics) and is driven by the **v5-S searcher**, whose only perception
input is the **Phase C student**'s bearing — and its range, when the student claims it — read off the live
wrist frame every step. No privileged target information reaches either policy; the white GT cross in the
window is overlay only. The **right** arm is the **v5-R reacher**. It is WITHHELD until the **release gate
latches**: 10 consecutive frames on which the student is confident (`c_hat ≥ 0.90`), the keypoint is ≥ 20 px
inside the image, the FK self-occlusion mask is clear, and the FK-lifted base-frame points agree within 10 mm.
The latched point (window mean, base frame) then feeds v5-R's trained estimator every step; v5-R reaches it,
and 300 steps (10 s) after its link6 origin first comes within 3 cm of the true target the reacher is
**frozen** at its current joints — the grasp-entry pose. Each episode starts with both arms at the operator's
parking pose, runs the scripted V3.1 (i) transition to the frozen HOME / REST pair (400 steps, 13.3 s,
clearance monitored, held under 0.12 m), then hands both arms to the policies. A new target is drawn inside
the reacher's trained box every episode.

### Windows

1. **Isaac Sim viewer** (on `:0`): the one env — both arms on the shared base, the red target sphere. Orbit it
   freely; it does not affect the run.
2. **Wrist window** — matplotlib, titled `Phase 1b live -- wrist camera: white + GT, gold + student   [ESC stops]`.
   Top: the live 224 × 126 wrist RGB upscaled 2×; **white cross** = GT keypoint (privileged, overlay only),
   **gold cross** = student keypoint (dim gold when `c_hat < 0.10`). Below it, refreshed every second step:

   | line | content |
   |---|---|
   | 1 | `ep E  step T   theta X deg   c_hat C   range R / GT G m` — theta = angle between the optical axis and the target ray; range = the adapter's current range (student when claimed, bridged point in BRIDGE, else last claimed, else box-centre distance) vs the true distance |
   | 2 | `source LIVE|BRIDGE|PRIOR   CLAIM | MASKED-border | MASKED-FK | no claim (c_hat < 0.90)   claim run n/10` — gold when the source is LIVE, red otherwise |
   | 3 | `LATCHED at step t   latch error x.x mm (privileged, overlay only)` or `not latched` |
   | 4 | `reacher: WITHHELD` → `RELEASED  EE-to-target mm` (first 10 steps after the latch) → `REACHING  EE-to-target mm` → `SETTLING  EE-to-target mm  dwell n/300` (inside 3 cm, counting the dwell) → `HELD (frozen at step t)  error mm` |
   | 5 | `inter-arm clearance d m (min this episode m)   (j') would-be aborts n` |
   | 6 | legend: `white + = GT keypoint   gold + = student keypoint   ESC = stop` |

3. **Terminal**: after the Isaac start-up log, one line `[p1b] N=1 spacing=12.0 obs policy 23 reacher 26; v5-R ckpt …`,
   one line `[live] ONE env, viewer on :0; base-frame latch, post-success hold ON; episodes of 900 steps with a
   new target each; ESC in the wrist window stops. Nothing recorded.`, then **one summary line per episode**,
   then `[live] stopped`.

### The per-episode summary line

```
[live] episode K: latch step T|never  latch error X.X mm  3cm crossing T|never  freeze step T|never[ TIMEOUT]  error at freeze X.X mm  end error X.X mm  inter-arm min D.DDD m  would-be aborts N
```

Steps count from the hand-over to the policies (after the transition). `TIMEOUT` can only appear with the
settle rule, never with `--freeze-dwell`. Expected values, from STEP41 (3 seeds × 128 envs) and STEP43 §1.4
(six live episodes):

| field | expected | observed, STEP43 §1.4 (6 episodes) |
|---|---|---|
| latch step | < 40 (N = 128 median 9–9.5, p90 37–39) | 9, 45, 21, 46, 31, 13 |
| latch error | ~1 mm (N = 128 median 1.06–1.10, p95 ≤ 2.0) | 0.9, 1.3, 1.2, 1.2, 0.4, 1.5 |
| 3 cm crossing | ~280–360 steps after the latch (N = 128 median 285–290, p90 341–354) | 282, 303, 299, 272, 362, 323 |
| freeze step | = crossing + 300, always | 582, 603, 599, 572, 662, 623 |
| error at freeze | 2–4 mm (N = 128 median 2.2, p90 3.6–4.0) — **this is the deployment number** | 2.4, 1.8, 3.3, 3.6, 2.8, 2.7 |
| end error | error at freeze + the sim hold's drift over the ~300 remaining steps: ratchet hold ≈ +1 mm (the frozen code); the §1.4 episodes ran the last-command hold, ≈ +2 mm | 6.4, 4.5, 4.7, 5.6, 5.0, 4.7 |
| inter-arm min | ≥ 0.26 m (N = 128 min 0.233–0.238, q10 0.278) | 0.282, 0.277, 0.285, 0.274, 0.275, 0.278 |
| would-be aborts | 0 | 0 × 6 |

`never` in latch or crossing, a `TIMEOUT`, an inter-arm minimum under 0.26 m or a non-zero would-be-abort
count on a single episode is a reason to look, not yet a failure: the measurements are 3 × 128, the demo is one env.

## (d) What the demo does NOT show

- **No occlusion recovery.** The sim has no viewpoint-dependent occlusion (STEP30 §3); BRIDGE is exercised only by
  the induced 60-step gap of STEP38 and the 5–10 % of moving steps where the right arm crosses the view. Nothing
  moves in front of the target.
- **No grasp.** The freeze is the grasp-entry pose; the gripper never actuates and no grasp tolerance has been stated
  (3 cm is v5-R's success radius, a detector). No post-freeze behaviour of v5-R is characterised.
- **Targets only inside the reacher's trained box** (v5-R's command box; eval anchors filtered to right link6
  y ≤ −0.05, STEP34). Nothing outside it, nothing on the table.
- **Post-freeze drift is a sim artefact.** After `HELD`, the EE error creeps ~1 mm (ratchet hold) because the implicit
  PD re-targets to a sagging joint reading; a position-controlled Piper holds where it is. The deployment number is the
  error **at** the freeze, not at the end of the episode.
- **No hardware.** Hand-eye calibration was never run (URDF nominal `T_link6_cam`); the student has never seen a real
  frame; the deploy stack (bridge, CBF filter, CAN) is untouched by this. The right arm's 5–8 cm sag at REST is a sim
  number.
- **The student is the 5k pilot's head**, not the main set (V3.1 (k), (m)); the cone (55°) vs image-rectangle gap stands.
- **One env, one seed per episode.** The numbers that matter are the 3 × 128 tables in HANDOFF_STEP42 §1 and STEP43 §1.3.

## (e) Smoke record — 2026-09-05, from a fresh `git worktree` of the tag

Worktree: `git worktree add --detach <scratch>/wt-sim-v1 sim-v1-phase1b-closed-2026-09-05` (HEAD `efef490f0`,
`git describe --tags --exact-match` = the tag; removed afterwards). A bare checkout of the tag lacks exactly three
files, all gitignored, and they were supplied like this — nothing else was changed:

- the two policy checkpoints: passed by **absolute path** (`--v5s-ckpt`, `--v5r-ckpt`), since `logs/` is not in git;
- the student checkpoint: has no flag, so it was **symlinked** into the worktree at its hard-coded relative path
  `isaac_so_arm101/p3_results/p4_pilot_ld1/phasec_seed20260902/phaseC_seed20260902_selected.pt`;
- the interpreter: the working checkout's `/mnt/data/isaac_so_arm101/.venv/bin/python` by absolute path (`.venv` is not in git).

The invocation, run from `<worktree>/isaac_so_arm101` on `DISPLAY=:0`, foreground:

```
DISPLAY=:0 /mnt/data/isaac_so_arm101/.venv/bin/python -u scripts/rsl_rl/v5s_phase1b.py \
    --v5s-ckpt /mnt/data/isaac_so_arm101/logs/rsl_rl/dual_piper_search_v5s/2026-08-29_13-39-57/model_399.pt \
    --v5r-ckpt /mnt/data/isaac_so_arm101/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/model_1499.pt \
    --seed 4343 --outdir <scratch>/smoke_out \
    --latch-mode base --post-success-hold --freeze-dwell 300 \
    --live --live-episodes 1
```

It launched (viewer + wrist window on `:0`), printed the `[p1b]` and `[live]` header lines, ran the transition and
one 900-step episode at real time, printed ONE summary line and `[live] stopped`, and exited 0 by itself.
Wall-clock 15:24:58 → 15:26:43 (105 s, of which ~60 s Isaac start-up). 0 tracebacks. `--outdir` stayed empty.

```
[live] episode 0: latch step 9  latch error 0.9 mm  3cm crossing 282  freeze step 582  error at freeze 2.4 mm  end error 4.0 mm  inter-arm min 0.282 m  would-be aborts 0
```

Against STEP43 §1.4 episode 0 (same seed 4343): latch step 9, latch error 0.9 mm, crossing 282, freeze 582, error at
freeze 2.4 mm, inter-arm min 0.282 m, would-be aborts 0 — **identical to printed precision on all seven fields**.
The one difference, end error 4.0 mm here vs 6.4 mm there, is expected: the §1.4 episodes ran the last-command hold
that STEP43 §0 retracted, the frozen code holds by ratchet (+1.6 mm over the ~300 post-freeze steps vs +4.0 mm).
Every field sits inside the expected column of the §(c) table.

Peak GPU memory during the run: 4,943 MiB for the python process, 6,018 MiB total on the card (51 samples, 2 s apart).
