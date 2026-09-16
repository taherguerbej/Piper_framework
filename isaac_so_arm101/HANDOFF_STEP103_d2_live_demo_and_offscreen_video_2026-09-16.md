# STEP103 — D2 seen live and recorded: the one-env replay of seed 22349 (search → BEST at row 7 → return to 0.001 rad → VERIFIED at 5.2 mm on a PARTIAL view), an offscreen video path for any future cell, three harness additions, and one privacy incident recorded

**2026-09-16 17:31–17:58, at the operator's instruction ("I want to see some live sim results" → "just 1 env" → "record it" → "just record
without showing me" → "commit the video"). GPU: five short one-env/eight-env runs + three no-op gates, all clean. Commits: this records commit
(includes the two mp4s, force-added over the `*.mp4` ignore at the operator's request).**

## 1. What was shown live (`--viewer`, real time ×2, wrist window + Isaac viewer on `:0`)
- **8 envs, seed 22345** (`p3_results/d2_live_2026-09-16/live_seed22345`): 4 correct stops in the search (k = 16/94/118/213), 1 false stop
  (k = 148), 3 timeouts. Of the timeouts: env 0 returned exactly (|dq| 0.000) but `claim` was false all window (geometric gate); env 3 — the one
  on screen — a fallback BEST (`c_hat` 0.48, true vf 0.26), not reached (0.18 rad), rightly not verified; **env 6 did NOT reach BEST (1.76 rad,
  joint 4) yet VERIFIED at the first eligible decision with `e_ver` 1.3 mm, true vf 1.00** — the verify layer judges the view, not the pose.
  **Lesson (mine):** I picked env 3 from the 128-env cell where it verified; at N = 8 the strata redraw and "env 3" is another scene. A viewer
  env cannot be transferred across N.
- **1 env, seed scan then replay** (`run_d2_live1.sh`): headless N = 1 scan over 22345…; seeds 22346/47/48 stop in the search (k = 247/88/181),
  22345 never claims (target hidden). **22349 = the clean case**: timeout; BEST **row 7** (`c_hat` 1.00, true vf 0.75); return **reached
  |dq| 0.001 rad**; **verified at k = 740 (the first possible decision), `e_ver` 5.2 mm.** Replayed live for the operator; identical outcome.

## 2. The recording (`oscbf-piper-fork/artifacts/d2_2026-09-16/video/`, committed)
- **`d2_seed22349_third_and_wrist.mp4`** — 26 s, 1280×480, 15 fps: fixed third-person scene camera (left) | annotated wrist camera (right),
  one frame per 2 decisions of the full 790-decision episode. Search (leaf covering the target, store already holding row 7) → return
  (target fully hidden, |dq| counting down) → verify (`hold 36/10 ** VERIFIED **`, keypoint on the truth ring, vf 0.75).
- **`d2_seed22349_wrist.mp4`** — the wrist camera alone, 672×378.
- Produced **entirely headless** (`run_d2_offscreen.sh`: no-op gate → `--dump-envs 0 --dump-every 2 --record-third` → ffmpeg stitch). No
  display involved. ffmpeg = the static binary from `imageio-ffmpeg` in the GUI venv (nothing installed system-wide or in the Isaac env).

## 3. Harness additions (`ap1_osc.py`, all flag-gated, default off; sweep no-op gate PASS after each)
- `--d2-verify-vf-hat-lo` — the `vf_hat` lower bound for RETURNING envs only (0.0 = `usable_view_v2` in the verify window while the search
  keeps `acceptance_v2`). The search phase is untouched (`returning` is False before decision 300).
- D2 status lines in the wrist overlay: `D2 SEARCH best-store n/3 … top c_hat @row`, `D2 RETURN/SETTLE/VERIFY to BEST row … |dq|`,
  `verify hold k/10 … ** VERIFIED **`.
- `--record-third` — a third-person TiledCamera per env (the gallery's "third" view, inlined because `phasec_scene_gallery.py` launches its
  own Kit app at import), dumped beside each wrist frame as `frames/third_env###_k####.png`. Nothing in the loop reads it.

## 4. Known interaction, to fix before the next D2 cells (harmless to every registered number)
The wrist overlay shows `STOP at k=559` during the return: with the looser verify bound active on returning envs, the search-stop counter
fires as the arm passes through claim views on the way back, setting `exited`, `q_hold`, and resetting the adapter's latch clock mid-return.
Scoring reads search stops from rows ≤ 300 and verify fires from the counter reset at 730, and the return override wins the actuator, so no
D2-1/1a/1b/confirmation figure is affected — but the stop logic must be masked for returning envs. Small patch, no-op gate after.

## 5. Privacy incident, recorded
The first recording attempt used `ffmpeg x11grab` on `:0`. It captured the operator's desktop — at the moment I checked, a personal chat
window was in front, not the sim. **The file, its log, the extracted frame and the test clip were deleted immediately; nothing from it was
ever staged or committed; the screen-capture runner was removed so it cannot be re-run.** Rule going forward: **no display capture unless the
operator has set the display up and says so; recordings come from the harness's own frame dumps (offscreen).**

## 6. Traps (again)
- The `pgrep` guard self-matches a launcher whose heredoc contains `ap1_osc.py` — refused twice today. Write the runner in one command, launch
  it in another.
- `setsid nohup cmd &` reports "Done" for the wrapper while the child lives on — a second recorder wrote the same file and corrupted it. Use
  `nohup cmd </dev/null &` and capture `$!` of the direct command; for ffmpeg prefer a fixed `-t` over signals (SIGINT during a blocked
  x11grab read left the mp4 without its trailer).
- N = 1 draws mostly from the easy stratum: 3 of 5 seeds stop in the search; scan before showing.

## 7. Files
Committed: this file; `ap1_osc.py` (§3); `artifacts/d2_2026-09-16/{run_d2_live.sh, run_d2_live1.sh, run_d2_offscreen.sh, *.log}`;
`video/*.mp4` (forced). Untracked results: `p3_results/d2_live_2026-09-16/`, `p3_results/d2_live1_2026-09-16/` (scan cells, the live and
offscreen replays with `frames/`).
