# HANDOFF — Operator console (Gradio) UX review, 2026-08-05

For the next session picking up `gui/`. **No code was changed in this session.**
This document is a review + a proposed work split, nothing more. Everything
below is a reading of the code as it stands at commit `78b3815` on branch
`version-deployment-package`.

## TL;DR

The console was launched and confirmed working. It is well built where it
matters — single-flight, never-guess-a-prompt, SIGINT-not-kill are all intact
and are the parts earning their keep. The problems found are **not** styling.
Two are defects (unbounded CAN polling, unbounded output push), one is a direct
instance of the known wrong-arm hazard (`can0` hardcoded in Diagnostics), and
the rest are papercuts. Recommended next step is Sprint A below.

## HOW TO RUN IT (unchanged)

```bash
cd /mnt/data/oscbf-piper-fork
gui/.venv/bin/python gui/app.py        # then open http://127.0.0.1:7860
```

`inbrowser=False` — open the URL yourself. Run it from the repo root (every
button shells out to `python -m oscbf....` with `cwd=REPO`). Keep it in a
foreground terminal you can watch: prompts surface in the page, but ABORT works
by SIGINT to the child's process group, and `connect` sends its sudo prompt to
that terminal.

Relaunch trouble: `Address already in use` means a stale instance —
`ss -ltnp | grep 7860`, then `pkill -f "gui/app.py"`.

**Off-host access is pinned shut on purpose** (`app.py:422-426`,
`server_name="127.0.0.1"`, `share=False`). If you need it from another machine,
use an SSH tunnel rather than changing that line:

```bash
ssh -N -L 7860:127.0.0.1:7860 <user>@<rig-host>
```

## FINDINGS

Ranked by what to do, not by effort. File:line refs are to the current tree —
verify before editing, they will drift.

### Tier 1 — defects, not polish

**F1. The status poll never stops, on any tab.** `app.py:420` arms
`gr.Timer(STATUS_POLL_S=10.0)` unconditionally on `refresh_status()`, which
spawns `can_ports` *and* `dual_preflight` as subprocesses. `dual_preflight`
opens an SDK connection per discovered interface (read-only — its module
docstring is explicit and audited). Net effect: the console opens CAN
connections every 10 s all day, including while you sit on the Logs tab, for
information nobody is looking at.
*Fix:* bind the timer's `active=` to the Status tab being selected, or go
on-demand with a long idle interval.
*Cost:* status is no longer pre-warmed when you switch to that tab. Judged
worth it — it is already suspended during runs (`app.py:87-88`).

**F2. Live output grows without bound and is re-sent whole every 0.5 s.**
`runner.py:111` (`self.output += text`) never truncates, and `tick()` returns
the entire string to the log Textbox on every poll (`app.py:232`, `POLL_S=0.5`).
A 200 Hz run with per-step prints becomes megabytes pushed over the websocket
twice a second — jank during exactly the runs you most need to watch.
*Fix:* keep the full text for the log file (`_write_log_locked` must stay
complete), return only the last ~400 lines to the UI.
*Note:* this is the only change recommended inside `runner.py`. Leave the
launch/confirm/abort path alone.

### Tier 2 — aimed at known hazards

**F3. Diagnostics hardcodes `can0` as free text.** `app.py:356` (`iface`) and
`app.py:374` (`st_port`). This is exactly the documented trap: a raw `canN`
bypasses adapter-serial resolution, and the ports swapped on 2026-08-04. The
default value reads the wrong arm half the time, silently.
*Fix:* replace both with a dropdown populated from `can_ports` resolution,
labeled `LEFT (canX)` / `RIGHT (canY)`. Highest safety-per-line on this list.

**F4. The resolved LEFT/RIGHT → canN mapping is not visible from most of the
UI.** It exists only inside the Status tab's 24-line textbox. It is the fact
most likely to be silently wrong, so it belongs in the persistent header with a
"resolved at HH:MM" stamp.

**F5. The margin check is decoupled from replay.** Two separate dropdowns
select the same file — `app.py:331` (replay panel) and `app.py:334` (margin
check) — and replay launches happily on a recording that is 78% pinned on the
CBF envelope.
*Fix:* one selector; run `tools/check_traj_margin.py` on selection; show a
pass/fail chip.
*Deliberate non-fix:* do **not** hard-block a failing trajectory. Replaying a
known-pinned recording on purpose is legitimate. Make it cost a click, not a
code edit.

### Tier 3 — papercuts

**F6.** Trajectory list is frozen at startup (`app.py:246`, `list_trajectories()`
called once). Record a new one and it is invisible until restart — on the
production path. Add a refresh, or repopulate on tab select.

**F7.** The unlock checkbox never resets after a launch (`app.py:201`, per
panel). Tick it once for a live run and the panel stays unlocked for the rest of
the session, including the next command. The gate is meant to be per-action.

**F8.** Quick action 1 (Connect CAN) looks dead for up to 120 s while sudo waits
on the launching terminal (`app.py:290`, `_read_only_run(..., timeout=120)` with
`capture_output=True`). The on-page note is accurate — sudo writes its prompt to
`/dev/tty`, so it does reach the terminal — but the button gives no immediate
feedback. Echo "check your terminal for the sudo prompt" on click.

## EXPLICITLY ARGUED AGAINST

- **Restyling / theming first.** The affordances and the safety copy are good.
  No theme fixes F1-F3.
- **Auto-answering prompts, or fuzzy-matching `prompts.py`.** That table is
  enumerated by grep, not guessed, and the never-guess rule is the safety core.
- **Structural changes to `runner.py`** beyond F2's output cap.
- **Multi-user / off-host serving.** See the tunnel recipe above.

## KNOWN, ACCEPTED, NOT A BUG

`SESSION` is a module-level global (`runner.py:221`), so two browser tabs share
one session. For a robot console that is the correct behaviour — it is what
makes single-flight actually single. Worth surfacing in the UI eventually; not
worth changing.

## PROPOSED SPLIT

- **Sprint A — F1, F2, F3, F7.** Contained, no new dependencies, no change to
  the launch/confirm/abort path. This is the recommended one.
- **Sprint B — F4, F5, F6.** More UI surface; do after A has been used in anger.

Sprint A was proposed and **not** started — the session ended at the proposal.

## VERIFICATION EXPECTED FOR ANY OF THIS

`gui/README.md` documents a grep that must return nothing (Hard Rule Zero: the
GUI never imports the robot stack). Re-run it after any edit here, plus:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 gui/.venv/bin/python -m pytest gui/tests -q
```

`gui/tests/test_argspec.py` asserts the introspected flag spec against the real
`--help`, so it catches drift in the wrapped CLIs, not just in the GUI.
