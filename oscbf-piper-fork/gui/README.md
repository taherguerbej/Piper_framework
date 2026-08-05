# dual-Piper operator console (Gradio)

A browser front-end for the existing CLI. It exists so you stop hunting through
`DUAL_ARM_CHEATSHEET.md` for the right flags — **not** to add a new way to drive
the arms.

```bash
gui/.venv/bin/python gui/app.py     # then open http://127.0.0.1:7860
```

## Hard Rule Zero: wrap, never reimplement

Every button launches a real entry point (`python -m oscbf....`) as a
subprocess. The GUI process never imports `PiperInterface`, `PiperRealEnv`,
`safety.gated_enable`, the CBF, or any enable/motion function. Enforced by:

```bash
grep -rn "\.enable(\|PiperInterface(\|DisableArm(\|EnableArm(" gui/ \
     --include=*.py --exclude-dir=.venv     # must return nothing
```

Because of this the GUI needs nothing from the robot environment, so it lives in
its **own venv** (`gui/.venv`). That is deliberate: installing a web framework
into the `oscbf` conda env would put a numpy/pydantic resolver in the same
environment that runs the arms. The venv is gitignored; recreate with:

```bash
/usr/bin/python3 -m venv gui/.venv && gui/.venv/bin/pip install gradio pytest
```

Flags are **introspected from each script's own `argparse --help` at startup**,
never hand-listed — `--policy-hz`, `--ema`, `--telemetry-timeout` and others all
appeared within one week, and a hand-synced list would drift silently.
`gui/tests/test_argspec.py` asserts the parse against the real `--help`.

## The confirm flow (the part that differs most from typing commands)

The scripts gate every drop-causing or motion-causing step behind `input()`.
The console **never auto-answers them**.

1. When a wrapped process blocks on a prompt from `gui/prompts.py` (that list was
   built by grepping `input(` across `oscbf/`, not guessed), the banner turns
   yellow, the **warning text that preceded the prompt** is shown verbatim, and
   a single Confirm button appears.
2. Only when you click does the console write the exact expected bytes —
   `yes\n` or `\n` — to the process's stdin.
3. If a process goes quiet on a prompt that is **not** in that list, the banner
   turns orange and you get a plain textbox. The console will not invent a
   response for something it does not recognise.

Read the warning, not the button. The button says what it will do; the process
output says what state your arms are actually in.

## Abort

The red **ABORT** button is visible from every tab and sends **SIGINT** to the
process group — exactly what Ctrl-C at a terminal does. Every script here already
treats Ctrl-C as "abort to a safe hold, never a drop," with cleanup attached to
it, so abort reuses that tested path rather than inventing a new stop.

> It is a **soft** stop. **The hardware e-stop is your hard stop — keep it in
> hand.**

## Single-flight

While any wrapped command is alive, launching another is refused
(`runner.Session.launch`) and the buttons grey out. Two commands driving the arms
at once is a hazard, not a UX wart. The Status tab's polling deliberately runs
*outside* this slot — it is read-only — and pauses while a command runs so it
cannot contend for the CAN bus.

**The mirror is also exempt**, and that is deliberate (`gui/mirror.py`).
Single-flight exists because two processes *commanding* the arms is a hazard; a
read-only observer is not a second commander, and the moment you most want the
twin is while a command is running. It neither takes nor blocks the slot.

## The header

Always visible, on every tab:

- **`LEFT can1 · RIGHT can0` + a resolution timestamp.** The interface names are
  assigned by USB enumeration order and have swapped three times (2026-07-21,
  -07-23, -08-04). This is the fact most likely to be silently wrong, so it is
  not buried in a tab. Every control that names a port picks from a **labelled**
  dropdown resolved by adapter serial — nothing offers a bare `canN`, and a
  failed resolution offers *nothing* rather than a plausible default.
- **🪞 Mirror toggle.** Starts/stops `mirror_dual_in_sim` as a standing,
  single-instance process. If it crashes or you close the PyBullet window, the
  toggle flips itself back off on the next poll — it never claims a live view
  that isn't there.

## Status polling is two-speed, never off

10 s while the Status tab is open, 60 s otherwise. The obvious design was to
disable it off-tab, but that stops watching CAN exactly when the operator is
looking elsewhere — the condition under which a telemetry failure goes
unnoticed longest. It slows to a heartbeat instead (~85% fewer connections).

## Tabs

`Record` authors a trajectory (policy runs in sim, joint path saved);
`Deploy` executes one — open-loop `replay` plus the closed-loop
`dual_policy_deploy`, with a **margin chip** on the trajectory selector. The
chip runs `tools/check_traj_margin.py` on whatever replay is about to run, and
warns when a recording ends pinned on the CBF envelope (`track_err` reads clean
while the end effector jitters). It does **not** block: replaying a knowingly
pinned recording is legitimate.

> Note `--from-real` performs read-only CAN reads even under `--mode sim`, so a
> sim preview still needs both arms plugged in. It is not an offline preview.

## Ladder discipline

`--mode` defaults to the safest value each script offers (`sim` where it exists,
otherwise `dry`), and `--backend` defaults to `sim`. Selecting `live`, `hold`, or
`--backend real` is **refused** unless you tick that panel's "Unlock hardware
modes" box first. The UI structure mirrors the sim → dry → hold → live ladder
rather than presenting the modes as equal-weight choices.

The unlock box is **per action, not per session**: every click of that panel's
Run button clears it again, including clicks that were refused. It used to stay
ticked, which meant one live run silently unlocked every later launch from that
panel — the second live command has to cost the same deliberate action as the
first.

## Live output

The log pane shows the last 400 lines (`runner.TAIL_LINES`). The full run is
kept in memory and written to `gui_logs/` in its entirety — only the on-screen
slice is bounded, because Gradio re-sends the whole textbox on every 0.5 s poll
and an uncapped 200 Hz run pushes megabytes twice a second.

## Logs

Every session's raw output is saved to `gui_logs/<timestamp>_<cmd>.log`, and the
live pane has a copy button. Past sessions are browsable in the Logs tab.

## Not wrapped (v1), on purpose

- **`zero_j6`** — needs hand-positioning a joint against a live readout while
  the motor is disabled. A browser button is the wrong interface for that; run it
  from a terminal. See `ZERO_SET_FINDINGS.md`.
- **Remote access** — localhost only. Making a robot that can move remotely
  triggerable is a separate, deliberate decision.
- Any multi-arm choreography beyond what the existing scripts already do.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 gui/.venv/bin/python -m pytest gui/tests -q
```

(`PYTEST_DISABLE_PLUGIN_AUTOLOAD` is needed because ROS's `launch_testing`
pytest plugin is on the system path and fails to import.)

Integration tests run `--mode sim` only and never touch hardware. The `'yes'`
gate is covered against a fixture that reproduces `dual_enable.py:116` verbatim,
because reaching that gate for real requires driving real arms — the scripts
guard it behind `if not is_sim:`.
