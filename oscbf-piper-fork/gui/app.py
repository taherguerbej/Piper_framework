"""Gradio operator console for the dual-Piper stack. LOCALHOST ONLY.

A wrapper, not a reimplementation. Every button launches a real
`python -m oscbf....` entry point as a subprocess. The GUI process never
imports PiperInterface, PiperRealEnv, safety.gated_enable, or the CBF — see
gui/README.md, Hard Rule Zero, and the grep that enforces it.

    gui/.venv/bin/python gui/app.py        # http://127.0.0.1:7860

Layout is built around three things v1 got wrong:
  * 17 raw argparse fields is not "easier than typing the command". Each panel
    now shows only its primary flags, with the rest behind Advanced.
  * You could not see what would run. Every panel has a live command preview,
    so the GUI teaches the CLI instead of hiding it.
  * The common jobs are five fixed sequences, not arbitrary flag combinations.
    Quick Actions puts those on one click each.

2026-08-05 pass (HANDOFF_gui_ux_2026-08-05.md):
  * F3 no control offers a raw `canN`; ports are picked from labelled,
    freshly-resolved choices.
  * F7 the unlock gate is per-action — consumed by every launch.
  * F1 status polling is two-speed, never off: a watchdog that slows down
    rather than one that stops watching.
  * Tabs split by verb: Record authors a trajectory, Deploy executes one.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr

import argspec
import canports
from argspec import PYTHON, REPO
from mirror import MIRROR
from runner import (DONE, LOG_DIR, RUNNING, SESSION, WAITING_KNOWN,
                    WAITING_UNKNOWN)

POLL_S = 0.5

# F1 — TWO-SPEED, NOT ON/OFF. The obvious fix was to gate the status poll to
# the Status tab being focused, but that stops the console watching CAN exactly
# when the operator is looking elsewhere, which is the condition under which a
# telemetry failure goes unnoticed longest. So it never stops; it slows to a
# heartbeat when unfocused (~85% fewer connections) and speeds up when watched.
STATUS_POLL_FOCUSED_S = 10.0
STATUS_POLL_IDLE_S = 60.0

COMMANDS = {
    "dual_enable": ["-m", "oscbf.dual_arm.dual_enable"],
    "dual_home":   ["-m", "oscbf.dual_arm.dual_home"],
    "dual_off":    ["-m", "oscbf.dual_arm.dual_off"],
    "record":      ["-m", "oscbf.dual_arm.dual_policy_record_replay", "record"],
    "replay":      ["-m", "oscbf.dual_arm.dual_policy_record_replay", "replay"],
    "deploy":      ["-m", "oscbf.dual_arm.dual_policy_deploy"],
    "j6_probe":    ["-m", "oscbf.dual_arm.j6_offset_probe"],
}

# mirror_dual_in_sim.py has NO argparse: `--help` would execute it and open a
# CAN connection (argspec.assert_introspectable refuses). It is launched
# verbatim, and its lifecycle lives in mirror.py, not in COMMANDS — it is a
# standing viewer, not a wrapped command. See mirror.py's docstring.
PRIMARY: dict[str, list[str]] = {
    "dual_enable": [],
    "dual_home":   ["--mode"],
    "dual_off":    ["--mode"],
    "replay":      ["#traj", "--mode", "--qdot-max", "--from-real"],
    "record":      ["--target-pos", "--duration", "--out", "--qdot-max"],
    "deploy":      ["--target-pos", "--backend", "--mode", "--duration",
                    "--qdot-max"],
    "j6_probe":    [],
}

RISKY_MODES = {"live", "hold"}
SPECS: dict[str, argspec.Spec] = {}

_status_text = "(not polled yet)"
RESOLUTION = canports.Resolution()


class Panel(NamedTuple):
    """What a command panel exposes to the tab that owns it."""
    btn: gr.Button
    comps: list
    keys: list[str]
    preview: gr.Code
    unlock: gr.Checkbox

    def component(self, key: str):
        """The input component bound to `key` ('--mode', '#traj', ...)."""
        return self.comps[self.keys.index(key)] if key in self.keys else None


# --------------------------------------------------------------- helpers
def _run_ro(argv: list[str], timeout: float) -> tuple[int, str]:
    """Run a read-only command to completion; return (returncode, output).

    NOT routed through SESSION: it must not consume the single-flight slot that
    guards arm-touching commands.
    """
    try:
        p = subprocess.run([PYTHON, "-u", *argv], cwd=REPO, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"[gui] timed out after {timeout}s: {' '.join(argv)}"
    except Exception as e:                                    # noqa: BLE001
        return 1, f"[gui] failed: {e}"


def _read_only_run(argv: list[str], timeout: float = 90.0) -> str:
    return _run_ro(argv, timeout)[1]


def resolve_ports() -> canports.Resolution:
    """Re-resolve LEFT/RIGHT and remember the answer. Never cached across calls."""
    global RESOLUTION
    RESOLUTION = canports.resolve()
    return RESOLUTION


def refresh_status() -> str:
    global _status_text
    if SESSION.is_active():
        return _status_text + "\n\n[gui] (paused: a command is running)"
    res = resolve_ports()
    pre = _read_only_run(["-m", "oscbf.robot_ops.dual_preflight"], timeout=90)
    _status_text = (f"=== can_ports ===\n{res.raw or res.error}\n"
                    f"=== dual_preflight ===\n{pre}")
    return _status_text


def poll_status() -> tuple[str, str]:
    """One tick of the status watchdog: (status tab text, header markdown)."""
    text = refresh_status()
    return text, RESOLUTION.header_md()


def can_choice_updates() -> tuple:
    """Fresh, labelled port choices for every control that names an interface.

    F3: these were free-text boxes defaulting to a literal 'can0'. The ports
    have swapped three times; a raw default silently addresses the wrong arm.
    """
    res = resolve_ports()
    choices = res.choices()
    first = choices[0][1] if choices else None
    return (gr.update(choices=choices, value=first),
            gr.update(choices=choices, value=first),
            res.header_md())


def list_trajectories() -> list[str]:
    return sorted(p.name for p in Path(REPO).glob("*.npz"))


def margin_report(traj: str | None) -> tuple[str, str]:
    """(chip markdown, full report) from tools/check_traj_margin.py.

    F5: NOT a block. Replaying a knowingly-pinned recording is legitimate; the
    operator just has to be told, because track_err reads clean while the end
    effector jitters. Exit 1 = pinned.
    """
    if not traj:
        return "<sub>pick a trajectory to check its envelope margin</sub>", ""
    rc, out = _run_ro(["tools/check_traj_margin.py", str(traj)], timeout=90)
    if rc == 0:
        chip = f"✅ **{traj}** clear of the envelope"
    elif rc == 1:
        chip = (f"⚠️ **{traj}** ends PINNED on the CBF envelope — replay will "
                "jitter at the EE while track_err still reads clean. Not blocked.")
    else:
        chip = f"❓ margin check could not run on **{traj}** (exit {rc})"
    return chip, out


def _collect(name: str, keys: list[str], vals) -> tuple[dict, list[str]]:
    values, positionals = {}, []
    for k, v in zip(keys, vals):
        if k.startswith("#"):
            positionals.append(v)
        else:
            values[k] = v
    return values, positionals


def _is_risky(values: dict) -> bool:
    return (str(values.get("--mode", "") or "") in RISKY_MODES
            or str(values.get("--backend", "") or "") == "real")


def make_preview(name: str, keys: list[str]):
    def _preview(*vals):
        values, positionals = _collect(name, keys, vals)
        cmd = argspec.build_command(SPECS[name], values, positionals)
        # Show it the way you'd type it, not with the absolute interpreter path.
        shown = " ".join(cmd[1:])
        warn = ("\n\n⚠️  DRIVES THE REAL ARMS — needs the unlock box"
                if _is_risky(values) else "")
        return f"python {shown}{warn}"
    return _preview


def make_launch(name: str, keys: list[str]):
    """Launch handler. Returns (message, unlock-reset).

    F7: the unlock box is CONSUMED by every click — success, refusal or
    failure. It was specified as a per-action gate but behaved as a per-session
    one: tick it for a single live run and every later launch from that panel
    was silently unlocked too. Resetting at click time is what makes the second
    live command cost the same deliberate action as the first.
    """
    def _launch(live_unlocked, *vals):
        cleared = gr.update(value=False)
        values, positionals = _collect(name, keys, vals)
        if _is_risky(values) and not live_unlocked:
            return (f"REFUSED — mode={values.get('--mode') or '-'} "
                    f"backend={values.get('--backend') or '-'} drives the real "
                    "arms. Tick 'Unlock hardware modes' first.", cleared)
        cmd = argspec.build_command(SPECS[name], values, positionals)
        _, msg = SESSION.launch(cmd, f"{name}-{values.get('--mode') or 'run'}")
        return msg, cleared
    return _launch


def command_panel(name: str, *, traj_choices=None) -> Panel:
    """One command: primary fields, Advanced fold, live preview, launch."""
    spec = SPECS[name]
    comps, keys = [], []
    primary = PRIMARY.get(name, [])

    def add_flag(f):
        label = f.name + ("  •required" if f.required else "")
        info = (f.help or "")[:240]
        if f.choices:
            default = f.choices[0]
            for safe in ("sim", "dry"):
                if f.name in ("--mode", "--backend") and safe in f.choices:
                    default = safe
                    break
            return gr.Radio(f.choices, value=default, label=label, info=info)
        if f.is_store_true:
            return gr.Checkbox(False, label=label, info=info)
        return gr.Textbox("", label=label, info=info,
                          placeholder=f"blank = default ({f.default or 'script default'})")

    # --- primary block ---
    with gr.Row():
        for key in primary:
            if key.startswith("#"):
                pos = next((p for p in spec.positionals if "#" + p.name == key), None)
                if pos is None:
                    continue
                if traj_choices is not None and pos.name == "traj":
                    comps.append(gr.Dropdown(traj_choices, label="trajectory •required",
                                             value=None, allow_custom_value=True,
                                             info=pos.help or "recorded .npz"))
                else:
                    comps.append(gr.Textbox("", label=f"{pos.name} •required",
                                            info=pos.help))
                keys.append(key)
            else:
                f = spec.flag(key)
                if f is None:
                    continue          # flag was renamed/removed: skip, no drift
                comps.append(add_flag(f))
                keys.append(f.name)

    # --- everything else, folded ---
    rest = [f for f in spec.flags if f.name not in keys]
    rest_pos = [p for p in spec.positionals if "#" + p.name not in keys]
    if rest or rest_pos:
        with gr.Accordion(f"Advanced — {len(rest) + len(rest_pos)} more flags",
                          open=not primary):
            for p in rest_pos:
                comps.append(gr.Textbox("", label=f"{p.name} •required",
                                        info=p.help))
                keys.append("#" + p.name)
            for row_start in range(0, len(rest), 3):
                with gr.Row():
                    for f in rest[row_start:row_start + 3]:
                        comps.append(add_flag(f))
                        keys.append(f.name)

    preview = gr.Code(label="will run", value="", language=None,
                      interactive=False)
    with gr.Row():
        unlock = gr.Checkbox(False, label="🔓 Unlock hardware modes "
                                          "(live / hold / real) — arms will move")
        btn = gr.Button(f"▶  Run {name}", variant="primary")
    result = gr.Textbox(label="launch result", lines=2, interactive=False)

    prev_fn = make_preview(name, keys)
    for c in comps:
        c.change(prev_fn, comps, preview)
    # Outputs include `unlock` so the gate is consumed on every click (F7).
    btn.click(make_launch(name, keys), [unlock, *comps], [result, unlock])
    return Panel(btn=btn, comps=comps, keys=keys, preview=preview, unlock=unlock)


def quick(label: str, argv: list[str], tag: str):
    """A one-click preset that goes through SESSION (so gates still apply)."""
    def _go():
        _, msg = SESSION.launch([PYTHON, "-u", *argv], tag)
        return msg
    return _go


# ----------------------------------------------------------------- mirror
def mirror_toggle(want_on: bool) -> tuple:
    """Operator flipped the twin on or off. Bound to .input(), NOT .change():
    the fast tick also writes this checkbox, and .change() would feed that back
    in as a user action and fight itself."""
    msg = MIRROR.toggle(bool(want_on))
    return gr.update(value=MIRROR.is_running()), MIRROR.status_md(), msg


def tick():
    SESSION.poll()
    state, out, plabel, pctx = SESSION.snapshot()
    banner = {
        RUNNING: "### 🟢 RUNNING",
        WAITING_KNOWN: "### 🟡 WAITING FOR YOUR CONFIRMATION",
        WAITING_UNKNOWN: "### 🟠 WAITING ON AN UNRECOGNISED PROMPT",
        DONE: f"### ⚪ finished (exit {SESSION.returncode})",
    }.get(state, "### ⚪ idle")
    if SESSION.is_active():
        banner += f" — `{SESSION.label}`"
    return (banner, out,
            gr.update(visible=state == WAITING_KNOWN),
            gr.update(value=f"### {plabel}\n```\n{pctx}\n```"),
            gr.update(visible=state == WAITING_UNKNOWN),
            gr.update(value=f"```\n{pctx}\n```"),
            # Mirror reflects REALITY, not what was last clicked: is_running()
            # reaps a crashed/closed twin, so the toggle cannot show "on" for a
            # dead process.
            gr.update(value=MIRROR.is_running()),
            MIRROR.status_md())


def build_ui() -> gr.Blocks:
    """Construct the console. Separated from main() so tests can build the UI
    without binding a port."""
    trajs = list_trajectories()

    with gr.Blocks(title="dual-Piper operator console") as demo:
        gr.Markdown("# dual-Piper operator console")

        # --- persistent header: visible on every tab -----------------------
        # The L/R mapping used to live only inside the Status tab's textbox. It
        # is the single fact most likely to be silently wrong (the ports have
        # swapped three times), so it belongs where it cannot be missed.
        with gr.Row():
            header_md = gr.Markdown("**LEFT** … · **RIGHT** …  <sub>resolving…</sub>")
            mirror_box = gr.Checkbox(False, label="🪞 Mirror (read-only twin)",
                                     scale=0)
            mirror_md = gr.Markdown("🪞 <sub>mirror off</sub>")
        mirror_msg = gr.Textbox(label="mirror", lines=1, interactive=False,
                                visible=False)

        with gr.Row():
            banner = gr.Markdown("### ⚪ idle")
        with gr.Row():
            abort_btn = gr.Button("⏹  ABORT  (SIGINT — soft stop)",
                                  variant="stop", scale=1)
            gr.Markdown("Sends Ctrl-C; each script runs its own hold/cleanup and "
                        "does **not** drop the arms.  \n"
                        "**The hardware e-stop is your hard stop — keep it in hand.**")

        with gr.Group(visible=False) as known_panel:
            known_md = gr.Markdown()
            confirm_btn = gr.Button("✅ Confirm", variant="primary")
        with gr.Group(visible=False) as unknown_panel:
            gr.Markdown("⚠️ Unrecognised prompt — this console will **not** guess "
                        "a response. Read the output and type the literal reply.")
            unknown_ctx = gr.Markdown()
            raw_box = gr.Textbox(label="literal response", value="")
            raw_btn = gr.Button("Send response")

        buttons = []

        with gr.Tabs():
            # ------------------------------------------------ Quick actions
            with gr.Tab("⚡ Quick") as tab_quick:
                gr.Markdown("The usual session, in order. Each still hits its "
                            "own confirmation gate — nothing here skips a prompt.")
                with gr.Row():
                    q1 = gr.Button("1 · Connect CAN", variant="secondary")
                    q2 = gr.Button("2 · Status check", variant="secondary")
                gr.Markdown("*1 needs sudo — **its password prompt appears in the "
                            "terminal you launched the GUI from**, not here, so "
                            "this button looks idle until you answer it there. "
                            "2 is read-only.*")
                with gr.Row():
                    q3 = gr.Button("3 · Enable both arms  ⚠ drop risk")
                    q4 = gr.Button("4 · Home both arms (live)  ⚠ moves")
                    q5 = gr.Button("5 · Park + power off  ⚠ moves, then drops")
                gr.Markdown("*3 resets the arms — they briefly depower and sag. "
                            "Support them first.*")
                quick_out = gr.Textbox(label="result", lines=8, interactive=False)

                q1.click(lambda: "[gui] running `robot_ops connect` — if it sits "
                                 "here, check the launching terminal for sudo's "
                                 "password prompt.", None, quick_out).then(
                    lambda: _read_only_run(["-m", "oscbf.robot_ops", "connect"],
                                           timeout=120), None, quick_out)
                q2.click(refresh_status, None, quick_out)
                q3.click(quick("enable", COMMANDS["dual_enable"], "quick-enable"),
                         None, quick_out)
                q4.click(quick("home", COMMANDS["dual_home"] + ["--mode", "live"],
                               "quick-home-live"), None, quick_out)
                q5.click(quick("off", COMMANDS["dual_off"], "quick-off"),
                         None, quick_out)
                buttons += [q3, q4, q5]

            # ------------------------------------------------ Status
            with gr.Tab("Status") as tab_status:
                gr.Markdown("Read-only; runs outside the single-flight slot and "
                            "pauses while a command is running. Polls every "
                            f"{STATUS_POLL_FOCUSED_S:.0f}s while this tab is "
                            f"open, {STATUS_POLL_IDLE_S:.0f}s otherwise — it "
                            "slows down, it never stops watching.")
                status_box = gr.Textbox(label="", lines=24, value="(polling…)",
                                        interactive=False)
                gr.Button("Refresh now").click(poll_status, None,
                                               [status_box, header_md])

            # ------------------------------------------------ Bring-up
            with gr.Tab("Bring-up") as tab_bringup:
                gr.Markdown("The twin lives in the header now — toggle "
                            "**🪞 Mirror** up there. It is read-only and runs "
                            "independently of whatever command is in flight.")
                for nm in ("dual_enable", "dual_home", "dual_off"):
                    with gr.Accordion(nm, open=(nm == "dual_enable")):
                        buttons.append(command_panel(nm).btn)

            # ------------------------------------------------ Record
            with gr.Tab("Record") as tab_record:
                gr.Markdown("Author a trajectory: the policy runs **in sim** and "
                            "the resulting joint path is saved. Execute it from "
                            "the **Deploy** tab.")
                with gr.Accordion("record a new trajectory", open=True):
                    buttons.append(command_panel("record").btn)

            # ------------------------------------------------ Deploy
            with gr.Tab("Deploy") as tab_deploy:
                gr.Markdown("**Ladder: sim → dry → hold → live.** `--mode` and "
                            "`--backend` preselect the safest value; the risky "
                            "ones need that panel's unlock box.  \n"
                            "*Note `--from-real` performs read-only CAN reads "
                            "even in `--mode sim`, so a sim preview still needs "
                            "both arms plugged in.*")

                with gr.Accordion("replay a recorded trajectory (open loop)",
                                  open=True):
                    replay_panel = command_panel("replay", traj_choices=trajs)
                    buttons.append(replay_panel.btn)
                    # F5: ONE selector. The margin check reads the same
                    # trajectory the replay will run, so the two cannot disagree.
                    margin_chip = gr.Markdown(
                        "<sub>pick a trajectory to check its envelope margin</sub>")
                    with gr.Accordion("margin report", open=False):
                        margin_out = gr.Textbox(label="", lines=12,
                                                interactive=False)
                    traj_comp = replay_panel.component("#traj")
                    if traj_comp is not None:
                        traj_comp.change(margin_report, traj_comp,
                                         [margin_chip, margin_out])

                with gr.Accordion("dual_policy_deploy — closed loop", open=False):
                    gr.Markdown("Closed loop oscillates: the policy needs |a|>1 "
                                "on 100% of steps against a ±1 space. Sim is the "
                                "place to work on it.")
                    buttons.append(command_panel("deploy").btn)

            # ------------------------------------------------ Diagnostics
            with gr.Tab("Diagnostics") as tab_diag:
                gr.Markdown("Ports are **resolved by adapter serial and "
                            "labelled** — `canN` names are not stable and have "
                            "swapped three times. Re-resolved every time you "
                            "open this tab.")
                with gr.Row():
                    iface = gr.Dropdown([], label="interface (candump)",
                                        value=None)
                    secs = gr.Slider(1, 10, value=3, step=1, label="seconds")
                    dump_btn = gr.Button("candump")
                diag_out = gr.Textbox(label="output", lines=18, interactive=False)

                def _candump(ifc, n):
                    if not ifc:
                        return ("no port selected — CAN resolution failed. "
                                "Check the header, then reopen this tab.")
                    try:
                        p = subprocess.run(["timeout", str(int(n)), "candump",
                                            str(ifc)], capture_output=True,
                                           text=True, timeout=int(n) + 10)
                        lines = (p.stdout or "").splitlines()
                        return (f"{len(lines)} frames in {int(n)}s on {ifc}\n\n"
                                + "\n".join(lines[:60]))
                    except Exception as e:                    # noqa: BLE001
                        return f"candump failed: {e}"
                dump_btn.click(_candump, [iface, secs], diag_out)

                with gr.Row():
                    st_port = gr.Dropdown([], label="arm (robot_ops status)",
                                          value=None)
                    st_btn = gr.Button("robot_ops status")
                    w_btn = gr.Button("watch_joint_frames (3 s)")

                def _status_one(port):
                    if not port:
                        return ("no port selected — CAN resolution failed. "
                                "Check the header, then reopen this tab.")
                    return _read_only_run(["-m", "oscbf.robot_ops", "status",
                                           "--can-port", str(port)])

                def _watch_frames():
                    res = RESOLUTION if RESOLUTION.ok else resolve_ports()
                    if not res.ok:
                        return f"cannot resolve CAN ports: {res.error}"
                    return _read_only_run(
                        ["tools/watch_joint_frames.py", "--can",
                         f"{res.left},{res.right}", "--duration", "3"],
                        timeout=60)

                st_btn.click(_status_one, st_port, diag_out)
                w_btn.click(_watch_frames, None, diag_out)

                with gr.Accordion("j6_offset_probe", open=False):
                    buttons.append(command_panel("j6_probe").btn)
                gr.Markdown("`zero_j6` is intentionally **not** wrapped — it needs "
                            "hand-positioning against a live readout. Use a terminal.")

            # ------------------------------------------------ Logs
            with gr.Tab("Logs") as tab_logs:
                log_list = gr.Dropdown(label="saved sessions", choices=[])
                log_view = gr.Textbox(label="", lines=24, interactive=False)
                gr.Button("Rescan").click(
                    lambda: gr.update(choices=sorted(
                        (p.name for p in LOG_DIR.glob("*.log")), reverse=True)),
                    None, log_list)
                log_list.change(
                    lambda n: (LOG_DIR / n).read_text(errors="replace") if n else "",
                    log_list, log_view)

        gr.Markdown("### Live output")
        log_box = gr.Textbox(label="", lines=24, interactive=False,
                             autoscroll=True)
        with gr.Row():
            copy_btn = gr.Button("⬇ Save + download full log")
            copy_out = gr.File(label="session log")
        copy_btn.click(lambda: SESSION.flush_log(), None, copy_out)

        confirm_btn.click(lambda: SESSION.confirm(), None, None)
        raw_btn.click(lambda t: SESSION.send_raw(t), raw_box, None)
        abort_btn.click(lambda: SESSION.abort(), None, None)

        # --- mirror toggle: .input() only, so the tick below cannot re-trigger it
        mirror_box.input(mirror_toggle, mirror_box,
                         [mirror_box, mirror_md, mirror_msg])

        # --- F6: trajectory list is re-read on tab open, not frozen at startup
        tab_deploy.select(lambda: gr.update(choices=list_trajectories()), None,
                          replay_panel.component("#traj"))
        # --- F3: ports re-resolved on tab open, never served from cache
        tab_diag.select(can_choice_updates, None, [iface, st_port, header_md])

        # --- fast tick: session state + mirror liveness (no subprocesses) ---
        gr.Timer(POLL_S).tick(tick, None,
                              [banner, log_box, known_panel, known_md,
                               unknown_panel, unknown_ctx, mirror_box, mirror_md])
        gr.Timer(POLL_S).tick(
            lambda: [gr.update(interactive=not SESSION.is_active())] * len(buttons),
            None, buttons)

        # --- F1: the two-speed status watchdog ---------------------------
        status_timer = gr.Timer(STATUS_POLL_IDLE_S)
        status_timer.tick(poll_status, None, [status_box, header_md])
        tab_status.select(lambda: gr.update(value=STATUS_POLL_FOCUSED_S), None,
                          status_timer).then(poll_status, None,
                                             [status_box, header_md])
        for other in (tab_quick, tab_bringup, tab_record, tab_deploy, tab_diag,
                      tab_logs):
            other.select(lambda: gr.update(value=STATUS_POLL_IDLE_S), None,
                         status_timer)

        demo.load(poll_status, None, [status_box, header_md])

    return demo


def main() -> int:
    for name, argv in COMMANDS.items():
        try:
            SPECS[name] = argspec.describe(argv)
        except Exception as e:                                # noqa: BLE001
            print(f"[gui] WARNING cannot introspect {name}: {e}")
            SPECS[name] = argspec.Spec(argv=argv)

    demo = build_ui()

    # 127.0.0.1 / share=False is the security posture, not a tunable: this
    # console can move a two-arm robot and must not be reachable off-host.
    # Gradio 6 moved `theme` from the Blocks constructor to launch().
    demo.queue().launch(server_name="127.0.0.1", server_port=7860,
                        share=False, inbrowser=False, theme=gr.themes.Soft())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
