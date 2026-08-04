"""Gradio operator console for the dual-Piper stack. LOCALHOST ONLY.

A wrapper, not a reimplementation. Every button runs one of the existing
`python -m oscbf....` entry points as a subprocess. The GUI process never
imports PiperInterface, PiperRealEnv, safety.gated_enable, or the CBF — see
gui/README.md, Hard Rule Zero, and the grep that enforces it.

    gui/.venv/bin/python gui/app.py

Binds 127.0.0.1 deliberately. This console can move a two-arm robot; it is not
made remotely triggerable without a separate, deliberate decision.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr

import argspec
from argspec import PYTHON, REPO
from runner import (DONE, LOG_DIR, RUNNING, SESSION, WAITING_KNOWN,
                    WAITING_UNKNOWN)

POLL_S = 0.5          # log/prompt refresh
STATUS_POLL_S = 10.0  # read-only preflight refresh

# ---------------------------------------------------------------- entry points
# (label, argv-after-interpreter). Flags are introspected at startup from each
# script's own argparse; never hand-listed.
#
# `mirror` is deliberately absent: mirror_dual_in_sim.py has NO argparse, so
# `--help` would execute it (and it connects to CAN). argspec.assert_introspectable
# refuses such modules. It is offered in Bring-up as a no-flag launch instead.
COMMANDS = {
    "dual_enable":  ["-m", "oscbf.dual_arm.dual_enable"],
    "dual_home":    ["-m", "oscbf.dual_arm.dual_home"],
    "dual_off":     ["-m", "oscbf.dual_arm.dual_off"],
    "record":       ["-m", "oscbf.dual_arm.dual_policy_record_replay", "record"],
    "replay":       ["-m", "oscbf.dual_arm.dual_policy_record_replay", "replay"],
    "deploy":       ["-m", "oscbf.dual_arm.dual_policy_deploy"],
    "j6_probe":     ["-m", "oscbf.dual_arm.j6_offset_probe"],
}

# Entry points with no argparse: launched verbatim, no flag UI.
NO_FLAG_COMMANDS = {
    "mirror": ["-m", "oscbf.dual_arm.mirror_dual_in_sim"],
}

SPECS: dict[str, argspec.Spec] = {}

# --------------------------------------------------------------- status poller
_status_lock = threading.Lock()
_status_text = "(not polled yet)"
_status_stamp = 0.0


def _read_only_run(argv: list[str], timeout: float = 60.0) -> str:
    """Run a read-only command to completion and return combined output.

    Deliberately NOT routed through SESSION: preflight is read-only and must not
    consume the single-flight slot that guards arm-touching commands.
    """
    try:
        p = subprocess.run([PYTHON, "-u", *argv], cwd=REPO, capture_output=True,
                           text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return f"[gui] timed out after {timeout}s: {' '.join(argv)}"
    except Exception as e:                                   # noqa: BLE001
        return f"[gui] failed: {e}"


def refresh_status() -> str:
    """can_ports + dual_preflight. Skipped while a wrapped command is running."""
    global _status_text, _status_stamp
    if SESSION.is_active():
        return _status_text + "\n\n[gui] (paused: a command is running)"
    if not _status_lock.acquire(blocking=False):
        return _status_text
    try:
        ports = _read_only_run(["-m", "oscbf.dual_arm.can_ports"], timeout=30)
        pre = _read_only_run(["-m", "oscbf.robot_ops.dual_preflight"], timeout=90)
        _status_text = (f"=== can_ports ===\n{ports}\n=== dual_preflight ===\n{pre}"
                        f"\n[gui] polled {time.strftime('%H:%M:%S')}")
        _status_stamp = time.monotonic()
        return _status_text
    finally:
        _status_lock.release()


def maybe_refresh_status() -> str:
    if time.monotonic() - _status_stamp >= STATUS_POLL_S:
        return refresh_status()
    return _status_text


# ------------------------------------------------------------------ UI helpers
def build_inputs(spec: argspec.Spec, *, force_safe_mode: bool = True):
    """Render one component per introspected flag/positional.

    Returns (components, keys) where a key is "--flag" or "#positional-name".
    """
    comps, keys = [], []
    for p in spec.positionals:
        comps.append(gr.Textbox(label=f"{p.name}  (required)", value="",
                                info=p.help or "positional argument"))
        keys.append("#" + p.name)
    for f in spec.flags:
        label = f.name + ("  (required)" if f.required else "")
        info = (f.help or "")[:300]
        if f.choices:
            default = f.choices[0]
            if force_safe_mode and f.name == "--mode" and "sim" in f.choices:
                default = "sim"
            elif force_safe_mode and f.name == "--mode" and "dry" in f.choices:
                default = "dry"
            elif force_safe_mode and f.name == "--backend" and "sim" in f.choices:
                default = "sim"
            comps.append(gr.Radio(choices=f.choices, value=default,
                                  label=label, info=info))
        elif f.is_store_true:
            comps.append(gr.Checkbox(value=False, label=label, info=info))
        else:
            comps.append(gr.Textbox(value="", label=label, info=info))
        keys.append(f.name)
    return comps, keys


def make_launch(name: str, keys: list[str]):
    """Build the click handler for one command panel."""
    def _launch(live_unlocked, *vals):
        spec = SPECS[name]
        values, positionals = {}, []
        for k, v in zip(keys, vals):
            if k.startswith("#"):
                positionals.append(v)
            else:
                values[k] = v
        mode = str(values.get("--mode", "") or "")
        backend = str(values.get("--backend", "") or "")
        risky = mode in ("live", "hold") or backend == "real"
        if risky and not live_unlocked:
            return (f"REFUSED: '{name}' is set to mode={mode or '-'} "
                    f"backend={backend or '-'}, which drives the real arms. "
                    "Tick 'Unlock hardware modes' and re-read the warning first.")
        cmd = argspec.build_command(spec, values, positionals)
        ok, msg = SESSION.launch(cmd, f"{name}-{mode or backend or 'run'}")
        return msg
    return _launch


def tick():
    """Timer callback: refresh log pane, prompt panel and button availability."""
    SESSION.poll()
    state, out, plabel, pctx = SESSION.snapshot()
    busy = SESSION.is_active()
    banner = {
        RUNNING: "🟢 RUNNING",
        WAITING_KNOWN: "🟡 WAITING FOR YOUR CONFIRMATION",
        WAITING_UNKNOWN: "🟠 PROCESS IS WAITING FOR INPUT (unrecognised prompt)",
        DONE: f"⚪ finished (exit {SESSION.returncode})",
    }.get(state, "⚪ idle")
    if busy:
        banner += f"  —  {SESSION.label}"
    return (
        banner,
        out,
        gr.update(visible=state == WAITING_KNOWN),
        gr.update(value=f"### {plabel}\n```\n{pctx}\n```"),
        gr.update(visible=state == WAITING_UNKNOWN),
        gr.update(value=f"```\n{pctx}\n```"),
    )


# ------------------------------------------------------------------------- app
def main() -> int:
    for name, argv in COMMANDS.items():
        try:
            SPECS[name] = argspec.describe(argv)
            print(f"[gui] introspected {name}: {len(SPECS[name].flags)} flags, "
                  f"{len(SPECS[name].positionals)} positional")
        except Exception as e:                               # noqa: BLE001
            print(f"[gui] WARNING could not introspect {name}: {e}")
            SPECS[name] = argspec.Spec(argv=argv)

    with gr.Blocks(title="dual-Piper operator console") as demo:
        gr.Markdown("# dual-Piper operator console\n"
                    "Wraps the existing CLI. Same scripts, same gates, same "
                    "output — less typing.")

        # ---- persistent abort + state, visible from every tab ----
        with gr.Row():
            banner = gr.Markdown("⚪ idle")
        with gr.Row():
            abort_btn = gr.Button("⏹  ABORT  (SIGINT — soft stop)",
                                  variant="stop", scale=2)
            gr.Markdown("**Soft stop.** Sends Ctrl-C; each script runs its own "
                        "hold/cleanup and does *not* drop the arms.  \n"
                        "**Hardware e-stop is your hard stop — keep it in hand.**")

        # ---- prompt panels ----
        with gr.Group(visible=False) as known_panel:
            known_md = gr.Markdown()
            confirm_btn = gr.Button("✅ Confirm", variant="primary")
        with gr.Group(visible=False) as unknown_panel:
            gr.Markdown("⚠️ The process is waiting on a prompt this console does "
                        "**not** recognise. It will not guess a response. Read "
                        "the output below and type the literal reply.")
            unknown_ctx = gr.Markdown()
            raw_box = gr.Textbox(label="literal response to send", value="")
            raw_btn = gr.Button("Send response")

        launch_buttons = []

        with gr.Tabs():
            # ------------------------------------------------ 1. Status
            with gr.Tab("Status"):
                gr.Markdown("Read-only. Polls `can_ports` + `dual_preflight`. "
                            "Runs outside the single-flight slot and pauses "
                            "while a command is running.")
                status_box = gr.Textbox(label="status", lines=22,
                                        value="(polling…)", interactive=False)
                gr.Button("Refresh now").click(refresh_status, None, status_box)

            # ------------------------------------------------ 2. Bring-up
            with gr.Tab("Bring-up"):
                gr.Markdown("Order: **connect → (mirror) → dual_enable → "
                            "dual_home → … → dual_off**")
                with gr.Row():
                    b_connect = gr.Button("connect  (sudo: CAN up)")
                    b_ports = gr.Button("can_ports  (read-only)")
                connect_out = gr.Textbox(label="result", lines=6, interactive=False)
                b_connect.click(
                    lambda: _read_only_run(["-m", "oscbf.robot_ops", "connect"],
                                           timeout=120), None, connect_out)
                b_ports.click(
                    lambda: _read_only_run(["-m", "oscbf.dual_arm.can_ports"]),
                    None, connect_out)

                with gr.Accordion("mirror_dual_in_sim (read-only, no flags)",
                                  open=False):
                    gr.Markdown("No argparse — launched verbatim. Reads both "
                                "arms and mirrors them in PyBullet.")
                    m_btn = gr.Button("Run mirror_dual_in_sim")
                    m_res = gr.Textbox(label="launch result", lines=2,
                                       interactive=False)
                    m_btn.click(
                        lambda: SESSION.launch(
                            [PYTHON, "-u", *NO_FLAG_COMMANDS["mirror"]],
                            "mirror")[1], None, m_res)
                    launch_buttons.append(m_btn)

                for name, title in (("dual_enable", "dual_enable"),
                                    ("dual_home", "dual_home"),
                                    ("dual_off", "dual_off")):
                    with gr.Accordion(title, open=(name == "dual_enable")):
                        comps, keys = build_inputs(SPECS[name])
                        unlock = gr.Checkbox(
                            False, label="Unlock hardware modes (live / hold / real)")
                        btn = gr.Button(f"Run {name}", variant="secondary")
                        res = gr.Textbox(label="launch result", lines=2,
                                         interactive=False)
                        btn.click(make_launch(name, keys), [unlock, *comps], res)
                        launch_buttons.append(btn)

            # ------------------------------------------------ 3. Run
            with gr.Tab("Run"):
                gr.Markdown("**Ladder: sim → dry → hold → live.** `--mode` "
                            "defaults to the safest value the script offers. "
                            "`live`/`hold`/`--backend real` are refused unless "
                            "you tick the unlock box in that panel.")
                for name, title in (("replay", "record_replay: replay"),
                                    ("record", "record_replay: record"),
                                    ("deploy", "dual_policy_deploy (closed loop)")):
                    with gr.Accordion(title, open=(name == "replay")):
                        comps, keys = build_inputs(SPECS[name])
                        unlock = gr.Checkbox(
                            False,
                            label="Unlock hardware modes (live / hold / real) — "
                                  "arms will move")
                        btn = gr.Button(f"Run {name}", variant="secondary")
                        res = gr.Textbox(label="launch result", lines=2,
                                         interactive=False)
                        btn.click(make_launch(name, keys), [unlock, *comps], res)
                        launch_buttons.append(btn)

            # ------------------------------------------------ 4. Diagnostics
            with gr.Tab("Diagnostics"):
                gr.Markdown("Read-only checks.")
                with gr.Row():
                    iface = gr.Textbox("can0", label="interface")
                    secs = gr.Slider(1, 10, value=3, step=1, label="candump seconds")
                dump_btn = gr.Button("candump (timed capture)")
                diag_out = gr.Textbox(label="output", lines=18, interactive=False)

                def _candump(ifc, n):
                    try:
                        p = subprocess.run(["timeout", str(int(n)), "candump",
                                            str(ifc)], capture_output=True,
                                           text=True, timeout=int(n) + 10)
                        lines = (p.stdout or "").splitlines()
                        head = "\n".join(lines[:60])
                        return (f"{len(lines)} frames in {int(n)}s on {ifc}\n\n"
                                f"{head}" + ("\n…" if len(lines) > 60 else ""))
                    except Exception as e:                   # noqa: BLE001
                        return f"candump failed: {e}"
                dump_btn.click(_candump, [iface, secs], diag_out)

                with gr.Row():
                    st_port = gr.Textbox("can0", label="--can-port")
                    st_btn = gr.Button("robot_ops status")
                st_btn.click(lambda p: _read_only_run(
                    ["-m", "oscbf.robot_ops", "status", "--can-port", str(p)]),
                    st_port, diag_out)

                with gr.Accordion("j6_offset_probe (interactive, read-only)",
                                  open=False):
                    comps, keys = build_inputs(SPECS["j6_probe"])
                    unlock = gr.Checkbox(False, label="Unlock hardware modes")
                    btn = gr.Button("Run j6_offset_probe")
                    res = gr.Textbox(label="launch result", lines=2,
                                     interactive=False)
                    btn.click(make_launch("j6_probe", keys), [unlock, *comps], res)
                    launch_buttons.append(btn)

                gr.Markdown("`zero_j6` is intentionally **not** wrapped — it "
                            "needs hand-positioning against a live readout. "
                            "Run it from a terminal.")

            # ------------------------------------------------ 5. Logs
            with gr.Tab("Logs"):
                log_list = gr.Dropdown(label="saved sessions", choices=[], value=None)
                log_view = gr.Textbox(label="contents", lines=24, interactive=False)

                def _list_logs():
                    files = sorted((p.name for p in LOG_DIR.glob("*.log")),
                                   reverse=True)
                    return gr.update(choices=files,
                                     value=files[0] if files else None)

                def _show_log(nm):
                    if not nm:
                        return ""
                    try:
                        return (LOG_DIR / nm).read_text(encoding="utf-8")
                    except OSError as e:
                        return f"could not read: {e}"
                gr.Button("Rescan").click(_list_logs, None, log_list)
                log_list.change(_show_log, log_list, log_view)

        # ---- live log pane, shared by every tab ----
        gr.Markdown("### Live output")
        log_box = gr.Textbox(label="", lines=26, interactive=False,
                             autoscroll=True)
        with gr.Row():
            copy_btn = gr.Button("📋 Copy full log to a file you can download")
            copy_out = gr.File(label="full session log")
        copy_btn.click(lambda: SESSION.flush_log(), None, copy_out)

        confirm_btn.click(lambda: SESSION.confirm(), None, None)
        raw_btn.click(lambda t: SESSION.send_raw(t), raw_box, None)
        abort_btn.click(lambda: SESSION.abort(), None, None)

        gr.Timer(POLL_S).tick(
            tick, None,
            [banner, log_box, known_panel, known_md, unknown_panel, unknown_ctx])

        # Single-flight, enforced in runner.launch(); this only mirrors it in
        # the UI so a disabled button explains itself before you click.
        gr.Timer(POLL_S).tick(
            lambda: [gr.update(interactive=not SESSION.is_active())] * len(launch_buttons),
            None, launch_buttons)
        gr.Timer(STATUS_POLL_S).tick(maybe_refresh_status, None, status_box)

    # 127.0.0.1 and share=False are the security posture, not defaults to tune:
    # this console can move a two-arm robot and must not be reachable off-host.
    demo.queue().launch(server_name="127.0.0.1", server_port=7860,
                        share=False, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
