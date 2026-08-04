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
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr

import argspec
from argspec import PYTHON, REPO
from runner import (DONE, LOG_DIR, RUNNING, SESSION, WAITING_KNOWN,
                    WAITING_UNKNOWN)

POLL_S = 0.5
STATUS_POLL_S = 10.0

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
# CAN connection (argspec.assert_introspectable refuses). No-flag launch only.
NO_FLAG_COMMANDS = {"mirror": ["-m", "oscbf.dual_arm.mirror_dual_in_sim"]}

# Ordering hint ONLY — which flags surface above the Advanced fold. Names that
# no longer exist are silently skipped, so this cannot drift into showing a
# stale flag; the introspected spec remains the single source of truth.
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


# --------------------------------------------------------------- helpers
def _read_only_run(argv: list[str], timeout: float = 90.0) -> str:
    """Run a read-only command to completion. NOT routed through SESSION: it
    must not consume the single-flight slot that guards arm-touching commands."""
    try:
        p = subprocess.run([PYTHON, "-u", *argv], cwd=REPO, capture_output=True,
                           text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return f"[gui] timed out after {timeout}s: {' '.join(argv)}"
    except Exception as e:                                    # noqa: BLE001
        return f"[gui] failed: {e}"


def refresh_status() -> str:
    global _status_text
    if SESSION.is_active():
        return _status_text + "\n\n[gui] (paused: a command is running)"
    ports = _read_only_run(["-m", "oscbf.dual_arm.can_ports"], timeout=30)
    pre = _read_only_run(["-m", "oscbf.robot_ops.dual_preflight"], timeout=90)
    _status_text = f"=== can_ports ===\n{ports}\n=== dual_preflight ===\n{pre}"
    return _status_text


def list_trajectories() -> list[str]:
    return sorted(p.name for p in Path(REPO).glob("*.npz"))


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
    def _launch(live_unlocked, *vals):
        values, positionals = _collect(name, keys, vals)
        if _is_risky(values) and not live_unlocked:
            return (f"REFUSED — mode={values.get('--mode') or '-'} "
                    f"backend={values.get('--backend') or '-'} drives the real "
                    "arms. Tick 'Unlock hardware modes' first.")
        cmd = argspec.build_command(SPECS[name], values, positionals)
        _, msg = SESSION.launch(cmd, f"{name}-{values.get('--mode') or 'run'}")
        return msg
    return _launch


def command_panel(name: str, *, traj_choices=None):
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
    btn.click(make_launch(name, keys), [unlock, *comps], result)
    return btn, comps, preview, prev_fn


def quick(label: str, argv: list[str], tag: str):
    """A one-click preset that goes through SESSION (so gates still apply)."""
    def _go():
        _, msg = SESSION.launch([PYTHON, "-u", *argv], tag)
        return msg
    return _go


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
            gr.update(value=f"```\n{pctx}\n```"))


def main() -> int:
    for name, argv in COMMANDS.items():
        try:
            SPECS[name] = argspec.describe(argv)
        except Exception as e:                                # noqa: BLE001
            print(f"[gui] WARNING cannot introspect {name}: {e}")
            SPECS[name] = argspec.Spec(argv=argv)
    trajs = list_trajectories()

    with gr.Blocks(title="dual-Piper operator console") as demo:
        gr.Markdown("# dual-Piper operator console")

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
            with gr.Tab("⚡ Quick"):
                gr.Markdown("The usual session, in order. Each still hits its "
                            "own confirmation gate — nothing here skips a prompt.")
                with gr.Row():
                    q1 = gr.Button("1 · Connect CAN", variant="secondary")
                    q2 = gr.Button("2 · Status check", variant="secondary")
                gr.Markdown("*1 needs sudo (password goes to the terminal you "
                            "launched the GUI from). 2 is read-only.*")
                with gr.Row():
                    q3 = gr.Button("3 · Enable both arms  ⚠ drop risk")
                    q4 = gr.Button("4 · Home both arms (live)  ⚠ moves")
                    q5 = gr.Button("5 · Park + power off  ⚠ moves, then drops")
                gr.Markdown("*3 resets the arms — they briefly depower and sag. "
                            "Support them first.*")
                quick_out = gr.Textbox(label="result", lines=8, interactive=False)

                q1.click(lambda: _read_only_run(["-m", "oscbf.robot_ops", "connect"],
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
            with gr.Tab("Status"):
                gr.Markdown("Read-only; runs outside the single-flight slot and "
                            "pauses while a command is running.")
                status_box = gr.Textbox(label="", lines=24, value="(polling…)",
                                        interactive=False)
                gr.Button("Refresh now").click(refresh_status, None, status_box)

            # ------------------------------------------------ Bring-up
            with gr.Tab("Bring-up"):
                with gr.Accordion("mirror_dual_in_sim — read-only, no flags",
                                  open=False):
                    gr.Markdown("No argparse, so it is launched verbatim.")
                    mb = gr.Button("▶  Run mirror")
                    mr = gr.Textbox(label="launch result", lines=2,
                                    interactive=False)
                    mb.click(quick("mirror", NO_FLAG_COMMANDS["mirror"], "mirror"),
                             None, mr)
                    buttons.append(mb)
                for nm in ("dual_enable", "dual_home", "dual_off"):
                    with gr.Accordion(nm, open=(nm == "dual_enable")):
                        b, *_ = command_panel(nm)
                        buttons.append(b)

            # ------------------------------------------------ Run
            with gr.Tab("Run"):
                gr.Markdown("**Ladder: sim → dry → hold → live.** `--mode` and "
                            "`--backend` preselect the safest value; the risky "
                            "ones need that panel's unlock box.")
                with gr.Accordion("replay a recorded trajectory", open=True):
                    b, *_ = command_panel("replay", traj_choices=trajs)
                    buttons.append(b)
                    with gr.Row():
                        mtraj = gr.Dropdown(trajs, label="check margin of",
                                            allow_custom_value=True)
                        mbtn = gr.Button("Check envelope margin")
                    mout = gr.Textbox(label="margin report", lines=12,
                                      interactive=False)
                    mbtn.click(lambda t: _read_only_run(
                        ["tools/check_traj_margin.py", str(t)]) if t else
                        "pick a trajectory", mtraj, mout)
                with gr.Accordion("record a new trajectory (policy runs in sim)",
                                  open=False):
                    b, *_ = command_panel("record")
                    buttons.append(b)
                with gr.Accordion("dual_policy_deploy — closed loop", open=False):
                    gr.Markdown("Closed loop oscillates: the policy needs |a|>1 "
                                "on 100% of steps against a ±1 space. Sim is the "
                                "place to work on it.")
                    b, *_ = command_panel("deploy")
                    buttons.append(b)

            # ------------------------------------------------ Diagnostics
            with gr.Tab("Diagnostics"):
                with gr.Row():
                    iface = gr.Textbox("can0", label="interface")
                    secs = gr.Slider(1, 10, value=3, step=1, label="seconds")
                    dump_btn = gr.Button("candump")
                diag_out = gr.Textbox(label="output", lines=18, interactive=False)

                def _candump(ifc, n):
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
                    st_port = gr.Textbox("can0", label="--can-port")
                    st_btn = gr.Button("robot_ops status")
                    w_btn = gr.Button("watch_joint_frames (3 s)")
                st_btn.click(lambda p: _read_only_run(
                    ["-m", "oscbf.robot_ops", "status", "--can-port", str(p)]),
                    st_port, diag_out)
                w_btn.click(lambda: _read_only_run(
                    ["tools/watch_joint_frames.py", "--can", "can0,can1",
                     "--duration", "3"], timeout=60), None, diag_out)

                with gr.Accordion("j6_offset_probe", open=False):
                    b, *_ = command_panel("j6_probe")
                    buttons.append(b)
                gr.Markdown("`zero_j6` is intentionally **not** wrapped — it needs "
                            "hand-positioning against a live readout. Use a terminal.")

            # ------------------------------------------------ Logs
            with gr.Tab("Logs"):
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

        gr.Timer(POLL_S).tick(tick, None,
                              [banner, log_box, known_panel, known_md,
                               unknown_panel, unknown_ctx])
        gr.Timer(POLL_S).tick(
            lambda: [gr.update(interactive=not SESSION.is_active())] * len(buttons),
            None, buttons)
        gr.Timer(STATUS_POLL_S).tick(refresh_status, None, status_box)

    # 127.0.0.1 / share=False is the security posture, not a tunable: this
    # console can move a two-arm robot and must not be reachable off-host.
    # Gradio 6 moved `theme` from the Blocks constructor to launch().
    demo.queue().launch(server_name="127.0.0.1", server_port=7860,
                        share=False, inbrowser=False, theme=gr.themes.Soft())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
