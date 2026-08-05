"""F7, F2 and the UI wiring — the parts that are safety behaviour, not layout.

F7 is the reason this file exists. The unlock checkbox was specified as a
per-ACTION gate and behaved as a per-SESSION one: tick it once for a live run
and every subsequent launch from that panel was silently unlocked. That is the
difference between "each live command costs a deliberate action" and "the first
one does". The test asserts the gate is consumed by every click, including the
clicks that did not launch anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app  # noqa: E402
import argspec  # noqa: E402
from runner import Session, TAIL_LINES  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def specs():
    """Introspect for real — the same specs main() builds."""
    for name, argv in app.COMMANDS.items():
        app.SPECS[name] = argspec.describe(argv)
    return app.SPECS


class _StubSession:
    """Records launches instead of spawning anything."""

    def __init__(self):
        self.launched = []

    def launch(self, cmd, label):
        self.launched.append((cmd, label))
        return True, f"launched: {' '.join(cmd)}"

    def is_active(self):
        return False


@pytest.fixture
def stub(monkeypatch):
    s = _StubSession()
    monkeypatch.setattr(app, "SESSION", s)
    return s


# ----------------------------------------------------------------- F7
def _replay_launch():
    """The replay panel's launch closure, with its real key order."""
    keys = ["#traj", "--mode", "--qdot-max", "--from-real"]
    return app.make_launch("replay", keys), keys


def test_unlock_is_consumed_by_a_successful_launch(stub):
    fn, _ = _replay_launch()
    msg, unlock_update = fn(True, "traj_v5.npz", "sim", "", False)
    assert "launched" in msg, msg
    assert unlock_update["value"] is False, "unlock survived a launch"


def test_unlock_is_consumed_by_a_refused_launch(stub):
    """A refusal must not leave the box armed for the next click either."""
    fn, _ = _replay_launch()
    msg, unlock_update = fn(False, "traj_v5.npz", "live", "", False)
    assert "REFUSED" in msg, msg
    assert unlock_update["value"] is False
    assert not stub.launched, "a live command launched without the unlock"


def test_a_second_live_launch_needs_the_box_ticked_again(stub):
    """The regression: unlock once, and live #2 goes through unchallenged."""
    fn, _ = _replay_launch()
    msg1, upd1 = fn(True, "traj_v5.npz", "live", "", False)
    assert "launched" in msg1 and upd1["value"] is False
    # The UI has now cleared the box, so the operator's next click passes False.
    msg2, _ = fn(False, "traj_v5.npz", "live", "", False)
    assert "REFUSED" in msg2, msg2
    assert len(stub.launched) == 1, "second live launch was not challenged"


def test_sim_launch_never_needs_the_unlock(stub):
    fn, _ = _replay_launch()
    msg, _ = fn(False, "traj_v5.npz", "sim", "", False)
    assert "launched" in msg
    cmd = stub.launched[0][0]
    assert "--mode" in cmd and "sim" in cmd


def test_risky_detection_covers_mode_and_backend():
    assert app._is_risky({"--mode": "live"})
    assert app._is_risky({"--mode": "hold"})
    assert app._is_risky({"--backend": "real"})
    assert not app._is_risky({"--mode": "sim"})
    assert not app._is_risky({"--mode": "dry", "--backend": "sim"})


# ----------------------------------------------------------------- F2
def test_display_tail_is_bounded_but_the_log_is_not():
    s = Session()
    s.output = "".join(f"line {i}\n" for i in range(5000))
    tail = s.tail()
    assert len(tail.splitlines()) <= TAIL_LINES + 1      # +1 elision notice
    assert "line 4999" in tail, "the newest output must survive"
    assert "line 0" not in tail
    assert "earlier lines not shown" in tail
    # The complete run is untouched — this is what reaches the log file.
    assert len(s.output.splitlines()) == 5000


def test_short_output_is_passed_through_unchanged():
    s = Session()
    s.output = "just\na\nfew\nlines\n"
    assert s.tail() == s.output


def test_snapshot_returns_the_tail_not_the_whole_run():
    s = Session()
    s.output = "".join(f"line {i}\n" for i in range(5000))
    _, shown, _, _ = s.snapshot()
    assert len(shown) < len(s.output)


# ----------------------------------------------------------------- F1 / F3
def test_two_speed_poll_intervals_are_distinct_and_never_zero():
    """F1: the watchdog slows down when unfocused; it does not switch off."""
    assert app.STATUS_POLL_FOCUSED_S < app.STATUS_POLL_IDLE_S
    assert app.STATUS_POLL_FOCUSED_S > 0 and app.STATUS_POLL_IDLE_S > 0


def test_can_choice_updates_never_yield_a_bare_default(monkeypatch):
    """F3: a failed resolution must leave the dropdowns EMPTY, not on can0."""
    import canports
    monkeypatch.setattr(canports, "resolve",
                        lambda *a, **k: canports.Resolution(error="no rig"))
    up1, up2, header = app.can_choice_updates()
    assert up1["choices"] == [] and up1["value"] is None
    assert up2["choices"] == [] and up2["value"] is None
    assert "UNRESOLVED" in header


def test_can_choice_updates_label_both_arms(monkeypatch):
    import canports
    monkeypatch.setattr(
        canports, "resolve",
        lambda *a, **k: canports.Resolution(left="can1", right="can0", at="12:00"))
    up1, _, header = app.can_choice_updates()
    assert [v for _, v in up1["choices"]] == ["can1", "can0"]
    assert up1["value"] == "can1"
    assert "can1" in header and "can0" in header


# ------------------------------------------------------- margin chip (F5)
def test_margin_chip_flags_a_pinned_trajectory(monkeypatch):
    monkeypatch.setattr(app, "_run_ro", lambda argv, timeout: (1, "PINNED report"))
    chip, out = app.margin_report("traj_v5.npz")
    assert "PINNED" in chip and "Not blocked" in chip
    assert out == "PINNED report"


def test_margin_chip_passes_a_clean_trajectory(monkeypatch):
    monkeypatch.setattr(app, "_run_ro", lambda argv, timeout: (0, "ok"))
    chip, _ = app.margin_report("traj_v4.npz")
    assert "clear of the envelope" in chip


def test_margin_chip_with_no_selection_does_not_shell_out(monkeypatch):
    def explode(argv, timeout):
        raise AssertionError("ran the margin check with no trajectory")
    monkeypatch.setattr(app, "_run_ro", explode)
    chip, out = app.margin_report(None)
    assert "pick a trajectory" in chip and out == ""


# ----------------------------------------------------------------- UI build
def test_ui_builds():
    """Catches wiring errors — bad event outputs, missing components — without
    binding a port."""
    demo = app.build_ui()
    assert demo is not None


def _tab_select_timer_handlers(demo):
    """{tab label: interval the tab's select handler sets} for the status timer.

    Reaches into the built Blocks rather than re-implementing the wiring, so
    this fails if the handlers are ever detached from the tabs.
    """
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    timers = {i for i, c in comps.items() if c["type"] == "timer"}
    tabs = {i: c["props"].get("label")
            for i, c in comps.items() if c["type"] == "tabitem"}
    found = {}
    for dep in cfg["dependencies"]:
        if not any(o in timers for o in dep["outputs"]):
            continue
        for cid, event in dep["targets"]:
            if cid in tabs and event == "select":
                fn = demo.fns[dep["id"]].fn
                found[tabs[cid]] = fn()["value"]
    return found


def test_status_tab_speeds_the_watchdog_up_and_others_slow_it_down():
    """F1, the actual behaviour: every tab sets an interval, and none sets zero
    or disables the timer. The rejected design was `active=False` off-tab —
    that stops watching CAN exactly when nobody is looking at the Status tab."""
    demo = app.build_ui()
    intervals = _tab_select_timer_handlers(demo)

    assert intervals, "no tab-select handler targets the status timer"
    assert intervals["Status"] == app.STATUS_POLL_FOCUSED_S

    others = {k: v for k, v in intervals.items() if k != "Status"}
    assert others, "only the Status tab was wired"
    assert set(others.values()) == {app.STATUS_POLL_IDLE_S}, others

    # The watchdog must never be switched off, only slowed.
    assert all(v and v > 0 for v in intervals.values()), intervals


def test_every_tab_is_wired_to_the_watchdog():
    """A tab added later must not silently leave the poll at whatever the
    previous tab set."""
    demo = app.build_ui()
    cfg = demo.get_config_file()
    labels = {c["props"].get("label") for c in cfg["components"]
              if c["type"] == "tabitem"}
    assert labels == set(_tab_select_timer_handlers(demo)), (
        "these tabs do not set the poll interval: "
        f"{labels - set(_tab_select_timer_handlers(demo))}")


def test_panel_exposes_its_components_by_key():
    """The Deploy tab reaches into the replay panel for the trajectory
    dropdown; if that lookup silently returns None the margin chip goes dead."""
    import gradio as gr
    with gr.Blocks():
        panel = app.command_panel("replay", traj_choices=["traj_v5.npz"])
    assert panel.component("#traj") is not None
    assert panel.component("--mode") is not None
    assert panel.component("--nope-not-a-flag") is None
