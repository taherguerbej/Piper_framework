"""Single-flight subprocess session: stream stdout, detect prompts, SIGINT abort.

This module is the whole of the GUI's interaction with the robot stack. It
launches the real CLI entry points and does nothing else — no import of
PiperInterface / PiperRealEnv / safety / the CBF, no enable or motion call.
See gui/README.md, Hard Rule Zero.

Three things here are safety-relevant rather than cosmetic:

1. SINGLE-FLIGHT. While a wrapped process is alive, `launch()` refuses. Two
   commands driving the arms concurrently is a real hazard, not a UX wart.

2. PROMPTS ARE NEVER AUTO-ANSWERED. The scripts gate every drop-causing or
   motion-causing step behind `input()`. The GUI detects those prompts and
   waits for an explicit operator click before writing the response. An
   unrecognised prompt gets a free-text box, never a guessed default.

3. ABORT IS SIGINT, not kill. Every script in this stack already treats Ctrl-C
   as "abort to a safe hold, never a drop" and has cleanup wired to it. We send
   the same signal to the child's process group rather than inventing a new
   stop path that none of that cleanup is attached to.

Output is read with os.read() on the raw fd, not readline(), because a blocking
prompt like `input("Type 'yes': ")` emits NO trailing newline — readline() would
block forever and the operator would never see the prompt.

`self.output` accumulates the COMPLETE run and is what gets written to disk.
What the UI is handed is `tail()`, not that — see TAIL_LINES.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from prompts import UNKNOWN_PROMPT_IDLE_S, match as match_prompt

REPO = Path(os.environ.get("OSCBF_REPO", "/mnt/data/oscbf-piper-fork"))
LOG_DIR = REPO / "gui_logs"

# How much of the live output the browser is given per poll. The log pane
# refreshes every POLL_S=0.5 s and Gradio re-sends the WHOLE textbox value each
# time, so an uncapped tail means a 200 Hz run with per-step prints pushes
# megabytes over the websocket twice a second — jank during exactly the runs
# worth watching. The full text is still kept in memory and still written to
# the log file; only the on-screen slice is bounded.
TAIL_LINES = 400

IDLE = "idle"
RUNNING = "running"
WAITING_KNOWN = "waiting_known"      # blocked on a prompt we recognise
WAITING_UNKNOWN = "waiting_unknown"  # blocked on something we don't
DONE = "done"


@dataclass
class Session:
    cmd: list[str] = field(default_factory=list)
    label: str = ""
    proc: subprocess.Popen | None = None
    state: str = IDLE
    output: str = ""
    log_path: Path | None = None
    returncode: int | None = None
    prompt_label: str = ""
    prompt_response: str = ""
    prompt_context: str = ""
    _last_read: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # ---------------------------------------------------------------- launch
    def is_active(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def launch(self, cmd: list[str], label: str) -> tuple[bool, str]:
        """Start `cmd`. Refused if anything is still running (single-flight)."""
        if self.is_active():
            return False, (f"REFUSED: '{self.label}' is still running. "
                           "One wrapped command at a time — abort it first.")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:60]
        self.log_path = LOG_DIR / f"{stamp}_{safe}.log"
        self.cmd, self.label = list(cmd), label
        self.output = f"$ {' '.join(cmd)}\n\n"
        self.state = RUNNING
        self.returncode = None
        self.prompt_label = self.prompt_context = self.prompt_response = ""
        self._last_read = time.monotonic()

        self.proc = subprocess.Popen(
            cmd, cwd=str(REPO),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONUNBUFFERED="1"),
            # New session => own process group, so SIGINT reaches the whole
            # tree exactly as a terminal Ctrl-C would.
            start_new_session=True,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        return True, f"launched: {' '.join(cmd)}"

    # ------------------------------------------------------------------ read
    def _pump(self) -> None:
        assert self.proc and self.proc.stdout
        fd = self.proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 4096)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            text = chunk.decode("utf-8", errors="replace")
            with self._lock:
                self.output += text
                self._last_read = time.monotonic()
                self._detect_prompt_locked()
        self.proc.wait()
        with self._lock:
            self.returncode = self.proc.returncode
            self.state = DONE
            self.output += f"\n[gui] process exited with code {self.returncode}\n"
            self._write_log_locked()

    def _detect_prompt_locked(self) -> None:
        tail = self.output[-800:]
        hit = match_prompt(tail)
        if hit and not self.output.rstrip(" ").endswith("\n"):
            _, resp, label = hit
            self.state = WAITING_KNOWN
            self.prompt_response = resp
            self.prompt_label = label
            self.prompt_context = "\n".join(self.output.splitlines()[-14:])
        elif self.state == WAITING_KNOWN:
            # Output resumed past the prompt (we answered, or it timed out).
            self.state = RUNNING

    def poll(self) -> None:
        """Promote a silent, still-running process to WAITING_UNKNOWN."""
        with self._lock:
            if self.state != RUNNING or not self.is_active():
                return
            quiet = time.monotonic() - self._last_read
            if quiet > UNKNOWN_PROMPT_IDLE_S and self.output and \
                    not self.output.endswith("\n"):
                self.state = WAITING_UNKNOWN
                self.prompt_label = ""
                self.prompt_response = ""
                self.prompt_context = "\n".join(self.output.splitlines()[-14:])

    # ---------------------------------------------------------------- answer
    def confirm(self) -> str:
        """Write the KNOWN response for the detected prompt. Never guesses."""
        with self._lock:
            if self.state != WAITING_KNOWN or not self.is_active():
                return "nothing is waiting for a known confirmation"
            resp = self.prompt_response
            shown = resp.replace("\n", "\\n")
            # stdin is a BINARY pipe: stdout is read with os.read() so that a
            # prompt with no trailing newline still reaches the operator, which
            # means no text=True, which means responses must be encoded.
            try:
                self.proc.stdin.write(resp.encode())
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError) as e:
                return f"could not write to process stdin: {e}"
            self.output += f"[gui] operator confirmed -> sent {shown!r}\n"
            self.state = RUNNING
            self._last_read = time.monotonic()
            return f"sent {shown!r}"

    def send_raw(self, text: str) -> str:
        """Operator-typed response for an UNRECOGNISED prompt."""
        with self._lock:
            if not self.is_active():
                return "no running process"
            payload = text if text.endswith("\n") else text + "\n"
            try:
                self.proc.stdin.write(payload.encode())   # binary pipe; see confirm()
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError) as e:
                return f"could not write to process stdin: {e}"
            self.output += f"[gui] operator sent {payload!r}\n"
            self.state = RUNNING
            self._last_read = time.monotonic()
            return f"sent {payload!r}"

    # ----------------------------------------------------------------- abort
    def abort(self) -> str:
        """SIGINT the process group — identical to Ctrl-C at a real terminal."""
        if not self.is_active():
            return "nothing running"
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
        except (ProcessLookupError, PermissionError) as e:
            return f"could not signal process: {e}"
        with self._lock:
            self.output += "\n[gui] SIGINT sent (soft stop — script hold/cleanup runs)\n"
        return "SIGINT sent; watch the log for the script's own hold/cleanup"

    # ------------------------------------------------------------------- log
    def _write_log_locked(self) -> None:
        if self.log_path is None:
            return
        try:
            self.log_path.write_text(self.output, encoding="utf-8")
        except OSError:
            pass

    def flush_log(self) -> str | None:
        """Write the log NOW and return its path.

        _pump() only persists on exit, so a mid-run "copy full log" would hand
        the operator a stale or missing file without this.
        """
        with self._lock:
            self._write_log_locked()
            return str(self.log_path) if self.log_path else None

    def tail(self, n: int = TAIL_LINES) -> str:
        """The last `n` lines, for display. NOT what gets logged to disk."""
        lines = self.output.splitlines()
        if len(lines) <= n:
            return self.output
        shown = lines[-n:]
        hidden = len(lines) - n
        return (f"[gui] … {hidden} earlier lines not shown — the full run is in "
                f"{self.log_path.name if self.log_path else 'the session log'}\n"
                + "\n".join(shown))

    def snapshot(self) -> tuple[str, str, str, str]:
        """State + the DISPLAY tail. `self.output` remains the complete run."""
        with self._lock:
            return (self.state, self.tail(), self.prompt_label,
                    self.prompt_context)


SESSION = Session()
