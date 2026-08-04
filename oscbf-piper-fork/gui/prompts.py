"""The exact interactive prompts the wrapped CLI scripts block on.

Enumerated by grepping `input(` across oscbf/ on 2026-08-04 — NOT guessed. Each
entry is a literal substring that appears in the prompt the script writes to
stdout before blocking on stdin, plus the exact bytes the operator's confirm
button should send.

Two response kinds:
  "yes\\n"  — the script compares the typed text against 'yes'
  "\\n"     — the script just calls input() and any Enter proceeds

If a script blocks on something NOT listed here, the GUI must NOT guess a
response. It surfaces a free-text box instead (see runner.Session.pending_kind).

Keep this in sync by re-running:
    grep -rn "input(" oscbf/ --include=*.py
"""

from __future__ import annotations

# (substring to match, response to write, human label for the confirm button)
KNOWN_PROMPTS: list[tuple[str, str, str]] = [
    # --- 'yes' gates: these precede a drop-causing reset or a power-off ---
    ("Type 'yes' to RESET + enable BOTH", "yes\n",
     "Confirm: RESET + ENABLE BOTH ARMS (both will sag/drop)"),
    ("Type 'yes' to RESET + enable", "yes\n",
     "Confirm: RESET + ENABLE (arm will sag/drop)"),
    ("Type 'yes' to POWER OFF BOTH", "yes\n",
     "Confirm: POWER OFF BOTH ARMS (they will DROP)"),
    ("Type 'yes' to POWER OFF", "yes\n",
     "Confirm: POWER OFF (arm will DROP)"),

    # --- Enter gates: motion is about to start ---
    ("arms will MOVE to the trajectory start pose", "\n",
     "Confirm: move arms to trajectory start pose"),
    ("REPLAY will start", "\n", "Confirm: START REPLAY"),
    ("BOTH arms will MOVE to the open HOME pose TOGETHER", "\n",
     "Confirm: move BOTH arms to HOME"),
    ("BOTH arms will MOVE to the compact rest pose", "\n",
     "Confirm: move BOTH arms to REST pose"),
    ("arm will MOVE to the open HOME pose", "\n", "Confirm: move arm to HOME"),
    ("arm will MOVE to the compact rest pose", "\n", "Confirm: move arm to REST"),
    ("arm will MOVE joint", "\n", "Confirm: move single joint"),
    ("dual-arm FILTERED motion will start", "\n",
     "Confirm: START dual-arm filtered motion"),
    ("filtered motion will start", "\n", "Confirm: START filtered motion"),
    ("ease to HOME first", "\n", "Confirm: ease to HOME first"),

    # --- benign: preview teardown, no hardware ---
    ("preview finished. Enter to close the GUI", "\n", "Close preview GUI"),
]

# Seconds of stdout silence, with the process still alive and its last output
# not ending in a newline, after which we treat it as blocked on an
# UNRECOGNISED prompt and hand control to the operator verbatim.
UNKNOWN_PROMPT_IDLE_S = 2.0


def match(tail: str) -> tuple[str, str, str] | None:
    """Return the (substring, response, label) whose substring is in `tail`.

    Ordered longest-substring-first so "Type 'yes' to RESET + enable BOTH" wins
    over the shorter "Type 'yes' to RESET + enable" that it contains.
    """
    best = None
    for sub, resp, label in KNOWN_PROMPTS:
        if sub in tail and (best is None or len(sub) > len(best[0])):
            best = (sub, resp, label)
    return best
