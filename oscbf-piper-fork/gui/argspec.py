"""Introspect each wrapped script's flags from its own argparse `--help`.

WHY NOT A HARDCODED LIST: flags in this stack change often — `--policy-hz`,
`--ema`, `--abort-track-err`, `--telemetry-timeout` were all added within a
week. A hand-maintained list in the GUI would drift silently and start showing
operators flags that no longer exist, or hide ones that do.

WHY --help AND NOT `import`: importing the modules to reach their parsers would
drag in jax, torch, pybullet and the hardware interfaces — exactly what Hard
Rule Zero forbids the GUI process from touching. Running `python -m <mod>
--help` in the robot env as a subprocess keeps the GUI process free of the
robot stack entirely, which is also why the GUI can live in its own venv.

Parsing argparse's own help output is a contract of sorts: the tests assert the
parsed fields against the real `--help` text, so a formatting change surfaces
as a test failure rather than a broken UI.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

REPO = os.environ.get("OSCBF_REPO", "/mnt/data/oscbf-piper-fork")
PYTHON = os.environ.get("OSCBF_PYTHON",
                        "/mnt/data/miniconda3/envs/oscbf/bin/python")

# "  --qdot-max QDOT_MAX   help..."  /  "  --mode {sim,dry,live}"  /  "  -h, --help"
_OPT_RE = re.compile(r"^  (?P<flags>-{1,2}[^\s,]+(?:, *-{1,2}[^\s,]+)*)"
                     r"(?P<meta>(?: [^\s-][^\s]*)*)\s*(?P<help>.*)$")
_CHOICES_RE = re.compile(r"\{([^}]*)\}")
_DEFAULT_RE = re.compile(r"\(default:?\s*([^)]*)\)", re.I)


@dataclass
class Flag:
    name: str                       # canonical long flag, e.g. "--qdot-max"
    metavar: str = ""
    choices: list[str] = field(default_factory=list)
    default: str | None = None
    help: str = ""
    required: bool = False
    is_store_true: bool = False


@dataclass
class Positional:
    name: str
    help: str = ""


@dataclass
class Spec:
    argv: list[str]                 # e.g. ["-m", "oscbf.dual_arm.dual_home"]
    usage: str = ""
    flags: list[Flag] = field(default_factory=list)
    positionals: list[Positional] = field(default_factory=list)
    raw_help: str = ""

    def flag(self, name: str) -> Flag | None:
        return next((f for f in self.flags if f.name == name), None)


class NotIntrospectable(RuntimeError):
    """The module has no argparse, so `--help` would EXECUTE it, not describe it."""


def module_source(argv: list[str]) -> Path | None:
    """Resolve ['-m', 'a.b.c', ...] to a/b/c.py under the repo. No import."""
    try:
        mod = argv[argv.index("-m") + 1]
    except (ValueError, IndexError):
        return None
    p = Path(REPO) / (mod.replace(".", "/") + ".py")
    return p if p.exists() else None


def assert_introspectable(argv: list[str]) -> None:
    """Refuse to run `--help` on a script that doesn't parse arguments.

    THIS IS A SAFETY CHECK, not a nicety. `python -m <mod> --help` on a module
    with no argparse does not print help — it runs main(), and several entry
    points here connect to CAN and read or move the arms on import of main.
    `mirror_dual_in_sim.py` has no argparse at all; introspecting it at GUI
    startup launched a hardware connection (caught 2026-08-04). Check the
    source statically first; never execute to find out.
    """
    src = module_source(argv)
    if src is None:
        raise NotIntrospectable(f"cannot locate source for {argv}")
    text = src.read_text(encoding="utf-8", errors="replace")
    if "argparse" not in text:
        raise NotIntrospectable(
            f"{src.name} has no argparse: `--help` would EXECUTE it, "
            "not describe it. Launch it with no flags instead.")


CACHE_PATH = Path(__file__).resolve().parent / ".argspec_cache.json"


def _cache_key(argv: list[str]) -> str | None:
    """Identity of a script's help output: its argv plus its source mtime."""
    src = module_source(argv)
    if src is None:
        return None
    return f"{' '.join(argv)}@{int(src.stat().st_mtime)}"


def _cache_load() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text())
    except (OSError, ValueError):
        return {}


def _cache_store(cache: dict) -> None:
    try:
        CACHE_PATH.write_text(json.dumps(cache, indent=1))
    except OSError:
        pass


def _run_help(argv: list[str], timeout: float = 90.0) -> str:
    """`python -m <module> [sub] --help`, in the robot env, capturing text.

    Cached on (argv, source mtime): each of these imports jax/torch, so a cold
    startup cost ~60 s for seven entry points. Editing a script changes its
    mtime and invalidates its entry, so the cache cannot serve stale flags.
    Only the raw help TEXT is cached, never the parsed Spec — improving the
    parser must not require busting the cache.
    """
    assert_introspectable(argv)
    key = _cache_key(argv)
    cache = _cache_load() if key else {}
    if key and key in cache:
        return cache[key]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.run([PYTHON, *argv, "--help"], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=timeout)
    # argparse writes help to stdout; some modules emit import warnings to stderr.
    text = p.stdout if p.stdout.strip() else p.stderr
    if not text.lstrip().startswith("usage:"):
        raise NotIntrospectable(
            f"{' '.join(argv)} --help did not produce argparse output; "
            "refusing to treat whatever it printed as a flag list")
    if key:
        cache[key] = text
        _cache_store(cache)
    return text


def _required_from_usage(usage: str) -> set[str]:
    """Long flags that appear OUTSIDE square brackets are required.

    argparse renders optional things as `[--foo FOO]` and required ones bare,
    e.g. `--target-pos TARGET_POS TARGET_POS TARGET_POS`.
    """
    stripped = re.sub(r"\[[^\[\]]*\]", " ", usage)     # drop bracketed groups
    return set(re.findall(r"(--[a-zA-Z0-9][\w-]*)", stripped))


def parse_help(text: str) -> Spec:
    spec = Spec(argv=[], raw_help=text)
    lines = text.splitlines()

    # --- usage block: everything up to the first blank line ---
    usage_lines: list[str] = []
    for i, ln in enumerate(lines):
        if i == 0 and ln.startswith("usage:"):
            usage_lines.append(ln)
        elif usage_lines and ln.startswith(" " * 6) and not ln.strip().startswith("-"):
            usage_lines.append(ln)
        elif usage_lines and (ln.strip() == "" or not ln.startswith(" ")):
            break
        elif usage_lines:
            usage_lines.append(ln)
    spec.usage = " ".join(x.strip() for x in usage_lines)
    required = _required_from_usage(spec.usage)

    # --- positional arguments block ---
    in_pos = False
    for ln in lines:
        if re.match(r"^positional arguments:", ln):
            in_pos = True
            continue
        if in_pos:
            if ln.strip() == "" or not ln.startswith("  "):
                if ln.strip() == "":
                    continue
                in_pos = False
            else:
                pm = re.match(r"^  (?P<name>[a-zA-Z][\w-]*)\s*(?P<help>.*)$", ln)
                if pm and not ln.strip().startswith("-"):
                    spec.positionals.append(
                        Positional(pm.group("name"), pm.group("help").strip()))

    # --- option lines ---
    cur: Flag | None = None
    in_usage = True
    for ln in lines:
        if in_usage:
            if ln.strip() == "":
                in_usage = False
            continue
        m = _OPT_RE.match(ln)
        if m:
            flags = [f.strip() for f in m.group("flags").split(",")]
            long = next((f for f in flags if f.startswith("--")), flags[0])
            if long in ("--help",):
                cur = None
                continue
            meta = m.group("meta").strip()
            helptext = m.group("help").strip()
            choices = []
            cm = _CHOICES_RE.search(meta) or _CHOICES_RE.search(long)
            if cm:
                choices = [c.strip() for c in cm.group(1).split(",") if c.strip()]
                meta = _CHOICES_RE.sub("", meta).strip()
            cur = Flag(name=long, metavar=meta, choices=choices,
                       help=helptext, required=long in required,
                       is_store_true=(meta == "" and not choices))
            spec.flags.append(cur)
        elif cur is not None and ln.startswith(" " * 8) and ln.strip():
            cur.help = (cur.help + " " + ln.strip()).strip()

    for f in spec.flags:
        dm = _DEFAULT_RE.search(f.help)
        if dm:
            f.default = dm.group(1).strip()
    return spec


def describe(argv: list[str]) -> Spec:
    """Introspect one entry point. `argv` is what follows the interpreter."""
    spec = parse_help(_run_help(argv))
    spec.argv = list(argv)
    return spec


def build_command(spec: Spec, values: dict[str, object],
                  positionals: list[str] | None = None) -> list[str]:
    """Turn {flag: value} into a full argv, skipping blanks and false toggles.

    Positionals go first (argparse accepts them interleaved, but leading is
    unambiguous and matches how the cheatsheet writes every command).
    """
    cmd = [PYTHON, "-u", *spec.argv]
    for p in (positionals or []):
        if str(p).strip():
            cmd.append(str(p).strip())
    for name, val in values.items():
        f = spec.flag(name)
        if f is None or val is None:
            continue
        if f.is_store_true:
            if val:
                cmd.append(name)
            continue
        s = str(val).strip()
        if s == "":
            continue
        cmd.append(name)
        cmd.extend(shlex.split(s) if " " in s else [s])
    return cmd
