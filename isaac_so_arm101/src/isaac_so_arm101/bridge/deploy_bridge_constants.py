"""The deployment bridge's gains, read out of the deployment source itself.

Why this is an AST reader and not three literals
------------------------------------------------
``STAGE0_MODULAR_SPEC_2026-08-24.md`` §2.2 specifies the training plant as an
emulation of what ``dual_policy_deploy.py`` actually does. If the gains were
retyped here, the emulator and the thing it emulates would be two independent
copies that drift silently -- which is the same class of defect as
``Q_DEFAULT``/``ACTION_SCALE`` being duplicated between the env cfg and the
deploy script (§2.1's "implementation invariant" calls for one shared module).

Importing ``dual_policy_deploy`` is not an option from the Isaac Lab venv: it
pulls in jax, pybullet, the piper SDK and the oscbf package, and inserts its own
sys.path entries at import time. So this reads the *source*, statically, and
reports the line each value came from. If a name disappears or stops being a
plain literal, this raises rather than falling back to a stale guess.

Values read (all module-level except ``qdot_max``, which is a CLI default):

    K_BRIDGE     module-level assignment       -- the bridge proportional gain
    CONTROL_DT   module-level assignment       -- the deployed loop period
    qdot_max     ``--qdot-max`` argparse default -- the velocity clamp

Usage::

    from isaac_so_arm101.training.mdp.deploy_bridge_constants import deploy_bridge

    b = deploy_bridge()
    b.k_bridge, b.qdot_max, b.control_dt
    b.cite("k_bridge")   # -> 'dual_policy_deploy.py:125'
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# The deployment source. Override with OSCBF_DEPLOY_PY when the fork lives
# elsewhere; nothing here guesses a second location.
DEFAULT_DEPLOY_PY = Path("/mnt/data/oscbf-piper-fork/oscbf/dual_arm/dual_policy_deploy.py")

_MODULE_CONSTANTS = {"K_BRIDGE": "k_bridge", "CONTROL_DT": "control_dt"}
_CLI_CONSTANTS = {"--qdot-max": "qdot_max"}


@dataclass(frozen=True)
class DeployBridge:
    """The deployed bridge's three numbers, plus where each was read from."""

    k_bridge: float
    qdot_max: float
    control_dt: float
    source: Path
    lines: dict = field(default_factory=dict)

    def cite(self, name: str) -> str:
        """``'dual_policy_deploy.py:125'`` for the named field."""
        return f"{self.source.name}:{self.lines[name]}"

    def provenance(self) -> str:
        return "  ".join(
            f"{n}={getattr(self, n):g} ({self.cite(n)})"
            for n in ("k_bridge", "qdot_max", "control_dt")
        )


def _literal(node: ast.AST, what: str, path: Path) -> float:
    try:
        value = ast.literal_eval(node)
    except ValueError as exc:  # not a literal any more -- a computed default, say
        raise ValueError(
            f"{path}: {what} is no longer a plain literal; this reader cannot "
            f"resolve it statically. Fix the reader or pass the value explicitly."
        ) from exc
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{path}: {what} is {value!r}, expected a number.")
    return float(value)


@lru_cache(maxsize=4)
def deploy_bridge(path: str | os.PathLike | None = None) -> DeployBridge:
    """Parse the deployment bridge's gains out of ``dual_policy_deploy.py``.

    Raises:
        FileNotFoundError: the deployment source is not where we expect it.
        ValueError: a name is missing, duplicated, or no longer a literal.
    """
    path = Path(path or os.environ.get("OSCBF_DEPLOY_PY") or DEFAULT_DEPLOY_PY)
    if not path.is_file():
        raise FileNotFoundError(
            f"deployment source not found at {path}. Set OSCBF_DEPLOY_PY to the "
            f"path of dual_policy_deploy.py -- the bridge gains are read from it, "
            f"never retyped (STAGE0 spec §2.2)."
        )
    tree = ast.parse(path.read_text(), filename=str(path))

    found: dict[str, float] = {}
    lines: dict[str, int] = {}

    def record(key: str, value: float, lineno: int, what: str) -> None:
        if key in found:
            raise ValueError(
                f"{path}:{lineno}: {what} assigned more than once "
                f"(first at line {lines[key]}); the reader would pick the wrong one."
            )
        found[key] = value
        lines[key] = lineno

    # Module-level constants only -- a same-named local inside a function is not
    # the contract and must not be picked up.
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        for target in stmt.targets:
            if isinstance(target, ast.Name) and target.id in _MODULE_CONSTANTS:
                key = _MODULE_CONSTANTS[target.id]
                record(key, _literal(stmt.value, target.id, path), target.lineno, target.id)

    # ``--qdot-max`` is a CLI default, not a module constant, so it needs the
    # add_argument call it is declared in.
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        flag = node.args[0]
        if not (isinstance(flag, ast.Constant) and flag.value in _CLI_CONSTANTS):
            continue
        for kw in node.keywords:
            if kw.arg == "default":
                key = _CLI_CONSTANTS[flag.value]
                record(key, _literal(kw.value, flag.value, path), kw.value.lineno, flag.value)

    missing = {"k_bridge", "qdot_max", "control_dt"} - found.keys()
    if missing:
        raise ValueError(
            f"{path}: could not read {sorted(missing)}. The deployment source has "
            f"changed shape; update this reader rather than hard-coding the values."
        )
    return DeployBridge(source=path, lines=lines, **found)


if __name__ == "__main__":  # quick provenance dump
    print(deploy_bridge().provenance())
