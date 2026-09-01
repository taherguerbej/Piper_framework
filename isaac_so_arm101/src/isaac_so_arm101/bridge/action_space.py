"""D1 — the action space *is* the deployment-legal joint box, normalised.

STAGE0_MODULAR_SPEC_2026-08-24.md §2.1::

    a in [-1, +1]^n                    (hard-clipped)
    q_des = c + s * a
    c = 0.5*(soft_lo + soft_hi)        s = 0.5*(soft_hi - soft_lo)

so ``|a| <= 1`` *is* envelope legality, ``a = 0`` is the joint-range centre, and
``a = q_norm`` means "hold position".

NOTHING HERE IS TYPED. ``c`` and ``s`` are derived, and every input to that derivation is
read from the file that owns it:

* hard limits      <- the URDF, parsed
* the 0.9 factor   <- ``robots/dual_piper/dual_piper.py``, AST-read (it is a keyword
                      argument of the ``ArticulationCfg`` call, not a module constant)
* the soft-limit formula <- mirrored from Isaac Lab's own code, not re-derived; see
                      :func:`soft_limits`

The §2.1 table is review-only and is asserted against the derivation in
``bridge/tests/test_action_space.py``. This is the successor to the ``Q_DEFAULT`` /
``ACTION_SCALE`` contract constants at ``dual_policy_deploy.py:115-126``.

No ``isaaclab`` import, so it is unit-testable without a ``SimulationApp`` -- the same
reasoning that put the D2 bridge arithmetic in this package.

A CAVEAT §2.1 DOES NOT STATE, and which this module therefore does
---------------------------------------------------------------
§2.1 says the box is "identical for both arms" and "numerically the same box the
deployment filter enforces". Both are true for eleven of the twelve joints and **false for
``left_joint6``**, which carries a physical clamp on the real rig (the ZED cable):
``ARM_JOINT_LIMIT_OVERRIDES`` in ``oscbf/robot_ops/config.py`` caps it at +1.30 rad, and
``dual_config.py:52-55`` applies that *before* the 0.9 factor. See
:func:`deploy_limit_overrides` and the numbers in
``p05_results/d1_action_space/D1_RESULTS_2026-08-24.md``.
"""

from __future__ import annotations

import ast
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve()
DEFAULT_URDF = _HERE.parents[1] / "robots" / "dual_piper" / "dual_piper.urdf"
DEFAULT_ROBOT_CFG = _HERE.parents[1] / "robots" / "dual_piper" / "dual_piper.py"
DEFAULT_OSCBF_ROOT = Path("/mnt/data/oscbf-piper-fork")

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))


# ---------------------------------------------------------------- the formula


def soft_limits(
    hard_lo: np.ndarray, hard_hi: np.ndarray, factor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Isaac Lab's soft joint position limits, mirrored rather than re-derived.

    Transcribed from ``isaaclab/assets/articulation/articulation.py:1624-1631``
    (identical code at ``:716-724``, used when limits are written at runtime)::

        joint_pos_mean  = (lo + hi) / 2
        joint_pos_range = hi - lo
        soft_lo = mean - 0.5 * range * factor
        soft_hi = mean + 0.5 * range * factor

    Kept in this shape, rather than the algebraically equal ``mean -+ factor*half``,
    so a future change in Isaac Lab shows up as a diff against a line-for-line copy.

    ``dual_config.py:101-102`` computes the deployment envelope the same way, which is
    what makes the two boxes comparable at all.
    """
    hard_lo = np.asarray(hard_lo, dtype=np.float64)
    hard_hi = np.asarray(hard_hi, dtype=np.float64)
    joint_pos_mean = (hard_lo + hard_hi) / 2
    joint_pos_range = hard_hi - hard_lo
    return (
        joint_pos_mean - 0.5 * joint_pos_range * factor,
        joint_pos_mean + 0.5 * joint_pos_range * factor,
    )


# ------------------------------------------------------------ derived inputs


@lru_cache(maxsize=4)
def read_soft_limit_factor(path: str | os.PathLike | None = None) -> float:
    """``soft_joint_pos_limit_factor`` from the articulation cfg, by AST.

    It is a keyword argument of the ``DUAL_PIPER_CFG = ArticulationCfg(...)`` call, so
    there is no module constant to import -- and importing the module would pull in
    ``isaaclab``. Raises rather than defaulting if it is absent or no longer a literal.
    """
    path = Path(path or DEFAULT_ROBOT_CFG)
    tree = ast.parse(path.read_text(), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "soft_joint_pos_limit_factor":
                    found.append((ast.literal_eval(kw.value), kw.value.lineno))
    if len(found) != 1:
        raise ValueError(
            f"{path}: expected exactly one soft_joint_pos_limit_factor, found "
            f"{len(found)} at lines {[l for _, l in found]}. Update this reader rather "
            f"than hard-coding the factor."
        )
    return float(found[0][0])


@lru_cache(maxsize=8)
def read_urdf_joint_limits(
    path: str | os.PathLike | None = None, prefix: str = "left_"
) -> tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]:
    """``(names, hard_lo, hard_hi)`` for one arm's six revolute joints, from the URDF.

    Returned in ``joint1..joint6`` order, which is the URDF's order and the deployment
    stack's order. It is NOT Isaac Lab's articulation order (which interleaves the arms),
    so anything indexing into a live articulation must go through joint *names*.
    """
    path = Path(path or DEFAULT_URDF)
    root = ET.parse(path).getroot()
    lo, hi, names = [], [], []
    for j in ARM_JOINTS:
        name = f"{prefix}{j}" if prefix else j
        node = next((n for n in root.iter("joint") if n.get("name") == name), None)
        if node is None:
            raise ValueError(f"{path}: no joint named {name!r}")
        lim = node.find("limit")
        if lim is None:
            raise ValueError(f"{path}: joint {name!r} has no <limit> element")
        names.append(name)
        lo.append(float(lim.get("lower")))
        hi.append(float(lim.get("upper")))
    return tuple(names), tuple(lo), tuple(hi)


@lru_cache(maxsize=4)
def deploy_limit_overrides(arm: str, oscbf_root: str | os.PathLike | None = None) -> dict:
    """Per-joint hard-limit overrides the DEPLOYMENT filter applies, by AST.

    ``{joint_index: (lower_or_None, upper_or_None)}``, indices 0-5 within the arm.

    Two files have to be joined: ``ARM_JOINT_LIMIT_OVERRIDES`` in
    ``oscbf/robot_ops/config.py`` is keyed by CAN-adapter serial, and
    ``ARM_SERIALS`` in ``oscbf/dual_arm/can_ports.py`` maps serial -> "left"/"right".
    Both are plain dict literals, so neither file has to be imported (they pull in the
    piper SDK).

    These are applied BEFORE the 0.9 factor (``dual_config.py:52-55``), so an override
    moves both ``c`` and ``s``, not just one limit. Returns ``{}`` when the deployment
    repo is not present -- the training envelope is still well defined without it, and
    only the cross-check is lost.
    """
    root = Path(oscbf_root or os.environ.get("OSCBF_ROOT") or DEFAULT_OSCBF_ROOT)
    cfg_py, can_py = root / "oscbf/robot_ops/config.py", root / "oscbf/dual_arm/can_ports.py"
    if not (cfg_py.is_file() and can_py.is_file()):
        return {}

    def literal_dict(path: Path, name: str) -> dict:
        tree = ast.parse(path.read_text(), filename=str(path))
        for stmt in tree.body:
            targets = (
                stmt.targets if isinstance(stmt, ast.Assign)
                else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
            )
            for t in targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(stmt.value)
        raise ValueError(f"{path}: no module-level {name}")

    serials = literal_dict(can_py, "ARM_SERIALS")
    overrides = literal_dict(cfg_py, "ARM_JOINT_LIMIT_OVERRIDES")
    for serial, which in serials.items():
        if which == arm and serial in overrides:
            return dict(overrides[serial])
    return {}


def apply_overrides(lo: np.ndarray, hi: np.ndarray, overrides: dict) -> tuple:
    """Tighten hard limits by an override dict. Mirrors ``config.apply_limit_override``."""
    lo, hi = np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)
    for j, (o_lo, o_hi) in overrides.items():
        if o_lo is not None:
            lo[j] = max(lo[j], o_lo)
        if o_hi is not None:
            hi[j] = min(hi[j], o_hi)
    return lo, hi


# ------------------------------------------------------------- the envelope


@dataclass(frozen=True)
class JointEnvelope:
    """One arm's normalised action box: ``q_des = c + s * a`` for ``a`` in [-1, 1]."""

    joint_names: tuple[str, ...]
    c: np.ndarray                  # (n,) envelope centre = hard-limit midpoint
    s: np.ndarray                  # (n,) envelope half-width = factor * hard half-range
    soft_lo: np.ndarray
    soft_hi: np.ndarray
    hard_lo: np.ndarray
    hard_hi: np.ndarray
    factor: float
    source: str

    def to_q_des(self, a: np.ndarray) -> np.ndarray:
        return self.c + self.s * np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)

    def to_q_norm(self, q: np.ndarray) -> np.ndarray:
        return (np.asarray(q, dtype=np.float64) - self.c) / self.s

    def torch_c_s(self, device=None, dtype=torch.float32):
        return (
            torch.as_tensor(self.c, device=device, dtype=dtype),
            torch.as_tensor(self.s, device=device, dtype=dtype),
        )

    def index(self, name: str) -> int:
        return self.joint_names.index(name)

    def table(self) -> str:
        w = "".join(f"{n.split('_')[-1]:>12}" for n in self.joint_names)
        rows = [f"{'':<14}{w}", f"{'hard lower':<14}" + "".join(f"{v:>12.4f}" for v in self.hard_lo),
                f"{'hard upper':<14}" + "".join(f"{v:>12.4f}" for v in self.hard_hi),
                f"{'c (anchor)':<14}" + "".join(f"{v:>12.4f}" for v in self.c),
                f"{'s (scale)':<14}" + "".join(f"{v:>12.4f}" for v in self.s)]
        return "\n".join(rows)


def envelope_from_hard_limits(
    joint_names, hard_lo, hard_hi, factor: float, source: str = "explicit"
) -> JointEnvelope:
    lo, hi = np.asarray(hard_lo, np.float64), np.asarray(hard_hi, np.float64)
    s_lo, s_hi = soft_limits(lo, hi, factor)
    return JointEnvelope(
        joint_names=tuple(joint_names),
        c=0.5 * (s_lo + s_hi),
        s=0.5 * (s_hi - s_lo),
        soft_lo=s_lo, soft_hi=s_hi, hard_lo=lo, hard_hi=hi,
        factor=factor, source=source,
    )


def training_envelope(
    arm: str = "right", urdf=None, robot_cfg=None
) -> JointEnvelope:
    """The box the POLICY acts in: URDF hard limits x the articulation cfg's factor.

    This is D1 exactly as §2.1 specifies it, and it is identical for both arms.
    """
    factor = read_soft_limit_factor(robot_cfg)
    names, lo, hi = read_urdf_joint_limits(urdf, prefix=f"{arm}_")
    return envelope_from_hard_limits(names, lo, hi, factor, source=f"urdf:{arm}")


def deploy_envelope(arm: str = "right", urdf=None, robot_cfg=None, oscbf_root=None) -> JointEnvelope:
    """The box the DEPLOYMENT CBF filter enforces: same formula, plus the rig overrides.

    Equal to :func:`training_envelope` on every joint that carries no override. Where
    they differ, the policy can represent a posture the QP is obliged to fight -- which
    is the one thing §2.1's "``|a| <= 1`` IS envelope legality" is supposed to rule out.
    """
    factor = read_soft_limit_factor(robot_cfg)
    names, lo, hi = read_urdf_joint_limits(urdf, prefix=f"{arm}_")
    lo, hi = apply_overrides(lo, hi, deploy_limit_overrides(arm, oscbf_root))
    return envelope_from_hard_limits(names, lo, hi, factor, source=f"deploy:{arm}")


def envelope_from_soft_limits(joint_names, soft_lo, soft_hi, factor: float) -> JointEnvelope:
    """Build from a live articulation's ``data.soft_joint_pos_limits`` (the sim source).

    The hard limits are recovered by inverting :func:`soft_limits`, so a round trip
    through this constructor is lossless and the sim-vs-URDF test compares like with like.
    """
    s_lo, s_hi = np.asarray(soft_lo, np.float64), np.asarray(soft_hi, np.float64)
    mean, half = 0.5 * (s_lo + s_hi), 0.5 * (s_hi - s_lo) / factor
    return JointEnvelope(
        joint_names=tuple(joint_names),
        c=0.5 * (s_lo + s_hi), s=0.5 * (s_hi - s_lo),
        soft_lo=s_lo, soft_hi=s_hi,
        hard_lo=mean - half, hard_hi=mean + half,
        factor=factor, source="sim:soft_joint_pos_limits",
    )


# ------------------------------------------------- the per-step map (torch)


def normalised_to_q_des(
    a: torch.Tensor, c: torch.Tensor, s: torch.Tensor, clip: float | None = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q_des, a_applied)``. The clip is applied HERE, so it is part of the space.

    Returning ``a_applied`` rather than only ``q_des`` is deliberate: the clip has to be
    observable to be testable, and ``a_applied`` is what an ``action_l2`` penalty should
    see -- penalising the raw action would charge for magnitude the plant never received.
    """
    if clip is not None:
        a = torch.clamp(a, -clip, clip)
    return c + s * a, a


def q_to_normalised(q: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Inverse map. ``a = q_to_normalised(q)`` is the action meaning "hold position"."""
    return (q - c) / s
