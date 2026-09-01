"""STAGE 1b — assert the sweep changes EXACTLY ONE field.

The brief says "everything else byte-identical to the Stage 1 config". A subclass makes
that true by construction, but construction is an argument, not a check: `__post_init__`
runs on both and could diverge for reasons a reader cannot see. This walks both fully
instantiated config trees and prints every difference. Exit 1 if the set of differing
paths is anything other than {rewards.action_l2.weight}.

No Isaac app needed -- config objects only.

Run::  python3 scripts/analysis/v5r_a05_config_diff.py
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

# The cfg classes are `isaaclab.utils.configclass`, so `isaaclab` has to be importable,
# and isaacsim refuses to be imported before a SimulationApp exists. Headless, no scene
# is ever built -- this only instantiates two config objects.
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--variant", default="a05",
                    help="a05 | c_weight | c_hinge, or 'all'")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from isaac_so_arm101.training import dual_piper_v5r_env_cfg as V  # noqa: E402

DualPiperV5REnvCfg = V.DualPiperV5REnvCfg

#: variant -> (cfg class, the EXACT set of config paths permitted to differ from the
#: Stage 1 baseline). Anything else differing, or any of these NOT differing, is a fail.
VARIANTS = {
    "a05":      (V.DualPiperV5RA05EnvCfg,     {"rewards.action_l2.weight"}),
    "c_weight": (V.DualPiperV5RCWeightEnvCfg, {"rewards.command_lead.weight"}),
    "c_hinge":  (V.DualPiperV5RCHingeEnvCfg,  {"rewards.command_lead.params.hinge_rad"}),
    # 1d: probe only. The added `metrics` obs term is logging-only and `obs_groups` never
    # references it; non-perturbation is verified empirically by reproducing Stage 1
    # seed 0's iteration-100 block exactly, which is a stronger check than this diff.
    "probe": (V.DualPiperV5RProbeEnvCfg, {"observations.metrics.j5_probe"}),
    # 1e: the probe PLUS the narrowed action term. Diffed against the PROBE baseline, so
    # the only differences shown are the action-space ones.
    # 1f is diffed against 1e, its own base, so only the new reward term shows.
    "posture": (V.DualPiperV5RPostureEnvCfg, {"rewards.joint_posture_l2"}),
    "j5clip": (V.DualPiperV5RJ5ClipEnvCfg, {
        "actions.right_arm_action.class_type",
        "actions.right_arm_action.clipped_joint_name",
        "actions.right_arm_action.clipped_joint_limit",
    }),
}


def walk(a, b, path="", out=None, seen=None):
    if out is None:
        out, seen = [], set()

    # Cycle guard, containers ONLY. Keying it on id() for every value is wrong: CPython
    # reuses one float object per literal, and `Unoise(n_min=-0.01, ...)` is walked
    # before `rewards` alphabetically -- so id(-0.01) landed in `seen` and
    # `rewards.action_l2.weight` was then skipped as "already visited", reporting NO
    # DIFFERENCES for a config that differs. Scalars are immutable and cannot form a
    # cycle, so they never need the guard.
    container = hasattr(a, "__dict__") or isinstance(a, (dict, list, tuple))
    if container:
        if id(a) in seen:
            return out
        seen.add(id(a))

    # CLASSES AND FUNCTIONS ARE LEAVES. `class_type` holds a class, which has a
    # `__dict__` full of methods, `_abc_impl` and inherited-vs-not asymmetries. Descending
    # into it reported five spurious "differences" for what is one fact -- the action term
    # is a different class -- and hid that fact behind them. Compared by identity and
    # reported once.
    if isinstance(a, (type, types.FunctionType, types.MethodType, property,
                      types.ModuleType, types.BuiltinFunctionType)):
        if a is not b:
            out.append((path, getattr(a, "__qualname__", a), getattr(b, "__qualname__", b)))
        return out

    # A subclass relationship is EXPECTED at the root (and permitted anywhere): the
    # sweep cfg IS a DualPiperV5REnvCfg. Only unrelated types are a real difference.
    if not (isinstance(a, type(b)) or isinstance(b, type(a))):
        out.append((path, type(a).__name__, type(b).__name__))
        return out

    da = getattr(a, "__dict__", None)
    db = getattr(b, "__dict__", None)
    if da is not None and db is not None and (da or db):
        for k in sorted(set(da) | set(db)):
            if k.startswith("__"):
                continue
            p = f"{path}.{k}" if path else k
            if k not in da or k not in db:
                out.append((p, da.get(k, "<missing>"), db.get(k, "<missing>")))
                continue
            walk(da[k], db[k], p, out, seen)
        return out

    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append((p, a.get(k, "<missing>"), b.get(k, "<missing>")))
            else:
                walk(a[k], b[k], p, out, seen)
        return out

    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append((path + ".<len>", len(a), len(b)))
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out, seen)
        return out

    try:
        same = bool(a == b)
    except Exception:
        same = a is b
    if not same:
        out.append((path, a, b))
    return out


#: 1e is compared against the 1d probe cfg, not the bare Stage 1 cfg: it INHERITS the
#: probe, so diffing it against Stage 1 would also surface the probe term and obscure the
#: one thing the variant actually changes.
BASELINE_FOR = {"j5clip": lambda: V.DualPiperV5RProbeEnvCfg(),
                "posture": lambda: V.DualPiperV5RJ5ClipEnvCfg()}


def check(name: str) -> int:
    cls, expected = VARIANTS[name]
    base = BASELINE_FOR.get(name, DualPiperV5REnvCfg)()
    diffs = walk(base, cls())

    print(f"CONFIG DIFF — Stage 1 baseline vs {name}  ({cls.__name__})")
    print("=" * 78)
    if not diffs:
        print("  NO DIFFERENCES AT ALL — the sweep did not take effect.")
        return 1
    for path, a, b in diffs:
        print(f"  {path}\n      baseline: {a!r}\n      variant : {b!r}")

    got = {p for p, _, _ in diffs}
    extra, missing = got - expected, expected - got
    if extra:
        print(f"FAIL — unexpected differences: {sorted(extra)}")
    if missing:
        print(f"FAIL — expected difference absent: {sorted(missing)}")
    if extra or missing:
        print("=" * 78)
        return 1
    print("PASS — exactly one field differs, and it is the intended one.")
    print("=" * 78)
    return 0


def main() -> int:
    names = list(VARIANTS) if args_cli.variant == "all" else [args_cli.variant]
    rc = 0
    for n in names:
        rc |= check(n)
    return rc


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    import os
    os._exit(rc)      # simulation_app.close() hangs on this env; see eval_v5r.py
