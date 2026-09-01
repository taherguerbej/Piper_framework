"""TEST 1 step 4 — canonical dump of a fully instantiated env cfg tree.

Adapted from `scripts/analysis/v5r_a05_config_diff.py`: same traversal rules (classes and
functions are LEAVES compared by qualname, containers get a cycle guard keyed on id(), and
scalars never enter the guard because CPython reuses float literals). The difference is
that this emits a canonical TEXT dump instead of comparing two live objects, so the
"before" and "after" trees can be produced by two SEPARATE processes with two different
`src/` trees on `sys.path` — which is what lets the resolution change be applied to a COPY
rather than to the live file.

    python p4t1_cfg_dump.py --src <dir with isaac_so_arm101> --cfg <name> --out <file>
"""
from __future__ import annotations

import argparse
import re
import sys
import types
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--src", required=True, help="directory containing isaac_so_arm101/")
parser.add_argument("--cfg", required=True,
                    help="v5s | v5r | vision  (vision is the POSITIVE CONTROL)")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, str(Path(args_cli.src).resolve()))

HEX = re.compile(r"0x[0-9a-fA-F]+")


def leafrepr(v) -> str:
    if isinstance(v, (type, types.FunctionType, types.MethodType, types.ModuleType,
                      types.BuiltinFunctionType, property)):
        return f"<{type(v).__name__} {getattr(v, '__module__', '?')}.{getattr(v, '__qualname__', v)}>"
    return HEX.sub("0xADDR", repr(v))


def flatten(a, path="", out=None, seen=None):
    if out is None:
        out, seen = [], set()
    if isinstance(a, (type, types.FunctionType, types.MethodType, types.ModuleType,
                      types.BuiltinFunctionType, property)):
        out.append((path, leafrepr(a)))
        return out
    container = hasattr(a, "__dict__") or isinstance(a, (dict, list, tuple))
    if container:
        if id(a) in seen:
            out.append((path, "<CYCLE>"))
            return out
        seen.add(id(a))
    d = getattr(a, "__dict__", None)
    if d:
        out.append((path + ".<type>", type(a).__module__ + "." + type(a).__qualname__))
        for k in sorted(d):
            if k.startswith("__"):
                continue
            flatten(d[k], f"{path}.{k}" if path else k, out, seen)
        return out
    if isinstance(a, dict):
        for k in sorted(a, key=repr):
            flatten(a[k], f"{path}.{k}" if path else str(k), out, seen)
        return out
    if isinstance(a, (list, tuple)):
        out.append((path + ".<len>", str(len(a))))
        for i, x in enumerate(a):
            flatten(x, f"{path}[{i}]", out, seen)
        return out
    out.append((path, leafrepr(a)))
    return out


def build(name):
    if name == "v5s":
        from isaac_so_arm101.training.dual_piper_v5s_env_cfg import DualPiperV5SEnvCfg
        return DualPiperV5SEnvCfg()
    if name == "v5r":
        from isaac_so_arm101.training.dual_piper_v5r_env_cfg import DualPiperV5REnvCfg
        return DualPiperV5REnvCfg()
    if name == "vision":
        from isaac_so_arm101.training.dual_piper_vision_env_cfg import DualPiperVisionEnvCfg
        return DualPiperVisionEnvCfg()
    raise SystemExit(f"unknown cfg {name}")


def main() -> None:
    names = ["v5s", "v5r", "vision"] if args_cli.cfg == "all" else [args_cli.cfg]
    root = str(Path(args_cli.src).resolve())
    for name in names:
        cfg = build(name)
        rows = flatten(cfg)
        out = args_cli.out.replace("CFG", name)
        with open(out, "w") as fh:
            for p, v in sorted(rows):
                # Normalise the src-tree root out of every leaf: the before/after trees
                # live at different absolute paths, and an asset path that embeds the
                # root would otherwise read as a config difference it is not.
                fh.write(f"{p}\t{v.replace(root, '<SRC>')}\n")
        print(f"DUMPED {len(rows)} leaves  cfg={name}  src={args_cli.src}  -> {out}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
