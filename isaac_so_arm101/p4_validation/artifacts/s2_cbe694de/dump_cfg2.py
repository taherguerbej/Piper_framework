"""TEST 1.4 — dump the FULLY INSTANTIATED v5-S and v5-R config trees to JSON.

Run once with CAMERA_WIDTH/HEIGHT at 98x70 and once at 154x112, then diff the two
files. If the diff is empty, the training input to v5-R/v5-S is bit-identical and the
resolution change cannot have perturbed `model_399`.

Follows `scripts/analysis/v5r_a05_config_diff.py`: no scene is ever built, only config
objects are instantiated. Classes/functions are LEAVES (descending into a class walks
its methods and `_abc_impl` and reports spurious differences); the cycle guard keys on
containers ONLY (CPython reuses one float object per literal, so guarding scalars by
id() silently skips real differences -- that exact bug is documented in the tool above).
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os  # noqa: E402

sys.path.insert(0, str(Path("/mnt/data/isaac_so_arm101/src")))

from isaac_so_arm101.training import dual_piper_v5s_env_cfg as S  # noqa: E402
from isaac_so_arm101.training import dual_piper_v5r_env_cfg as R  # noqa: E402
from isaac_so_arm101.training import dual_piper_vision_env_cfg as VIS  # noqa: E402


def flatten(o, path="", out=None, seen=None, depth=0):
    if out is None:
        out, seen = {}, set()
    if depth > 25:
        out[path] = "<max depth>"
        return out
    if isinstance(o, (type, types.FunctionType, types.MethodType, property,
                      types.ModuleType, types.BuiltinFunctionType)):
        out[path] = f"<{getattr(o, '__qualname__', repr(o))}>"
        return out
    if isinstance(o, (int, float, str, bool)) or o is None:
        out[path] = o
        return out
    container = hasattr(o, "__dict__") or isinstance(o, (dict, list, tuple))
    if container:
        if id(o) in seen:
            out[path] = "<cycle>"
            return out
        seen.add(id(o))
    if isinstance(o, dict):
        for k in sorted(map(str, o.keys())):
            kk = next(x for x in o if str(x) == k)
            flatten(o[kk], f"{path}.{k}" if path else k, out, seen, depth + 1)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            flatten(v, f"{path}[{i}]", out, seen, depth + 1)
    elif hasattr(o, "__dict__"):
        for k in sorted(vars(o)):
            if k.startswith("__"):
                continue
            flatten(vars(o)[k], f"{path}.{k}" if path else k, out, seen, depth + 1)
    else:
        out[path] = repr(o)
    return out


dump = {
    "_camera_constants": {"CAMERA_WIDTH": VIS.CAMERA_WIDTH, "CAMERA_HEIGHT": VIS.CAMERA_HEIGHT},
    "v5S": flatten(S.DualPiperV5SEnvCfg()),
    "v5S_PLAY": flatten(S.DualPiperV5SEnvCfg_PLAY()),
    "v5R": flatten(R.DualPiperV5REnvCfg()),
    "VISION": flatten(VIS.DualPiperVisionEnvCfg()),
    "VISION_PLAY": flatten(VIS.DualPiperVisionEnvCfg_PLAY()),
}
Path(args_cli.out).write_text(json.dumps(dump, indent=1, sort_keys=True, default=str))
print(f"WROTE {args_cli.out}")
print(f"  camera constants seen: {dump['_camera_constants']}")
print(f"  v5S leaves {len(dump['v5S'])}  v5S_PLAY {len(dump['v5S_PLAY'])}  v5R {len(dump['v5R'])}")
sys.stdout.flush()
os._exit(0)   # simulation_app.close() hangs for minutes holding GPU memory
