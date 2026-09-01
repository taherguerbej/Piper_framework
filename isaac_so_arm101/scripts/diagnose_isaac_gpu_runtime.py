"""Probe the GPU runtime the way Isaac Sim actually sees it. Read-only diagnostic.

Follows the repo's standard AppLauncher pattern exactly (same as
scripts/analysis/render_check_wrist_cam.py and scripts/vision/verify_vision_scene.py):
build the parser, add the launcher args, set `enable_cameras`, construct
AppLauncher, and only THEN import torch / isaaclab modules.

That ordering is the point. `torch.cuda.is_available()` called before Isaac Sim
starts can report False for reasons that have nothing to do with the GPU, so
this reports CUDA state both before and after launch and treats only the
post-launch reading as authoritative.

    .venv/bin/python -u scripts/diagnose_isaac_gpu_runtime.py --headless
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

# ---------------------------------------------------------------------------
# PRE-LAUNCH: everything observable without touching Isaac Sim.
# ---------------------------------------------------------------------------


def sh(cmd: list[str]) -> str:
    """Run a command, return combined output or an error marker. Never raises."""
    if shutil.which(cmd[0]) is None:
        return f"<{cmd[0]} not on PATH>"
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        out = (r.stdout + r.stderr).strip()
        return out if out else f"<no output, rc={r.returncode}>"
    except Exception as e:  # noqa: BLE001 - diagnostic must not die here
        return f"<failed: {e}>"


print("=" * 78)
print("PRE-LAUNCH RUNTIME STATE")
print("=" * 78)
print(f"  python executable : {sys.executable}")
print(f"  python version    : {sys.version.split()[0]}")
for var in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "VK_ICD_FILENAMES",
            "__NV_PRIME_RENDER_OFFLOAD", "__GLX_VENDOR_LIBRARY_NAME", "DISPLAY",
            "WAYLAND_DISPLAY", "LD_LIBRARY_PATH"):
    print(f"  {var:26s}: {os.environ.get(var, '<unset>')}")

print("\n  --- kernel driver ---")
print(f"  /proc/driver/nvidia/version : {sh(['cat', '/proc/driver/nvidia/version']).splitlines()[0] if os.path.exists('/proc/driver/nvidia/version') else '<absent: module not loaded>'}")
smi = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"])
print(f"  nvidia-smi                  : {smi}")

# The mismatch signature: userspace libnvidia upgraded while the OLD kernel
# module is still resident. nvidia-smi fails, libcuda fails, GPU looks absent.
if "mismatch" in smi.lower() or "communicate" in smi.lower():
    print("  >> NVML/driver mismatch or unreachable driver detected.")
    print("  >> Compare the loaded module against the installed package:")
    print(f"     loaded  : {sh(['cat', '/proc/driver/nvidia/version'])[:120]}")
    print(f"     on-disk : {sh(['modinfo', '-F', 'version', 'nvidia'])}")

print("\n  --- torch BEFORE Isaac Sim (advisory only, NOT a failure signal) ---")
try:
    import torch as _t

    print(f"  torch {_t.__version__}  cuda.is_available()={_t.cuda.is_available()}  count={_t.cuda.device_count()}")
    del _t
except Exception as e:  # noqa: BLE001
    print(f"  <torch pre-import failed: {e}>")

# ---------------------------------------------------------------------------
# LAUNCH: the repo's standard AppLauncher pattern.
# ---------------------------------------------------------------------------

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Isaac Sim GPU runtime probe.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # matches the rendering scripts

print("\n" + "=" * 78)
print("LAUNCHING ISAAC SIM (enable_cameras=True)")
print("=" * 78, flush=True)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb  # noqa: E402
import torch  # noqa: E402

# Let Kit settle so the renderer has actually initialised before we ask.
for _ in range(5):
    simulation_app.update()

settings = carb.settings.get_settings()
cuda_available = torch.cuda.is_available()

print("\n" + "=" * 78)
print("POST-LAUNCH STATE (authoritative)")
print("=" * 78)
print(f"  AppLauncher device        : {getattr(app_launcher, 'device', '<n/a>')}")
print(f"  AppLauncher device_id     : {getattr(app_launcher, 'device_id', '<n/a>')}")
print(f"  args_cli.device           : {getattr(args_cli, 'device', '<n/a>')}")
print(f"  torch.cuda.is_available() : {cuda_available}")
print(f"  torch.cuda.device_count() : {torch.cuda.device_count()}")
print(f"  torch.cuda.get_device_name: {torch.cuda.get_device_name(0) if cuda_available else 'NO GPU'}")
print(f"  torch version             : {torch.__version__}")
print(f"  app.is_running()          : {simulation_app.is_running()}")

print("\n  --- Kit renderer settings ---")
for key in ("/renderer/activeGpu", "/renderer/enabled", "/renderer/multiGpu/enabled",
            "/physics/cudaDevice", "/rtx/rendermode", "/app/hydraEngine/waitIdle"):
    print(f"  {key:34s}: {settings.get(key)!r}")

# Allocating on the device is the real test that CUDA works in-process; a
# settings read alone would pass even on a stub context.
try:
    x = torch.zeros(64, device="cuda:0")
    torch.cuda.synchronize()
    free_b, total_b = torch.cuda.mem_get_info()
    print("\n  CUDA allocation test      : PASS")
    print(f"  VRAM free / total         : {free_b / 2**30:.2f} / {total_b / 2**30:.2f} GiB")
    del x
except Exception as e:  # noqa: BLE001
    print(f"\n  CUDA allocation test      : FAIL — {e}")

print(f"\n  nvidia-smi (post-launch)  : {sh(['nvidia-smi', '--query-gpu=name,driver_version,memory.used', '--format=csv,noheader'])}")

ok = bool(cuda_available and simulation_app.is_running())
print("\n" + "=" * 78)
print(f"RESULT: {'PASS — GPU runtime healthy' if ok else 'FAIL — GPU runtime degraded'}")
print("=" * 78, flush=True)

simulation_app.close()
sys.exit(0 if ok else 3)
