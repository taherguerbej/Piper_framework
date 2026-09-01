#!/usr/bin/env python3
"""Minimal Isaac Lab / Isaac Sim RTX-launch diagnostic.

Run:
    .venv/bin/python -u scripts/diagnose_isaac_rtx.py --headless

This deliberately follows the camera diagnostic's AppLauncher path: cameras
are enabled, so headless mode selects Isaac Lab's rendering experience.
"""

from __future__ import annotations

import argparse
import sys
import traceback

from isaaclab.app import AppLauncher


EXIT_RTX_UNAVAILABLE = 3
EXIT_LAUNCH_FAILED = 4

print("[RTX DEBUG] entering script", flush=True)
parser = argparse.ArgumentParser(description="Probe Isaac Sim RTX initialization.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

exit_code = 0
try:
    app_launcher = AppLauncher(args_cli)
except Exception as error:
    traceback.print_exc()
    print(f"RUNTIME VERIFICATION FAILED: Isaac Sim initialization error: {error}", flush=True)
    raise SystemExit(EXIT_LAUNCH_FAILED)

simulation_app = app_launcher.app
print("[RTX DEBUG] AppLauncher created", flush=True)
print("[RTX DEBUG] Isaac Sim initialized", flush=True)

try:
    import carb
    import torch

    selected_device = getattr(args_cli, "device", "cuda:0")
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(app_launcher.device_id) if cuda_available else "NO GPU"
    app_running = simulation_app.is_running()
    settings = carb.settings.get_settings()
    active_gpu = settings.get("/renderer/activeGpu")
    physics_gpu = settings.get("/physics/cudaDevice")

    # Advance a few Kit frames: a live application after these updates is the
    # runtime renderer signal, not merely a pre-launch CUDA-library probe.
    for _ in range(3):
        simulation_app.update()
    app_running_after_updates = simulation_app.is_running()
    renderer_valid = bool(app_running_after_updates and cuda_available and "cuda" in selected_device)

    print(f"selected device: {selected_device} (AppLauncher device_id={app_launcher.device_id})", flush=True)
    print(f"Isaac Sim app running: {app_running_after_updates}", flush=True)
    print(f"Isaac Sim renderer active GPU setting: {active_gpu!r}", flush=True)
    print(f"Isaac Sim physics CUDA device setting: {physics_gpu!r}", flush=True)
    print(f"PyTorch CUDA available after Isaac Sim launch: {cuda_available}", flush=True)
    print(f"NVIDIA GPU name: {gpu_name}", flush=True)
    print(f"Isaac Sim valid GPU/RTX renderer: {renderer_valid}", flush=True)
    if not renderer_valid:
        print("RUNTIME VERIFICATION BLOCKED: Isaac Sim RTX device unavailable", flush=True)
        exit_code = EXIT_RTX_UNAVAILABLE
except Exception as error:
    traceback.print_exc()
    print(f"RUNTIME VERIFICATION FAILED: RTX probe error: {error}", flush=True)
    exit_code = EXIT_LAUNCH_FAILED
finally:
    print("[RTX DEBUG] shutting down Isaac Sim", flush=True)
    simulation_app.close()

if exit_code == 0:
    print("RESULT: PASS — Isaac Sim completed renderer initialization", flush=True)
sys.exit(exit_code)
