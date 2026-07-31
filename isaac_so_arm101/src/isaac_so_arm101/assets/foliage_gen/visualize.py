"""Generate one foliage instance, load it in Isaac Sim, and screenshot it.

Also runs a physics probe that pushes the leaves and releases them, which is the
evidence for the claim that the petiole joints give visible swing-and-return
under a pushing force (rather than the leaves being effectively rigid).

Run::

    uv run python -m isaac_so_arm101.assets.foliage_gen.visualize --enable_cameras

Unlike the generator and its tests -- which touch raw USD only and need no Kit
app -- this module DOES start Isaac Sim, so expect ~40 s of startup.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

DEFAULT_OUTPUT = "/mnt/user-data/outputs/foliage_preview.png"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, default=0, help="generation seed")
parser.add_argument("--usd", type=str, default=None, help="reuse an existing foliage USD")
parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="screenshot destination")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=960)
parser.add_argument("--settle-steps", type=int, default=180, help="physics steps before capture")
parser.add_argument("--push-force", type=float, default=0.1, help="probe push per leaf, newtons")
parser.add_argument("--no-probe", action="store_true", help="skip the swing-and-return probe")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# Rendering the screenshot requires the camera pipeline.
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402

from isaac_so_arm101.assets.foliage_gen.foliage_cfg import (  # noqa: E402
    FOLIAGE_ASSETS_DATA_DIR,
    make_foliage_cfg,
)
from isaac_so_arm101.assets.foliage_gen.generator import (  # noqa: E402
    FoliageGenCfg,
    build_foliage_usd,
)

PLANT_PRIM = "/World/Plant"


def _resolve_output(requested: Path) -> Path:
    """Prepare ``requested``, falling back to the module's ``generated/`` dir.

    The default lives under ``/mnt/user-data/outputs``, which does not exist on
    every machine and is not always creatable. Losing a completed render (~1 min
    of Isaac Sim) to a permission error is not worth it, so fall back loudly.
    """
    try:
        requested.parent.mkdir(parents=True, exist_ok=True)
        return requested
    except OSError as exc:
        fallback = FOLIAGE_ASSETS_DATA_DIR / requested.name
        fallback.parent.mkdir(parents=True, exist_ok=True)
        print(f"[visualize] {requested.parent} unavailable ({exc.strerror}); using {fallback.parent}")
        return fallback


def _setup_scene(gen_cfg: FoliageGenCfg, usd_path: str) -> tuple[Articulation, Camera]:
    """Ground, lights, the plant, and a camera framing the canopy."""
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2200.0, color=(0.85, 0.9, 1.0)).func(
        "/World/domeLight", sim_utils.DomeLightCfg(intensity=2200.0, color=(0.85, 0.9, 1.0))
    )
    key = sim_utils.DistantLightCfg(intensity=2600.0, angle=6.0)
    key.func("/World/keyLight", key, translation=(2.0, -2.0, 3.0))

    plant = Articulation(make_foliage_cfg(usd_path, gen_cfg).replace(prim_path=PLANT_PRIM))

    camera = Camera(
        CameraCfg(
            prim_path="/World/previewCam",
            update_period=0.0,
            width=args_cli.width,
            height=args_cli.height,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, clipping_range=(0.05, 20.0)
            ),
        )
    )
    return plant, camera


def _aim_camera(camera: Camera, gen_cfg: FoliageGenCfg, device: str) -> None:
    """Place the camera along ``cfg.camera_dir`` -- the same viewpoint the fruit
    occlusion sampling is scored against, so the screenshot shows what the bias
    was actually optimising for."""
    canopy_height = 0.75 * gen_cfg.trunk_height
    direction = np.array(gen_cfg.camera_dir, dtype=float)
    direction /= np.linalg.norm(direction)
    target = np.array([0.0, 0.0, canopy_height])
    eye = target + direction * 1.15
    camera.set_world_poses_from_view(
        eyes=torch.tensor([eye], dtype=torch.float32, device=device),
        targets=torch.tensor([target], dtype=torch.float32, device=device),
    )


def _probe_swing_and_return(
    plant: Articulation, sim: sim_utils.SimulationContext, push_force: float
) -> str:
    """Push every leaf, release, and report peak deflection and recovery.

    Confirms the petiole drives behave as springs: a modest lateral force must
    produce a large, visible deflection, and removing it must bring the leaves
    back to rest.
    """
    petiole_ids, _ = plant.find_joints("petiole_.*")
    leaf_ids, _ = plant.find_bodies("leaf_.*")
    branch_ids, _ = plant.find_joints(["trunk_to_branch_.*", "branch_to_branch_.*"])
    if not petiole_ids or not leaf_ids:
        return "  [probe] no petiole joints found -- skipped"

    rest = plant.data.joint_pos[:, petiole_ids].clone()

    # Push along the canopy's -Y, i.e. away from the camera: the direction an arm
    # reaching in from the viewpoint would actually shove the leaves.
    forces = torch.zeros((plant.num_instances, len(leaf_ids), 3), device=plant.device)
    forces[..., 1] = -push_force
    torques = torch.zeros_like(forces)

    peak = 0.0
    for _ in range(120):
        plant.set_external_force_and_torque(forces, torques, body_ids=leaf_ids)
        plant.write_data_to_sim()
        sim.step()
        plant.update(sim.get_physics_dt())
        peak = max(peak, float((plant.data.joint_pos[:, petiole_ids] - rest).abs().max()))
    branch_peak = float((plant.data.joint_pos[:, branch_ids] - 0.0).abs().max()) if branch_ids else 0.0

    # Release: zero the external force and let the springs recover.
    zero = torch.zeros_like(forces)
    for _ in range(240):
        plant.set_external_force_and_torque(zero, zero, body_ids=leaf_ids)
        plant.write_data_to_sim()
        sim.step()
        plant.update(sim.get_physics_dt())
    residual = float((plant.data.joint_pos[:, petiole_ids] - rest).abs().max())

    return "\n".join(
        [
            f"  [probe] push {push_force:.3f} N per leaf, along -Y",
            f"  [probe] peak leaf deflection   : {math.degrees(peak):6.2f} deg",
            f"  [probe] peak branch deflection : {math.degrees(branch_peak):6.2f} deg",
            f"  [probe] residual after release : {math.degrees(residual):6.2f} deg",
            f"  [probe] leaf/branch deflection ratio: "
            f"{(peak / branch_peak if branch_peak > 1e-9 else float('inf')):.1f}x",
        ]
    )


def main() -> None:
    gen_cfg = FoliageGenCfg(seed=args_cli.seed)

    if args_cli.usd:
        usd_path = args_cli.usd
        print(f"[visualize] reusing {usd_path}")
        info = None
    else:
        usd_path = str(FOLIAGE_ASSETS_DATA_DIR / f"foliage_seed{args_cli.seed}.usd")
        info = build_foliage_usd(gen_cfg, usd_path)
        print(info.summary())

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)
    )
    plant, camera = _setup_scene(gen_cfg, usd_path)
    sim.reset()
    _aim_camera(camera, gen_cfg, sim.device)

    print(f"[visualize] articulation: {plant.num_bodies} bodies, {plant.num_joints} joints")

    # Let gravity settle the compliant canopy before capturing.
    for _ in range(args_cli.settle_steps):
        plant.write_data_to_sim()
        sim.step()
        plant.update(sim.get_physics_dt())

    camera.update(sim.get_physics_dt())
    rgb = camera.data.output["rgb"][0].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)

    out = _resolve_output(Path(args_cli.output))
    Image.fromarray(rgb[..., :3]).save(out)
    print(f"[visualize] screenshot -> {out.resolve()}")

    if not args_cli.no_probe:
        print(_probe_swing_and_return(plant, sim, args_cli.push_force))

    simulation_app.close()


if __name__ == "__main__":
    main()
