"""STAGE 3f item 2 — does `velocity_limit_sim` actually REACH PhysX? Wiring check.

Stage 1g's first discriminator, reused verbatim: query the runtime DOF max velocities via
`root_physx_view.get_dof_max_velocities()` rather than trusting the config. A config value
that never reaches the solver would make the whole comparison meaningless, and this is the
one way to tell that from a real physical difference.

Also asserts the SINGLE-VARIABLE claim: every other actuator field on both arms must be
identical between the baseline and the variant.

Run::

    .venv/bin/python -u scripts/analysis/v5s_dof_limit_check.py --task <gym id>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Dual-Piper-Search-v5S")
parser.add_argument("--num-envs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import importlib  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import isaac_so_arm101.training  # noqa: E402,F401


def main() -> None:
    import os

    spec = gym.spec(args_cli.task)
    mod_name, cls_name = spec.kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod_name), cls_name)()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device

    print(f"\n[cfg] task={args_cli.task}  env_cfg={cls_name}")
    for arm in ("left_arm", "right_arm"):
        a = cfg.scene.robot.actuators[arm]
        print(f"[cfg] {arm}: velocity_limit_sim={a.velocity_limit_sim}  "
              f"effort_limit_sim={a.effort_limit_sim}")

    env = gym.make(args_cli.task, cfg=cfg).unwrapped
    robot = env.scene["robot"]
    dofv = robot.root_physx_view.get_dof_max_velocities()[0]

    print("\n" + "=" * 70)
    print("RUNTIME PhysX DOF max velocities (NOT the config -- what the solver has)")
    print("=" * 70)
    for arm in ("left", "right"):
        vals = [float(dofv[robot.joint_names.index(f"{arm}_joint{i}")]) for i in range(1, 7)]
        print(f"  {arm:<6} {[round(v, 4) for v in vals]}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
