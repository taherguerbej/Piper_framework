"""Interactive Genesis viewer for the DUAL-ARM rig's collision models.

Shows the sphere geometry the deployed CBF actually reasons over, on both arms
at once, in the world frame:

  * dense external model   (GREEN)  -> table + inter-arm barriers
  * reduced self-coll model (RED)   -> per-arm self-collision barriers
  * base keep-out sphere   (BLUE)   -> per-arm arm-vs-base barrier
  * closest inter-arm pair (MAGENTA line + spheres) -> the binding constraint

Geometry follows the deployment convention (dual_home / dual_policy_deploy):
LEFT base at y = +base_sep/2, RIGHT at y = -base_sep/2, both +x facing, and the
RIGHT arm loads `zed_mirrored=True` (its camera bracket is flipped 180 deg about
the wrist axis). Margins are recomputed with the same formulas as
`oscbf/dual_arm/dual_config.py:DualPiperFullConfig.h_1`, so what you see is what
the filter sees.

Spheres are redrawn every frame as debug geometry, so they track the arms live.

Run (needs a display):
    /mnt/data/miniconda3/envs/oscbf/bin/python -m \
        oscbf.examples.genesis.tools.visualize_dual_arm_collision

    # sweep a few hand-picked poses instead of holding home
    ... visualize_dual_arm_collision --poses sweep

    # play back a recorded 12-DOF trajectory
    ... visualize_dual_arm_collision --traj traj_v5.npz

    # only the reduced self-collision model
    ... visualize_dual_arm_collision --show reduced,base
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import jax.numpy as jnp

import genesis as gs

from oscbf.core.manipulator import load_piper
from oscbf.assets import ASSETS_DIR

PIPER_URDF = ASSETS_DIR / "piper" / "piper.urdf"
N_DOF = 6

# Same defaults as the deploy scripts (dual_home.py, dual_policy_deploy.py)
BASE_SEP = 0.32
INTER_ARM_MARGIN = 0.03
TABLE_MARGIN = 0.05

C_DENSE = (0.0, 0.9, 0.2, 0.22)
C_REDUCED = (0.9, 0.1, 0.1, 0.32)
C_BASE = (0.1, 0.35, 1.0, 0.28)
C_CLOSEST = (1.0, 0.0, 0.9, 0.75)

# dual_home.py drives BOTH arms to the same HOME_POSE_OPEN.
from oscbf.robot_ops.homing import HOME_POSE_OPEN, REST_POSE_COMPACT

Q_HOME_L = np.asarray(HOME_POSE_OPEN, dtype=np.float64)
Q_HOME_R = np.asarray(HOME_POSE_OPEN, dtype=np.float64)

# Poses chosen to exercise different barriers: reach-across (inter-arm),
# folded (base keep-out), low (table), wrist-tuck (self-collision).
# "rest compact" is expected to show negative margins — homing.py documents it
# as unreachable under the full filter (park under the relaxed one only).
POSE_SWEEP = [
    ("home", Q_HOME_L, Q_HOME_R),
    ("rest compact", REST_POSE_COMPACT, REST_POSE_COMPACT),
    ("reach across", np.array([-0.9, 1.2, -1.2, 0.0, 0.4, 0.0]),
     np.array([0.9, 1.2, -1.2, 0.0, -0.4, 0.0])),
    ("folded onto base", np.array([0.0, 2.5, -2.0, 0.0, 0.0, 0.0]),
     np.array([0.0, 2.5, -2.0, 0.0, 0.0, 0.0])),
    ("low over table", np.array([0.0, 1.9, -0.9, 0.0, 0.6, 0.0]),
     np.array([0.0, 1.9, -0.9, 0.0, 0.6, 0.0])),
    ("wrist tuck", np.array([0.0, 1.5, -1.5, 1.0, 1.2, 0.0]),
     np.array([0.0, 1.5, -1.5, -1.0, 1.2, 0.0])),
]


def _spheres_world(robot, q, offset, reduced=False):
    """(K, 4) sphere set in world frame: columns are x, y, z, radius."""
    fn = robot.link_self_collision_data if reduced else robot.link_collision_data
    s = np.array(fn(jnp.asarray(q)), dtype=np.float64)  # copy: jax arrays are read-only
    s[:, :3] += np.asarray(offset, dtype=np.float64)
    return s


def _draw(scene, spheres, color):
    """Batch debug spheres by radius (draw_debug_spheres takes one radius)."""
    if len(spheres) == 0:
        return
    for r in np.unique(spheres[:, 3]):
        pts = spheres[spheres[:, 3] == r, :3]
        scene.draw_debug_spheres(poss=pts, radius=float(r), color=color)


def _margins(left, right, qL, qR, bL, bR, inter_margin, table_z):
    """Barrier margins mirroring DualPiperFullConfig.h_1 (metres, >0 = safe)."""
    out = {}

    denseL = _spheres_world(left, qL, bL)
    denseR = _spheres_world(right, qR, bR)

    # inter-arm: every left dense sphere vs every right dense sphere
    d = np.linalg.norm(denseL[:, None, :3] - denseR[None, :, :3], axis=-1)
    h_inter = d - (denseL[:, None, 3] + denseR[None, :, 3]) - inter_margin
    i, j = np.unravel_index(np.argmin(h_inter), h_inter.shape)
    out["inter"] = float(h_inter[i, j])
    out["inter_pair"] = (denseL[i], denseR[j])

    # table: every dense sphere's bottom above the (offset) table plane
    out["table"] = float(min((denseL[:, 2] - denseL[:, 3] - table_z).min(),
                             (denseR[:, 2] - denseR[:, 3] - table_z).min()))

    # self-collision and base keep-out, per arm, in arm-local frame
    for tag, robot, q in (("L", left, qL), ("R", right, qR)):
        sc = np.array(robot.link_self_collision_data(jnp.asarray(q)),
                      dtype=np.float64)
        pos, rad = sc[:, :3], sc[:, 3]
        pairs = np.asarray(robot.self_collision_pairs, dtype=int)
        out[f"self_{tag}"] = float(
            (np.linalg.norm(pos[pairs[:, 1]] - pos[pairs[:, 0]], axis=-1)
             - rad[pairs[:, 0]] - rad[pairs[:, 1]]).min()
        )
        bpos = np.asarray(robot.base_self_collision_position, dtype=np.float64)
        brad = float(robot.base_self_collision_radius)
        idxs = np.asarray(robot.base_self_collision_idxs, dtype=int)
        out[f"base_{tag}"] = float(
            (np.linalg.norm(pos[idxs] - bpos, axis=-1) - rad[idxs] - brad).min()
        )
    return out


def _fmt(m):
    worst = min(m["inter"], m["table"], m["self_L"], m["self_R"],
                m["base_L"], m["base_R"])
    flag = "  <-- VIOLATED" if worst < 0 else ""
    return (f"inter {m['inter']:+.3f} | table {m['table']:+.3f} | "
            f"self L {m['self_L']:+.3f} R {m['self_R']:+.3f} | "
            f"base L {m['base_L']:+.3f} R {m['base_R']:+.3f}{flag}")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-sep", type=float, default=BASE_SEP,
                    help="center-to-center base separation [m]")
    ap.add_argument("--inter-margin", type=float, default=INTER_ARM_MARGIN,
                    help="inter-arm safety margin [m] (dual_config default)")
    ap.add_argument("--table-margin", type=float, default=TABLE_MARGIN,
                    help="table clearance margin [m]")
    ap.add_argument("--show", default="dense,reduced,base",
                    help="comma list of layers: dense, reduced, base")
    ap.add_argument("--poses", choices=["home", "sweep"], default="home",
                    help="hold the home pose, or cycle the built-in sweep")
    ap.add_argument("--hold", type=float, default=3.0,
                    help="seconds to hold each swept pose")
    ap.add_argument("--traj", type=Path, default=None,
                    help="npz with a (N,12) 'q' or 'q_ref' array to play back")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="trajectory playback speed multiplier")
    ap.add_argument("--headless", action="store_true",
                    help="run without the viewer (margin printout only)")
    return ap.parse_args()


def _load_traj(path):
    d = np.load(path)
    for key in ("q", "q_ref"):
        if key in d.files:
            q = np.asarray(d[key], dtype=np.float64)
            break
    else:
        raise SystemExit(f"{path}: no 'q' or 'q_ref' array (has {d.files})")
    if q.ndim != 2 or q.shape[1] != 2 * N_DOF:
        raise SystemExit(f"{path}: expected (N,12), got {q.shape}")
    sep = float(d["base_sep"]) if "base_sep" in d.files else None
    return q, sep, str(key)


def main():
    args = parse_args()
    layers = {s.strip() for s in args.show.split(",") if s.strip()}
    unknown = layers - {"dense", "reduced", "base"}
    if unknown:
        raise SystemExit(f"unknown --show layer(s): {sorted(unknown)}")

    left = load_piper(with_collision=True)
    right = load_piper(with_collision=True, zed_mirrored=True)

    traj, q_seq, seq_label = None, None, None
    if args.traj is not None:
        traj, traj_sep, key = _load_traj(args.traj)
        if traj_sep is not None and abs(traj_sep - args.base_sep) > 1e-6:
            print(f"[viz] NOTE: {args.traj.name} was recorded at base_sep="
                  f"{traj_sep:.3f} m; overriding --base-sep {args.base_sep:.3f}"
                  f" -> {traj_sep:.3f}")
            args.base_sep = traj_sep
        seq_label = f"{args.traj.name}:{key}"

    # Deployment convention: LEFT +y, RIGHT -y
    bL = np.array([0.0, +args.base_sep / 2.0, 0.0])
    bR = np.array([0.0, -args.base_sep / 2.0, 0.0])
    table_z = args.table_margin

    print(f"[viz] base_sep {args.base_sep:.3f} m -> left {tuple(bL)}, right {tuple(bR)}")
    print(f"[viz] right arm zed_mirrored=True | inter-arm margin "
          f"{args.inter_margin:.3f} m | table margin {args.table_margin:.3f} m")
    print(f"[viz] dense {sum(len(p) for p in left.collision_positions)} spheres/arm, "
          f"reduced {sum(len(p) for p in left.self_collision_positions)} spheres/arm, "
          f"{len(left.self_collision_pairs)} self pairs/arm")
    print(f"[viz] layers: {', '.join(sorted(layers))}")

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.4, 0.0, 1.0),
            camera_lookat=(0.25, 0.0, 0.3),
            camera_fov=50,
            max_FPS=60,
        ),
        vis_options=gs.options.VisOptions(
            background_color=(0.95, 0.95, 0.97),
            ambient_light=(0.8, 0.8, 0.8),
            shadow=False,
        ),
        show_viewer=not args.headless,
    )
    scene.add_entity(gs.morphs.Plane())
    piper_L = scene.add_entity(gs.morphs.URDF(
        file=str(PIPER_URDF), fixed=True, pos=tuple(bL)))
    piper_R = scene.add_entity(gs.morphs.URDF(
        file=str(PIPER_URDF), fixed=True, pos=tuple(bR)))
    scene.build()

    for arm in (piper_L, piper_R):
        arm.set_dofs_kp([300.0] * N_DOF)
        arm.set_dofs_kv([30.0] * N_DOF)

    def set_pose(qL, qR):
        for arm, q in ((piper_L, qL), (piper_R, qR)):
            t = torch.tensor(np.asarray(q, dtype=np.float32), device=gs.device)
            arm.set_dofs_position(t)
            arm.set_dofs_velocity(torch.zeros(N_DOF, device=gs.device))
            arm.control_dofs_position(t)

    def draw_frame(qL, qR):
        scene.clear_debug_objects()
        if "dense" in layers:
            _draw(scene, _spheres_world(left, qL, bL), C_DENSE)
            _draw(scene, _spheres_world(right, qR, bR), C_DENSE)
        if "reduced" in layers:
            _draw(scene, _spheres_world(left, qL, bL, reduced=True), C_REDUCED)
            _draw(scene, _spheres_world(right, qR, bR, reduced=True), C_REDUCED)
        if "base" in layers:
            for robot, b in ((left, bL), (right, bR)):
                p = np.asarray(robot.base_self_collision_position) + b
                scene.draw_debug_sphere(
                    pos=tuple(p), radius=float(robot.base_self_collision_radius),
                    color=C_BASE)

        m = _margins(left, right, qL, qR, bL, bR, args.inter_margin, table_z)
        sL, sR = m["inter_pair"]
        scene.draw_debug_sphere(pos=tuple(sL[:3]), radius=float(sL[3]), color=C_CLOSEST)
        scene.draw_debug_sphere(pos=tuple(sR[:3]), radius=float(sR[3]), color=C_CLOSEST)
        scene.draw_debug_line(start=tuple(sL[:3]), end=tuple(sR[:3]), color=C_CLOSEST)
        return m

    steps_per_hold = max(1, int(args.hold / 0.01))

    if traj is not None:
        stride = max(1, int(round(args.speed)))
        print(f"[viz] playing {seq_label}: {len(traj)} samples, stride {stride}")
        worst = None
        for k in range(0, len(traj), stride):
            qL, qR = traj[k, :N_DOF], traj[k, N_DOF:]
            set_pose(qL, qR)
            m = draw_frame(qL, qR)
            scene.step()
            lo = min(m["inter"], m["table"], m["self_L"], m["self_R"],
                     m["base_L"], m["base_R"])
            if worst is None or lo < worst[0]:
                worst = (lo, k, dict(m))
            if k % (stride * 50) == 0:
                print(f"  [{k:5d}/{len(traj)}] {_fmt(m)}")
        print(f"\n[viz] worst margin over the trajectory: {worst[0]:+.3f} m "
              f"at sample {worst[1]}")
        print(f"       {_fmt(worst[2])}")
        # keep the last frame up so the viewer stays interactive
        if not args.headless:
            qL, qR = traj[-1, :N_DOF], traj[-1, N_DOF:]
            while True:
                set_pose(qL, qR)
                draw_frame(qL, qR)
                scene.step()
        return

    seq = POSE_SWEEP if args.poses == "sweep" else [("home", Q_HOME_L, Q_HOME_R)]
    while True:
        for name, qL, qR in seq:
            m = None
            for _ in range(steps_per_hold):
                set_pose(qL, qR)
                m = draw_frame(qL, qR)
                scene.step()
            print(f"  [{name:>16}] {_fmt(m)}")
        if args.headless:
            return


if __name__ == "__main__":
    main()
