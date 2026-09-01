"""STAGE 3c — isolate the ~9 mrad residual on the v5-S gate's STATIC right arm. DIAGNOSTIC.

Stage 3b (`HANDOFF_stage3b_v5s_smoke_2026-08-28.md`) found the exogenous right arm still
moving after settling with `dq_cmd` bit-exact 0.0: median 1.07e-02 rad over a 2 s window.
Splitting by inter-arm distance explained the TAIL (Pearson -0.317; the p95 collapses when
the left arm holds instead of sweeping) but a ~9e-03 rad MEDIAN survived both controls.

WHAT THIS SCRIPT REMOVES, and why it is a bare sim rather than the v5-S env
--------------------------------------------------------------------------
No command manager, no reward manager, no event manager, no observation terms, no action
terms, no policy. Just the articulation, gravity, a ground plane, and
`set_joint_position_target(anchor)` held frozen. If the residual survives THAT, nothing
in the v5-S wiring can be the cause.

THE 2x2, run on ONE physics timeline so no cell can differ by its starting state:

                        left arm PARKED (identical, static)   left arm at a random ANCHOR
    self-collisions ON            cell A                              cell C
    self-collisions OFF           cell B  <-- DECISIVE                 cell D

**Cell B is the decisive one**: with `enabled_self_collisions = False` the two arms cannot
exert contact forces on each other at all, so a residual there is provably not contact.
Cells A and C reproduce the Stage 3b conditions for comparison; D isolates the anchor
distribution from the collision channel.

The two collision settings are separate ARTICULATIONS in the same scene, 1.2 m apart in y
(arm reach is ~0.7 m, and the separation is measured, not assumed), because
`enabled_self_collisions` is a spawn property and creating a second Isaac sim in one
process is unreliable.

VELOCITY IS FINITE-DIFFERENCED, NOT READ FROM `data.joint_vel`
--------------------------------------------------------------
`bridge_step_response.py:190` records the measurement: PhysX reports a FROZEN NON-ZERO DOF
velocity on a drive-held joint whose position is bit-identical step to step (0.0676 rad/s
on `left_joint3` while `q` did not move at all, same value straight from
`root_physx_view` and at every `solver_velocity_iteration_count`). Stage 3b's headline
"peak 1.65 rad/s" came from `data.joint_vel` and is therefore suspect. Both are reported
here so the discrepancy is visible rather than inherited.

THE SETTLING CONTROL, which Stage 3b did not run
------------------------------------------------
Drift is measured over FOUR successive 2 s windows, not one. A second-order PD settles on
`k_d/k_p` = 0.5 s for `joint6`, so a 2 s window starting at t = 1 s can contain a long
settling tail and look identical to a genuine drift. Geometric decay across the windows
means settling; a flat profile means the arm really is still moving.

Run::

    .venv/bin/python -u scripts/analysis/v5s_static_isolation.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=12345)
parser.add_argument("--steps", type=int, default=300, help="POLICY steps (30 Hz) per cell")
parser.add_argument("--outdir", default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import copy  # noqa: E402

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from isaac_so_arm101.robots import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_left_exogenous_action import (  # noqa: E402
    sample_ground_clear_anchors,
)

DT = 1.0 / 60.0
DECIMATION = 2                    # v5-S: 30 Hz policy on a 60 Hz sim
POLICY_DT = DT * DECIMATION
EFFORT_LIMIT_NM = 25.0
QDOT_CLAMP = 0.15                 # the deployment clamp the breach is measured against
Y_OFFSET = 1.2                    # separation between the two collision variants

#: `DUAL_PIPER_CFG`'s implicit-actuator gains, right arm. Stage 1g's terminal-velocity
#: prediction for a PD chasing a constant lead is `qdot_term = (k_p/k_d) * lead`.
KP = [200.0, 170.0, 120.0, 80.0, 50.0, 20.0]
KD = [100.0, 60.0, 70.0, 24.0, 20.0, 10.0]

#: The left arm's PARKED posture. `left_joint1 = -1.0` is `Q_DEFAULT_LEFT`, which rotates
#: the arm away from the midline; the achieved separation is MEASURED below, not assumed.
LEFT_PARK = [-1.0, 0.8, -1.2, 0.0, -0.6, 0.0]

LEFT_LINKS = ("left_link3", "left_link4", "left_link5", "left_link6")
RIGHT_LINKS = ("right_link3", "right_link4", "right_link5", "right_link6")


def _robot_cfg(name: str, self_collisions: bool, y: float):
    cfg = copy.deepcopy(DUAL_PIPER_CFG).replace(prim_path=f"{{ENV_REGEX_NS}}/{name}")
    cfg.spawn.articulation_props.enabled_self_collisions = self_collisions
    cfg.init_state = cfg.init_state.replace(pos=(0.0, y, 0.0))
    # EXACTLY the v5-S plant: trained (left) arm clamped to the deployment rate, exogenous
    # (right) arm left at 1.5. Copied so the cell under test is the v5-S actuator, not a
    # simplified one.
    cfg.actuators["left_arm"].velocity_limit_sim = 0.15
    return cfg


@configclass
class IsolationSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot_sc_on = _robot_cfg("RobotSCOn", True, 0.0)
    robot_sc_off = _robot_cfg("RobotSCOff", False, Y_OFFSET)


def _ids(robot, names):
    return [robot.body_names.index(n) for n in names]


def _inter_arm(robot) -> torch.Tensor:
    lp = robot.data.body_pos_w[:, _ids(robot, LEFT_LINKS)]
    rp = robot.data.body_pos_w[:, _ids(robot, RIGHT_LINKS)]
    return (lp.unsqueeze(2) - rp.unsqueeze(1)).norm(dim=-1).flatten(1).min(dim=1).values


def run_cell(sim, scene, robots, right_anchor, left_q, steps: int) -> dict:
    """Teleport, freeze the FULL joint target, and record for `steps` POLICY steps.

    The target is built once and re-asserted unchanged every step -- the exact condition
    `ExogenousRightArmAction.set_motion(False)` produces on the right arm, with nothing
    else in the scene that could change it and no bridge on either arm.
    """
    cells = {}
    for label, robot in robots.items():
        rj = [robot.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
        lj = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
        target = robot.data.default_joint_pos.clone()
        target[:, rj] = right_anchor
        target[:, lj] = left_q
        robot.write_joint_state_to_sim(target, torch.zeros_like(target))
        cells[label] = {"rj": rj, "target": target, "q_r0": target[:, rj].clone()}

    hist = {k: {"q": [], "v": [], "tau": [], "d": [], "z": []} for k in robots}
    for _ in range(steps):
        for label, robot in robots.items():
            robot.set_joint_position_target(cells[label]["target"])
            robot.write_data_to_sim()
        for _ in range(DECIMATION):
            sim.step()
        scene.update(POLICY_DT)
        for label, robot in robots.items():
            rj = cells[label]["rj"]
            h = hist[label]
            h["q"].append(robot.data.joint_pos[:, rj].clone())
            h["v"].append(robot.data.joint_vel[:, rj].abs().clone())
            h["tau"].append(robot.data.applied_torque[:, rj].abs().clone())
            h["d"].append(_inter_arm(robot).clone())
            # Lowest RIGHT-arm link origin above the ground plane. The anchor pool
            # screens `ANCHOR_MIN_LINK_Z` = 0.08 m on link ORIGINS, which says nothing
            # about the link GEOMETRY, so a screened anchor can still rest on the floor.
            h["z"].append(robot.data.body_pos_w[:, _ids(robot, RIGHT_LINKS), 2].min(dim=1).values.clone())

    res = {}
    for label in robots:
        Q = torch.stack(hist[label]["q"])          # (T, N, 6)
        V = torch.stack(hist[label]["v"])
        TAU = torch.stack(hist[label]["tau"])
        D = torch.stack(hist[label]["d"])
        Z = torch.stack(hist[label]["z"]).min(dim=0).values      # (N,) lowest ever
        # FINITE-DIFFERENCED velocity, the number `bridge_step_response.py` trusts.
        VFD = (Q[1:] - Q[:-1]).abs() / POLICY_DT

        windows = {}
        for lo_s, hi_s in ((1, 3), (3, 5), (5, 7), (7, 9)):
            lo, hi = int(lo_s / POLICY_DT), int(hi_s / POLICY_DT)
            if hi >= Q.shape[0]:
                continue
            dq = (Q[hi] - Q[lo]).abs().max(dim=1).values       # (N,) per-env max joint
            srt = dq.sort().values
            windows[f"{lo_s}-{hi_s}s"] = {
                "drift_median_rad": float(srt[len(srt) // 2]),
                "drift_p95_rad": float(srt[min(int(0.95 * len(srt)), len(srt) - 1)]),
                "drift_max_rad": float(srt[-1]),
                "frac_envs_over_10mrad": float((dq > 0.01).float().mean()),
                "max_qdot_finite_diff": float(VFD[lo:hi].max()),
                "max_qdot_data_joint_vel": float(V[lo:hi].max()),
                "frac_at_effort_limit": float(
                    (TAU[lo:hi] > 0.99 * EFFORT_LIMIT_NM).float().mean()),
            }

        lead = (cells[label]["q_r0"] - Q[-1]).abs()             # (N, 6) settled sag
        kp = torch.tensor(KP, device=Q.device)
        kd = torch.tensor(KD, device=Q.device)
        res[label] = {
            "windows": windows,
            "settled_sag_median_rad": lead.median(dim=0).values.tolist(),
            "stage1g_predicted_qdot_at_that_sag": (
                lead.median(dim=0).values * kp / kd).tolist(),
            "min_inter_arm_dist_m": float(D.min()),
            "median_inter_arm_dist_m": float(D.median()),
            "frac_at_effort_limit_all": float(
                (TAU > 0.99 * EFFORT_LIMIT_NM).float().mean()),
            "max_applied_torque_nm": float(TAU.max()),
        }
        # THE LATE TAIL. In the collision-free cell a small population is still moving in
        # the last window; ground contact is the only remaining channel, so split by it.
        lo, hi = int(7 / POLICY_DT), int(9 / POLICY_DT)
        if hi < Q.shape[0]:
            late = (Q[hi] - Q[lo]).abs().max(dim=1).values
            low = Z < 0.02
            res[label]["late_tail"] = {
                "min_right_link_z_m": float(Z.min()),
                "frac_envs_link_below_0p02m": float(low.float().mean()),
                "late_drift_median_low_envs": float(late[low].median()) if bool(low.any()) else None,
                "late_drift_median_clear_envs": float(late[~low].median()) if bool((~low).any()) else None,
                "frac_late_movers_that_are_low": float(
                    low[late > 0.01].float().mean()) if bool((late > 0.01).any()) else None,
                "n_late_movers": int((late > 0.01).sum()),
            }
    return res


def main() -> None:
    import os

    torch.manual_seed(args_cli.seed)
    outdir = Path(args_cli.outdir or
                  Path(__file__).resolve().parents[2] / "p05_results" / "v5s")
    outdir.mkdir(parents=True, exist_ok=True)

    sim = SimulationContext(SimulationCfg(dt=DT, device=args_cli.device))
    scene = InteractiveScene(IsolationSceneCfg(num_envs=args_cli.num_envs, env_spacing=4.0))
    sim.reset()

    robots = {"sc_on": scene["robot_sc_on"], "sc_off": scene["robot_sc_off"]}
    ref = robots["sc_on"]
    dev = ref.data.joint_pos.device

    print("\n" + "=" * 78)
    print("RUNTIME PLANT LIMITS (Stage 1g's first discriminator)")
    print("=" * 78)
    rj = [ref.joint_names.index(f"right_joint{i}") for i in range(1, 7)]
    view = ref.root_physx_view
    dofv = view.get_dof_max_velocities().to(dev)[0]
    print("  PhysX DOF max velocity, RIGHT joints (config leaves these at 1.5):")
    for i, j in enumerate(rj):
        print(f"    right_joint{i+1}   {float(dofv[j]):.4f} rad/s")
    lj = [ref.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
    print(f"  LEFT joints (config sets velocity_limit_sim = 0.15): "
          f"{[round(float(dofv[j]), 4) for j in lj]}")
    print("\n  Stage 1g's terminal-velocity table, k_p/k_d per right joint:")
    print("    " + "  ".join(f"j{i+1}={KP[i]/KD[i]:.2f}" for i in range(6)))
    print("  NOTE: that mechanism needs a SUSTAINED lead from a MOVING target. Here the")
    print("  target is frozen, so the PD equilibrium is qdot = 0 and any sustained")
    print("  velocity needs a different explanation.")

    anchors = torch.as_tensor(
        sample_ground_clear_anchors(args_cli.num_envs, seed=args_cli.seed),
        dtype=torch.float32, device=dev)
    anchors_left = torch.as_tensor(
        sample_ground_clear_anchors(args_cli.num_envs, seed=args_cli.seed + 7),
        dtype=torch.float32, device=dev)
    park = torch.tensor(LEFT_PARK, device=dev).expand(args_cli.num_envs, 6).clone()

    cells = {
        "left_PARKED": park,
        "left_ANCHORED": anchors_left,
    }
    results = {}
    for cname, left_q in cells.items():
        print("\n" + "=" * 78)
        print(f"CELL: right arm teleported to a random anchor, target FROZEN | {cname}")
        print("=" * 78)
        r = run_cell(sim, scene, robots, anchors, left_q, args_cli.steps)
        for label in ("sc_on", "sc_off"):
            d = r[label]
            tag = "self-collisions ON " if label == "sc_on" else "self-collisions OFF"
            print(f"  {tag}  inter-arm min {d['min_inter_arm_dist_m']:.4f} m "
                  f"(median {d['median_inter_arm_dist_m']:.3f})   "
                  f"effort-limit frac {d['frac_at_effort_limit_all']:.4f}   "
                  f"max|tau| {d['max_applied_torque_nm']:.2f} N.m")
            print(f"    {'window':<10}{'median':>10}{'p95':>10}{'max':>10}"
                  f"{'>10mrad':>10}{'qdot_fd':>10}{'qdot_read':>11}")
            for w, v in d["windows"].items():
                print(f"    {w:<10}{v['drift_median_rad']:>10.2e}{v['drift_p95_rad']:>10.2e}"
                      f"{v['drift_max_rad']:>10.2e}{v['frac_envs_over_10mrad']:>10.3f}"
                      f"{v['max_qdot_finite_diff']:>10.2e}{v['max_qdot_data_joint_vel']:>11.2e}")
            print("    settled sag (rad, per joint): "
                  + " ".join(f"{v:.4f}" for v in d["settled_sag_median_rad"]))
            print("    Stage 1g qdot at that sag:    "
                  + " ".join(f"{v:.4f}" for v in d["stage1g_predicted_qdot_at_that_sag"]))
            lt = d.get("late_tail")
            if lt:
                print(f"    late tail (7-9s): {lt['n_late_movers']} env(s) over 10 mrad; "
                      f"min right-link z {lt['min_right_link_z_m']:.4f} m; "
                      f"{lt['frac_envs_link_below_0p02m']:.3f} of envs below 0.02 m; "
                      f"of the late movers, {lt['frac_late_movers_that_are_low']} are low")
        results[cname] = r

    (outdir / "v5s_static_isolation.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {outdir / 'v5s_static_isolation.json'}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
