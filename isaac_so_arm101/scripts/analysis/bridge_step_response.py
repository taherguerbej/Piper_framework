"""STAGE 0 / D2 validation gate — step response of the deployment-bridge plant.

STAGE0_MODULAR_SPEC_2026-08-24.md §2.2.

THE QUESTION
------------
Every policy in this repo was trained with ``velocity_limit_sim = 1.5`` rad/s while
``dual_policy_deploy.py`` clamps at ``0.15`` rad/s. That is a 10x sim-to-real plant
gap and it has never been measured. §2.2 proposes closing it with an explicit
emulation of the deployment velocity bridge rather than by lowering the velocity
limit, on the grounds that the two differ in *shape* on final approach -- which is
where a 2 cm acceptance bar lives. This script measures a 0.5 rad step on
``right_joint2`` under each plant and reports the pre-registered criteria.

WHAT IS AND IS NOT MEASURED HERE
--------------------------------
The gate in §2.2 is a two-legged comparison: (a) the sim env with the emulator
against (b) ``dual_policy_deploy.py --mode sim``. Leg (b) does not exist -- see
``--help`` on the deploy script: ``--mode`` is ``{dry,hold,live}`` and the sim
selector is a separate ``--backend sim`` flag, which runs the real bridge but takes
its ``q_des`` only from ``policy.to_q_des(a)``. There is no entry point for a
commanded joint step. This script therefore measures leg (a) and the diagnostics,
and reports leg (b) as blocked rather than substituting a different reference.

PLANTS COMPARED (``--modes``)
-----------------------------
``raw``        status quo: ``set_joint_position_target(q_des)``, velocity_limit_sim
               1.5. This is the 10x gap, on the record.
``raw-slow``   the one-line alternative §2.2 argues against: same, velocity_limit_sim
               0.15. Included so "shape, not just speed" is an observation and not
               an assertion.
``measured``   §2.2 verbatim: ``q_cmd = q_meas + clip(K(q_des-q_meas)) * dt``,
               velocity_limit_sim 0.15.
``command``    the same bridge integrating its own reference instead of the measured
               position -- ``q_cmd = q_cmd_prev + qdot_cmd * dt``. See
               ``BridgeEmulatedJointPositionActionCfg.integrate_from``.

THE ACTION TERM ITSELF IS DRIVEN
--------------------------------
``measured``/``command`` construct the real
``BridgeEmulatedJointPositionAction`` against a duck-typed env and call
``process_actions`` once per policy step and ``apply_actions`` once per physics
step -- byte for byte the loop in ``ManagerBasedRLEnv.step``. Nothing about the
bridge is re-implemented here, so a green gate is a statement about the term that
will train, not about a copy of it.

REST IS VERIFIED, NOT ASSUMED
-----------------------------
p05_results/BLOCKER_arm_settling_2026-08-20.md: a fixed settling-step count let a
measurement start while the arm was still moving. Here the settle phase runs to a
velocity gate and the achieved rest velocity is printed with every result.

Run::

    .venv/bin/python -u scripts/analysis/bridge_step_response.py
    .venv/bin/python -u scripts/analysis/bridge_step_response.py --physics-hz 100
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--joint", default="right_joint2", help="joint to step")
parser.add_argument("--step", type=float, default=0.5, help="step amplitude [rad]")
parser.add_argument(
    "--modes",
    nargs="+",
    default=["raw", "raw-slow", "measured", "command"],
    choices=["raw", "raw-slow", "measured", "command", "command-noaw"],
)
parser.add_argument("--physics-hz", type=float, default=60.0, help="1/sim.dt")
parser.add_argument("--decimation", type=int, default=2, help="physics steps per policy step")
parser.add_argument("--duration", type=float, default=12.0, help="post-step run time [s]")
parser.add_argument("--settle-tol", type=float, default=1e-4,
                    help="max |qdot| [rad/s] over all joints that counts as rest")
parser.add_argument("--settle-hold", type=int, default=30,
                    help="consecutive physics steps that must satisfy --settle-tol")
parser.add_argument("--settle-verbose", action="store_true",
                    help="print who is still moving, once a second")
parser.add_argument("--settle-max-s", type=float, default=20.0, help="settle timeout [s]")
parser.add_argument("--settled-window-s", type=float, default=0.5,
                    help="trailing window averaged for the settled-error metric")
parser.add_argument("--block-at", type=float, default=None,
                    help="ANTI-WINDUP TEST: after settling, narrow the stepped joint's "
                         "upper position limit to this value, so the commanded step "
                         "drives into a hard stop and the reference has something to "
                         "wind up against.")
parser.add_argument("--drift-window-s", type=float, default=2.0,
                    help="trailing span over which a still-moving plant is detected")
parser.add_argument("--drift-tol", type=float, default=1e-3,
                    help="max |dq| [rad] across that span that still counts as settled")
parser.add_argument("--lever-dq", type=float, default=0.05,
                    help="half-width of the moment-arm perturbation [rad]")
parser.add_argument("--lever-settle-s", type=float, default=3.0,
                    help="settle time at each moment-arm endpoint [s]")
parser.add_argument("--outdir", default=None, help="CSV output directory")
parser.add_argument("--gui", action="store_true", help="show the viewer")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if not args_cli.gui:
    args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---------------------------------------------------------------------- isaac
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from isaac_so_arm101.robots.dual_piper.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.bridge import deploy_bridge  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_bridge_action import (  # noqa: E402
    BridgeEmulatedJointPositionAction,
    BridgeEmulatedJointPositionActionCfg,
)

DT = 1.0 / args_cli.physics_hz
BRIDGE = deploy_bridge()
# velocity_limit_sim per mode: §2.2's backstop is 0.15 everywhere the bridge runs.
VEL_LIMIT = {"raw": 1.5, "raw-slow": 0.15, "measured": 0.15, "command": 0.15,
             "command-noaw": 0.15}
# "command-noaw" is "command" with anti_windup off -- the A/B control that shows the
# clamp is inert in free motion and is the only thing stopping the runaway when blocked.
USES_TERM = {"measured", "command", "command-noaw"}
INTEGRATE_FROM = {"measured": "measured", "command": "command", "command-noaw": "command"}
SPACING = 4.0   # metres between the per-mode robots; far past any reach


class _StubEnv:
    """The four attributes ``ActionTerm.__init__`` actually reads.

    Constructing the real term against this is what makes the gate a measurement of
    the shipped class rather than of a copy of its arithmetic. ``ManagerBasedEnv``
    itself is not usable here: it needs a registered task, a reward manager and an
    observation manager, none of which this measurement has an opinion about.
    """

    def __init__(self, robot, device, physics_dt):
        self.scene = {"robot": robot}
        self.num_envs = 1
        self.device = device
        self.physics_dt = physics_dt


def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78, flush=True)


def build_robot(mode: str, index: int) -> Articulation:
    """One articulation per mode, side by side on ONE physics timeline.

    Running the plants simultaneously rather than sequentially removes the whole
    class of "the two runs did not start from the same state" doubt: they share the
    solver, the substep boundaries and the settle phase, so a difference in the
    response is the actuator config and the controller, and nothing else.
    """
    cfg = copy.deepcopy(DUAL_PIPER_CFG)
    cfg.prim_path = f"/World/Robot_{mode.replace('-', '_')}"
    cfg.init_state.pos = (0.0, index * SPACING, 0.0)
    # §5.3: the limit change is on the trained (right) arm. The left arm holds
    # still throughout, so its limit is left alone rather than quietly widened.
    cfg.actuators["right_arm"].velocity_limit_sim = VEL_LIMIT[mode]
    return Articulation(cfg)


def settle(robots: dict, sim) -> tuple[float, float]:
    """Hold every robot at its default pose until ALL of them are genuinely at rest.

    Deliberately controller-independent -- a direct position target, identical for
    every mode -- so the step starts from the same physical state everywhere.

    p05_results/BLOCKER_arm_settling_2026-08-20.md: a fixed settling-step count once
    let a measurement start while the arm was still moving and invalidated every
    downstream cell. Hence a velocity gate, and hence the achieved value is returned
    and printed rather than assumed.

    Returns ``(settle_seconds, max_abs_qdot_over_all_robots)``.
    """
    ok = 0
    v = float("inf")
    prev = {m: r.data.joint_pos.clone() for m, r in robots.items()}
    for i in range(int(args_cli.settle_max_s / DT)):
        for r in robots.values():
            r.set_joint_position_target(r.data.default_joint_pos)
            r.write_data_to_sim()
        sim.step()
        for r in robots.values():
            r.update(DT)
        # Finite difference, NOT data.joint_vel -- PhysX reports a frozen non-zero
        # DOF velocity on a drive-held joint whose position is bit-identical step to
        # step (measured 2026-08-24: 0.0676 rad/s on left_joint3 while q did not move
        # at all, same value from root_physx_view directly and at every
        # solver_velocity_iteration_count). Gating rest on that number never converges.
        v = 0.0
        for m, r in robots.items():
            q = r.data.joint_pos
            v = max(v, float((q - prev[m]).abs().max()) / DT)
            prev[m] = q.clone()
        ok = ok + 1 if v < args_cli.settle_tol else 0
        if ok >= args_cli.settle_hold:
            return (i + 1) * DT, v
        if args_cli.settle_verbose and i % int(1.0 / DT) == 0:
            print(f"    settling t={i*DT:5.1f}s  max|dq/dt|={v:.3e} rad/s", flush=True)
    raise RuntimeError(
        f"arms never settled below {args_cli.settle_tol} rad/s within "
        f"{args_cli.settle_max_s} s (last max|dq/dt| = {v:.3e}). Every metric "
        f"downstream of an unsettled start is invalid -- see the P0.5 blocker."
    )


def moment_arm(robot, sim, jid: int, arm: str) -> float | None:
    """How far ``{arm}_link6`` moves per radian of the stepped joint, at the rest pose.

    §2.2's "settled position error < 1 mm" is a task-space bar on a joint-space step,
    so it needs a conversion, and the conversion has to be honest.

    Measured, not read off ``body_pos_w`` at spawn: that buffer holds a pre-reset pose
    until the articulation has actually been stepped, which is the same stale-readback
    trap documented for ``Camera.data.pos_w`` on 2026-08-14. Reading it early here gave
    102 mm against a true link2->link6 separation of 445 mm.

    Method: settle at ``q0 - dq``, settle at ``q0 + dq``, take the centred difference of
    the ``link6`` world position. Both endpoints are fully settled, so each carries its
    own gravity droop and the droop very largely cancels in the difference.

    Returns metres per radian, or ``None`` if the bodies are not in this articulation.
    """
    try:
        b2 = robot.body_names.index(f"{arm}_link2")
        b6 = robot.body_names.index(f"{arm}_link6")
    except ValueError:
        return None
    dq = args_cli.lever_dq
    ends = []
    q_base = robot.data.default_joint_pos.clone()
    for sign in (-1.0, +1.0):
        q = q_base.clone()
        q[0, jid] += sign * dq
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        for _ in range(int(args_cli.lever_settle_s / DT)):
            robot.set_joint_position_target(q)
            robot.write_data_to_sim()
            sim.step()
            robot.update(DT)
        ends.append(robot.data.body_pos_w[0, b6].clone())
    lever = float((ends[1] - ends[0]).norm()) / (2.0 * dq)
    sep = float((robot.data.body_pos_w[0, b6] - robot.data.body_pos_w[0, b2]).norm())
    print(f"  moment arm     {lever*1e3:.1f} mm/rad at {arm}_link6 "
          f"(centred +-{dq:g} rad, both ends settled)")
    print(f"                 pure rotation about the joint axis would give at most "
          f"{sep*1e3:.1f} mm/rad (|{arm}_link2->link6|); the excess is the downstream "
          f"joints re-drooping under the changed load, so this is the CLOSED-LOOP "
          f"sensitivity, ~10% above the kinematic moment arm")
    print(f"                 => 1 mrad at {args_cli.joint} ~ {lever:.3f} mm of EE arc")
    return lever


def crossing(rows, key, level, rising: bool) -> float | None:
    """First time ``key`` crosses ``level``, linearly interpolated. None if never."""
    for a, b in zip(rows, rows[1:]):
        lo, hi = (a[key], b[key]) if rising else (b[key], a[key])
        if lo <= level <= hi and b[key] != a[key]:
            f = (level - a[key]) / (b[key] - a[key])
            return a["t"] + f * (b["t"] - a["t"])
    return None


def analyse(mode: str, rows: list, q0: float, qd: float) -> dict:
    travel = qd - q0
    rising = travel > 0
    t10 = crossing(rows, "q", q0 + 0.10 * travel, rising)
    t90 = crossing(rows, "q", q0 + 0.90 * travel, rising)
    w = max(1, int(args_cli.settled_window_s / DT))
    tail = rows[-w:]
    q_settled = sum(r["q"] for r in tail) / len(tail)
    # "Settled error" only means anything if the thing settled. A plant still
    # travelling at the end of the run has no settled error to report, and quoting
    # one would flatter it.
    d = max(1, int(args_cli.drift_window_s / DT))
    drift = abs(rows[-1]["q"] - rows[-1 - d]["q"]) if len(rows) > d else float("nan")
    settled = drift < args_cli.drift_tol
    has_cmd = rows[0]["qdot_cmd"] == rows[0]["qdot_cmd"]   # NaN check
    sat = [r for r in rows if has_cmd and abs(r["qdot_cmd"]) >= 0.999 * BRIDGE.qdot_max]
    return {
        "mode": mode,
        "t10": t10,
        "t90": t90,
        "rise": None if (t10 is None or t90 is None) else t90 - t10,
        "reached_frac": (rows[-1]["q"] - q0) / travel,
        "settled_err_rad": qd - q_settled,
        "tail_drift_rad": drift,
        "settled": settled,
        "peak_qdot": max(abs(r["qdot_fd"]) for r in rows),
        "peak_qdot_physx": max(abs(r["qdot_physx"]) for r in rows),
        "peak_qdot_cmd": max((abs(r["qdot_cmd"]) for r in rows), default=float("nan"))
        if has_cmd else float("nan"),
        # §2.2: the bridge saturates while |q_des - q| > qdot_max / K_BRIDGE.
        "sat_exit_t": sat[-1]["t"] if sat else None,
        "sat_exit_err": abs(sat[-1]["err"]) if sat else None,
        "sat_frac": len(sat) / len(rows) if has_cmd else float("nan"),
        "q_rest": q0,
        "q_des": qd,
    }


def main() -> None:
    outdir = Path(args_cli.outdir or (Path(__file__).resolve().parents[1].parent
                                      / "p05_results" / "d2_bridge"))
    outdir.mkdir(parents=True, exist_ok=True)
    modes = list(dict.fromkeys(args_cli.modes))

    banner("STAGE 0 / D2 — deployment-bridge plant, step response")
    print(f"  deploy gains   {BRIDGE.provenance()}")
    print(f"  step           {args_cli.step:+.3f} rad on {args_cli.joint}")
    print(f"  physics        {1/DT:.1f} Hz (dt {DT:.6f} s), decimation "
          f"{args_cli.decimation} -> policy {1/(DT*args_cli.decimation):.1f} Hz")
    print(f"  deployed loop  {1/BRIDGE.control_dt:.0f} Hz "
          f"({BRIDGE.cite('control_dt')}) -- the rate mismatch this run measures")
    print(f"  modes          {modes}")
    print(f"  out            {outdir}", flush=True)

    sim = SimulationContext(SimulationCfg(dt=DT, device=args_cli.device))
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/ground", ground)
    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func("/World/light", light)

    robots = {m: build_robot(m, i) for i, m in enumerate(modes)}
    sim.reset()

    ref = robots[modes[0]]
    jid = ref.joint_names.index(args_cli.joint)
    print(f"\n  joint index    {jid} of {ref.num_joints} ({args_cli.joint})")
    arm = args_cli.joint.split("_")[0]

    for r in robots.values():
        q0 = r.data.default_joint_pos.clone()
        r.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    settle_s, rest_v = settle(robots, sim)
    print(f"  settled        {settle_s:.2f} s, max|qdot| over all robots "
          f"{rest_v:.2e} rad/s (gate {args_cli.settle_tol:g})")
    lever = moment_arm(ref, sim, jid, arm)

    # The moment-arm probe moved the reference robot. Put everything back at the
    # default pose and settle again, so q_rest is a rest pose and not a leftover.
    for r in robots.values():
        q0 = r.data.default_joint_pos.clone()
        r.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    settle_s2, rest_v2 = settle(robots, sim)
    print(f"  re-settled     {settle_s2:.2f} s, max|dq/dt| {rest_v2:.2e} rad/s "
          f"(after the moment-arm probe)")

    q_rest = {m: float(r.data.joint_pos[0, jid]) for m, r in robots.items()}
    # The commanded step is measured from the *default*, so every mode is handed the
    # identical q_des; the droop each plant settles at is part of what is measured.
    q_des = {}
    for m, r in robots.items():
        t = r.data.default_joint_pos.clone()
        t[0, jid] += args_cli.step
        q_des[m] = t
        print(f"  [{m:<9}] rest {q_rest[m]:+.6f} rad (droop "
              f"{(q_rest[m] - float(r.data.default_joint_pos[0, jid]))*1e3:+.3f} mrad)"
              f"  ->  q_des {float(t[0, jid]):+.6f}")

    if args_cli.block_at is not None:
        # A physical block, not a scripted one: PhysX stops the joint at a hard limit
        # while the bridge keeps commanding into it. That is the contact/collision case
        # the anti-windup clamp exists for, and it needs no external forcing that could
        # itself explain the result.
        for r in robots.values():
            lim = r.data.joint_pos_limits[:, jid, :].clone()
            lim[:, 1] = args_cli.block_at
            r.write_joint_position_limit_to_sim(lim.unsqueeze(1), joint_ids=[jid])
        print(f"\n  ** BLOCKED: {args_cli.joint} upper limit narrowed to "
              f"{args_cli.block_at:+.4f} rad; the step commands past it")

    terms = {}
    for m in modes:
        if m not in USES_TERM:
            continue
        cfg = BridgeEmulatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=[".*"],
            scale=1.0,
            offset=0.0,
            # The harness feeds absolute radians, not a normalised action: the §2.1
            # action box is a separate Stage-0 item and must not leak into this
            # measurement. So the +-1 raw-action bound is off here, and only here.
            clip_action=None,
            integrate_from=INTEGRATE_FROM[m],
            anti_windup=(m != "command-noaw"),
        )
        term = BridgeEmulatedJointPositionAction(cfg, _StubEnv(robots[m], sim.device, DT))
        term.reset()
        k, vmax, dt_t = term.bridge_gains
        assert abs(dt_t - DT) < 1e-12, f"term resolved dt {dt_t}, expected {DT}"
        lead = term.max_lead
        lead_s = ("off" if lead is None
                  else f"{float(lead[0, jid]):.4f} rad on {args_cli.joint} "
                       f"(per-joint {float(lead.min()):.3f}..{float(lead.max()):.3f})")
        print(f"  [{m:<9}] term K_BRIDGE={k:g} qdot_max={vmax:g} dt_sim={dt_t:g} "
              f"anti-windup {lead_s}")
        terms[m] = term

    rows = {m: [] for m in modes}
    q_prev = {m: q_rest[m] for m in modes}
    n_policy = int(round(args_cli.duration / (DT * args_cli.decimation)))
    print(f"\n  running {n_policy} policy steps "
          f"({n_policy * args_cli.decimation} physics steps, "
          f"{args_cli.duration:.1f} s)...", flush=True)
    for _ in range(n_policy):
        for m, term in terms.items():
            term.process_actions(q_des[m].clone())          # ONCE per policy step
        for _ in range(args_cli.decimation):
            cmd = {}
            for m in modes:
                if m in terms:
                    terms[m].apply_actions()                 # PER PHYSICS STEP
                    cmd[m] = (float(terms[m]._joint_pos_target[0, jid]),
                              float(terms[m].qdot_cmd[0, jid]))
                else:
                    robots[m].set_joint_position_target(q_des[m])
                    cmd[m] = (float(q_des[m][0, jid]), float("nan"))
                robots[m].write_data_to_sim()
            sim.step()
            for m in modes:
                robots[m].update(DT)
                q = float(robots[m].data.joint_pos[0, jid])
                rows[m].append({
                    "t": len(rows[m]) * DT,
                    "q": q,
                    # qdot_fd is the measurement; qdot_physx is logged beside it so the
                    # rest-velocity artefact above can be checked against real motion
                    # rather than taken on trust.
                    "qdot_fd": (q - q_prev[m]) / DT,
                    "qdot_physx": float(robots[m].data.joint_vel[0, jid]),
                    "q_cmd": cmd[m][0],
                    "qdot_cmd": cmd[m][1],
                    "err": float(q_des[m][0, jid]) - q,
                    "lead": cmd[m][0] - q,
                })
                q_prev[m] = q

    results = []
    for m in modes:
        path = outdir / f"step_{args_cli.joint}_{m}_{args_cli.physics_hz:g}hz.csv"
        with path.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[m][0]))
            wr.writeheader()
            wr.writerows(rows[m])
        print(f"  wrote {path}  ({len(rows[m])} rows)")
        results.append(analyse(m, rows[m], q_rest[m], float(q_des[m][0, jid])))

    banner("RESULTS")
    fmt = lambda v, s="{:.3f}": "n/a" if v is None else s.format(v)
    hdr = (f"{'mode':<10}{'rise10-90':>11}{'t10':>8}{'t90':>8}{'reached':>9}"
           f"{'settled?':>10}{'tail_drift':>13}{'settled_err':>14}{'peak|qdot|':>12}"
           f"{'peak|cmd|':>11}{'sat_exit_t':>12}{'sat_exit_err':>14}{'sat_frac':>10}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['mode']:<10}{fmt(r['rise']):>11}{fmt(r['t10']):>8}{fmt(r['t90']):>8}"
              f"{r['reached_frac']*100:>8.1f}%{'yes' if r['settled'] else 'NO':>10}"
              f"{r['tail_drift_rad']*1e3:>8.3f} mrad{r['settled_err_rad']*1e3:>9.3f} mrad"
              f"{r['peak_qdot']:>12.4f}{r['peak_qdot_cmd']:>11.4f}"
              f"{fmt(r['sat_exit_t']):>12}{fmt(r['sat_exit_err'], '{:.4f}'):>14}"
              f"{r['sat_frac']*100:>9.1f}%")
    print(f"\n  saturation band qdot_max/K_BRIDGE = "
          f"{BRIDGE.qdot_max/BRIDGE.k_bridge:.4f} rad — §2.2 says sat_exit_err "
          f"should equal this")
    if lever is not None:
        print(f"  1 mrad at {args_cli.joint} = {lever:.3f} mm of arc at "
              f"{arm}_link6")

    banner("PRE-REGISTERED CRITERIA (§2.2) — NOT adjusted after seeing the numbers")
    scale = lever if lever is not None else 1.0
    print("  (1) 10-90% rise times agree within 15%  -- needs leg (b); see the report")
    print("  (2) settled position error < 1 mm")
    print("  (3) peak |qdot| <= 0.15 rad/s AND actually reaches it\n")
    for r in results:
        err_mm = abs(r["settled_err_rad"]) * scale * 1e3
        if not r["settled"]:
            print(f"  [{r['mode']:<9}] (2) DID NOT SETTLE — still moving "
                  f"{r['tail_drift_rad']*1e3:.1f} mrad per "
                  f"{args_cli.drift_window_s:g} s at the end of the run; the "
                  f"{err_mm:.1f} mm figure is where it happened to be, not an "
                  f"equilibrium  FAIL")
            reaches = r["peak_qdot"] >= 0.98 * BRIDGE.qdot_max
            under = r["peak_qdot"] <= 1.02 * BRIDGE.qdot_max
            print(f"  {'':<12}(3) peak {r['peak_qdot']:.4f} rad/s "
                  f"{'<=' if under else '>'} {BRIDGE.qdot_max} and "
                  f"{'reaches' if reaches else 'does NOT reach'} it  "
                  f"{'PASS' if (reaches and under) else 'FAIL'}")
            continue
        c2 = err_mm < 1.0
        reaches = r["peak_qdot"] >= 0.98 * BRIDGE.qdot_max
        under = r["peak_qdot"] <= 1.02 * BRIDGE.qdot_max
        c3 = reaches and under
        print(f"  [{r['mode']:<9}] (2) {err_mm:9.4f} mm  {'PASS' if c2 else 'FAIL'}"
              f"    (3) peak {r['peak_qdot']:.4f} rad/s "
              f"{'<=' if under else '>'} {BRIDGE.qdot_max} and "
              f"{'reaches' if reaches else 'does NOT reach'} it  "
              f"{'PASS' if c3 else 'FAIL'}")

    summary = outdir / f"summary_{args_cli.physics_hz:g}hz.csv"
    with summary.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(results[0]))
        wr.writeheader()
        wr.writerows(results)
    print(f"\n  summary -> {summary}")


try:
    main()
except KeyboardInterrupt:
    print("\ninterrupted")
except Exception:
    traceback.print_exc()
finally:
    sys.stdout.flush()
    os._exit(0)
