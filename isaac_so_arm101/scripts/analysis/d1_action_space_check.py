"""STAGE 0 / D1 — GPU sanity run for the normalised action space (§2.1).

Assertions in a unit test only prove the arithmetic. This drives the real
``NormalisedJointPositionAction`` against a real articulation with the D2 bridge plant
active, under deliberately illegal actions, and measures what actually happened:

  * ``|a_applied|`` never exceeds 1 -- the clip is live, not decorative
  * ``q`` stays inside the soft limits every step of every env
  * the D2 anti-windup clamp stays inert (if it engages, that is reported, not hidden)

It also writes the live ``soft_joint_pos_limits`` to JSON, so
``bridge/tests/test_action_space.py`` can assert sim-vs-shared-module agreement without a
GPU. That file is a RECORDED ARTEFACT of this run, not a fixture to hand-edit.

Run::

    .venv/bin/python -u scripts/analysis/d1_action_space_check.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=100, help="policy steps")
parser.add_argument("--decimation", type=int, default=2)
parser.add_argument("--physics-hz", type=float, default=60.0)
parser.add_argument("--action-range", type=float, default=5.0,
                    help="random actions ~ U(-r, +r); 5 means 5x outside the legal box")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--settle-tol", type=float, default=1e-4)
parser.add_argument("--outdir", default=None)
parser.add_argument("--gui", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if not args_cli.gui:
    args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from isaac_so_arm101.bridge import envelope_from_soft_limits, training_envelope  # noqa: E402
from isaac_so_arm101.robots.dual_piper.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.mdp.dual_piper_normalised_action import (  # noqa: E402
    NormalisedJointPositionAction,
    NormalisedJointPositionActionCfg,
)

DT = 1.0 / args_cli.physics_hz


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


class _StubEnv:
    """What ``ActionTerm.__init__`` reads. See bridge_step_response.py for the argument."""

    def __init__(self, robot, device, physics_dt, num_envs):
        self.scene = {"robot": robot}
        self.num_envs = num_envs
        self.device = device
        self.physics_dt = physics_dt


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78, flush=True)


def main() -> None:
    outdir = Path(args_cli.outdir or (Path(__file__).resolve().parents[2]
                                      / "p05_results" / "d1_action_space"))
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args_cli.seed)

    banner("STAGE 0 / D1 — normalised action space, GPU sanity run")
    print(f"  envs {args_cli.num_envs} | {args_cli.steps} policy steps | "
          f"decimation {args_cli.decimation} | physics {1/DT:.0f} Hz")
    print(f"  actions ~ U(-{args_cli.action_range:g}, +{args_cli.action_range:g})  "
          f"-- {args_cli.action_range:g}x outside the legal box", flush=True)

    sim = SimulationContext(SimulationCfg(dt=DT, device=args_cli.device))
    scene = InteractiveScene(SceneCfg(num_envs=args_cli.num_envs, env_spacing=4.0))
    sim.reset()
    robot = scene["robot"]

    # settle, so the run starts from rest (finite-difference gate -- data.joint_vel is
    # unusable at rest, see p05_results/d2_bridge/D2_RESULTS_2026-08-24.md §8)
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    prev = robot.data.joint_pos.clone()
    for i in range(int(20.0 / DT)):
        robot.set_joint_position_target(q0)
        scene.write_data_to_sim()
        sim.step()
        scene.update(DT)
        v = float((robot.data.joint_pos - prev).abs().max()) / DT
        prev = robot.data.joint_pos.clone()
        if v < args_cli.settle_tol and i > 60:
            break
    print(f"  settled after {i*DT:.2f} s, max|dq/dt| {v:.2e} rad/s")

    term = NormalisedJointPositionAction(
        NormalisedJointPositionActionCfg(asset_name="robot", joint_names=[".*"]),
        _StubEnv(robot, sim.device, DT, args_cli.num_envs),
    )
    term.reset()
    c, s = term.envelope
    soft_lo, soft_hi = term.soft_limits
    names = [robot.joint_names[j] for j in range(robot.num_joints)]
    print(f"  term over {term.action_dim} joints; dtype {c.dtype}")

    # ---- the derived box, sim vs shared module -----------------------------
    banner("c and s, derived from the LIVE articulation")
    print(f"{'joint':<16}{'soft_lo':>11}{'soft_hi':>11}{'c':>11}{'s':>11}"
          f"{'|c-urdf|':>11}{'|s-urdf|':>11}")
    urdf = {arm: training_envelope(arm) for arm in ("left", "right")}
    worst_c = worst_s = 0.0
    for j, n in enumerate(names):
        arm, jn = n.split("_", 1)
        e = urdf[arm]
        k = e.index(n)
        dc = abs(float(c[0, j]) - e.c[k])
        ds = abs(float(s[0, j]) - e.s[k])
        worst_c, worst_s = max(worst_c, dc), max(worst_s, ds)
        print(f"{n:<16}{float(soft_lo[0,j]):>11.6f}{float(soft_hi[0,j]):>11.6f}"
              f"{float(c[0,j]):>11.6f}{float(s[0,j]):>11.6f}{dc:>11.2e}{ds:>11.2e}")
    print(f"\n  worst sim-vs-URDF disagreement: c {worst_c:.3e}, s {worst_s:.3e} rad")
    # The sim stores these in float32. Rounding the float64 URDF derivation to float32
    # should reproduce the sim value EXACTLY -- which is a far stronger statement than
    # "they agree to 3e-7", and is the tightest true claim available.
    import numpy as np
    worst32 = 0.0
    for j, n in enumerate(names):
        arm, _ = n.split("_", 1)
        e = urdf[arm]; k = e.index(n)
        worst32 = max(worst32,
                      abs(float(c[0, j]) - float(np.float32(e.c[k]))),
                      abs(float(s[0, j]) - float(np.float32(e.s[k]))))
    print(f"  after rounding the URDF derivation to float32: worst {worst32:.3e} rad "
          f"({'BIT-EXACT' if worst32 == 0.0 else 'NOT bit-exact'})")
    # Decompose that residue. Two candidates: the URDF->USD conversion changed the HARD
    # limits, or Isaac Lab's soft-limit arithmetic runs in float32 and rounds at each
    # step where the shared module works in float64 and rounds once.
    sim_hard = robot.data.joint_pos_limits[0]
    dh = max(abs(float(sim_hard[j, 0]) - urdf[n.split('_',1)[0]].hard_lo[urdf[n.split('_',1)[0]].index(n)])
             for j, n in enumerate(names))
    dh = max(dh, max(abs(float(sim_hard[j, 1]) - urdf[n.split('_',1)[0]].hard_hi[urdf[n.split('_',1)[0]].index(n)])
                     for j, n in enumerate(names)))
    print(f"    (a) sim HARD limits vs URDF hard limits:      {dh:.3e} rad")
    mean32 = (sim_hard[:, 0] + sim_hard[:, 1]) / 2
    rng32 = sim_hard[:, 1] - sim_hard[:, 0]
    f = urdf["right"].factor
    lo32 = mean32 - 0.5 * rng32 * f
    hi32 = mean32 + 0.5 * rng32 * f
    d32 = max(float((lo32 - soft_lo[0]).abs().max()), float((hi32 - soft_hi[0]).abs().max()))
    print(f"    (b) Isaac's formula re-run in float32 on the sim's own hard limits: "
          f"{d32:.3e} rad ({'BIT-EXACT' if d32 == 0.0 else 'not exact'})")

    # record for the no-GPU test
    rec = {
        "recorded": "d1_action_space_check.py",
        "num_envs": args_cli.num_envs,
        "dtype": str(c.dtype),
        "joint_names": names,
        "soft_joint_pos_limits": robot.data.soft_joint_pos_limits[0].tolist(),
    }
    (outdir / "sim_soft_joint_pos_limits.json").write_text(json.dumps(rec, indent=2))
    print(f"  recorded -> {outdir/'sim_soft_joint_pos_limits.json'}")

    # ---- the run -----------------------------------------------------------
    banner(f"driving U(-{args_cli.action_range:g}, {args_cli.action_range:g}) actions")
    cap = term.max_lead
    max_a = 0.0
    max_lead = 0.0
    lead_pj = torch.zeros_like(c)          # per-joint worst lead
    lo_v = torch.zeros_like(soft_lo)      # per-joint worst excursion below soft_lo
    hi_v = torch.zeros_like(soft_hi)      # ... and above soft_hi
    hard_lo = robot.data.joint_pos_limits[0, :, 0].unsqueeze(0)
    hard_hi = robot.data.joint_pos_limits[0, :, 1].unsqueeze(0)
    hard_v = 0.0
    clamp_steps = 0
    for _ in range(args_cli.steps):
        a = (torch.rand(args_cli.num_envs, term.action_dim, device=sim.device) * 2 - 1) \
            * args_cli.action_range
        term.process_actions(a)
        max_a = max(max_a, float(term.raw_actions.abs().max()))
        for _ in range(args_cli.decimation):
            term.apply_actions()
            scene.write_data_to_sim()
            sim.step()
            scene.update(DT)
            q = robot.data.joint_pos
            lead = (term.q_cmd - q).abs()
            max_lead = max(max_lead, float(lead.max()))
            lead_pj = torch.maximum(lead_pj, lead.amax(0, keepdim=True))
            if cap is not None:
                clamp_steps += int((lead >= cap - 1e-7).any())
            lo_v = torch.maximum(lo_v, (soft_lo - q).amax(0, keepdim=True).clamp_min(0))
            hi_v = torch.maximum(hi_v, (q - soft_hi).amax(0, keepdim=True).clamp_min(0))
            hard_v = max(hard_v, float((hard_lo - q).clamp_min(0).max()),
                         float((q - hard_hi).clamp_min(0).max()))

    banner("RESULTS")
    n_phys = args_cli.steps * args_cli.decimation
    print(f"  max |a_applied|            {max_a:.10f}   (bar 1 + 1e-6)  "
          f"{'PASS' if max_a <= 1 + 1e-6 else 'FAIL'}")
    print(f"  max excursion below soft_lo {float(lo_v.max())*1e3:>9.4f} mrad")
    print(f"  max excursion above soft_hi {float(hi_v.max())*1e3:>9.4f} mrad")
    j_lo, j_hi = int(lo_v.argmax()), int(hi_v.argmax())
    print(f"    worst joints: below {names[j_lo]}, above {names[j_hi]}")
    print(f"  max excursion beyond HARD limits {hard_v*1e3:.4f} mrad "
          f"(PhysX enforces these)")
    print(f"\n  anti-windup cap (per joint) {float(cap.min()):.4f} .. {float(cap.max()):.4f} rad")
    print(f"  max |q_cmd - q_meas| reached {max_lead:.4f} rad")
    print(f"  clamp engaged on {clamp_steps}/{n_phys} physics steps "
          f"({100*clamp_steps/n_phys:.1f}%)  -> "
          f"{'INERT' if clamp_steps == 0 else 'ENGAGED (informative, not a failure)'}")
    print(f"  per-joint headroom (cap / worst lead on THAT joint):")
    ratios = (cap[0:1] / lead_pj.clamp_min(1e-12)).squeeze(0)
    order = ratios.argsort()
    for j in order[:4].tolist():
        print(f"    {names[int(j)]:<16} lead {float(lead_pj[0,int(j)]):.4f}  cap "
              f"{float(cap[0,int(j)]):.4f}  -> {float(ratios[int(j)]):>6.2f}x")
    print(f"    tightest joint-wise headroom {float(ratios.min()):.2f}x "
          f"(comparing the global min cap to the global max lead would have said "
          f"{float(cap.min())/max(max_lead,1e-12):.2f}x, but they are different joints)")


try:
    main()
except KeyboardInterrupt:
    print("\ninterrupted")
except Exception:
    traceback.print_exc()
finally:
    sys.stdout.flush()
    os._exit(0)
