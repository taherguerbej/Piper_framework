"""Bounded Isaac coupled-yield demo. Separate CPU worker; no dependency installs.

Standalone fixture experiment, not the AP memory-driver launcher or a real-time claim.
Physics advances only after a checked CPU response and actuator-target readback.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
ISAAC = ROOT.parent / "isaac_so_arm101"
FIXTURES = ROOT / "artifacts/ap_coupled_v1_1_2026-09-12_trial06/fixtures.json"


def fixture():
    return next(x for x in json.loads(FIXTURES.read_text()) if x['name'] == 'inter_arm_left10')


def worker():
    # Keep stdout exclusively for the line-delimited protocol.
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        from oscbf.dual_arm.ap_coupled import CoupledExecutor, PositionBridge, Nominal, piper_filter
        from oscbf.dual_arm.ap_coupled_smoke import geometry_functions, hashes
        from oscbf.dual_arm.ap_isaac_bridge import range_rows, validate_range_target
        fx = fixture()
        filt, lo, hi, offsets = piper_filter((10, 1))
        H, _, camera, DC = geometry_functions(filt, offsets)
        filt.warmup(np.array(fx['q']))
        executor = None
        pending = None
        count = 0
        def ranges(q):
            return range_rows(np.asarray(camera(q)), np.array(fx['target']),
                              np.asarray(DC(q))[:, :6], fx['initial_range'])
    print(json.dumps({'ready': True, 'fixture': fx, 'hashes': hashes()}), flush=True)
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                msg = json.loads(line)
                q = np.asarray(msg['q'], dtype=float)
                if q.shape != (12,) or not np.isfinite(q).all():
                    raise ValueError('Invalid measured pose')
                if pending is not None and not np.array_equal(np.asarray(msg['ack']), pending):
                    raise ValueError('Previous actual target acknowledgement mismatch')
                hmin = float(filt.check_state(q))
                validate_range_target(ranges(q))
                if executor is None:
                    # Conservative scalar lead capped by actual actuator effort/stiffness.
                    lead = min(.05, float(msg['max_lead']))
                    executor = CoupledExecutor(filt, PositionBridge(lambda target: target.copy(), lo, hi,
                        max_lead=lead, target_representation=lambda x: x.astype(np.float32).astype(float)))
                    executor.reset(q)
                    expected = np.stack([np.asarray(robot.joint_to_world_transforms(q[start:start+6]))[-1,:3,3]+offset
                                         for robot, start, offset in ((filt.cfg.left,0,offsets[0]),(filt.cfg.right,6,offsets[1]))])
                    if np.max(np.abs(expected - np.asarray(msg['link6']))) > 1e-5:
                        raise ValueError('Isaac/filter link6 FK mismatch')
                if msg.get('check_only'):
                    reply = {'checked': True, 'model_min': hmin, 'inter_margin': float(np.asarray(H(q))[-289:].min())}
                else:
                    if count >= 120:
                        raise ValueError('120-tick bound exceeded')
                    row = executor.tick(q, count/60, count/60,
                        left=Nominal(np.array(fx['left_velocity']), count/60, 'acquisition'),
                        extra=ranges(q), target_validator=lambda target: validate_range_target(ranges(target)))
                    pending = row['applied_target']
                    reply = {key: np.asarray(row[key]).tolist() for key in
                             ('applied_target', 'nominal', 'filtered', 'bridge_velocity', 'yielding', 'hold_reference')}
                    reply.update(tick=count, model_min=hmin, inter_margin=float(np.asarray(H(q))[-289:].min()),
                                 active=list(row['active']), solver_seconds=row['latency_seconds'])
                    count += 1
            print(json.dumps(reply), flush=True)
        except Exception as exc:
            print(json.dumps({'fault': f'{type(exc).__name__}: {exc}'}), flush=True)
            return 1
    return 0


class FilterProcess:
    def __init__(self, python, out):
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env.update(JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1')
        self.log = (out / 'worker.log').open('w')
        self.proc = subprocess.Popen([python, '-u', '-m', 'oscbf.dual_arm.ap_live_yield', '--worker'],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True)

    def receive(self):
        if not select.select([self.proc.stdout], [], [], 60)[0]:
            raise RuntimeError('CPU worker timeout; physics remains paused')
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('CPU worker exited; inspect worker.log')
        reply = json.loads(line)
        if 'fault' in reply:
            raise RuntimeError(reply['fault'])
        return reply

    def request(self, msg):
        self.proc.stdin.write(json.dumps(msg)+'\n')
        self.proc.stdin.flush()
        return self.receive()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def live():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--worker-python', default='/mnt/data/miniconda3/envs/oscbf/bin/python')
    parser.add_argument('--slow', type=float, default=4)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.slow <= 0:
        parser.error('--slow must be positive')
    args.outdir.mkdir(parents=True, exist_ok=False)
    cpu = FilterProcess(args.worker_python, args.outdir)
    launcher = None
    try:
        ready = cpu.receive()
        (args.outdir/'manifest.json').write_text(json.dumps(ready, indent=2)+'\n')
        launcher = AppLauncher(args)
        import numpy as np
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.utils import configclass
        sys.path.insert(0, str(ISAAC/'src'))
        from isaac_so_arm101.robots.dual_piper.dual_piper import DUAL_PIPER_CFG

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path='/World/ground', spawn=sim_utils.GroundPlaneCfg())
            light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=2500))
            robot = DUAL_PIPER_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')

        names = [f'{arm}_joint{i}' for arm in ('left','right') for i in range(1,7)]
        fx = ready['fixture']
        cfg = SceneCfg(num_envs=1, env_spacing=2.5)
        cfg.robot.init_state.joint_pos = dict(zip(names, fx['q']))
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/60, device=args.device))
        scene = InteractiveScene(cfg)
        sim.set_camera_view(eye=(1.2,1.0,.95), target=(.15,0,.35))
        sim.reset()
        robot = scene['robot']
        ids = [robot.joint_names.index(n) for n in names]
        body_ids = [robot.body_names.index(n) for n in ('left_link6','right_link6')]
        pose = robot.data.default_joint_pos.clone()
        pose[:,ids] = torch.tensor(fx['q'], device=sim.device)
        robot.write_joint_state_to_sim(pose, torch.zeros_like(pose))
        robot.set_joint_position_target(pose)
        scene.write_data_to_sim()
        scene.update(1/60)
        stiffness = robot.data.joint_stiffness[0,ids]
        effort = robot.data.joint_effort_limits[0,ids]
        max_lead = float(torch.min(effort/stiffness).item())
        if not np.isfinite(max_lead) or max_lead <= 0:
            raise RuntimeError('Invalid actuator lead bound')
        ack = None
        fault = None
        steps = 0
        def message():
            return dict(q=robot.data.joint_pos[0,ids].cpu().tolist(), ack=ack, max_lead=max_lead,
                        link6=(robot.data.body_pos_w[0,body_ids]-scene.env_origins[0]).cpu().tolist())
        with (args.outdir/'trace.jsonl').open('w') as trace:
            try:
                print('[coupled] Fixed close pair; weights L:R=10:1; right nominal HOLD; 120 physics ticks.', flush=True)
                for k in range(120):
                    if not launcher.app.is_running():
                        raise RuntimeError('Viewer closed before completion')
                    msg = message()
                    row = cpu.request(msg)
                    target = torch.tensor([row['applied_target']], dtype=pose.dtype, device=sim.device)
                    robot.set_joint_position_target(target, joint_ids=ids)
                    ack = robot.data.joint_pos_target[0,ids].cpu().tolist()
                    if not np.array_equal(ack, row['applied_target']):
                        raise RuntimeError('Isaac target readback mismatch; physics paused')
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(1/60)
                    steps += 1
                    row.update(measured_before=msg['q'], measured_after=robot.data.joint_pos[0,ids].cpu().tolist(), ack=ack)
                    trace.write(json.dumps(row)+'\n'); trace.flush()
                    if k % 10 == 0:
                        correction = np.max(np.abs(np.array(row['filtered'])[6:]-np.array(row['nominal'])[6:]))
                        print(f"[coupled] tick={k:03d} inter_h={row['inter_margin']:.6f} m right_correction={correction:.6f} rad/s yielding={row['yielding'][1]}", flush=True)
                    time.sleep(args.slow/60)
                final_check = cpu.request(dict(message(), check_only=True))
            except Exception as exc:
                fault = str(exc)
                final_check = None
                # This offline demo halts physics; it makes no physical-stop claim.
                print(f'[coupled FAULT] {fault}. Physics halted.', flush=True)
        (args.outdir/'summary.json').write_text(json.dumps(dict(steps=steps, fault=fault,
            final_check=final_check, max_lead=min(.05,max_lead), weights=[10,1],
            scope='Standalone scripted fixture; sampled-state checks; no AP recovery or real-time qualification'), indent=2)+'\n')
        print('[coupled] Physics paused. Inspect the scene; close the viewer to exit.', flush=True)
        if not args.headless:
            while launcher.app.is_running():
                sim.render()
                time.sleep(.03)
        return int(fault is not None)
    finally:
        cpu.close()
        if launcher is not None:
            launcher.app.close()


if __name__ == '__main__':
    raise SystemExit(worker() if '--worker' in sys.argv else live())
