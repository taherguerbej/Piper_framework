"""Bounded CPU geometry audit and PyBullet position-actuator smoke (no hardware).

Run --prepare first; it fixes fixtures and source hashes without stepping physics.
Run --run on that directory once. Failed trials are retained, never overwritten.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
import jax
import jax.numpy as jnp
from scipy.spatial.transform import Rotation
from oscbf.dual_arm.ap_coupled import (CoupledExecutor, Nominal, Phase, PositionBridge,
                                      Rows, contract, piper_filter, stack_rows)
from oscbf.dual_arm.ap_isaac_bridge import range_rows, FrozenV5RSource, validate_range_target

ROOT = Path(__file__).resolve().parents[2]
ISAAC = ROOT.parent/'isaac_so_arm101'
URDF = ISAAC/'src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf'
POLICY = ISAAC/'logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/exported/policy.pt'
DT = 1/60


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))+'\n')


def hashes():
    paths = [Path(__file__), URDF, POLICY, ROOT/'AP_EXECUTION_CONTRACT_v1.md']
    paths += [ROOT/'oscbf/dual_arm'/f for f in ('ap_coupled.py', 'ap_isaac_bridge.py', 'ap_execution_v1.json', 'dual_config.py', 'filter_diag.py', 'v5r_deploy.py')]
    paths += list((ROOT/'oscbf/core').glob('*.py'))
    paths += list((ROOT/'oscbf/assets/piper').rglob('*'))
    paths += list((URDF.parent.parent/'piper_description/meshes').glob('*'))
    paths += list((ISAAC/'src/isaac_so_arm101/bridge').glob('*.py'))
    paths += [ISAAC/'scripts/rsl_rl'/f for f in ('ap1_osc.py', 'ap1_common.py', 'v5s_student_adapter.py')]
    for package in ('cbfpy', 'qpax'):
        paths += list(Path(importlib.import_module(package).__file__).parent.rglob('*.py'))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def camera_transform():
    root = ET.parse(URDF).getroot()
    by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
    link, chain = 'left_zed_left_camera_frame_optical', []
    while link != 'left_link6':
        joint = by_child[link]
        assert joint.get('type') == 'fixed'
        origin = joint.find('origin')
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        T[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        chain.append(T); link = joint.find('parent').get('link')
    T = np.eye(4)
    for part in reversed(chain): T = T @ part
    return T


def geometry_functions(filt, offsets):
    optical = jnp.asarray(camera_transform())
    def camera(q):
        return (filt.cfg.left.joint_to_world_transforms(q[:6])[-1] @ optical)[:3, 3]+jnp.asarray(offsets[0])
    return jax.jit(filt.cfg.h_1), jax.jit(jax.jacfwd(filt.cfg.h_1)), jax.jit(camera), jax.jit(jax.jacfwd(camera))


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    filt, lo, hi, offsets = piper_filter()
    H, DH, camera, DC = geometry_functions(filt, offsets)
    # Fixed seed, purely static geometry search. No recovery outcomes or physics.
    rng = np.random.default_rng(20260910)
    candidates = rng.uniform(lo, hi, (8192, 12))
    values = np.asarray(jax.jit(jax.vmap(filt.cfg.h_1))(jnp.array(candidates)))
    safe = np.where(values.min(1) > .002)[0]
    near = min(safe, key=lambda i: values[i, -289:].min())
    far = max(safe, key=lambda i: values[i, -289:].min())
    inter, free = candidates[near].copy(), candidates[far].copy()
    row = len(values[near])-289 + np.argmin(values[near, -289:])
    grad = np.asarray(DH(inter))[row, :6]
    approach = -.12*grad/np.max(abs(grad))
    wall = None
    for i in safe:
        trial = candidates[i].copy(); trial[0] = hi[0]-.0005
        if np.asarray(H(trial)).min() > .00049 and np.asarray(H(trial))[-289:].min() > .10:
            wall = trial; break
    if wall is None: raise RuntimeError('No static joint wall fixture')
    fixtures = []
    for name, q, u, weights in [
        ('free', free, np.array([.025, 0, 0, 0, 0, 0]), [1, 1]),
        ('inter_arm_equal', inter, approach, [1, 1]),
        ('inter_arm_left10', inter, approach, [10, 1]),
        ('right_limited', inter, approach, [10, 1]),
        ('joint_wall', wall, np.array([.08, 0, 0, 0, 0, 0]), [10, 1]),
        ('handover_and_view_loss', free, np.array([.025, 0, 0, 0, 0, 0]), [10, 1]),
    ]:
        fixtures.append(dict(name=name, q=q, left_velocity=u, weights=weights, ticks=120,
                             target=np.asarray(camera(q))+np.array([0, 0, .4]), initial_range=.4))
    single = ET.parse(ROOT/'oscbf/assets/piper/piper.urdf').getroot()
    dual = ET.parse(URDF).getroot()
    differences = []
    for arm in ('left', 'right'):
        for k in range(1, 7):
            a, b = single.find(f"joint[@name='joint{k}']"), dual.find(f"joint[@name='{arm}_joint{k}']")
            for element, attr, default in [('origin', 'xyz', '0 0 0'), ('origin', 'rpy', '0 0 0'), ('axis', 'xyz', '0 0 1')]:
                delta = np.max(abs(np.fromstring(a.find(element).get(attr, default), sep=' ')-np.fromstring(b.find(element).get(attr, default), sep=' ')))
                if delta > 1e-12: differences.append(dict(joint=f'{arm}_{k}', field=attr, max_difference=float(delta)))
    errors = []
    for q in (free, inter, wall):
        step = 1e-6
        finite = np.stack([(np.asarray(H(q+step*np.eye(12)[k]))-np.asarray(H(q-step*np.eye(12)[k])))/(2*step) for k in range(12)], axis=1)
        errors.append(float(np.max(abs(np.asarray(DH(q))-finite))))
    assert not differences, differences
    assert max(errors) < 1e-6, errors
    dump(out/'fixtures.json', fixtures)
    dump(out/'geometry_audit.json', dict(candidate_seed=20260910, candidates=8192, static_safe_candidates=len(safe),
        origin_axis_differences=differences, barrier_gradient_max_errors=errors, base_offsets=offsets,
        optical_transform_link6=camera_transform(), dense_spheres_per_arm=17, inter_arm_pairs=289,
        fixture_initial_min_barriers={x['name']:float(np.asarray(H(x['q'])).min()) for x in fixtures},
        coverage='Hand-fit sphere proxy; Isaac camera is present only on left, proxy includes camera on both. No carried-object coverage; no full mesh enclosure proof.'))
    dump(out/'manifest.json', dict(prepared_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        source_hashes=hashes(), fixtures_sha256=hashlib.sha256((out/'fixtures.json').read_bytes()).hexdigest(),
        contract=contract(), plant=dict(backend='PyBullet DIRECT', asset=str(URDF), physics_dt=DT,
            gravity=[0,0,-9.81], motor_force=100, position_gain=.3, velocity_gain=1., max_ticks=120),
        interpretation='Deterministic controller fixtures; no AP success or physical certification. Reacher estimate is explicit synthetic diagnostic.'))
    print('Prepared', out, 'gradient errors', errors, flush=True)


class BulletPlant:
    def __init__(self, q):
        import pybullet as p
        self.p = p
        self.client = p.connect(p.DIRECT)
        p.setTimeStep(DT); p.setGravity(0,0,-9.81)
        self.body = p.loadURDF(str(URDF), useFixedBase=True, flags=p.URDF_USE_SELF_COLLISION)
        info = [p.getJointInfo(self.body, i) for i in range(p.getNumJoints(self.body))]
        joints = {x[1].decode():x[0] for x in info}
        self.ids = [joints[f'{arm}_joint{k}'] for arm in ('left','right') for k in range(1,7)]
        self.links = [{x[0] for x in info if x[12].decode().startswith(arm+'_')} for arm in ('left','right')]
        for i in range(p.getNumJoints(self.body)):
            if info[i][2] != p.JOINT_FIXED:
                p.setJointMotorControl2(self.body,i,p.POSITION_CONTROL,targetPosition=0,force=100)
        for i,v in zip(self.ids,q): p.resetJointState(self.body,i,v)
        self.written = None
        self.write(q)
    def read(self):
        s = self.p.getJointStates(self.body,self.ids)
        return np.array([x[0] for x in s]), np.array([x[1] for x in s])
    def write(self, target):
        self.p.setJointMotorControlArray(self.body,self.ids,self.p.POSITION_CONTROL,
            targetPositions=target.tolist(), forces=[100.]*12, positionGains=[.3]*12, velocityGains=[1.]*12)
        self.written = target.copy()  # API command buffer; measured response is read separately
        return self.written.copy()
    def inter_surface_distance(self):
        points = self.p.getClosestPoints(self.body,self.body,1.)
        distances = [x[8] for x in points if x[3] in self.links[0] and x[4] in self.links[1]]
        return min(distances) if distances else 1.
    def fk_error(self, filt, offsets, q):
        errors=[]
        for arm in range(2):
            transforms=np.asarray(filt.cfg.left.joint_to_world_transforms(jnp.array(q[arm*6:arm*6+6])))
            for k,i in enumerate(self.ids[arm*6:arm*6+6]):
                pos=self.p.getLinkState(self.body,i,computeForwardKinematics=True)[4]
                errors.append(np.linalg.norm(np.asarray(pos)-transforms[k,:3,3]-offsets[arm]))
        return float(max(errors))
    def close(self): self.p.disconnect(self.client)


def run(out, only=None, fault_tick=None):
    manifest=json.loads((out/'manifest.json').read_text())
    if manifest['source_hashes'] != hashes(): raise RuntimeError('Source changed after preparation; prepare a NEW directory')
    if manifest['fixtures_sha256'] != hashlib.sha256((out/'fixtures.json').read_bytes()).hexdigest():
        raise RuntimeError('Fixtures changed')
    resultdir=out/'results'; resultdir.mkdir(exist_ok=False)
    fixtures=json.loads((out/'fixtures.json').read_text())
    if only is not None:
        fixtures=[fixture for fixture in fixtures if fixture['name']==only]
        if not fixtures: raise ValueError(f'Unknown registered fixture: {only}')
    if fault_tick is not None and (only is None or not 0 <= fault_tick < fixtures[0]['ticks']):
        raise ValueError('Fault injection requires one selected fixture and a tick within its registered limit')
    import torch
    dump(resultdir/'execution_runtime.json', dict(selected_fixtures=[f['name'] for f in fixtures],
        torch_intraop_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
        physics_dt=DT, injected_stale_state_tick=fault_tick))
    filters={w:piper_filter((w,1)) for w in (1,10)}
    reports=[]
    for fixture in fixtures:
        name=fixture['name']; f,lo,hi,offsets=filters[fixture['weights'][0]]
        H,DH,camera,DC=geometry_functions(f,offsets)
        q=np.array(fixture['q']); plant=BulletPlant(q)
        records=[]; fault=None; fk_error=plant.fk_error(f,offsets,q)
        now=0.
        e=CoupledExecutor(f,PositionBridge(plant.write,lo,hi,
            state_reader=lambda:(plant.read()[0], now))); e.reset(q)
        f.warmup(q)
        camera(q).block_until_ready()
        DC(q).block_until_ready()
        source=FrozenV5RSource(f.cfg.right,offsets[1],POLICY,
            lambda i,q,t:(np.array([.4,-.15,.35]),0.,1.)) if name=='handover_and_view_loss' else None
        try:
            if fk_error>1e-6: raise RuntimeError(f'Plant FK disagrees with filter: {fk_error}')
            if np.asarray(H(q)).min()<0: raise RuntimeError('Unsafe modeled initial state')
            for k in range(fixture['ticks']):
                callback_started=time.perf_counter()
                now=k*DT; q,qd=plant.read()
                phase=e.phase; accepted=False; view_valid=True; right=None
                if source is not None:
                    if k<20: phase=Phase.ACQUIRE
                    elif k<40: phase=Phase.PARTIAL
                    if k==40: accepted=True
                    if 40<=k<80: right=source(0,q,now)
                    if k>=80: view_valid=False
                left=Nominal(np.array(fixture['left_velocity']), now,phase.value)
                extra=range_rows(np.asarray(camera(q)),np.array(fixture['target']),np.asarray(DC(q))[:,:6],fixture['initial_range'])
                if name=='right_limited':
                    G=np.zeros((12,12)); G[:6,6:]=np.eye(6); G[6:,6:]=-np.eye(6)
                    extra=stack_rows(extra,Rows(G,np.full(12,.001),('right_diagnostic_limit',)*12))
                state_time=now-10 if k==fault_tick else now
                row=e.tick(q,state_time,now,left=left,right=right,phase=phase,accepted=accepted,view_valid=view_valid,extra=extra,
                    target_validator=lambda target:validate_range_target(range_rows(np.asarray(camera(target)),
                        np.array(fixture['target']),np.asarray(DC(target))[:,:6],fixture['initial_range'])))
                row['physics_callback_seconds']=time.perf_counter()-callback_started
                plant.p.stepSimulation()
                after,velocity=plant.read(); barriers=np.asarray(H(after))
                row.update(tick=k,physics_time=now,measured_after=after,measured_velocity=velocity,
                    camera_velocity_nominal=np.asarray(DC(q))@row['nominal'],
                    camera_velocity_filtered=np.asarray(DC(q))@row['bridge_velocity'],
                    camera_velocity_measured=np.asarray(DC(q))@velocity,
                    model_min_barrier=float(barriers.min()),model_inter_clearance=float(barriers[-289:].min()),
                    surface_distance=plant.inter_surface_distance(), range=float(np.linalg.norm(np.asarray(camera(after))-fixture['target'])),
                    actual_command=plant.written.copy(),tracking_error=after-row['applied_target'])
                records.append(row)
                if barriers.min() < -1e-6: raise RuntimeError('Measured plant left modeled admissible set')
                if row['surface_distance'] < -1e-6: raise RuntimeError('Simulator inter-arm penetration')
                if not .95*fixture['initial_range']-1e-6 <= row['range'] <= 1.05*fixture['initial_range']+1e-6:
                    raise RuntimeError('Measured plant left modeled range band')
            assert f.calls>=len(records)
        except Exception as exc:
            fault=f'{type(exc).__name__}: {exc}'
            e.bridge.stop(plant.read()[0])
            stop_trace=[]
            # Registered v1.1 stop observation: fixed measured-position target,
            # at most 20 extra physics ticks, no policy or recovery commands.
            for stop_tick in range(20):
                plant.p.stepSimulation()
                stopped, speed=plant.read()
                stop_trace.append(dict(tick=stop_tick,q=stopped,velocity=speed,
                    min_barrier=float(np.asarray(H(stopped)).min()),surface_distance=plant.inter_surface_distance(),
                    range=float(np.linalg.norm(np.asarray(camera(stopped))-fixture['target']))))
                last=stop_trace[-1]
                if (last['min_barrier'] < -1e-6 or last['surface_distance'] < -1e-6
                        or not .95*fixture['initial_range']-1e-6 <= last['range'] <= 1.05*fixture['initial_range']+1e-6):
                    break
            dump(resultdir/f'{name}_fault.json',dict(reason=fault,stop_target=plant.written,stop_observation=stop_trace,
                injected_stale_state_tick=fault_tick,latched_fault=e.fault))
        finally:
            plant.close()
        # Keep full constraint matrices, duals, actual target and measured response.
        if records:
            numeric={key:np.array([r[key] for r in records]) for key in records[0] if key not in ('sources','active','phase')}
            np.savez_compressed(resultdir/f'{name}.npz',**numeric)
            dump(resultdir/f'{name}_events.json',[{k:r[k] for k in ('tick','phase','sources','active')} for r in records])
        report=dict(name=name, weights=fixture['weights'],ticks=len(records),fault=fault,plant_fk_max_error=fk_error)
        if records:
            report.update(min_barrier=min(r['model_min_barrier'] for r in records),
                min_inter_clearance=min(r['model_inter_clearance'] for r in records),
                min_surface_distance=min(r['surface_distance'] for r in records),
                max_qp_residual=max(float(np.max(r['residual'])) for r in records),
                max_applied_residual=max(float(np.max(r['G']@r['bridge_velocity']-r['h'])) for r in records),
                min_target_barrier=min(r['target_min_barrier'] for r in records),
                max_solver_rows=max(r['solver_rows'] for r in records),
                max_tracking_error=max(float(np.max(abs(r['tracking_error']))) for r in records),
                max_measured_velocity=max(float(np.max(abs(r['measured_velocity']))) for r in records),
                mean_left_velocity_error=float(np.mean([np.linalg.norm(r['filtered'][:6]-r['nominal'][:6]) for r in records])),
                mean_right_correction=float(np.mean([np.linalg.norm(r['filtered'][6:]-r['nominal'][6:]) for r in records])),
                mean_camera_velocity_error=float(np.mean([np.linalg.norm(r['camera_velocity_filtered']-r['camera_velocity_nominal']) for r in records])),
                first_left_error=float(np.linalg.norm(records[0]['filtered'][:6]-records[0]['nominal'][:6])),
                first_right_correction=float(np.linalg.norm(records[0]['filtered'][6:]-records[0]['nominal'][6:])),
                first_active=records[0]['active'],inter_active_ticks=sum(
                    'inter_arm' in r['active'] or 'target_inter_arm' in r['active'] for r in records),
                right_displacement=float(np.linalg.norm(records[-1]['measured_after'][6:]-fixture['q'][6:])),
                range_min=min(r['range'] for r in records),range_max=max(r['range'] for r in records),
                solver_latency_first=records[0]['latency_seconds'],
                solver_latency_median=float(np.median([r['latency_seconds'] for r in records[1:]])) if len(records)>1 else None,
                callback_latency_median=float(np.median([r['physics_callback_seconds'] for r in records[1:]])) if len(records)>1 else None,
                callback_latency_p99=float(np.percentile([r['physics_callback_seconds'] for r in records],99)),
                source_transitions=[(r['tick'],r['sources']) for i,r in enumerate(records) if i==0 or r['sources']!=records[i-1]['sources']])
        reports.append(report); dump(resultdir/'summary.json',reports)
        print(json.dumps(report),flush=True)
    print('Saved',resultdir,flush=True)


if __name__=='__main__':
    jax.config.update('jax_enable_x64',True)
    parser=argparse.ArgumentParser(); parser.add_argument('--prepare',action='store_true'); parser.add_argument('--run',action='store_true')
    parser.add_argument('--only', help='Run just this already registered fixture; never changes its contents')
    parser.add_argument('--cpu-threads', type=int, default=None,
                        help='PyTorch intra-op threads in this standalone worker only (default: inherit)')
    parser.add_argument('--fault-tick', type=int, default=None,
                        help='Inject a stale-state fault at this tick in the selected fixture')
    parser.add_argument('out',type=Path); args=parser.parse_args()
    if args.prepare == args.run: parser.error('Choose exactly one of --prepare and --run')
    if args.cpu_threads is not None:
        if args.cpu_threads < 1: parser.error('--cpu-threads must be positive')
        import torch
        torch.set_num_threads(args.cpu_threads)
    if args.prepare: prepare(args.out)
    else: run(args.out, only=args.only, fault_tick=args.fault_tick)
