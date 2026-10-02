"""Exercise the physics-step command owner without importing SimulationApp."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from oscbf.dual_arm.ap_coupled import FilterFailure, Phase, Rows, StrictCoupledFilter
from oscbf.dual_arm.ap_isaac_bridge import IsaacCoupledAdapter, range_rows, FrozenV5RSource
from oscbf.dual_arm.tests.test_ap_coupled import LinearConfig


class Articulation:
    device = 'cpu'
    def __init__(self, n, dtype):
        q = torch.zeros((n, 12), dtype=dtype); q[:, 6] = 1
        self.data = SimpleNamespace(joint_pos=q, joint_pos_target=q.clone())
        self.writes = []
    def find_joints(self, names, preserve_order):
        return list(range(12)), names
    def set_joint_position_target(self, value, joint_ids, env_ids):
        self.writes.append((env_ids.clone(), value.clone()))
        self.data.joint_pos_target[env_ids[:, None], torch.tensor(joint_ids)[None]] = value


def make_adapter(dtype=torch.float32):
    asset = Articulation(4, dtype)
    term = SimpleNamespace(bridge_gains=(5., .15, 1/60), processed_actions=torch.zeros((4, 6), dtype=dtype))
    def forbidden(): raise AssertionError('legacy actuator writer ran')
    manager = SimpleNamespace(get_term=lambda name: term, process_action=lambda a: setattr(term, 'processed_actions', a),
                              apply_action=forbidden, reset=lambda ids=None: {})
    env = SimpleNamespace(scene={'robot': asset}, action_manager=manager, physics_dt=1/60,
                          num_envs=4, _sim_step_counter=0)
    filt = StrictCoupledFilter(LinearConfig())
    adapter = IsaacCoupledAdapter(env, filt, np.full(12, -2.), np.full(12, 2.),
        range_provider=lambda i, q, t: range_rows([0, 0, 0], [1, 0, 0], np.zeros((3, 6)), 1))
    return adapter, env, term


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_physics_owner_readback_and_async_reset(dtype):
    a, env, term = make_adapter(dtype)
    initial = env.scene['robot'].data.joint_pos.clone()
    env.action_manager.process_action(torch.full((4, 6), .01, dtype=dtype))
    env.action_manager.apply_action()
    assert a.filter.calls == 4 and len(env.scene['robot'].writes) == 4
    row = a.trace[0]
    np.testing.assert_allclose(row['applied_target'], env.scene['robot'].data.joint_pos_target[0].numpy(), atol=0)
    np.testing.assert_allclose(row['bridge_velocity'], (row['applied_target']-initial[0].numpy())*60, atol=1e-9)
    a.phases[1] = Phase.PARTIAL
    untouched = a.executors[1].anchor.copy()
    env.action_manager.reset(torch.tensor([0]))
    assert a.pending_reset.tolist() == [True, False, False, False]
    assert a.phases[1] == Phase.PARTIAL
    np.testing.assert_array_equal(a.executors[1].anchor, untouched)
    env._sim_step_counter += 1
    env.action_manager.apply_action()
    assert a.filter.calls == 8  # filter again on decimation substep, no process_action
    assert len(a.trace) == 8
    a.uninstall()
    with pytest.raises(AssertionError, match='legacy'):
        env.action_manager.apply_action()


def test_adapter_rejects_duplicate_owner_and_missing_range():
    a, env, term = make_adapter()
    with pytest.raises(ValueError, match='already'):
        IsaacCoupledAdapter(env, a.filter, np.full(12, -2.), np.full(12, 2.), range_provider=lambda *x: Rows.empty())
    a.range_provider = lambda *x: Rows.empty()
    env.action_manager.process_action(term.processed_actions)
    with pytest.raises(ValueError, match='omitted'):
        env.action_manager.apply_action()
    assert all(e.fault for e in a.executors)
    assert len(env.scene['robot'].writes) == 4  # bounded stop on every environment


def test_range_derivative_signs():
    J = np.zeros((3, 6)); J[0, 0] = 1
    rows = range_rows([.05, 0, 0], [1, 0, 0], J, 1)
    toward = np.zeros(12); toward[0] = .01
    assert (rows.G @ toward-rows.h)[0] > 0  # further shortening forbidden at lower bound
    rows = range_rows([-.05, 0, 0], [1, 0, 0], J, 1)
    assert (rows.G @ -toward-rows.h)[1] > 0  # further lengthening forbidden at upper bound


def test_frozen_v5r_inference_and_policy_cadence():
    from oscbf.core.manipulator import load_piper
    checkpoint = '/mnt/data/isaac_so_arm101/logs/rsl_rl/dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21/exported/policy.pt'
    calls = []
    def estimate(i, q, t):
        calls.append(t)
        return np.array([.4, -.15, .35]), 0., 1.  # explicit diagnostic estimate, not a success evaluation
    source = FrozenV5RSource(load_piper(), np.array([0, -.15, 0]), checkpoint, estimate)
    q = np.tile([0., 1.5, -1.5, 0., 0., 0.], 2)
    from oscbf.dual_arm.v5r_deploy import V5RObsBuilder
    reference = V5RObsBuilder(source.robot, source.offset)
    compiled = source.builder_type(source.robot, source.offset)
    args = (q[6:], np.arange(6)*.01, np.array([.4, -.15, .35]), .2, .7)
    np.testing.assert_allclose(compiled.build(*args), reference.build(*args), atol=1e-7)
    assert calls == [] and not source.builders and not source.previous
    commands = [source(0, q, k/60) for k in range(3)]
    assert calls == [0, 2/60]
    assert [c.timestamp for c in commands] == [0, 0, 2/60]
    assert all(c.source == 'v5-R' and np.isfinite(c.velocity).all() and np.max(abs(c.velocity)) <= .15 for c in commands)
    source.reset(0)
    assert not source.builders and not source.targets and not source.previous


def test_adapter_handover_and_view_loss_do_not_call_inactive_policy():
    from oscbf.dual_arm.ap_coupled import Nominal
    a, env, term = make_adapter()
    calls = []
    def reacher(i, q, t):
        calls.append(i)
        return Nominal(np.full(6, .02), t, 'v5-R')
    a.reacher = reacher
    a.phases = [Phase.PARTIAL]*4
    env.action_manager.process_action(term.processed_actions)
    env.action_manager.apply_action()
    a.accepted[:] = True
    env._sim_step_counter = 1
    env.action_manager.apply_action()
    assert calls == [0, 1, 2, 3]
    assert all(r['sources'] == ['HOLD', 'v5-R'] for r in a.trace[-4:])
    a.view_valid[:] = False
    env._sim_step_counter = 2
    env.action_manager.apply_action()
    assert calls == [0, 1, 2, 3]  # invalid view prevents even nominal policy inference
    assert all(r['sources'] == ['HOLD', 'HOLD'] and r['phase'] == 'paused' for r in a.trace[-4:])
    assert a.filter.calls == 12 and len(env.scene['robot'].writes) == 12


def test_bad_environment_cannot_prevent_other_environments_stopping():
    a, env, term = make_adapter()
    asset=env.scene['robot']
    asset.data.joint_pos[0,0]=float('nan')
    env.action_manager.process_action(term.processed_actions)
    with pytest.raises(FilterFailure,match='Batch stop incomplete'):
        env.action_manager.apply_action()
    assert [int(ids[0]) for ids,_ in asset.writes]==[1,2,3]
    assert all(e.fault for e in a.executors)
    assert 'backend stop unavailable' in a.executors[0].fault
