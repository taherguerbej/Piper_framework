"""Behavioral CPU checks of weighted coupled authority and the actual D2 bridge."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from cbfpy import CBFConfig

from oscbf.dual_arm.ap_coupled import (
    CoupledExecutor, FilterFailure, Nominal, Phase, PositionBridge, Rows,
    StrictCoupledFilter, isaac_base_offsets,
)

jax.config.update("jax_enable_x64", True)


class LinearConfig(CBFConfig):
    def __init__(self, weights=(1, 1), separation=0):
        self.weights = np.repeat(weights, 6)
        self.separation = separation
        super().__init__(n=12, m=12, u_min=-np.ones(12)*.15, u_max=np.ones(12)*.15,
                         relax_cbf=False, solver_tol=1e-7)

    def f(self, q): return jnp.zeros(12)
    def g(self, q): return jnp.eye(12)
    def h_1(self, q): return jnp.array([q[6]-q[0]+self.separation])
    def P(self, q, nominal): return jnp.diag(jnp.array(self.weights))
    def q(self, q, nominal): return -jnp.array(self.weights)*nominal


@pytest.fixture(scope="module")
def filters():
    return {w: StrictCoupledFilter(LinearConfig((w, 1)), ("inter_arm",)+("control",)*24)
            for w in (1, 10)}


def executor(filt, q=None, writer=None):
    sink = writer if writer else lambda target: target
    bridge = PositionBridge(sink, np.full(12, -2.), np.full(12, 2.))
    e = CoupledExecutor(filt, bridge)
    e.reset(np.zeros(12) if q is None else q)
    return e


def nominal(v=.1, time=0, source="acquisition"):
    u = np.zeros(6); u[0] = v
    return Nominal(u, time, source)


def test_analytic_coupled_priority(filters):
    for w, f in filters.items():
        u = np.zeros(12); u[0] = .1
        got, info = f(np.zeros(12), u)
        np.testing.assert_allclose(got[[0, 6]], w*.1/(w+1), atol=1e-6)
        assert "inter_arm" in info["active"]


def test_unconstrained_weighted_nominal_and_hold(filters):
    state = np.zeros(12); state[6] = 1
    for f in filters.values():
        e = executor(f, state)
        row = e.tick(state, 0, 0, left=nominal())
        np.testing.assert_allclose(row["filtered"], row["nominal"], atol=1e-6)
        np.testing.assert_allclose(row["filtered"][6:], 0, atol=1e-6)


def test_right_limit_forces_left_change(filters):
    u = np.zeros(12); u[0] = .1
    G = np.zeros((1, 12)); G[0, 6] = 1
    got, info = filters[10](np.zeros(12), u, Rows(G, np.array([.001]), ("right_limit",)))
    assert got[0] <= .001001 and got[6] <= .001001
    assert "right_limit" in info["active"]


def test_joint_wall_does_not_move_right(filters):
    state = np.zeros(12); state[6] = 1
    G = np.zeros((1, 12)); G[0, 0] = 1
    e = executor(filters[10], state)
    row = e.tick(state, 0, 0, left=nominal(), extra=Rows(G, np.array([.001]), ("joint_wall",)))
    assert abs(row["filtered"][6]) < 1e-6
    assert "joint_wall" in row["active"]
    assert "inter_arm" not in row["active"]


def test_yielding_hold_retains_measured_posture(filters):
    e = executor(filters[10])
    q = np.zeros(12)
    first = e.tick(q, 0, 0, left=nominal())
    assert first["filtered"][6] > .08
    assert first["hold_reference"][6] == 0  # prediction cannot update anchor
    q = first["applied_target"].copy()
    for k in range(1, 5):
        t = k/60
        row = e.tick(q, t, t, left=nominal(0, t))
        assert abs(row["nominal"][6]) < 1e-6
        np.testing.assert_allclose(row["hold_reference"][6:], q[6:], atol=1e-8)
    assert not e.yielding[1]
    q[7] += .001  # unrelated tracking error does not redefine anchor
    row = e.tick(q, 5/60, 5/60, left=nominal(0, 5/60))
    assert row["nominal"][7] < 0
    assert abs(row["hold_reference"][7]) < 1e-8


def test_phase_handover_and_view_loss_keep_filter(filters):
    state = np.zeros(12); state[6] = 1
    e = executor(filters[10], state)
    before = e.filter.calls
    for k, phase in enumerate((Phase.ACQUIRE, Phase.HIDDEN, Phase.PARTIAL, Phase.VERIFY)):
        t = k/60
        row = e.tick(state, t, t, phase=phase, left=nominal(0, t, phase.value))
        assert row["sources"][1] == "HOLD"
    row = e.tick(state, 4/60, 4/60, accepted=True, right=nominal(.02, 4/60, "v5-R"))
    assert row["sources"] == ["HOLD", "v5-R"]
    row = e.tick(state, 5/60, 5/60, view_valid=False)
    assert row["phase"] == "paused" and row["sources"] == ["HOLD", "HOLD"]
    assert e.filter.calls-before == 6


def test_reach_cannot_bypass_acceptance(filters):
    e = executor(filters[1])
    with pytest.raises(FilterFailure, match="accepted handover"):
        e.tick(np.zeros(12), 0, 0, phase=Phase.REACH)


def test_bridge_shared_and_no_postfilter_clamp(filters):
    from isaac_so_arm101.bridge.bridge_math import bridge_position_target
    e = executor(filters[1])
    assert e.bridge.shared_bridge is bridge_position_target
    with pytest.raises(FilterFailure, match="clipped"):
        e.bridge.prepare(np.zeros(12), np.full(12, .2))
    row = e.tick(np.zeros(12), 0, 0, left=nominal())
    np.testing.assert_allclose(row["bridge_velocity"], row["filtered"], atol=1e-9)
    np.testing.assert_allclose(row["applied_target"], row["filtered"]/60, atol=1e-9)


@pytest.mark.parametrize("failure", ["state", "nominal", "infeasible", "solver"])
def test_failure_stops_and_latches(filters, failure):
    written = []
    e = executor(filters[1], writer=lambda q: written.append(q.copy()) or q)
    kw = dict(left=nominal())
    if failure == "nominal": kw["left"] = nominal(time=-10)
    if failure == "infeasible":
        kw["extra"] = Rows(np.zeros((1, 12)), np.array([-1.]), ("impossible",))
    if failure == "solver":
        def broken(*args): raise RuntimeError("solver failed")
        e.filter = broken
    with pytest.raises(FilterFailure):
        e.tick(np.zeros(12), -10 if failure == "state" else 0, 0, **kw)
    if failure == "state":
        assert not written  # the expired input is not a fresh stop measurement
    else:
        np.testing.assert_array_equal(written[-1], np.zeros(12))
    assert e.fault
    with pytest.raises(FilterFailure, match="Latched fault"):
        e.tick(np.zeros(12), .01, .01, left=nominal(time=.01))


def test_sink_cannot_silently_change_filtered_command(filters):
    calls = []
    def writer(target):
        calls.append(target)
        return target*.5
    e = executor(filters[1], writer=writer)
    with pytest.raises(FilterFailure, match="changed"):
        e.tick(np.zeros(12), 0, 0, left=nominal())
    assert e.fault


def test_reset_isolation(filters):
    a, b = executor(filters[1]), executor(filters[1])
    b.phase = Phase.PARTIAL; b.anchor[:] = .3
    a.reset(np.ones(12))
    assert b.phase == Phase.PARTIAL
    np.testing.assert_array_equal(b.anchor, np.full(12, .3))


def test_isaac_offsets_are_not_deployment_defaults():
    offsets = isaac_base_offsets('/mnt/data/isaac_so_arm101/src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf')
    np.testing.assert_array_equal(offsets, [[0, .15, 0], [0, -.15, 0]])


def test_real_config_weights_and_legacy_defaults():
    from oscbf.core.manipulator import load_piper
    from oscbf.dual_arm.dual_config import DualPiperFullConfig
    robot = load_piper()
    nominal12 = jnp.arange(12, dtype=float)/100
    old = DualPiperFullConfig(robot, robot)
    np.testing.assert_array_equal(old.P(jnp.zeros(12), nominal12), np.eye(12))
    np.testing.assert_array_equal(old.q(jnp.zeros(12), nominal12), -nominal12)
    assert old.relax_cbf is True
    weighted = DualPiperFullConfig(robot, robot, arm_weights=(10, 1), relax_cbf=False)
    np.testing.assert_array_equal(weighted.q(jnp.zeros(12), nominal12), -np.repeat([10, 1], 6)*nominal12)
    for weights in ((0, 1), (np.nan, 1), (-1, 1), (1,)):
        with pytest.raises(ValueError, match="arm_weights"):
            DualPiperFullConfig(robot, robot, arm_weights=weights)


def test_target_representation_rechecked_before_write(filters):
    written = []
    e = executor(filters[1], writer=lambda q: written.append(q.copy()) or q)
    # Emulate a downstream representation change large enough to cross separation.
    def bad_representation(target):
        target = target.copy(); target[0] += .01
        return target
    e.bridge.target_representation = bad_representation
    with pytest.raises(FilterFailure, match='Final bridge output'):
        e.tick(np.zeros(12), 0, 0, left=nominal())
    assert len(written) == 1  # only the measured-position stop, never the invalid target
    np.testing.assert_array_equal(written[0], np.zeros(12))


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_invalid_measurement_cannot_fabricate_stop_state(filters, bad):
    written=[]
    e=executor(filters[1], writer=lambda q: written.append(q.copy()) or q)
    state=np.zeros(12); state[0]=bad
    with pytest.raises(FilterFailure, match='finite'):
        e.tick(state,0,0,left=nominal())
    assert e.fault and not written  # independent backend watchdog is required here


def test_accumulated_target_cannot_cross_barrier_even_with_feasible_velocity(filters):
    state = np.zeros(12); state[6] = .04
    written = []
    e = executor(filters[1], state, writer=lambda q: written.append(q.copy()) or q)
    e.bridge.base[0] = .0399  # admissible old target with substantial tracking lead
    u = np.zeros(12); u[0] = .02
    # Old velocity-only formulation accepts this, yet D2 crosses separation.
    P, linear, A, b, G, h = e.filter.data(state, u)
    assert np.max(np.asarray(G) @ u-np.asarray(h)) <= 0
    old_target = e.bridge.base + u/60
    assert old_target[0] > old_target[6]
    with pytest.raises(FilterFailure):
        e.tick(state, 0, 0, left=nominal(.02))
    assert len(written) == 1
    np.testing.assert_array_equal(written[0], state)  # stop only, no unsafe target


def test_box_reduction_matches_unreduced_qp(filters):
    f = filters[10]
    state = np.zeros(12)
    desired = np.zeros(12); desired[0] = .1
    G = np.zeros((200, 12)); G[:, 2] = np.linspace(-1, 1, 200)
    extra = Rows(G, np.ones(200), ('provably_redundant',)*200)
    reduced, info = f(state, desired, extra)
    from oscbf.dual_arm.ap_coupled import _qp_solver
    P, linear, A, b, baseG, baseh = f.data(state, desired)
    full = _qp_solver(f.cfg.solver_tol)(P, linear, A, b, np.asarray(info['G']), np.asarray(info['h']))
    assert bool(full[-2])
    np.testing.assert_allclose(reduced, np.asarray(full[0]), atol=1e-6)
    assert info['solver_rows'] == 32
    assert len(info['residual']) == len(baseh)+200  # original rows still verified/logged


def test_expired_pose_is_not_used_when_backend_can_read_fresh_state(filters):
    written=[]
    e=executor(filters[1],writer=lambda q:written.append(q.copy()) or q)
    actual=np.full(12,.25)
    e.bridge.state_reader=lambda:(actual,1.)
    with pytest.raises(FilterFailure,match='Stale'):
        e.tick(np.zeros(12),0,1,left=nominal(time=1))
    assert len(written)==1
    np.testing.assert_array_equal(written[0],actual)


def test_expired_backend_stop_sample_requires_watchdog(filters):
    written=[]
    e=executor(filters[1],writer=lambda q:written.append(q.copy()) or q)
    e.bridge.state_reader=lambda:(np.full(12,.25),0.)
    with pytest.raises(FilterFailure,match='Backend stop state is stale'):
        e.tick(np.zeros(12),0,1,left=nominal(time=1))
    assert not written and e.fault
