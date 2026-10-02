"""Opt-in AP coupled execution. No hardware imports or command suppression modes.

Nominal sources are replaceable; one checked filter and one position sink own all
12 outputs. This module does not claim to install itself into the legacy Isaac loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np


def contract():
    return json.loads(Path(__file__).with_name("ap_execution_v1.json").read_text())


def vector(value, name, size=12):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{name}: expected finite ({size},) vector")
    return value.copy()


@dataclass(frozen=True)
class Rows:
    G: np.ndarray
    h: np.ndarray
    names: tuple[str, ...]

    def __post_init__(self):
        if (self.G.shape != (len(self.h), 12) or self.h.ndim != 1
                or len(self.names) != len(self.h) or not np.isfinite(self.G).all()
                or not np.isfinite(self.h).all()):
            raise ValueError("Invalid constraint rows")

    @staticmethod
    def empty():
        return Rows(np.zeros((0, 12)), np.zeros(0), ())


def stack_rows(*rows):
    return Rows(np.concatenate([r.G for r in rows]), np.concatenate([r.h for r in rows]),
                tuple(name for r in rows for name in r.names))


@dataclass(frozen=True)
class Nominal:
    velocity: np.ndarray
    timestamp: float
    source: str


class Phase(str, Enum):
    ACQUIRE = "acquisition"
    HIDDEN = "hidden"
    PARTIAL = "partial"
    VERIFY = "verify"
    REACH = "reach"
    PAUSED = "paused"


class FilterFailure(RuntimeError):
    pass


@lru_cache(maxsize=8)
def _qp_solver(tolerance):
    import jax
    import qpax
    return jax.jit(lambda P, q, A, b, G, h: qpax.solve_qp(
        P, q, A, b, G, h, backend="i", solver_tol=tolerance, max_iter=100))


class StrictCoupledFilter:
    """CBFpy matrix construction, QPax hard solve, explicit convergence/residual check."""

    def __init__(self, cfg, names=None):
        import jax
        import qpax
        from cbfpy import CBF
        if cfg.relax_cbf:
            raise ValueError("AP requires relax_cbf=False")
        if not jax.config.jax_enable_x64:
            raise ValueError("AP hard solver requires JAX_ENABLE_X64=1 before initialization")
        if cfg.n != 12 or cfg.m != 12:
            raise ValueError("AP requires a 12-state joint-velocity model")
        vector(cfg.u_min, "QP lower velocity bounds")
        vector(cfg.u_max, "QP upper velocity bounds")
        self.cfg = cfg
        self.cbf = CBF.from_config(cfg)
        self.data = jax.jit(self.cbf.qp_data)
        self.solve = _qp_solver(cfg.solver_tol)
        self.barriers = jax.jit(cfg.h_1)
        self.gradient = jax.jit(jax.jacfwd(cfg.h_1))
        self.names = names
        self.calls = 0

    def position_rows(self, measured, base, dt):
        """Constrain the full measured-to-next-target displacement, including lead.

        For q_target=base+dt*u, require the linearized target barrier to be
        at least h(q)-dt*alpha(h(q)). This is additional to velocity CBF rows.
        Nonlinear target admissibility is checked separately before writing.
        """
        G = -np.asarray(self.gradient(measured))
        h = np.asarray(self.cfg.alpha(self.barriers(measured))) - G @ (base-measured)/dt
        labels = self.names[:len(h)] if self.names else tuple(f"cbf_{i}" for i in range(len(h)))
        return Rows(G, h, tuple("target_"+name for name in labels))

    def check_state(self, q):
        values = np.asarray(self.barriers(q))
        if not np.isfinite(values).all() or np.min(values) < -1e-9:
            raise FilterFailure(f"Nonlinear position barrier violated: {np.min(values)}")
        return float(np.min(values))

    def warmup(self, q):
        """Compile common solver shapes before entering the physics command loop."""
        P, linear, A, b, _, _ = self.data(np.asarray(q), np.zeros(12))
        self.barriers(q).block_until_ready()
        self.gradient(q).block_until_ready()
        for size in (32, 64, 128):
            self.solve.lower(P, linear, A, b, np.zeros((size, 12)), np.ones(size)).compile()

    def __call__(self, q, nominal, extra=Rows.empty()):
        import jax.numpy as jnp
        t0 = time.perf_counter()
        q, nominal = vector(q, "q"), vector(nominal, "nominal")
        self.calls += 1
        P, linear, A, b, G0, h0 = self.data(jnp.asarray(q), jnp.asarray(nominal))
        if (not np.array_equal(np.asarray(G0)[-24:], np.r_[np.eye(12), -np.eye(12)])
                or not np.array_equal(np.asarray(h0)[-24:], np.r_[self.cfg.u_max, -np.asarray(self.cfg.u_min)])):
            raise FilterFailure("QP velocity-box rows disagree with reduction premises")
        G = np.concatenate([np.asarray(G0), extra.G])
        h = np.concatenate([np.asarray(h0), extra.h])
        if not all(np.isfinite(np.asarray(x)).all() for x in (P, linear, A, b, G, h)):
            raise FilterFailure("Non-finite QP matrices")
        # For a strictly convex objective the feasible unconstrained minimizer is
        # the exact QP solution (zero duals). This is checked before iteration,
        # never used as a fallback after solver failure.
        minimum = np.linalg.solve(np.asarray(P), -np.asarray(linear))
        analytic = len(b) == 0 and np.all(G @ minimum <= h)
        if analytic:
            x, slack, dual, eqdual = minimum, h-G@minimum, np.zeros(len(h)), np.zeros(0)
            converged, iterations = True, 0
        else:
            # Remove only rows proved redundant over the already enforced velocity
            # box. Preserve its original 24 rows as the proof's premises. This is
            # exact constraint elimination, not a proximity-based collision mask.
            lower, upper = np.asarray(self.cfg.u_min), np.asarray(self.cfg.u_max)
            worst = np.maximum(G, 0)@upper + np.minimum(G, 0)@lower
            keep = worst > h
            keep[len(h0)-24:len(h0)] = True
            indices = np.flatnonzero(keep)
            size = 2**max(5, (len(indices)-1).bit_length())
            reduced_G, reduced_h = np.zeros((size, 12)), np.ones(size)
            reduced_G[:len(indices)], reduced_h[:len(indices)] = G[indices], h[indices]
            x, _, reduced_dual, eqdual, converged, iterations = self.solve(
                P, linear, A, b, jnp.asarray(reduced_G), jnp.asarray(reduced_h))
            dual = np.zeros(len(h)); dual[indices] = np.asarray(reduced_dual)[:len(indices)]
            slack = h-G@np.asarray(x)
        x = np.asarray(x)
        residual = G @ x - h
        dual = np.asarray(dual)
        kkt = np.concatenate([np.asarray(P)@x+np.asarray(linear)+np.asarray(A).T@np.asarray(eqdual)+G.T@dual,
                              np.asarray(slack)*dual, G@x+np.asarray(slack)-h,
                              np.asarray(A)@x-np.asarray(b)])
        if (not bool(converged) or not np.isfinite(kkt).all() or not np.isfinite(x).all()
                or np.max(residual) > 1e-6 or np.max(abs(kkt)) > 1e-6 or np.min(dual) < -1e-7):
            raise FilterFailure(f"QP rejected: converged={bool(converged)}, max_residual={np.max(residual)}")
        names = self.names or tuple(f"cbf_{i}" for i in range(len(h0)))
        names = (*names, *extra.names)
        active = [names[i] for i in range(len(h)) if residual[i] > -1e-5 and dual[i] > 1e-7]
        return x, dict(G=G, h=h, residual=residual, active=active,
                       dual=dual, converged=True, iterations=int(iterations),
                       analytic_minimizer=bool(analytic), kkt_max_residual=float(np.max(abs(kkt))),
                       solver_rows=0 if analytic else size,
                       latency_seconds=time.perf_counter()-t0)


class PositionBridge:
    """Shared training D2 arithmetic; all clipping bounds are imposed BEFORE the QP.

    writer(target) returns the target actually sent to simulated actuators. Only this
    sink is allowed to write. A failed acknowledgement latches controller failure.
    """

    def __init__(self, writer, lo, hi, dt=1/60, gain=5., velocity_max=.15, max_lead=.05,
                 target_representation=None, state_reader=None):
        self.lo, self.hi = vector(lo, "lo"), vector(hi, "hi")
        if np.any(self.lo >= self.hi) or not all(np.isfinite(v) and v > 0 for v in (dt, gain, velocity_max, max_lead)):
            raise ValueError("Invalid bridge limits/gains")
        self.dt, self.gain, self.velocity_max, self.max_lead = dt, gain, velocity_max, max_lead
        self.writer = writer
        self.target_representation = target_representation
        self.state_reader = state_reader
        self.base = None
        # Import exactly the same function as the training action term.
        src = str(Path("/mnt/data/isaac_so_arm101/src"))
        if src not in sys.path:
            sys.path.insert(0, src)
        from isaac_so_arm101.bridge.bridge_math import bridge_position_target
        self.shared_bridge = bridge_position_target

    def reset(self, measured):
        self.base = vector(measured, "reset state")

    def bounds(self, measured):
        q = vector(measured, "measured")
        if self.base is None:
            raise ValueError("Bridge must be reset")
        # Inverse target q+u/K must fit action envelope; integrated target must fit
        # joint envelope and anti-windup leash. The intersection is in the final QP.
        upper = np.minimum(self.hi, q + self.max_lead)
        lower = np.maximum(self.lo, q - self.max_lead)
        uhi = np.minimum((upper-self.base)/self.dt, self.gain*(self.hi-q))
        ulo = np.maximum((lower-self.base)/self.dt, self.gain*(self.lo-q))
        uhi = np.minimum(uhi, self.velocity_max)
        ulo = np.maximum(ulo, -self.velocity_max)
        return Rows(np.r_[np.eye(12), -np.eye(12)], np.r_[uhi, -ulo], ("bridge_bound",)*24)

    def prepare(self, measured, velocity):
        import torch
        q, u = vector(measured, "measured"), vector(velocity, "filtered velocity")
        desired = q + u/self.gain
        target, realized = self.shared_bridge(torch.as_tensor(desired), torch.as_tensor(q), self.gain,
                                              self.velocity_max, self.dt, base=torch.as_tensor(self.base))
        target, realized = target.numpy(), realized.numpy()
        if not np.allclose(realized, u, atol=1e-8, rtol=0):
            raise FilterFailure("D2 bridge clipped the filtered velocity")
        bounds = self.bounds(q)
        if np.max(bounds.G @ u - bounds.h) > 1e-6:
            raise FilterFailure("Filtered command outside final bridge envelope")
        if self.target_representation is not None:
            # Validate the velocity represented by actuator precision BEFORE writing.
            # Rounding is allowed only if the full final QP remains satisfied.
            target = vector(self.target_representation(target), "represented target")
            realized = (target-self.base)/self.dt
            desired = q + realized/self.gain
        return desired, target, realized

    def apply(self, target):
        target = vector(target, "position target")
        ack = vector(self.writer(target.copy()), "applied target")
        if not np.allclose(ack, target, atol=1e-9, rtol=0):
            raise FilterFailure("Actuator sink changed the filtered target")
        self.base = ack.copy()
        return ack

    def stop(self, measured):
        q = vector(measured, "stop measured state")
        self.apply(q)

    def stop_from_backend(self, now, max_age):
        if self.state_reader is None:
            raise FilterFailure("No fresh stop state; independent backend watchdog required")
        measured, timestamp = self.state_reader()
        if (not np.isfinite([now, timestamp]).all() or timestamp > now+1e-9
                or now-timestamp > max_age+1e-9):
            raise FilterFailure("Backend stop state is stale/future; independent watchdog required")
        self.stop(measured)


class CoupledExecutor:
    """One environment instance. Separate instances isolate asynchronous resets."""

    def __init__(self, safety_filter, bridge):
        self.filter, self.bridge = safety_filter, bridge
        self.c = contract()
        self.anchor = None
        self.phase = Phase.ACQUIRE
        self.yielding = np.zeros(2, bool)
        self.quiet = np.zeros(2, int)
        self.fault = None
        self.last_tick = None

    def reset(self, measured, phase=Phase.ACQUIRE):
        self.anchor = vector(measured, "reset state")
        self.bridge.reset(self.anchor)
        self.phase = Phase(phase)
        if self.phase == Phase.REACH:
            raise ValueError("Reset cannot bypass accepted handover")
        self.yielding[:] = False
        self.quiet[:] = 0
        self.fault, self.last_tick = None, None

    def tick(self, measured, state_time, now, *, left=None, right=None, phase=None,
             accepted=False, view_valid=True, extra=Rows.empty(), target_validator=None):
        tick_started = time.perf_counter()
        q = None
        fresh = False
        try:
            q = vector(measured, "measured state")
            fresh = bool(np.isfinite([state_time, now]).all() and state_time <= now+1e-9
                         and now-state_time <= self.c["max_state_age_seconds"]+1e-9)
            if self.anchor is None:
                raise ValueError("Executor must be reset")
            if self.fault:
                raise FilterFailure(f"Latched fault: {self.fault}")
            if (not fresh
                    or (self.last_tick is not None and now <= self.last_tick)):
                raise ValueError("Stale/future/non-monotonic state/tick")
            self.last_tick = now
            old = self.phase
            requested = Phase(phase) if phase is not None else old
            if accepted:
                if old not in (Phase.PARTIAL, Phase.VERIFY) or not view_valid:
                    raise ValueError("Invalid accepted handover")
                requested = Phase.REACH
            elif requested == Phase.REACH and old != Phase.REACH:
                raise ValueError("REACH requires accepted handover")
            if (old == Phase.REACH or requested == Phase.REACH) and not view_valid:
                requested = Phase.PAUSED
            self.phase = requested
            held = (requested in (Phase.VERIFY, Phase.REACH, Phase.PAUSED), requested != Phase.REACH)
            old_held = (old in (Phase.VERIFY, Phase.REACH, Phase.PAUSED), old != Phase.REACH)
            for arm in range(2):
                s = slice(6*arm, 6*arm+6)
                if held[arm] and (not old_held[arm] or self.yielding[arm]):
                    # Only next measured state acknowledges actual displacement.
                    self.anchor[s] = q[s]
                if not held[arm]:
                    self.yielding[arm] = False
                    self.quiet[arm] = 0
            nominal, sources = np.zeros(12), []
            for arm, command in enumerate((left, right)):
                s = slice(6*arm, 6*arm+6)
                if held[arm]:
                    nominal[s] = np.clip(self.c["hold_gain"]*(self.anchor[s]-q[s]),
                                         -self.bridge.velocity_max, self.bridge.velocity_max)
                    sources.append("HOLD")
                else:
                    expected = "v5-R" if arm else requested.value
                    if command is None or command.source != expected:
                        raise ValueError(f"Missing/wrong nominal source: expected {expected}")
                    if (not np.isfinite(command.timestamp) or command.timestamp > now + 1e-9
                            or now-command.timestamp > self.c["max_command_age_seconds"]):
                        raise ValueError("Stale/future nominal command")
                    nominal[s] = vector(command.velocity, "nominal", 6)
                    sources.append(command.source)
            rows = stack_rows(self.bridge.bounds(q), extra)
            if hasattr(self.filter, "position_rows"):
                self.filter.check_state(q)
                rows = stack_rows(rows, self.filter.position_rows(q, self.bridge.base, self.bridge.dt))
                # Range rows use the same derivative/alpha convention as CBF rows.
                mask = np.array([name.startswith("range_") for name in extra.names], dtype=bool)
                if mask.any():
                    G = extra.G[mask]
                    rows = stack_rows(rows, Rows(G, extra.h[mask]-G@(self.bridge.base-q)/self.bridge.dt,
                                                  ("accumulated_range",)*int(mask.sum())))
            filtered, info = self.filter(q, nominal, rows)
            desired, target, realized = self.bridge.prepare(q, filtered)
            if np.max(info["G"] @ realized - info["h"]) > self.c["constraint_residual_tolerance"]:
                raise FilterFailure("Final bridge output violates QP constraints")
            target_min = self.filter.check_state(target) if hasattr(self.filter, "check_state") else None
            if target_validator is not None:
                target_validator(target.copy())
            applied = self.bridge.apply(target)
            for arm in range(2):
                s = slice(6*arm, 6*arm+6)
                correction = np.linalg.norm(filtered[s]-nominal[s])
                if held[arm] and correction > self.c["hold_intervention_enter_rad_s"]:
                    self.yielding[arm], self.quiet[arm] = True, 0
                elif held[arm] and self.yielding[arm]:
                    self.quiet[arm] = self.quiet[arm]+1 if correction < self.c["hold_intervention_exit_rad_s"] else 0
                    if self.quiet[arm] >= self.c["hold_exit_quiet_ticks"]:
                        self.yielding[arm] = False
            return dict(phase=self.phase.value, sources=sources, measured=q.copy(), hold_reference=self.anchor.copy(),
                        nominal=nominal, filtered=filtered, inverse_target=desired, applied_target=applied,
                        bridge_velocity=realized, target_min_barrier=target_min, yielding=self.yielding.copy(),
                        execution_latency_seconds=time.perf_counter()-tick_started, **info)
        except Exception as exc:
            self.fault = str(exc)
            try:
                if q is not None and fresh:
                    self.bridge.stop(q)
                else:
                    self.bridge.stop_from_backend(now, self.c["max_state_age_seconds"])
            except Exception as stop_exc:
                self.fault += f"; stop unavailable: {stop_exc}"
            # No stale target/nominal fallback. Sink needs an independent watchdog
            # if state itself is unavailable; no fictitious safe stop is reported.
            raise FilterFailure(self.fault) from exc


def isaac_base_offsets(urdf):
    root = ET.parse(urdf).getroot()
    offsets = []
    for arm in ("left", "right"):
        joint = root.find(f"joint[@name='{arm}_base_joint']")
        origin = joint.find("origin")
        xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
        rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
        if xyz.shape != (3,) or not np.allclose(rpy, 0) or xyz[2] != 0:
            raise ValueError("Current collision model requires unrotated bases at table height")
        offsets.append(xyz)
    return offsets


def piper_filter(weights=(1., 1.)):
    """Isaac base translations; sphere coverage remains a separately reported proxy."""
    from oscbf.core.manipulator import load_piper
    from oscbf.dual_arm.dual_config import DualPiperFullConfig
    from oscbf.dual_arm.filter_diag import barrier_layout
    c = contract()
    urdf = Path("/mnt/data/isaac_so_arm101/src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf")
    offsets = isaac_base_offsets(urdf)
    left, right = load_piper(with_collision=True), load_piper(with_collision=True)
    cfg = DualPiperFullConfig(left, right, base_offset_left=offsets[0], base_offset_right=offsets[1],
                              arm_weights=weights, relax_cbf=False, solver_tol=c["solver_tolerance"],
                              table_margin=c["table_margin"], inter_arm_margin=c["inter_arm_margin"],
                              alpha_gain=c["alpha_gain"],
                              qdot_max=c["velocity_max"], joint_limit_factor=c["joint_limit_factor"])
    layout = barrier_layout(cfg)
    names = ["unclassified"] * layout.n_rows
    for name, blocks in layout.slices.items():
        for arm, s in enumerate(blocks):
            label = f"{name}_{('left', 'right')[arm]}" if len(blocks) == 2 else name
            names[s] = [label] * (s.stop-s.start)
    filt = StrictCoupledFilter(cfg, tuple(names))
    lows, highs = [], []
    for robot in (left, right):
        lo, hi = np.array(robot.joint_lower_limits), np.array(robot.joint_upper_limits)
        mid, half = (lo+hi)/2, (hi-lo)*c["joint_limit_factor"]/2
        lows.extend(mid-half); highs.extend(mid+half)
    return filt, np.array(lows), np.array(highs), offsets
