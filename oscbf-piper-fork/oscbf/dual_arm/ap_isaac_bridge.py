"""Opt-in physics-step integration seam for the existing Isaac AP environment.

No Isaac imports at module scope: the seam can be tested with an articulation double.
The host must have JAX/CBFpy plus Torch; it must call install AFTER constructing the
environment and BEFORE stepping. Legacy process_action remains the nominal source;
legacy apply_action is replaced, never run alongside the new position writer.
"""
from __future__ import annotations

import numpy as np
import torch

from oscbf.dual_arm.ap_coupled import CoupledExecutor, FilterFailure, Nominal, Phase, PositionBridge, Rows


def validate_range_target(rows):
    mask = np.array([n.startswith("range_") for n in rows.names], dtype=bool)
    if not mask.any() or np.min(rows.h[mask]) < -1e-9:
        raise ValueError("Nonlinear position target leaves range band")


def range_rows(position, target, Jv, initial_range, fraction=.05, alpha=4.):
    """Two smooth signed range barriers in the same final QP; root-frame inputs.

    dR/dt=-direction.T @ Jv @ qdot_left for a stationary target. This deliberately
    requires actual geometry; privileged executor inputs remain explicitly privileged.
    """
    position, target, Jv = map(lambda x: np.asarray(x, dtype=float), (position, target, Jv))
    if (position.shape != (3,) or target.shape != (3,) or Jv.shape != (3, 6)
            or not all(np.isfinite(x).all() for x in (position, target, Jv))
            or not np.isfinite([initial_range, fraction, alpha]).all()
            or initial_range <= 0 or not 0 < fraction < 1 or alpha <= 0):
        raise ValueError("Invalid range geometry")
    displacement = target-position
    distance = np.linalg.norm(displacement)
    if distance < 1e-9:
        raise ValueError("Undefined range direction")
    derivative = -(displacement/distance) @ Jv
    G = np.zeros((2, 12))
    G[0, :6], G[1, :6] = -derivative, derivative
    h = alpha*np.array([distance-(1-fraction)*initial_range, (1+fraction)*initial_range-distance])
    return Rows(G, h, ("range_lower", "range_upper"))


class IsaacCoupledAdapter:
    def __init__(self, env, safety_filter, lo, hi, *, range_provider, reacher=None, osc=None,
                 left_term="left_arm_action", gain=None, velocity_max=None, max_lead=.05):
        if range_provider is None:
            raise ValueError("State-aligned range_provider is mandatory; do not silently drop AP range constraints")
        self.env, self.filter, self.range_provider = env, safety_filter, range_provider
        self.reacher, self.osc = reacher, osc
        self.manager = env.action_manager
        if getattr(self.manager, "_ap_coupled_owner", None) is not None:
            raise ValueError("Action manager already has a coupled command owner")
        self.asset = env.scene["robot"]
        names = [f"{arm}_joint{j}" for arm in ("left", "right") for j in range(1, 7)]
        self.ids, resolved = self.asset.find_joints(names, preserve_order=True)
        if list(resolved) != names:
            raise ValueError("Articulation joint order does not match coupled contract")
        self.left_term = self.manager.get_term(left_term)
        gains = self.left_term.bridge_gains
        self.gain = float(gains[0] if gain is None else gain)
        self.velocity_max = float(gains[1] if velocity_max is None else velocity_max)
        if abs(float(gains[2])-float(env.physics_dt)) > 1e-10:
            raise ValueError("Bridge period differs from actual physics period")
        self.executors = []
        for i in range(env.num_envs):
            def writer(target, i=i):
                value = torch.as_tensor(target, device=self.asset.device, dtype=self.asset.data.joint_pos.dtype)[None]
                # Account for representational precision before accepting a target.
                if not np.allclose(value.cpu().numpy()[0], target, atol=1e-7, rtol=0):
                    raise ValueError("Position target loses excessive precision")
                self.asset.set_joint_position_target(value, joint_ids=self.ids,
                                                      env_ids=torch.tensor([i], device=self.asset.device))
                actual = self.asset.data.joint_pos_target[i, self.ids].detach().cpu().numpy().astype(float)
                if not np.allclose(actual, target, atol=1e-7, rtol=0):
                    raise ValueError("Articulation changed the coupled target")
                # Return actual stored target, never a fabricated echo.
                return actual
            sink = PositionBridge(writer, lo, hi, dt=float(env.physics_dt), gain=self.gain,
                                  velocity_max=self.velocity_max, max_lead=max_lead,
                                  target_representation=lambda target: torch.as_tensor(
                                      target, dtype=self.asset.data.joint_pos.dtype).numpy().astype(float),
                                  state_reader=lambda i=i: (
                                      self.asset.data.joint_pos[i, self.ids].detach().cpu().numpy().astype(float), self.now()))
            self.executors.append(CoupledExecutor(safety_filter, sink))
        self.pending_reset = np.ones(env.num_envs, bool)
        self.phases = [Phase.ACQUIRE]*env.num_envs
        self.accepted = np.zeros(env.num_envs, bool)
        self.view_valid = np.ones(env.num_envs, bool)
        self.command_time = -np.inf
        self.trace = []
        if hasattr(safety_filter, "warmup"):
            safety_filter.warmup(self.asset.data.joint_pos[0, self.ids].detach().cpu().numpy().astype(float))
        # Range providers are pure evaluations of the supplied state. Warm their
        # geometry/Jacobian path before installing the first command callback.
        for i in range(env.num_envs):
            q = self.asset.data.joint_pos[i, self.ids].detach().cpu().numpy().astype(float)
            rows = self.range_provider(i, q, self.now())
            if not isinstance(rows, Rows):
                raise ValueError("Range provider must return Rows")
        self.old_process, self.old_apply, self.old_reset = self.manager.process_action, self.manager.apply_action, self.manager.reset
        self.manager._ap_coupled_owner = self
        self.manager.process_action, self.manager.apply_action, self.manager.reset = self.process_action, self.apply_action, self.reset

    def now(self):
        return float(self.env._sim_step_counter)*float(self.env.physics_dt)

    def process_action(self, actions):
        self.old_process(actions)
        self.command_time = self.now()

    def reset(self, env_ids=None):
        result = self.old_reset(env_ids)
        ids = np.arange(self.env.num_envs) if env_ids is None else np.asarray(env_ids.cpu() if hasattr(env_ids, "cpu") else env_ids)
        self.pending_reset[ids] = True
        self.accepted[ids] = False
        self.view_valid[ids] = True
        for i in ids:
            self.phases[int(i)] = Phase.ACQUIRE
            if self.reacher is not None and hasattr(self.reacher, "reset"):
                self.reacher.reset(int(i))
        return result

    def apply_action(self):
        now = self.now()
        measured = self.asset.data.joint_pos[:, self.ids].detach().cpu().numpy().astype(float)
        targets = self.left_term.processed_actions.detach().cpu().numpy().astype(float)
        try:
            for i, e in enumerate(self.executors):
                if self.pending_reset[i]:
                    e.reset(measured[i]); self.pending_reset[i] = False
                nominal_left = np.clip(self.gain*(targets[i]-measured[i, :6]), -self.velocity_max, self.velocity_max)
                left = Nominal(nominal_left, self.command_time, self.phases[i].value)
                right = None
                if self.view_valid[i] and (self.accepted[i] or e.phase == Phase.REACH):
                    if self.reacher is None:
                        raise ValueError("Accepted handover has no registered v5-R nominal provider")
                    if self.accepted[i] and hasattr(self.reacher, "reset"):
                        self.reacher.reset(i)
                    right = self.reacher(i, measured[i], now)
                extra = self.range_provider(i, measured[i].copy(), now)
                if not isinstance(extra, Rows) or not any(n.startswith("range_") for n in extra.names):
                    raise ValueError("Range provider omitted runtime range constraints")
                row = e.tick(measured[i], now, now, left=left, right=right, phase=self.phases[i],
                             accepted=bool(self.accepted[i]), view_valid=bool(self.view_valid[i]), extra=extra,
                             target_validator=lambda target, i=i: validate_range_target(
                                 self.range_provider(i, target, now)))
                self.accepted[i] = False
                self.phases[i] = e.phase
                if self.osc is not None:
                    # OSC.q_cmd denotes its pre-D2 target. Bridge.base denotes the
                    # actually integrated actuator target; they are intentionally distinct.
                    self.osc.q_cmd[i] = torch.as_tensor(row["inverse_target"][:6], device=self.osc.q_cmd.device)
                self.trace.append(dict(env_id=i, physics_time=now, **row))
        except Exception as exc:
            # Do not leave later vector environments executing old targets after an early fault.
            stop_errors = []
            for i, e in enumerate(self.executors):
                e.fault = e.fault or "Coupled batch aborted"
                try:
                    e.bridge.stop_from_backend(self.now(), e.c["max_state_age_seconds"])
                except Exception as stop_exc:
                    e.fault += f"; backend stop unavailable: {stop_exc}"
                    stop_errors.append(f"env {i}: {stop_exc}")
            if stop_errors:
                raise FilterFailure("Batch stop incomplete; independent watchdog required: "+"; ".join(stop_errors)) from exc
            raise

    def uninstall(self):
        self.manager.process_action, self.manager.apply_action, self.manager.reset = self.old_process, self.old_apply, self.old_reset
        self.manager._ap_coupled_owner = None


class FrozenV5RSource:
    """CPU frozen inference using the existing deploy observation and D1/D2 functions.

    estimate_provider(env_id, q, now) supplies target_world, staleness, confidence.
    It must be supplied explicitly; this seam never substitutes simulator truth.
    """
    def __init__(self, robot, offset_right, policy_path, estimate_provider, gain=5., velocity_max=.15):
        from oscbf.dual_arm.v5r_deploy import V5RObsBuilder, to_q_des_right
        import jax
        # Compile the exact link6-origin FK used by V5RObsBuilder. No TCP offset,
        # observation convention, estimator call or policy history is changed.
        fk = jax.jit(lambda q: robot.joint_to_world_transforms(q)[-1, :3, 3])
        fk(np.zeros(6)).block_until_ready()
        class CompiledObsBuilder(V5RObsBuilder):
            def ee_pos_local(self, q_right):
                return np.asarray(fk(np.asarray(q_right, dtype=float)))
        self.builder_type, self.map = CompiledObsBuilder, to_q_des_right
        self.robot, self.offset = robot, offset_right
        self.net = torch.jit.load(str(policy_path), map_location="cpu").eval()
        # Warm the frozen feed-forward export before a handover. Synthetic inputs
        # never enter estimator callbacks, last-action state or episode history.
        with torch.no_grad():
            for _ in range(3):
                self.net(torch.zeros((1, 26), dtype=torch.float32))
        self.estimate_provider = estimate_provider
        self.gain, self.velocity_max = gain, velocity_max
        self.builders, self.previous, self.targets = {}, {}, {}

    def __call__(self, env_id, q, now):
        cached = self.targets.get(env_id)
        if cached is not None and 0 <= now-cached[1] < 1/30-1e-9:
            return Nominal(np.clip(self.gain*(cached[0]-q[6:]), -self.velocity_max,
                                   self.velocity_max), cached[1], "v5-R")
        if env_id not in self.builders:
            self.builders[env_id] = self.builder_type(self.robot, self.offset)
        b = self.builders[env_id]
        previous = self.previous.get(env_id)
        velocity = np.zeros(6) if previous is None else (q[6:]-previous[0])/max(now-previous[1], 1e-9)
        estimate, stale, confidence = self.estimate_provider(env_id, q, now)
        obs = b.build(q[6:], velocity, estimate, stale, confidence)
        with torch.no_grad():
            action = self.net(torch.as_tensor(obs, dtype=torch.float32)[None]).numpy()[0]
        b.last_action = action.copy()
        from isaac_so_arm101.bridge.action_space import training_envelope
        box = training_envelope("right")
        target = self.map(action, np.array(box.c), np.array(box.s))
        self.previous[env_id] = (q[6:].copy(), now)
        self.targets[env_id] = (target.copy(), now)
        return Nominal(np.clip(self.gain*(target-q[6:]), -self.velocity_max, self.velocity_max), now, "v5-R")

    def reset(self, env_id):
        self.builders.pop(env_id, None)
        self.previous.pop(env_id, None)
        self.targets.pop(env_id, None)
