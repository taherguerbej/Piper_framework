"""P0.2 conditions A-D — the four left-arm sources the frozen teacher is tested against.

Authoritative reference: ``TEACHER_STUDENT_STRATEGY_V2.md`` §7.2.

::

    A  TeacherLeftArm        v3's own left action, untouched          (control)
    B  PerturbedTeacherLeftArm  v3's left action + bounded perturbation  (tolerance knee)
    C  ScriptedSweepLeftArm   scripted camera sweep, amplitude-swept   (realistic baseline)
    D  RandomSearchLeftArm    smooth OU random search                  (upper bound)

Every source returns a NORMALISED left action ``a`` such that
``q_des = Q_DEFAULT_LEFT + 0.5 * a`` — i.e. exactly the quantity v3 itself emits, and
exactly what must land in ``left_last_action`` (contract §16.4).

Two deliberate asymmetries, both of which matter for interpreting the results:

1. **Condition A applies no clamping, limiting or filtering of any kind.** It has to
   reproduce the existing noise-envelope baseline bit for bit, so anything applied to
   it would silently move the control. In particular v3 emits ``|a| = 10-12`` against a
   nominal +/-1 action space (STRATEGY §4.4) — that saturation is part of the baseline
   and is left intact.
2. **Conditions C and D are clamp-legal by construction** — joint-limited and
   rate-limited to the deployment clamp — because the strategy calls for *safe*
   scripted sweeps and *safe* random search. They are proxies for what an external
   owner of the left arm would be allowed to do, not for what v3 does.
   Condition B sits in between: it is v3's own (saturating) action plus a bounded
   perturbation, and is not rate-limited, because rate-limiting the sum would also
   limit v3's own component and stop measuring what B exists to measure.

torch-only by design — see the note at the bottom of ``contract.py``.
"""

from __future__ import annotations

import math

import torch

from .contract import ACTION_SCALE_LEFT, N_ARM_DOF, Q_DEFAULT_LEFT, normalised_left_action

__all__ = [
    "DEPLOY_RATE_LIMIT_RAD_PER_STEP",
    "InDistributionSweepLeftArm",
    "LeftArmSource",
    "PerturbedTeacherLeftArm",
    "RandomSearchLeftArm",
    "ReplayLeftArm",
    "ScriptedSweepLeftArm",
    "TeacherLeftArm",
]

#: 0.005 rad/step at the 30 Hz policy rate = the 0.15 rad/s the deployment bridge
#: clamps to. Established by v4a (``training/dual_piper_delta_v4a_env_cfg.py:79``);
#: STRATEGY §7.4 adopts it for anything that owns the left arm.
DEPLOY_RATE_LIMIT_RAD_PER_STEP = 0.005


class LeftArmSource:
    """Base class: produces a normalised left action per policy step.

    Subclasses own per-env internal state and must handle partial resets — Isaac Lab
    resets envs individually as they time out, so ``reset`` is called with the subset
    of env ids that restarted, not with all of them.
    """

    #: "A" | "B" | "C" | "D" — the P0.2 condition this source implements.
    condition: str = "?"

    def __init__(self, num_envs: int, device: torch.device | str, *, seed: int = 0):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.seed = int(seed)
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(self.seed)

    @property
    def label(self) -> str:
        """Short human-readable identity, used as the CSV row key."""
        return self.condition

    @property
    def params(self) -> dict[str, float | str]:
        """Flat parameter dict recorded alongside this source's metrics."""
        return {}

    def reset(self, env_ids: torch.Tensor | slice | None, q_left: torch.Tensor) -> None:
        """Re-initialise internal state for ``env_ids``. ``q_left`` is (N, 6), measured."""

    def __call__(self, step: int, teacher_left_action: torch.Tensor, q_left: torch.Tensor) -> torch.Tensor:
        """Return the normalised left action, (N, 6), for this policy step."""
        raise NotImplementedError

    # -- helpers shared by the clamp-legal sources -------------------------------

    def _rand(self, *shape: int) -> torch.Tensor:
        """U(-1, 1) from this source's own generator (reproducible, independent of sim RNG)."""
        return torch.rand(*shape, generator=self._gen, device=self.device) * 2.0 - 1.0

    def _randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=self._gen, device=self.device)


class TeacherLeftArm(LeftArmSource):
    """Condition A — v3's own left action, passed through untouched.

    The control. If this row does not reproduce the noise-envelope CSV baseline, the
    harness is wrong and nothing else in the sweep can be believed.
    """

    condition = "A"

    def __call__(self, step: int, teacher_left_action: torch.Tensor, q_left: torch.Tensor) -> torch.Tensor:
        return teacher_left_action


class PerturbedTeacherLeftArm(LeftArmSource):
    """Condition B — v3's left action plus a bounded, smoothly-varying perturbation.

    ``delta_inf`` is the infinity-norm bound on the perturbation in *action* units;
    the strategy sweeps {0.05, 0.1, 0.2, 0.4}. In joint terms the bound is
    ``delta_inf * ACTION_SCALE_LEFT`` radians of commanded offset.

    PROPOSAL (documented because it is a judgement call, not a spec): the perturbation
    is a piecewise-constant target resampled every ``hold_s`` seconds and slewed toward
    with time constant ``tau_s``, rather than per-step i.i.d. noise. A 30 Hz i.i.d.
    perturbation is largely absorbed by the arm's own dynamics, so it would understate
    the departure at any given ``delta_inf`` — B is meant to be a graded *departure*,
    not dither. The bound holds exactly: a convex combination of values in
    [-delta, +delta] stays in [-delta, +delta].
    """

    condition = "B"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        delta_inf: float,
        dt: float,
        hold_s: float = 1.0,
        tau_s: float = 0.25,
        seed: int = 0,
    ):
        super().__init__(num_envs, device, seed=seed)
        self.delta_inf = float(delta_inf)
        self.dt = float(dt)
        self.hold_s = float(hold_s)
        self.tau_s = float(tau_s)
        self.hold_steps = max(1, int(round(self.hold_s / self.dt)))
        # first-order slew coefficient; tau_s -> 0 recovers piecewise-constant steps
        self.alpha = 1.0 if self.tau_s <= 0.0 else 1.0 - math.exp(-self.dt / self.tau_s)
        self._delta = torch.zeros(self.num_envs, N_ARM_DOF, device=self.device)
        self._target = torch.zeros(self.num_envs, N_ARM_DOF, device=self.device)

    @property
    def label(self) -> str:
        return f"B(delta={self.delta_inf:g})"

    @property
    def params(self) -> dict[str, float | str]:
        return {"delta_inf": self.delta_inf, "hold_s": self.hold_s, "tau_s": self.tau_s}

    def reset(self, env_ids: torch.Tensor | slice | None, q_left: torch.Tensor) -> None:
        idx = slice(None) if env_ids is None else env_ids
        n = self._delta[idx].shape[0]
        self._delta[idx] = 0.0
        self._target[idx] = self._rand(n, N_ARM_DOF) * self.delta_inf

    def __call__(self, step: int, teacher_left_action: torch.Tensor, q_left: torch.Tensor) -> torch.Tensor:
        if step % self.hold_steps == 0:
            self._target = self._rand(self.num_envs, N_ARM_DOF) * self.delta_inf
        self._delta = (1.0 - self.alpha) * self._delta + self.alpha * self._target
        return teacher_left_action + self._delta


class _ClampLegalSource(LeftArmSource):
    """Shared machinery for the externally-generated (C, D) sources.

    Maintains a commanded joint target ``_q_cmd`` that is rate-limited and clamped to
    the soft joint limits, then converts it to a normalised action. The rate limit is
    applied to the COMMAND, not to the measured pose: limiting against the measurement
    would let a saturated or blocked arm drag the command backwards, which is a
    different (and much less safe) behaviour than the one being modelled.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        q_min: torch.Tensor | None = None,
        q_max: torch.Tensor | None = None,
        max_step_rad: float = DEPLOY_RATE_LIMIT_RAD_PER_STEP,
        seed: int = 0,
    ):
        super().__init__(num_envs, device, seed=seed)
        self.max_step_rad = float(max_step_rad)
        self.q_default = torch.as_tensor(Q_DEFAULT_LEFT, dtype=torch.float32, device=self.device)
        self.q_min = None if q_min is None else q_min.to(self.device)
        self.q_max = None if q_max is None else q_max.to(self.device)
        self._q_cmd = self.q_default.expand(self.num_envs, N_ARM_DOF).clone()

    def reset(self, env_ids: torch.Tensor | slice | None, q_left: torch.Tensor) -> None:
        # Start the command at the arm's actual post-reset pose so the first steps are
        # a smooth slew from where the arm is, not a jump from wherever it was left.
        idx = slice(None) if env_ids is None else env_ids
        self._q_cmd[idx] = q_left[idx].to(self._q_cmd.dtype)

    def _advance_to(self, q_target: torch.Tensor) -> torch.Tensor:
        delta = (q_target - self._q_cmd).clamp(-self.max_step_rad, self.max_step_rad)
        q_cmd = self._q_cmd + delta
        if self.q_min is not None and self.q_max is not None:
            q_cmd = torch.max(torch.min(q_cmd, self.q_max), self.q_min)
        self._q_cmd = q_cmd
        return normalised_left_action(q_cmd)


class ScriptedSweepLeftArm(_ClampLegalSource):
    """Condition C — a deterministic sinusoidal camera sweep. Also P5's Baseline B.

    Sweeps ``joints`` about ``Q_DEFAULT_LEFT`` with the given amplitude and period.
    Joint 0 (``left_joint1``) is the yaw that swings the camera across the right arm's
    workspace; adding joint 3 with a quarter-period phase offset turns the sweep into a
    Lissajous figure that covers a 2-D patch of viewpoints instead of a line.

    ``max_speed_rad_per_step`` is exposed so the caller can check the sweep is actually
    achievable: if ``2*pi*A/T`` exceeds the rate limit, the sinusoid is clipped into a
    triangle wave and the nominal amplitude is NOT the amplitude the arm executes.
    """

    condition = "C"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        amplitude_rad: float,
        dt: float,
        period_s: float | None = None,
        joints: tuple[int, ...] = (0,),
        phases_rad: tuple[float, ...] | None = None,
        **kwargs,
    ):
        super().__init__(num_envs, device, **kwargs)
        self.amplitude_rad = float(amplitude_rad)
        self.dt = float(dt)
        # period_s=None -> the shortest period this amplitude can actually be swept at
        # under the rate limit. Picking it automatically avoids the quiet failure where
        # a nominally large-amplitude sweep is clipped into a triangle wave and the
        # condition-C row is labelled with an amplitude the arm never reached.
        self.period_s = (
            float(period_s)
            if period_s is not None
            else self.min_feasible_period_s(self.amplitude_rad, self.dt, self.max_step_rad)
        )
        self.joints = tuple(int(j) for j in joints)
        if phases_rad is None:
            # quarter-period offset per extra joint -> Lissajous rather than a line
            phases_rad = tuple(0.5 * math.pi * i for i in range(len(self.joints)))
        if len(phases_rad) != len(self.joints):
            raise ValueError("phases_rad must match joints in length")
        self.phases_rad = tuple(float(p) for p in phases_rad)

    @property
    def label(self) -> str:
        js = "+".join(f"j{j + 1}" for j in self.joints)
        return f"C(amp={self.amplitude_rad:g},T={self.period_s:g}s,{js})"

    @property
    def params(self) -> dict[str, float | str]:
        return {
            "amplitude_rad": self.amplitude_rad,
            "period_s": self.period_s,
            "joints": "+".join(str(j) for j in self.joints),
        }

    @staticmethod
    def min_feasible_period_s(amplitude_rad: float, dt: float, max_step_rad: float) -> float:
        """Shortest period at which ``amplitude_rad`` is sweepable within the rate limit.

        A sinusoid's peak speed is ``2*pi*A/T``; requiring ``peak * dt <= max_step``
        gives this bound. NOTE the consequence, which is a real constraint on P0.2 and
        not a detail: at the 0.15 rad/s deployment clamp a +/-0.5 rad sweep needs a
        ~21 s period, which is longer than the 20 s episode. Large-amplitude scripted
        search does not fit in one episode at clamp-legal speed.
        """
        if amplitude_rad <= 0.0:
            return 1.0
        return 2.0 * math.pi * amplitude_rad * dt / max_step_rad

    @property
    def max_speed_rad_per_step(self) -> float:
        return 2.0 * math.pi * self.amplitude_rad * self.dt / self.period_s

    @property
    def is_rate_feasible(self) -> bool:
        return self.max_speed_rad_per_step <= self.max_step_rad + 1e-12

    def __call__(self, step: int, teacher_left_action: torch.Tensor, q_left: torch.Tensor) -> torch.Tensor:
        t = step * self.dt
        q_target = self.q_default.expand(self.num_envs, N_ARM_DOF).clone()
        for j, phase in zip(self.joints, self.phases_rad):
            q_target[:, j] = self.q_default[j] + self.amplitude_rad * math.sin(
                2.0 * math.pi * t / self.period_s + phase
            )
        return self._advance_to(q_target)


class RandomSearchLeftArm(_ClampLegalSource):
    """Condition D — smooth random search: an OU process about ``Q_DEFAULT_LEFT``.

    Upper bound on what an untrained search policy might do while still being safe:
    mean-reverting so it does not wander off, joint-limited, and rate-limited to the
    deployment clamp. ``sigma_rad`` is the stationary standard deviation per joint;
    ``tau_s`` is the correlation time.
    """

    condition = "D"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        sigma_rad: float,
        tau_s: float,
        dt: float,
        joints: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
        **kwargs,
    ):
        super().__init__(num_envs, device, **kwargs)
        self.sigma_rad = float(sigma_rad)
        self.tau_s = float(tau_s)
        self.dt = float(dt)
        self.joints = tuple(int(j) for j in joints)
        self.theta = self.dt / max(self.tau_s, 1e-6)
        # OU increment that yields the requested stationary sigma
        self.noise_scale = self.sigma_rad * math.sqrt(2.0 * self.theta)
        self._x = torch.zeros(self.num_envs, N_ARM_DOF, device=self.device)
        self._joint_mask = torch.zeros(N_ARM_DOF, device=self.device)
        self._joint_mask[list(self.joints)] = 1.0

    @property
    def label(self) -> str:
        return f"D(sigma={self.sigma_rad:g},tau={self.tau_s:g}s)"

    @property
    def params(self) -> dict[str, float | str]:
        return {"sigma_rad": self.sigma_rad, "tau_s": self.tau_s}

    def reset(self, env_ids: torch.Tensor | slice | None, q_left: torch.Tensor) -> None:
        super().reset(env_ids, q_left)
        idx = slice(None) if env_ids is None else env_ids
        self._x[idx] = 0.0

    def __call__(self, step: int, teacher_left_action: torch.Tensor, q_left: torch.Tensor) -> torch.Tensor:
        self._x = self._x + (-self.theta) * self._x + self.noise_scale * self._randn(self.num_envs, N_ARM_DOF)
        q_target = self.q_default.expand(self.num_envs, N_ARM_DOF) + self._x * self._joint_mask
        return self._advance_to(q_target)


class InDistributionSweepLeftArm(_ClampLegalSource):
    """Condition E — an external sweep that stays INSIDE condition A's own occupied state.

    The causal discriminator for the P0.2 mechanism question. B1 and B2 varied what the
    teacher is TOLD about the left arm while its physical state stayed out of distribution;
    this varies the physical state while leaving the slot content external, completing a
    2x2:

        =================  slot = external      slot = native (--shadow ... native)
        state OOD          B1 (= condition C)   B2
        state in-distrib.  E  (this class)      E + shadow native
        =================

    ``hold_targets`` is condition A's own measured per-joint mean left-arm position,
    captured from the control run in the same process, so the match is per-seed and
    nothing is hardcoded from an earlier experiment. The swept joint is driven about A's
    measured mean for that joint rather than about ``Q_DEFAULT``.

    **This source is deliberately NOT clamp-legal, and that is the point.** v3 parks left
    joints 2-6 against their hard stops, 0.12-0.21 rad outside the 0.9 soft envelope. A
    trajectory clamped to the soft envelope therefore cannot reach A's posture at all, and
    a trajectory rate-limited to the 0.15 rad/s deployment clamp cannot get there inside a
    20 s episode (j6 alone would need ~14 s). Reproducing A's state requires dropping both
    constraints, so this is a DIAGNOSTIC — never a deployable search behaviour.
    """

    condition = "E"

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        hold_targets: torch.Tensor,
        swept_joint: int,
        amplitude_rad: float,
        period_s: float,
        dt: float,
        q_min_hard: torch.Tensor,
        q_max_hard: torch.Tensor,
        seed: int = 0,
    ):
        # hard limits, and no rate limit: match A's own aggressiveness (see the docstring)
        super().__init__(
            num_envs, device, q_min=q_min_hard, q_max=q_max_hard, max_step_rad=float("inf"), seed=seed
        )
        self.hold_targets = hold_targets.to(self.device).reshape(-1)[:N_ARM_DOF]
        self.swept_joint = int(swept_joint)
        self.amplitude_rad = float(amplitude_rad)
        self.period_s = float(period_s)
        self.dt = float(dt)

    @property
    def label(self) -> str:
        return f"E(indist,amp={self.amplitude_rad:g},j{self.swept_joint + 1})"

    @property
    def params(self) -> dict[str, float | str]:
        return {
            "amplitude_rad": self.amplitude_rad,
            "period_s": self.period_s,
            "joints": str(self.swept_joint),
            "hold_targets_rad": ";".join(f"{v:.4f}" for v in self.hold_targets.tolist()),
        }

    def __call__(self, step: int, teacher_left_action: torch.Tensor, q_left: torch.Tensor) -> torch.Tensor:
        t = step * self.dt
        q_target = self.hold_targets.expand(self.num_envs, N_ARM_DOF).clone()
        q_target[:, self.swept_joint] = self.hold_targets[self.swept_joint] + self.amplitude_rad * math.sin(
            2.0 * math.pi * t / self.period_s
        )
        return self._advance_to(q_target)


class ReplayLeftArm(LeftArmSource):
    """Condition R — replay a recorded left-arm action trace through the external path.

    The positive control for the intervention path itself. It answers: *does driving the
    left arm through the external override reproduce native v3 behaviour when the actions
    are the same actions v3 itself produced?*

    If the whole loop is deterministic and the override is faithful, R must reproduce
    condition A to within float tolerance: identical actions -> identical left state ->
    identical observations -> identical right-arm output. Any divergence is a defect in
    the intervention path, and every external-left result would then be suspect.

    ``trace`` is (steps, num_envs, 6) of normalised left actions recorded from condition A
    in the same process at the same seed. Indexing is by GLOBAL step, matching how the
    trace was recorded; ``step`` here is the per-episode step and the caller supplies the
    episode offset via :meth:`set_episode`.
    """

    condition = "R"

    def __init__(self, num_envs: int, device: torch.device | str, *, trace: torch.Tensor, seed: int = 0):
        super().__init__(num_envs, device, seed=seed)
        if trace.ndim != 3 or trace.shape[1] != num_envs or trace.shape[2] != N_ARM_DOF:
            raise ValueError(f"trace must be (steps, {num_envs}, {N_ARM_DOF}), got {tuple(trace.shape)}")
        self.trace = trace.to(self.device)
        self._offset = 0

    @property
    def label(self) -> str:
        return "R(replay of A)"

    def set_episode(self, episode_index: int, steps_per_episode: int) -> None:
        self._offset = episode_index * steps_per_episode

    def __call__(self, step: int, teacher_left_action: torch.Tensor, q_left: torch.Tensor) -> torch.Tensor:
        idx = min(self._offset + step, self.trace.shape[0] - 1)
        return self.trace[idx]
