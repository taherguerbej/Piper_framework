"""STAGE 2 — deployment path for the STANDARD v5-R reacher (right arm only).

`dual_policy_deploy.py` deploys **v3**: one 51-D policy driving BOTH arms through
`q_des = Q_DEFAULT + ACTION_SCALE * a`. `v5-R` is a different interface in four ways
(see HANDOFF_stage2), so this module supplies the v5-R half and REUSES everything else
in `dual_policy_deploy.py` -- the CBF/QP, the PyBullet and CAN backends, the loop.

THE INTEGRATION RISK THIS MODULE IS BUILT AROUND
------------------------------------------------
The action space (D1) and the bridge (D2) must be the SAME CODE training used, not a
faithful-looking copy. This project has been bitten twice by exactly that class of bug
(the frame-offset and prior-point incidents), so the arithmetic is IMPORTED:

    from isaac_so_arm101.bridge.action_space import normalised_to_q_des, q_to_normalised
    from isaac_so_arm101.bridge.bridge_math   import bridge_position_target

Those are the identical function objects `NormalisedJointPositionAction.process_actions`
and `BridgeEmulatedJointPositionAction.apply_actions` call in training. `bridge/` was
deliberately built with no `isaaclab` import so this is possible at all;
`tests/test_v5r_deploy_shares_action_space.py` asserts the sharing by object identity
and by AST scan, not by comparing numbers.

WHAT IS *NOT* SHARED, AND WHY -- stated rather than hidden
----------------------------------------------------------
The parametric ESTIMATE model (bias / sigma / 1-step delay / staleness machine) lives in
`training/mdp/dual_piper_teacher_obs.py`, which is an IsaacLab observation term and
cannot be imported without a live `SimulationApp`. Its two-state dropout chain IS shared
(`teacher_compat.dropout.BurstDropout`); the ~10 lines of bias/noise/delay around it are
re-stated here against the same constants. That is a residual duplication and it is the
first place to look if deploy and training ever disagree on the estimate.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

_ISAAC_SRC = Path("/mnt/data/isaac_so_arm101/src")
if str(_ISAAC_SRC) not in sys.path:
    sys.path.insert(0, str(_ISAAC_SRC))

import torch  # noqa: E402

# ---- THE SHARED ARITHMETIC. Imported, never re-implemented. ----------------
from isaac_so_arm101.bridge.action_space import (  # noqa: E402
    normalised_to_q_des,
    q_to_normalised,
    training_envelope,
)
from isaac_so_arm101.bridge.bridge_math import bridge_position_target  # noqa: E402
from isaac_so_arm101.teacher_compat.contract import (  # noqa: E402
    ACTION_SCALE_LEFT,
    Q_DEFAULT_LEFT,
)
from isaac_so_arm101.teacher_compat.dropout import BurstDropout  # noqa: E402
from isaac_so_arm101.teacher_compat.left_arm_sources import (  # noqa: E402
    RandomSearchLeftArm,
    ScriptedSweepLeftArm,
)

N_DOF = 6
QDOT_NORM = 0.15          # §5.1 term 2: qdot normalised by the deployment clamp
STALENESS_CAP = 30.0      # §7.4
CONFIDENCE_DECAY = 10.0   # Stage 1's PROVISIONAL formula, exp(-s/decay)
J5_CLIP = 0.7             # the adopted standard config (Stage 1g)
J5_COL = 4


# ════════════════════════════════════════════════════════════════════════════
# THE SEAM: whatever drives the left arm
# ════════════════════════════════════════════════════════════════════════════


class LeftArmDriver(ABC):
    """One method. This is the seam `v5-S` replaces.

    The reacher was trained against a MOVING left arm (ScriptedSweep / RandomSearch,
    amplitude and seed redrawn per episode), and Stage 1's metric 3 is defined as its
    success ratio under that disturbance. Deploying it against a static left arm would
    rehearse a condition it was never evaluated in, which is why a driver is required
    here at all rather than simply parking the arm.

    Swapping in the searcher later means writing one more subclass and changing one
    line in `build_left_arm_driver`. Nothing else in this module knows what is on the
    other side of `step()`.
    """

    @abstractmethod
    def step(self, q_left: np.ndarray) -> np.ndarray:
        """Return the commanded left-arm joint target `q_des_left` (6,), in rad."""

    @abstractmethod
    def describe(self) -> str:
        """One line for the run log, so a trace records what drove the left arm."""


class ScriptedLeftArmDriver(LeftArmDriver):
    """**STAND-IN, NOT A DESIGN COMMITMENT.**

    Reuses `teacher_compat/left_arm_sources.py` -- the exact sources the reacher was
    trained and evaluated against, so this rehearsal exercises the disturbance the
    acceptance numbers were measured under. It is a placeholder for `v5-S`, which will
    drive the left arm from the search policy instead.

    The sources are torch, per-env-batched, and rate-limited to
    `DEPLOY_RATE_LIMIT_RAD_PER_STEP` internally; this wraps one env of one source and
    converts at the boundary. Their contract is
    `q_cmd = Q_DEFAULT_LEFT + ACTION_SCALE_LEFT * a` (`left_arm_sources.py:24-26`),
    inverted here exactly as `ExogenousLeftArmAction` does in training.
    """

    def __init__(self, kind: str = "sweep_0.30", seed: int = 0, dt: float = 1.0 / 30.0):
        self.kind, self.seed, self.dt = kind, seed, dt
        dev = torch.device("cpu")
        if kind.startswith("sweep_"):
            amp = float(kind.split("_", 1)[1])
            self._src = ScriptedSweepLeftArm(1, dev, amplitude_rad=amp, dt=dt,
                                             joints=(0, 3), seed=seed)
        elif kind == "random_search":
            self._src = RandomSearchLeftArm(1, dev, sigma_rad=0.30, tau_s=4.0, dt=dt,
                                            joints=(0, 1, 2, 3, 4), seed=seed)
        elif kind == "static":
            self._src = None
        else:
            raise ValueError(f"unknown left-arm driver {kind!r}")
        self._q_default = torch.as_tensor(Q_DEFAULT_LEFT, dtype=torch.float32).unsqueeze(0)
        self._step = 0

    def step(self, q_left: np.ndarray) -> np.ndarray:
        if self._src is None:
            return np.asarray(Q_DEFAULT_LEFT, dtype=np.float64)
        qt = torch.as_tensor(q_left, dtype=torch.float32).unsqueeze(0)
        zero = torch.zeros(1, N_DOF)
        a = self._src(self._step, zero, qt)
        q_cmd = self._q_default + ACTION_SCALE_LEFT * a
        self._step += 1
        return q_cmd.squeeze(0).double().numpy()

    def describe(self) -> str:
        return f"ScriptedLeftArmDriver(kind={self.kind}, seed={self.seed}) [STAND-IN for v5-S]"


def build_left_arm_driver(kind: str, seed: int, dt: float) -> LeftArmDriver:
    """THE ONE LINE v5-S CHANGES."""
    return ScriptedLeftArmDriver(kind=kind, seed=seed, dt=dt)


# ════════════════════════════════════════════════════════════════════════════
# The parametric target estimate -- the SAME contract training used
# ════════════════════════════════════════════════════════════════════════════


class ParametricTargetEstimator:
    """`estimated_target_position` + `staleness` + `confidence`, per §5.7 / §7.4.

    Deliberately NOT a clean value. The reacher never saw a noiseless estimate in
    training, so feeding it one would rehearse an interface it was not trained on and
    would flatter the result. Nominal model, matching training exactly:
    bias `U(+-0.01)` m/axis per episode, sigma 0.01 m/axis per step, 1-step delay,
    plus the shared `BurstDropout` chain (90 visible / 45 occluded policy steps).
    """

    def __init__(self, true_target_world: np.ndarray, *, bias_mag: float = 0.01,
                 noise_std: float = 0.01, seed: int = 0,
                 mean_visible_steps: float = 90.0, mean_occluded_steps: float = 45.0):
        self.true = np.asarray(true_target_world, dtype=np.float64)
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)
        self.bias = self._rng.uniform(-bias_mag, bias_mag, size=3)
        self._burst = BurstDropout(1, "cpu", mean_visible_steps=mean_visible_steps,
                                   mean_occluded_steps=mean_occluded_steps, seed=seed)
        self._last_valid = self.true + self.bias
        self._pending = self._last_valid.copy()     # the 1-step delay buffer
        self._staleness = 0.0
        self._ever_fresh = False

    def update(self) -> tuple[np.ndarray, float, float]:
        """-> (estimate_world, staleness_norm, confidence). One POLICY step."""
        out = self._pending.copy()
        out_stale = self._staleness
        occluded = bool(self._burst.step()[0].item())
        if not occluded:
            self._last_valid = (self.true + self.bias
                                + self._rng.normal(0.0, self.noise_std, size=3))
            self._staleness = 0.0
            self._ever_fresh = True
        else:
            self._staleness += 1.0
        self._pending = self._last_valid.copy()
        conf = float(np.exp(-out_stale / CONFIDENCE_DECAY)) if self._ever_fresh else 0.0
        return out, min(out_stale, STALENESS_CAP) / STALENESS_CAP, conf


# ════════════════════════════════════════════════════════════════════════════
# Observation (26-D) and action -- the v5-R interface
# ════════════════════════════════════════════════════════════════════════════


class V5RObsBuilder:
    """§5.1's 26 terms, right arm only. No left-arm term of any kind, by design."""

    def __init__(self, right_robot, offset_right, arm: str = "right"):
        env = training_envelope(arm)
        self.c = np.asarray(env.c, dtype=np.float64)
        self.s = np.asarray(env.s, dtype=np.float64)
        self.right_robot = right_robot
        self.offset_right = np.asarray(offset_right, dtype=np.float64)
        self.last_action = np.zeros(N_DOF, dtype=np.float32)

    def ee_pos_local(self, q_right: np.ndarray) -> np.ndarray:
        """`right_link6` ORIGIN in the RIGHT BASE frame. Never `ee_position()`.

        §7.7 invariant 3 -- `ee_position()` adds a 20 cm gripper-TCP offset and is a
        documented trap. `joint_to_world_transforms[-1]` is the link origin.
        """
        import jax.numpy as jnp
        T = self.right_robot.joint_to_world_transforms(jnp.asarray(q_right))
        return np.asarray(T[-1][:3, 3], dtype=np.float64)

    def build(self, q_right, qdot_right, estimate_world, staleness_norm, confidence):
        q_norm = q_to_normalised(
            torch.as_tensor(q_right, dtype=torch.float64),
            torch.as_tensor(self.c), torch.as_tensor(self.s)).numpy()
        # Arms are placed by TRANSLATION ONLY (dual_env places bases with
        # basePosition and no orientation), so the right-base frame differs from the
        # rig frame by `offset_right` alone -- the same reason the Isaac dry run could
        # assert `right_base_link` is unrotated wrt the root.
        target_rb = np.asarray(estimate_world, np.float64) - self.offset_right
        ee_rb = self.ee_pos_local(q_right)
        obs = np.concatenate([
            q_norm,                                              # 1  (6)
            np.asarray(qdot_right, np.float64) / QDOT_NORM,      # 2  (6)
            self.last_action.astype(np.float64),                 # 3  (6)
            target_rb,                                           # 4  (3)
            target_rb - ee_rb,                                   # 5  (3)
            [staleness_norm],                                    # 6  (1)
            [confidence],                                        # 7  (1)
        ]).astype(np.float32)
        assert obs.shape == (26,), f"obs {obs.shape} != (26,)"
        return obs


def to_q_des_right(a: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """`q_des = c + s * clip(a, +-1)`, with the adopted `|a_j5| <= 0.7`.

    Calls D1's `normalised_to_q_des` -- the SAME function object
    `NormalisedJointPositionAction.process_actions` calls. The j5 narrowing is applied
    BEFORE it, exactly as `J5ClippedNormalisedJointPositionAction` does, so the two
    orderings cannot diverge.
    """
    a = np.asarray(a, dtype=np.float64).copy()
    a[J5_COL] = np.clip(a[J5_COL], -J5_CLIP, J5_CLIP)
    q_des, _ = normalised_to_q_des(
        torch.as_tensor(a).unsqueeze(0), torch.as_tensor(c).unsqueeze(0),
        torch.as_tensor(s).unsqueeze(0), clip=1.0)
    return q_des.squeeze(0).numpy()


__all__ = ["LeftArmDriver", "ScriptedLeftArmDriver", "build_left_arm_driver",
           "ParametricTargetEstimator", "V5RObsBuilder", "to_q_des_right",
           "bridge_position_target", "normalised_to_q_des", "q_to_normalised"]


# ════════════════════════════════════════════════════════════════════════════
# The adapter that lets `dual_policy_deploy.py`'s loop run v5-R unchanged
# ════════════════════════════════════════════════════════════════════════════


class V5RDeployAdapter:
    """Presents BOTH interfaces `dual_policy_deploy.py`'s loop expects.

    The loop does exactly four things with these two objects::

        obs   = obs_builder.build(qL, qR, qdotL, qdotR, target_source)
        a     = policy(obs)
        obs_builder.last_action = a.copy()
        q_des = policy.to_q_des(a)

    so one object bound to both names runs v5-R through the REAL deployment path --
    the same `--backend sim|real` ladder, the same CBF/QP, the same `env.step()`, the
    same logging and abort gates -- with no parallel loop to drift out of sync. An
    earlier attempt DID write a parallel loop and immediately reproduced a bug the real
    loop does not have: it omitted `env.step()`, so the arm never moved.

    THE LEFT ARM. v5-R emits 6 numbers for the right arm and has no left-arm output at
    all, so `to_q_des` fills the left half from the `LeftArmDriver` seam. It uses the
    `q_left` stashed by `build()` in the same policy tick, which is the same measurement
    the right-arm half sees.
    """

    def __init__(self, right_robot, offset_right, policy_path: str,
                 true_target_world, left_driver: LeftArmDriver, *,
                 estimator_seed: int = 0, arm: str = "right"):
        env = training_envelope(arm)
        self.c = np.asarray(env.c, dtype=np.float64)
        self.s = np.asarray(env.s, dtype=np.float64)
        self._obs = V5RObsBuilder(right_robot, offset_right, arm=arm)
        self._net = torch.jit.load(policy_path, map_location="cpu").eval()
        self._left = left_driver
        self._est = ParametricTargetEstimator(true_target_world, seed=estimator_seed)
        self._q_left = np.asarray(Q_DEFAULT_LEFT, dtype=np.float64)
        self.last_estimate = np.asarray(true_target_world, dtype=np.float64)
        self.last_staleness = 0.0
        self.last_confidence = 1.0

    # -- obs_builder role -----------------------------------------------------
    @property
    def last_action(self) -> np.ndarray:
        """12-D for the RUN LOG; the 6-D truth lives on the inner obs builder.

        `RunLogger.add` reshapes `action` to (12,) because v3 emitted 12 numbers.
        v5-R emits 6 and has no left-arm output, so the left half is logged as NaN --
        which is the honest record: nothing chose those values, the LeftArmDriver seam
        did, and it is not the policy's action.
        """
        out = np.full(2 * N_DOF, np.nan)
        out[N_DOF:] = self._obs.last_action
        return out

    @last_action.setter
    def last_action(self, a) -> None:
        self._obs.last_action = np.asarray(a, np.float32).reshape(N_DOF)

    def build(self, q_left, q_right, qdot_left, qdot_right, target_source):
        """`target_source` is accepted for signature compatibility and NOT used.

        v5-R's estimate must come from the parametric contract it trained against --
        bias, sigma, 1-step delay and burst dropout -- not from the clean manual point
        `ManualTargetSource` hands out. Feeding it a clean value would rehearse an
        interface the policy has never seen. The manual point is the GROUND TRUTH the
        estimator corrupts, and it was passed to this object's constructor.
        """
        self._q_left = np.asarray(q_left, dtype=np.float64)
        est, stale, conf = self._est.update()
        self.last_estimate, self.last_staleness, self.last_confidence = est, stale, conf
        return self._obs.build(q_right, qdot_right, est, stale, conf)

    # -- policy role ----------------------------------------------------------
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self._net(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()

    def to_q_des(self, a: np.ndarray) -> np.ndarray:
        """(12,) = [left from the SEAM, right from D1's shared envelope map]."""
        return np.concatenate([self._left.step(self._q_left),
                               to_q_des_right(a, self.c, self.s)])


__all__ += ["V5RDeployAdapter"]
