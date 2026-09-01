"""STAGE 1 / v5-R — the left arm as an EXOGENOUS disturbance, owned by nobody.

`STAGE0_MODULAR_SPEC_2026-08-24.md` §5.7 and §7.3: `left_joint1..6` are not part of
`v5-R`'s action space, are not observed by its actor, and are driven during Stage 1 by
`teacher_compat/left_arm_sources.py` -- the P0.2 harness, reused wholesale.

WHY AN ACTION TERM WITH ``action_dim = 0``
------------------------------------------
The left arm needs a hook that fires exactly once per POLICY step (to advance the source
at 30 Hz) and once per PHYSICS step (to hold the target). `ActionTerm` is the only
manager that gives both, and `ActionManager.process_actions` slices the incoming action
as ``action[:, idx : idx + term.action_dim]`` (`action_manager.py:390`) -- with
``action_dim = 0`` that is a well-formed empty `(N, 0)` tensor and `total_action_dim`
stays **6**. So the policy's action space is the right arm alone, exactly as §5.2
specifies, while the left arm still gets a first-class per-step seam.

The alternatives were worse. An `interval` event fires at `manager_based_rl_env.py:233`,
*after* the physics loop and the reward computation, so the left target would land one
policy step late. A custom `_pre_physics_step` override would work but hides the left arm
from the action manager, and `dual_piper_v4a_metrics.py` reads action terms by name.

THE THREE THINGS RANDOMISED PER EPISODE (§5.7)
----------------------------------------------
1. **which source** -- drawn from a bank of `ScriptedSweepLeftArm` amplitudes plus
   `RandomSearchLeftArm`. Per-env, redrawn on reset.
2. **the posture anchor** -- uniform over the **0.9 envelope**, NOT `Q_DEFAULT_LEFT`.
   v3 saw exactly one anchor and parked j2-j6 on their hard stops (A-vs-C state histogram
   overlap 0.007-0.038, near-disjoint). `v5-R` must see the whole legal set.
3. **the source's own RNG** -- `RandomSearchLeftArm` draws from its own generator.

The anchor is applied OUTSIDE the sources rather than by mutating them. Every source in
`left_arm_sources.py` sweeps about the module constant `Q_DEFAULT_LEFT` and indexes it as
a scalar per joint (`ScriptedSweepLeftArm.__call__`: ``self.q_default[j] + ...``), so an
`(N, 6)` per-env anchor cannot be substituted without editing the P0.2 harness -- which
would invalidate the P0.2 results that harness produced. Instead this term takes the
source's own command and shifts it by a per-env constant, then clamps to the envelope.
A constant shift has zero rate, and clamping is 1-Lipschitz, so **the source's
0.15 rad/s rate legality survives both operations unchanged**.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from isaac_so_arm101.teacher_compat.contract import ACTION_SCALE_LEFT, Q_DEFAULT_LEFT
from isaac_so_arm101.teacher_compat.left_arm_sources import (
    RandomSearchLeftArm,
    ScriptedSweepLeftArm,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

#: Sweep amplitudes the reacher trains against. The evaluation set in §5.8 metric 3 is
#: {0.15, 0.30, 0.50} plus RandomSearch; training sees the same family so the gate
#: measures generalisation across postures, not across an unseen disturbance class.
TRAIN_SWEEP_AMPLITUDES = (0.15, 0.30, 0.50)


#: Minimum height of every left link ORIGIN above the ground plane for an anchor to be
#: usable. Link geometry extends past the origin, so this is a margin, not a contact test.
ANCHOR_MIN_LINK_Z = 0.08


def sample_ground_clear_anchors(
    n: int, seed: int = 0, min_z: float = ANCHOR_MIN_LINK_Z, oversample: int = 3
) -> "np.ndarray":
    """Anchors uniform over the 0.9 envelope, REJECTING those that hit the floor.

    WHY THIS EXISTS -- a §5.7 defect found by the dry run, not anticipated by the spec.
    §5.7 says the left posture anchor is "randomised per episode over the 0.9 envelope".
    Taken literally that is not implementable: **a joint box is not a set of physically
    valid postures.** Measured over 20 000 uniform draws, **15.8%** put a left link origin
    below z = 0.02 m, i.e. inside the ground plane -- driven by j2 (corr −0.63 with the
    minimum link height) and j3 (−0.30). Teleporting the arm into the floor produced an
    explosive contact impulse: `left_joint4` left its **HARD** limit by 12.4 rad within
    three physics steps, at 9.6 rad/step.

    The filter is a physical-validity test, not a range restriction, and it is cheap:
    **77.4% of draws survive, and every joint keeps its full envelope range** (only j2's
    spread narrows, std 0.693 vs 0.818). Self-collision was measured over the same set and
    never binds -- the closest non-adjacent link-origin pair is 0.058 m, with 0% below
    0.05 m -- so no self-collision term is needed here.

    Uses `perception/fk.py`'s URDF-parsed chain, so the geometry stays in sync with the
    URDF automatically and nothing about the arm is typed here.
    """
    import numpy as np

    from isaac_so_arm101.bridge import training_envelope
    from isaac_so_arm101.perception import geometry
    from isaac_so_arm101.perception.fk import load_left_arm_joints

    env = training_envelope("left")
    joints = load_left_arm_joints()
    rng = np.random.default_rng(seed)
    q = env.soft_lo + rng.uniform(size=(n * oversample, 6)) * (env.soft_hi - env.soft_lo)

    # Rodrigues, vectorised over samples. Each joint's axis is FIXED, so the whole batch
    # of rotations for one joint is two outer products and a couple of scalars -- a
    # per-sample Python call to geometry.axis_angle_to_matrix would be ~600k calls here.
    T = np.broadcast_to(np.eye(4), (q.shape[0], 4, 4)).copy()
    z_min = np.full(q.shape[0], np.inf)
    for i, j in enumerate(joints):
        fixed = np.eye(4)
        fixed[:3, :3] = geometry.rpy_to_matrix(j.rpy)
        fixed[:3, 3] = j.xyz
        T = T @ fixed

        axis = np.asarray(j.axis, dtype=np.float64)
        axis = axis / np.linalg.norm(axis)
        K = np.array([[0.0, -axis[2], axis[1]],
                      [axis[2], 0.0, -axis[0]],
                      [-axis[1], axis[0], 0.0]])
        th = q[:, i][:, None, None]
        rot = np.broadcast_to(np.eye(4), (q.shape[0], 4, 4)).copy()
        rot[:, :3, :3] = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
        T = T @ rot
        z_min = np.minimum(z_min, T[:, 2, 3])

    keep = q[z_min >= min_z]
    if len(keep) < n:
        raise RuntimeError(
            f"only {len(keep)}/{n} ground-clear anchors at min_z={min_z}; raise oversample"
        )
    return keep[:n]


def build_default_source_bank(
    num_envs: int, device: torch.device | str, dt: float, seed: int = 0
) -> list:
    """`ScriptedSweepLeftArm` at each training amplitude, plus `RandomSearchLeftArm`.

    Each source is built at the FULL env count and stepped for every env every step;
    which env consumes which source is chosen per episode. They are a handful of
    elementwise ops on `(N, 6)` tensors, so running all four costs far less than the
    bookkeeping to run one.

    `period_s=None` asks each sweep for its own shortest rate-feasible period
    (`min_feasible_period_s`). At the 0.15 rad/s clamp a 0.50 rad sweep needs ~21 s --
    which does NOT fit P0.2's 20 s episode but DOES fit this env's 36 s one, so the
    large-amplitude sweep is executed at its nominal amplitude here rather than being
    silently clipped into a triangle wave.
    """
    bank = [
        ScriptedSweepLeftArm(
            num_envs, device, amplitude_rad=a, dt=dt, joints=(0, 3), seed=seed + i
        )
        for i, a in enumerate(TRAIN_SWEEP_AMPLITUDES)
    ]
    bank.append(
        RandomSearchLeftArm(
            num_envs, device, sigma_rad=0.30, tau_s=4.0, dt=dt,
            joints=(0, 1, 2, 3, 4), seed=seed + 100,
        )
    )
    return bank


class ExogenousLeftArmAction(ActionTerm):
    """Drives `left_joint1..6` from the P0.2 source bank. Consumes no policy action."""

    cfg: "ExogenousLeftArmActionCfg"

    def __init__(self, cfg: "ExogenousLeftArmActionCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        self._asset: Articulation = env.scene[cfg.asset_name]
        self._joint_ids, self._joint_names = self._asset.find_joints(cfg.joint_names)
        if len(self._joint_ids) != 6:
            raise ValueError(f"expected 6 left joints, matched {self._joint_names}")

        dev, N = self.device, self.num_envs
        soft = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, :]
        self._soft_lo, self._soft_hi = soft[0, :, 0], soft[0, :, 1]
        self._q_default = torch.as_tensor(
            Q_DEFAULT_LEFT, dtype=torch.float32, device=dev
        ).unsqueeze(0)

        # FOLD THE RUN SEED IN. `train.py` sets `env_cfg.seed` from `--seed` (:120) but
        # nothing propagates it into an action term's own cfg, so three "different seeds"
        # would otherwise share one left-arm disturbance stream -- identical source draws,
        # identical anchor pool, identical RandomSearch trajectories. The across-seed
        # spread the §5.8 3-seed requirement is meant to measure would then be network
        # init and PPO sampling only. Evaluation pins `cfg.seed` explicitly and is
        # unaffected: the same fold gives the same held-out stream for every checkpoint.
        seed = int(cfg.seed) + 1_000_003 * int(getattr(env.cfg, "seed", 0) or 0)

        self._sources = cfg.source_factory(N, dev, env.step_dt, seed)
        self._src_gen = torch.Generator(device=dev)
        self._src_gen.manual_seed(seed + 7919)

        # The ground-clear anchor pool, built once. Drawn from per episode rather than
        # rejection-sampled online: rejection needs a variable-length loop on the GPU,
        # and a fixed pool of 16 384 postures is far more than 4096 envs can exhaust
        # within a run while being an unbiased sample of the accepted set.
        self._anchor_pool = torch.as_tensor(
            sample_ground_clear_anchors(cfg.anchor_pool_size, seed=seed),
            dtype=torch.float32,
            device=dev,
        )

        self._which = torch.zeros(N, dtype=torch.long, device=dev)
        self._anchor_offset = torch.zeros(N, 6, device=dev)
        self._q_des = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        self._step = 0
        self.reset()

    # -- ActionTerm interface -------------------------------------------------

    @property
    def action_dim(self) -> int:
        """Zero. The left arm is exogenous; the policy does not command it."""
        return 0

    @property
    def raw_actions(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 0, device=self.device)

    @property
    def processed_actions(self) -> torch.Tensor:
        """`q_des` for the six left joints -- what this term is actually commanding."""
        return self._q_des

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Draw the episode's source and posture anchor, and PLACE the arm at the anchor.

        Order matters and is safe: `manager_based_rl_env._reset_idx` applies reset EVENTS
        at `:360` and only then calls `action_manager.reset` at `:372`, so the joint state
        written here is not overwritten by `reset_right_joints`.

        The arm is MOVED to the anchor rather than having the anchor added as an offset to
        wherever it happened to be. The first dry run caught why: adding a constant offset
        of up to ~2 rad at t=0 is a step change in `q_des`, and the arm chased it at the
        actuator's velocity limit -- 0.088 rad/step measured, 18x the 0.005 rad/step the
        deployment clamp allows. The disturbance has to be clamp-legal to be honest, and a
        teleport at reset is not a rate violation because no episode is running yet.
        """
        idx = slice(None) if env_ids is None else env_ids
        n = self.num_envs if isinstance(idx, slice) else len(idx)

        # (1) which source, per episode
        self._which[idx] = torch.randint(
            0, len(self._sources), (n,), generator=self._src_gen, device=self.device
        )
        # (2) the posture anchor: uniform over the 0.9 envelope, restricted to the
        # ground-clear subset (77.4% of it -- see sample_ground_clear_anchors). NOT
        # Q_DEFAULT_LEFT, which is the single posture v3 saw.
        pick = torch.randint(
            0, self._anchor_pool.shape[0], (n,), generator=self._src_gen, device=self.device
        )
        anchor = self._anchor_pool[pick]
        self._anchor_offset[idx] = anchor - self._q_default
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if isinstance(idx, slice)
            else torch.as_tensor(env_ids, device=self.device)
        )
        self._asset.write_joint_state_to_sim(
            anchor, torch.zeros_like(anchor), joint_ids=self._joint_ids, env_ids=ids
        )

        # (3) the sources' own state, restarted at Q_DEFAULT_LEFT -- the centre of their
        # own sweep. Combined with the anchor offset that puts `q_des` at exactly the
        # anchor on step 0, so the episode opens with zero command discontinuity.
        # ALL sources are reset for these envs: an env may draw a different source next
        # episode and must not inherit stale internal state.
        q_at_default = self._q_default.expand(self.num_envs, 6)
        for src in self._sources:
            src.reset(env_ids, q_at_default)
        self._q_des[idx] = anchor

    def process_actions(self, actions: torch.Tensor) -> None:
        """Once per POLICY step. `actions` is `(N, 0)` and is ignored by construction."""
        q_left = self._asset.data.joint_pos[:, self._joint_ids]
        zero = torch.zeros(self.num_envs, 6, device=self.device)

        # Each source returns a NORMALISED left action in v3's parameterisation:
        # q_cmd = Q_DEFAULT_LEFT + ACTION_SCALE_LEFT * a (left_arm_sources.py:24-26).
        # Inverting that documented contract is how the commanded joint target is
        # recovered without touching the source's private state.
        q_cmd = torch.stack(
            [
                self._q_default + ACTION_SCALE_LEFT * src(self._step, zero, q_left)
                for src in self._sources
            ],
            dim=0,
        )  # (S, N, 6)
        sel = self._which.view(1, -1, 1).expand(1, self.num_envs, 6)
        q_sel = q_cmd.gather(0, sel).squeeze(0)

        self._q_des = torch.clamp(
            q_sel + self._anchor_offset, self._soft_lo, self._soft_hi
        )
        self._step += 1

    def apply_actions(self) -> None:
        """Once per PHYSICS step. Re-assert the latched target; no feedback term here.

        The sources are already rate-limited to 0.005 rad/step = the 0.15 rad/s
        deployment clamp, so the COMMAND itself never asks for more than the deployed
        left arm could execute. No bridge emulator is needed on this arm: emulating a
        bridge on top of an already-clamp-legal command would slow it below the clamp
        and understate the disturbance the reacher must tolerate.
        """
        self._asset.set_joint_position_target(self._q_des, joint_ids=self._joint_ids)


@configclass
class ExogenousLeftArmActionCfg(ActionTermCfg):
    """Configuration for :class:`ExogenousLeftArmAction`."""

    class_type: type[ActionTerm] = ExogenousLeftArmAction

    joint_names: list[str] = ["left_joint.*"]
    seed: int = 0
    anchor_pool_size: int = 16384
    source_factory: callable = build_default_source_bank
    """`(num_envs, device, dt, seed) -> list[LeftArmSource]`. Swapped at evaluation to
    pin ONE source, which is how §5.8 metric 3 isolates each disturbance."""
