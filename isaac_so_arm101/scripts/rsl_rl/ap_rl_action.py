"""Phase C — the ONE action mapping shared by training (`ap_rl_env.step`) and evaluation (`ap1_osc.py --driver policy`).

PHASE_B_PREREG_2026-09-13.md §8 amendment (2026-09-13, "action mapping = normalise-raw"): the actor's raw 2-D output a is
mapped to the unit tangent direction a / ||a|| with NO clipping; ||a|| <= ACTION_DEAD keeps the previous direction (the
drivers' stuck rule). `clip_actions` of the PPO cfg is NOT applied on this path (there is no RslRlVecEnvWrapper), and it is
not wanted: clipping a direction vector first compresses every heading with ||a|| > 1 toward the diagonals ([2, 1] -> 26.6 deg
raw, 45 deg clipped). Unclipped, the heading is exactly atan2(a) and ||mu|| is the policy's own precision knob.

Non-finite input is a fault (raised), never silently mapped. Also the seeding protocol that gives `training_seed` ownership
of the actor initialisation (PHASE_B §1.2; the env seeds torch with the scene seed during construction).
"""
from __future__ import annotations

import numpy as np
import torch

ACTION_DEAD = 0.05            # ||a|| <= this keeps the previous direction (strict >, as in the drivers' stuck rule)


def direction_from_action(a: torch.Tensor, prev_dirs: torch.Tensor, dead: float = ACTION_DEAD) -> torch.Tensor:
    """(B, 2) raw actor output -> (B, 2) float64 unit direction; rows with ||a|| <= dead return prev_dirs' row.

    Raises ValueError on a non-finite action or a wrong shape; asserts prev_dirs is unit (the state it keeps must be valid)."""
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"action must be (B, 2), got {tuple(a.shape)}")
    a2 = a.detach().to(prev_dirs.device, torch.float64)
    if not torch.isfinite(a2).all():
        bad = torch.nonzero(~torch.isfinite(a2).all(dim=1)).flatten().tolist()
        raise ValueError(f"non-finite action on envs {bad[:16]}{'...' if len(bad) > 16 else ''}")
    if prev_dirs.shape != a2.shape:
        raise ValueError(f"prev_dirs must be (B, 2), got {tuple(prev_dirs.shape)}")
    nrm = a2.norm(dim=-1, keepdim=True)
    return torch.where(nrm > dead, a2 / nrm.clamp(min=1e-300), prev_dirs.to(torch.float64))


def seed_policy_init(training_seed: int) -> None:
    """Call IMMEDIATELY before constructing the runner / ActorCritic: the env construction re-seeds torch with the scene
    seed and consumes the global streams in its resets, so without this the actor init would depend on the scene seed and
    the reset workload, not on `training_seed` (design-audit finding 3)."""
    torch.manual_seed(int(training_seed)); np.random.seed(int(training_seed))
