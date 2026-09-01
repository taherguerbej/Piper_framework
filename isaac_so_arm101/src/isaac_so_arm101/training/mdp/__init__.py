"""Teacher-specific MDP terms (obs + rewards) for dual-Piper active perception."""

from .dual_piper_teacher_obs import *  # noqa: F401, F403
from .dual_piper_v4a_metrics import *  # noqa: F401, F403
from .dual_piper_left_exogenous_action import *  # noqa: F401, F403
from .dual_piper_v5r_obs import *  # noqa: F401, F403
from .dual_piper_v5r_rewards import *  # noqa: F401, F403
from .dual_piper_v5r_j5_probe import *  # noqa: F401, F403
from .dual_piper_j5_clipped_action import *  # noqa: F401, F403

# STAGE 3 / v5-S, the searcher. Imported AFTER the v5-R modules deliberately:
# `dual_piper_v5s_obs.left_q_norm` and `dual_piper_v5r_obs.left_q_norm` are the same
# four-line `_q_norm` call on whatever joints `asset_cfg` selects -- the v5-S copy exists
# so the searcher's actor term reads from its own module -- so the shadowing is a no-op.
# Verified by `scripts/analysis/v5s_smoke.py`, which asserts the two are the same object
# or produce identical output before anything is trained on it.
from .dual_piper_right_exogenous_action import *  # noqa: F401, F403
from .dual_piper_v5s_obs import *  # noqa: F401, F403
from .dual_piper_v5s_rewards import *  # noqa: F401, F403
