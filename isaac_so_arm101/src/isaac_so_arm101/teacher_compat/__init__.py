"""Frozen-teacher compatibility layer (STRATEGY_V2 P0.1 / P0.2).

Three pure-torch modules that must stay importable WITHOUT a live Isaac Sim
``SimulationApp`` — ``import isaaclab`` fails outside one, so every piece of this
logic that deserves an offline unit test lives here rather than under ``training/``:

- :mod:`~isaac_so_arm101.teacher_compat.contract` — P0.1 left-arm authority contract
- :mod:`~isaac_so_arm101.teacher_compat.left_arm_sources` — P0.2 conditions A-D
- :mod:`~isaac_so_arm101.teacher_compat.dropout` — correlated (bursty) dropout model
"""

from . import contract, dropout, left_arm_sources  # noqa: F401
