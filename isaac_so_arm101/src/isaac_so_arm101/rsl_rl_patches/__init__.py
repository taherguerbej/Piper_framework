"""Changes this repo makes to the installed ``rsl_rl``, owned here rather than in the venv.

A SEPARATE PACKAGE, for the reason spelled out in ``bridge/__init__.py``: everything
under ``training/`` transitively imports ``isaaclab``, which needs a live
``SimulationApp``, so nothing there is reachable from an ordinary ``pytest`` run.
``rsl_rl`` itself is pure torch, so the patches and their tests live here and run in
milliseconds without a GPU -- which is what makes them checkable after a venv rebuild.

Importing this package applies the patches. ``training/agents/rsl_rl_ppo_cfg.py``
imports it, so every dual-Piper task registered through ``training/`` carries them.

- :mod:`~isaac_so_arm101.rsl_rl_patches.noise_std` — per-dimension action-noise-std
  logging (always on) and the opt-in ``RSL_RL_STD_CEILING`` clamp (inert unless set).
"""

from . import noise_std  # noqa: F401
