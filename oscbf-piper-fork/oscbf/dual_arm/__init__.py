"""Dual-arm Piper: two arms, mutually collision-aware, OSCBF-filtered.

Built on the sim_to_real plug pattern (PyBullet sim now, real CAN later),
NOT Genesis - so the same code path reaches the two physical Pipers.

Scene/geometry conventions follow oscbf/examples/genesis/piper_dual_arm.py:
    left  arm base offset = (0, -0.15, 0)
    right arm base offset = (0, +0.15, 0)
both facing +x, 30 cm apart.
"""
