"""STAGE 0 — the integration contract of STAGE0_MODULAR_SPEC_2026-08-24.md §7.

**This package currently contains NO code, only tests.** That is deliberate and is
itself a finding: §7.7 lists six invariants that must hold before anything trains, and
five of them can be asserted today against seams that already exist, but the §7.1
ADAPTER those invariants are nominally about **has not been built**. See
``tests/test_stage0_contract.py`` for exactly what exists and what does not.

When the adapter is built it belongs here -- it is the one place §7.2 steps 1-5 (frame
composition, perception optical frame -> ``right_base_link``) may happen, and putting it
in a package with no ``isaaclab`` import keeps it testable in milliseconds, the same
reasoning that put the D1/D2 arithmetic in ``bridge/``.
"""
