# D2-2 amendment 4 — no search stop after the drive budget when the reach is on (2026-09-16 20:43, before D2-2a)

The as-registered OFF arm shows 27 of 186 contract TIMEOUTS latched: with `--best-return off` nothing masks the search-stop counter after
decision 300, so late stops in the hold window wrote the latch fields and v5-R reached from them. A stop after the budget is outside the
contract; it must not feed the reacher in either arm (in the D2 arm the returning mask already prevents it). Patch: `new_exit &= (k <
ap2_steps)` when `--d2-reach` is set. Bias direction of the artefact: in OFF's favour (conservative for D2). Recorded; D2-2a runs with it.
