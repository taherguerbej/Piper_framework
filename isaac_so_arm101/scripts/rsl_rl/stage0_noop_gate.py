#!/usr/bin/env python3
"""STAGE-0 item 0 -- the NO-OP GATE. Does today's code still reproduce a frozen AP cell?

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_noop_gate.py REF NEW

REF and NEW are two `ap1_osc.py` launch dirs. Every array in every `.npz` they share is compared
ELEMENT-FOR-ELEMENT (exact equality, NaN-aware), and every scalar in `ap1_osc.json` alongside it.
The gate PASSES only when nothing differs.

WHICH CELLS THIS IS VALID ON. `--mode sweep` only. A `--mode ap2` (or `latch`) cell runs the student
IN THE LOOP -- the renderer is not bit-reproducible, the driver closes on the student's claims, and a
sub-percent render difference compounds over 300 steps (AP3_CLOSEOUT section 5; observed 2026-09-09,
the same env reaching drive-vf max 0.924 in one run and 0.859 in another). Handing this gate an ap2
cell measures the renderer, not the code change. `ap1_osc.py:533` installs the student for
latch/ap2 and for nothing else, which is why a sweep cell is the valid reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _eq(a: np.ndarray, b: np.ndarray) -> tuple[bool, str]:
    if a.shape != b.shape:
        return False, f"shape {a.shape} vs {b.shape}"
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        same = np.array_equal(a, b, equal_nan=True)
        if same:
            return True, ""
        d = np.abs(np.nan_to_num(a.astype(np.float64)) - np.nan_to_num(b.astype(np.float64)))
        n = int((~np.isclose(a, b, rtol=0, atol=0, equal_nan=True)).sum())
        return False, f"{n}/{a.size} elements differ, max|d| {d.max():.6e}"
    same = bool(np.array_equal(a, b))
    return same, "" if same else f"{int((a != b).sum())}/{a.size} elements differ"


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    ref, new = Path(sys.argv[1]), Path(sys.argv[2])
    fails, checked = [], 0

    jr, jn = json.loads((ref / "ap1_osc.json").read_text()), json.loads((new / "ap1_osc.json").read_text())
    if jr.get("mode") != "sweep":
        print(f"REFUSING: reference mode is {jr.get('mode')!r}, not 'sweep' -- see this file's docstring.")
        return 2
    #: wall_clock_s is the one field that MUST differ; leaf_place is the new field under test.
    SKIP = {"wall_clock_s"}
    for k in sorted(set(jr) | set(jn)):
        if k in SKIP:
            continue
        checked += 1
        if jr.get(k, "<missing>") != jn.get(k, "<missing>"):
            fails.append(f"json[{k}]: {jr.get(k, '<missing>')!r} vs {jn.get(k, '<missing>')!r}")

    names = sorted({p.name for p in ref.glob("*.npz")} | {p.name for p in new.glob("*.npz")})
    for nm in names:
        if not (ref / nm).exists() or not (new / nm).exists():
            fails.append(f"{nm}: present in only one dir")
            continue
        za, zb = np.load(ref / nm), np.load(new / nm)
        if set(za.files) != set(zb.files):
            fails.append(f"{nm}: key sets differ ({sorted(set(za.files) ^ set(zb.files))})")
        for key in sorted(set(za.files) & set(zb.files)):
            checked += 1
            ok, why = _eq(za[key], zb[key])
            if not ok:
                fails.append(f"{nm}[{key}]: {why}")

    print(f"NO-OP GATE  ref {ref}\n            new {new}")
    print(f"  arrays + scalars compared: {checked}")
    if fails:
        print(f"  FAIL -- {len(fails)} difference(s):")
        for f in fails[:40]:
            print(f"    {f}")
        return 1
    print("  PASS -- every array and scalar identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
