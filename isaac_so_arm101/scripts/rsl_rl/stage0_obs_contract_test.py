#!/usr/bin/env python3
"""STAGE-0 item 7 -- the RL_AP_OBS_SPEC_V0 contract test.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_obs_contract_test.py CELL

Four assertions, each of which must be able to FAIL:
  1. the assembled observation is finite everywhere (no NaN ever reaches a policy);
  2. its width equals sum(field dims), and the field index covers it with no gap or overlap;
  3. every declared source names an array the cell actually carries;
  4. NO PRIVILEGED ARRAY is read -- the assembler is parsed and every np.load key it touches is
     checked against PRIVILEGED_DENYLIST. This is the one that matters: it is what stops a privileged
     quantity being wired into the policy input by an edit that looks harmless.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import rl_ap_obs_spec_v0 as SPEC  # noqa: E402


def keys_read_by_assembler() -> set[str]:
    """Every string literal used as a subscript on `a` or `z` inside assemble_from_cell."""
    src = Path(SPEC.__file__).read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "assemble_from_cell")
    out = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ("a", "z"):
            k = node.slice
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                out.add(k.value)
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            out.add(node.left.value)          # the "b_fed" not in a.files guard
    return out


def main() -> int:
    cell = Path(sys.argv[1])
    X, idx = SPEC.assemble_from_cell(cell)
    fails = []
    if not np.isfinite(X).all():
        fails.append(f"non-finite observation: {int((~np.isfinite(X)).sum())} entries")
    if X.shape[-1] != SPEC.OBS_DIM:
        fails.append(f"width {X.shape[-1]} != OBS_DIM {SPEC.OBS_DIM}")
    cov = np.zeros(SPEC.OBS_DIM, int)
    for f in SPEC.FIELDS:
        cov[idx[f.name]] += 1
    if not (cov == 1).all():
        fails.append(f"field index does not tile the vector: {cov.tolist()}")
    read = keys_read_by_assembler()
    # EXACT names, not substrings: `vf_hat` is the DEPLOYABLE stop signal (n_red / n_fp_hat, computed
    # from the rendered image) and contains the substring "vf", which is the PRIVILEGED analytic label.
    # A substring test conflates them and fails a correct spec.
    bad = sorted(k for k in read if k in SPEC.PRIVILEGED_DENYLIST)
    if bad:
        fails.append(f"PRIVILEGED ARRAY READ INTO THE OBSERVATION: {bad}")
    a = np.load(cell / "adapter.npz"); z = np.load(cell / "ap2.npz")
    missing = sorted(k for k in read if k not in a.files and k not in z.files)
    if missing:
        fails.append(f"assembler reads arrays the cell does not carry: {missing}")
    print(f"RL_AP_OBS_SPEC_V0 contract on {cell.name}")
    print(f"  rows {X.shape[0]}x{X.shape[1]}  dim {X.shape[2]}  arrays read: {sorted(read)}")
    print(f"  privileged denylist entries: {len(SPEC.PRIVILEGED_DENYLIST)}  -> violations: {len(bad)}")
    if fails:
        print("  FAIL"); [print(f"    {f}") for f in fails]; return 1
    print("  PASS -- finite, tiled, sourced, and free of privileged inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
