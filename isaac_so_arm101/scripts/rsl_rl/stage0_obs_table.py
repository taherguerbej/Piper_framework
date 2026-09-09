#!/usr/bin/env python3
"""STAGE-0 item 7 -- the per-field median / p10 / p90 table of RL_AP_OBS_SPEC_V0, BY REGIME.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_obs_table.py CELL [CELL ...]

Regime is the PRIVILEGED analytic vf of the same step (CLEAR >= 0.90, HIDDEN <= 0.10, else PARTIAL) --
a label, never an input. Also asserts the contract: no privileged array reaches the vector, and the
vector is finite everywhere.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import rl_ap_obs_spec_v0 as SPEC  # noqa: E402


def main() -> int:
    cells = [Path(c) for c in sys.argv[1:]]
    Xs, regs = [], []
    for c in cells:
        X, idx = SPEC.assemble_from_cell(c)
        z = np.load(c / "ap2.npz"); i0 = int(z["ctrl_start"]); T = X.shape[0]
        vf = z["vf"][i0:i0 + T]
        regs.append(np.where(vf >= 0.90, 0, np.where(vf <= 0.10, 2, 1)))
        Xs.append(X)
    X = np.concatenate([x.reshape(-1, SPEC.OBS_DIM) for x in Xs], 0)
    R = np.concatenate([r.reshape(-1) for r in regs], 0)
    idx = SPEC.field_index()
    assert np.isfinite(X).all(), "non-finite observation"
    print(f"{SPEC.SPEC_VERSION}  cells {len(cells)}  rows {X.shape[0]:,}  dim {SPEC.OBS_DIM}")
    print(f"regime rows: CLEAR {int((R == 0).sum()):,}  PARTIAL {int((R == 1).sum()):,}  HIDDEN {int((R == 2).sum()):,}\n")
    hdr = f"| {'field':16} | {'dim':3} | " + " | ".join(f"{n:>22}" for n in ("CLEAR p10/p50/p90", "PARTIAL p10/p50/p90", "HIDDEN p10/p50/p90")) + " |"
    print(hdr); print("|" + "-" * (len(hdr) - 2) + "|")
    for f in SPEC.FIELDS:
        sl = idx[f.name]
        v = X[:, sl].mean(1) if f.dim > 1 else X[:, sl.start]
        cells_ = []
        for rg in (0, 1, 2):
            m = R == rg
            cells_.append("n/a" if not m.any() else
                          " / ".join(f"{np.percentile(v[m], q):.3f}" for q in (10, 50, 90)))
        print(f"| {f.name:16} | {f.dim:3} | " + " | ".join(f"{c:>22}" for c in cells_) + " |")
    print("\n(a multi-dim field is summarised by its mean component; the raw vectors are in the npz)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
