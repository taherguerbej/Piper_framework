"""Phase A shared loader (AP_PHASE_A_DESIGN_2026-09-12.md §2). CPU only.

Row conventions (verified, HANDOFF_STEP69 / critic 2026-09-12):
  s_0                = start_state.npz['vf'][e]
  s_k (k >= 1)       = ap2.npz['vf'][k-1, e]
  decision at s_k    = ap2.npz['exited'][k, e]     (recorded BEFORE env.step)
  adapter row j      = the observation AFTER action j == state s_(j+1)   (same row index as ap2 vf[j])
So the perception the stop reads at decision k is adapter row k-1, and the truth it is scored
against is s_k = ap2 vf[k-1]. The frozen scorer (ap_episode_first_stop_v1.score_episode) owns
the A/B/C classes; nothing here re-implements it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from ap_episode_first_stop_v1 import load_contract, score_episode  # noqa: E402

CONTRACT_PATH = ROOT / "AP_EPISODE_CONTRACT_first_stop_v1.json"
K1_MIXED = ROOT / "p3_results" / "stage0b" / "k1_mixed"
SEEDS = (12345, 12346, 12347)
DRIVERS = ("circle", "memory", "oracle")
OUT_ROOT = ROOT / "p3_results" / "phaseA"

# the frozen (p) predicate, PERCEPTION_SPEC_V1.md §4 / perception_spec_v1.py:121-123
STOP_VF_LO, STOP_VF_HI, STOP_HOLD = 0.90, 1.036, 10
CLEAR_THRESHOLD = 0.90
CLAIM_BORDER_PX = 20.0
T_RANGE = 0.90      # c_hat claim threshold (adapter :719)
T_NONE = 0.10       # LIVE threshold (adapter :716)


def load_contract_frozen():
    return load_contract(CONTRACT_PATH)


def load_cell(cell: Path) -> dict:
    cell = Path(cell)
    d = {"cell": cell, "name": cell.name}
    for f in ("ap2", "adapter", "per_env", "start_state", "wall_exec", "radial", "frame", "obs_v1"):
        p = cell / f"{f}.npz"
        if p.exists():
            d[f] = np.load(p)
    j = cell / "ap1_osc.json"
    if j.exists():
        d["json"] = json.loads(j.read_text())
    return d


def cell_seed(d: dict) -> int:
    if "json" in d and "seed" in d["json"]:
        return int(d["json"]["seed"])
    return int(d["per_env"]["seed"]) if "per_env" in d else -1


def states_of(z, s, e) -> np.ndarray:
    """[s_0, s_1, ..., s_T] as float64 for env e (T = ap2 rows)."""
    return np.concatenate(([float(s["vf"][e])], np.asarray(z["vf"][:, e], dtype=np.float64)))


def outcomes(d: dict, contract) -> list:
    z, s = d["ap2"], d["start_state"]
    n = z["vf"].shape[1]
    return [score_episode(s["vf"][e], z["vf"][:, e], z["exited"][:, e], contract) for e in range(n)]


def stop_hot_rows(a) -> np.ndarray:
    """The (p) 'hot' predicate per adapter row: finite vf_hat in [0.90, 1.036] AND claim."""
    vfh = np.asarray(a["vf_hat"], dtype=np.float64)
    claim = np.asarray(a["claim"], dtype=bool)
    return np.isfinite(vfh) & (vfh >= STOP_VF_LO) & (vfh <= STOP_VF_HI) & claim


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return int(best)


def k1_mixed_cells() -> list:
    return [K1_MIXED / f"{drv}_seed{s}" for drv in DRIVERS for s in SEEDS]


def quantiles(x, qs=(0, 10, 50, 90, 100)) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"p{q}": None for q in qs} | {"n": 0}
    return {f"p{q}": float(np.percentile(x, q)) for q in qs} | {"n": int(x.size)}


def write_csv(path: Path, rows: list, cols: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")


def md_table(cols: list, rows: list) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)
