"""PHASE_B §6.1 / PROMPT_A item 9: the RL_AP_OBS_SPEC_V1 per-field reference table on the k1_mixed pool, BY REGIME (the privileged
true vf of the same decision: CLEAR >= 0.90, HIDDEN <= 0.10, else PARTIAL -- a label, never an input). Continuous fields:
median / p10 / p90; binary fields: prevalence. Later policies are flagged (never gated) at a median shift > 0.10 or a prevalence
change > 0.10 against this table. CPU only.

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasec_obs_table_v1.py [cells ...]   (default: the 9 frozen k1_mixed cells)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_ap_obs_spec_v1 import FIELDS, IDX, assemble_from_cell
from phasea_common import OUT_ROOT, ROOT, k1_mixed_cells, md_table

BINARY = {"claim", "latched", "src_live", "src_bridge", "src_prior", "stop_hot"}
cells = [ROOT / c for c in sys.argv[1:]] or k1_mixed_cells()
Xs, regs = [], []
for c in cells:
    X, _ = assemble_from_cell(c)
    z = np.load(c / "ap2.npz"); T = X.shape[0]
    # X[j] = o_(j+1) reads the state after step j, whose true vf is ap2.vf[j]
    vf = z["vf"][:T]
    regs.append(np.where(vf >= 0.90, 0, np.where(vf <= 0.10, 2, 1)).reshape(-1)); Xs.append(X.reshape(-1, X.shape[-1]))
X = np.concatenate(Xs); reg = np.concatenate(regs)
names = {0: "CLEAR", 1: "PARTIAL", 2: "HIDDEN"}
table = {}
rows = []
for f in FIELDS:
    sl = IDX[f.name]
    for d in range(f.dim):
        col = X[:, sl.start + d]; key = f.name if f.dim == 1 else f"{f.name}[{d}]"
        table[key] = {}
        for r, nm in names.items():
            v = col[reg == r]
            if f.name in BINARY:
                table[key][nm] = {"n": int(v.size), "prevalence": float(v.mean())}
                rows.append([key, nm, int(v.size), f"prev {v.mean():.3f}", "", ""])
            else:
                table[key][nm] = {"n": int(v.size), "p10": float(np.percentile(v, 10)), "p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90))}
                rows.append([key, nm, int(v.size), f"{np.percentile(v, 10):.4f}", f"{np.percentile(v, 50):.4f}", f"{np.percentile(v, 90):.4f}"])
out = OUT_ROOT.parent / "phaseC"; out.mkdir(parents=True, exist_ok=True)
(out / "obs_table_v1_k1_mixed.json").write_text(json.dumps({"cells": [str(c.relative_to(ROOT)) for c in cells], "rows_total": int(X.shape[0]),
                                                            "regime_counts": {nm: int((reg == r).sum()) for r, nm in names.items()}, "table": table}, indent=1))
md = ["# RL_AP_OBS_SPEC_V1 reference table, k1_mixed (9 cells), by true-vf regime", "",
      f"rows {X.shape[0]}; regimes " + ", ".join(f"{nm} {int((reg == r).sum())}" for r, nm in names.items()), "",
      md_table(["field", "regime", "n", "p10 | prevalence", "p50", "p90"], rows)]
(out / "obs_table_v1_k1_mixed.md").write_text("\n".join(md) + "\n")
print("\n".join(md[:4])); print(f"wrote {out.relative_to(ROOT)}/obs_table_v1_k1_mixed.{{json,md}} ({len(rows)} rows)")
