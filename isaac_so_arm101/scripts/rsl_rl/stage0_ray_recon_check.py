#!/usr/bin/env python3
"""STAGE-0 item 13 -- does the SPEC reconstruction reproduce a cell's logged vf? It must on a spec cell
and must NOT on a ray cell. Empirical, on real cells, not a reading of the code.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/stage0_ray_recon_check.py CELL [CELL ...]

For every env of a cell: regenerate its leaves exactly as `ap3_map.leaf_discs_root` /
`aggregate_ap31_cue.score_cell` do (per-env stream `SeedSequence([seed, 4243, env])`, draw
`N_RESET_DRAWS`, first K discs, re-centred on `target_root`), evaluate the label's own vf at the logged
take-over camera pose (adapter row 0 == sim step ctrl_start) with the cell's own supersample, and
compare with `ap2.npz["vf"][ctrl_start]`. CPU by default.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import ap1_common as C                       # noqa: E402
import ap3_map                               # noqa: E402  (leaf_discs_root, N_RESET_DRAWS, OCC_SEED_STREAM)
from isaac_so_arm101.perception import geometry as _pgeo   # noqa: E402


def check(cell: Path, dev="cpu", tol=1e-3):
    j = json.loads((cell / "ap1_osc.json").read_text()); a = np.load(cell / "adapter.npz"); z = np.load(cell / "ap2.npz")
    place = j.get("leaf_place", j["ap2"].get("leaf_place", "spec")); K = int(j["ap2"]["leaf_k"]); seed = int(j["seed"])
    SS = int(j.get("supersample", 4)) if "supersample" in j else 4
    CAM = (C.CAM1[0] * SS, C.CAM1[1] * SS, C.CAM1[2] * SS, C.CAM1[3] * SS, C.W_IMG * SS, C.H_IMG * SS, C.PAD * SS)
    i0 = int(z["ctrl_start"]); N = a["c_hat"].shape[1]; tgt = z["target_root"]
    vf_logged = z["vf"][i0]                                           # the cell's own analytic vf at take-over
    op = torch.tensor(a["opt_pos_root"][0].astype(np.float64), device=dev)
    Rm = torch.tensor(np.stack([_pgeo.quat_wxyz_to_matrix(q) for q in a["opt_quat_w"][0].astype(np.float64)]), device=dev)
    c_true = torch.tensor(a["p_cam_true"][0].astype(np.float64), device=dev)
    dcw = np.zeros((N, K, 3)); dnw = np.zeros((N, K, 3)); drw = np.zeros((N, K))
    for n in range(N):
        dcw[n], dnw[n], drw[n] = ap3_map.leaf_discs_root(seed, n, tgt[n], K)
    dcw_t, dnw_t, drw_t = (torch.tensor(v, device=dev) for v in (dcw, dnw, drw))
    RT = Rm.transpose(-1, -2)
    dc = torch.einsum("bij,bkj->bki", RT, dcw_t - op[:, None, :]); dn = torch.einsum("bij,bkj->bki", RT, dnw_t)
    vf_rec = C.vf_perenv(c_true, dc, dn, drw_t, CAM, dtype=torch.float32)[0].cpu().numpy()
    d = np.abs(vf_rec - vf_logged)
    print(f"{cell.name}: leaf_place={place} K={K} seed={seed} envs={N} SS={SS} draw={ap3_map.N_RESET_DRAWS}")
    print(f"   |vf_reconstructed - vf_logged| at take-over: max {d.max():.4f}  median {np.median(d):.4f}  "
          f"envs > {tol}: {int((d > tol).sum())}/{N}")
    if place == "ray":
        rec_ok = np.array(j.get("ap0_leaf_ray_ok", [None] * N)) if "ap0_leaf_ray_ok" in j else None
        print(f"   -> a ray cell: the spec rule regenerates a disc the env never placed. "
              f"{'MISMATCH CONFIRMED' if (d > tol).any() else 'no mismatch seen (every plan must have failed)'}")
    else:
        print(f"   -> a spec cell: {'REPRODUCED' if not (d > tol).any() else 'FAILED TO REPRODUCE -- investigate'}")
    return d


if __name__ == "__main__":
    for c in sys.argv[1:]:
        check(Path(c))
