#!/usr/bin/env python3
"""A1 equivalence test -- RL_AP_OBS_SPEC_V1 online == offline, bit for bit, on a stored cell.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_obs_v1_equivalence.py CELL [CELL ...]

Per cell:
  1. offline batch  X_off = assemble_from_cell(cell)                      (T, N, 17)
  2. online replay  X_on[j] = ObsV1Online.step(adapter row j, ap2 row j)  fed one row at a time, fresh state
     -> np.array_equal(X_off, X_on) must hold exactly (no tolerance).
  3. finite everywhere; width == OBS_DIM; index tiles the vector; every array the assembler reads exists;
     no PRIVILEGED_DENYLIST name is read (ast scan of assemble_from_cell, _row and ObsV1Online.step).
  3b. stop_hot has an INDEPENDENT oracle: recomputed from the raw arrays with the frozen (p) constants written
     here (0.90, 1.036, claim; PERCEPTION_SPEC_V1.md §4), not imported from the spec module.
  3c. if the cell carries obs_v1.npz (logged by ap1_osc.py --log-obs-v1): its X has T+1 rows, X[1:] equals the
     offline assembly seeded from its row 0, stop_run_checked is True and stop_run_mismatch == 0. THIS is the
     live-loop equivalence; steps 1-2 alone only prove the assembler's determinism on the same arrays.
  4. V0 -> V1 alignment check: for every field shared with V0, V1's X[j] equals V0's X[j] on the
     perception fields and V0's X[j+1] on the action fields (last_action, wall_pass_ratio == exec_over_cmd),
     which is exactly the one-row shift the V1 docstring describes.
  5. stop_run_norm equals a direct recount of consecutive stop_hot per env.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
import rl_ap_obs_spec_v0 as V0  # noqa: E402
import rl_ap_obs_spec_v1 as V1  # noqa: E402


def keys_read(module, fn_names) -> set[str]:
    src = Path(module.__file__).read_text()
    tree = ast.parse(src)
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef,)) and node.name in fn_names:
            for n in ast.walk(node):
                if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in ("a", "z", "o"):
                    k = n.slice
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        out.add(k.value)
                if isinstance(n, ast.Compare) and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
                    out.add(n.left.value)
    return out


def check_cell(cell: Path) -> list[str]:
    fails = []
    a = np.load(cell / "adapter.npz"); z = np.load(cell / "ap2.npz")
    X_off, idx = V1.assemble_from_cell(cell, seed_from_obs_v1=False)
    T, N, D = X_off.shape
    asm = V1.ObsV1Online(N)
    X_on = np.zeros_like(X_off)
    for j in range(T):
        X_on[j] = asm.step(a["b_fed"][j], a["r_fed"][j], a["c_hat"][j], a["claim"][j], a["vf_hat"][j],
                           z["claim_run"][j], a["latched"][j], a["src"][j], z["dirs"][j], z["v_cmd"][j], z["v_exec"][j])
    if not np.array_equal(X_off, X_on):
        nd = int((X_off != X_on).sum())
        fails.append(f"online != offline: {nd} differing entries (max |d| {np.abs(X_off - X_on).max():.3e})")
    if not np.isfinite(X_off).all():
        fails.append("non-finite observation")
    if D != V1.OBS_DIM:
        fails.append(f"width {D} != OBS_DIM {V1.OBS_DIM}")
    cov = np.zeros(V1.OBS_DIM, int)
    for f in V1.FIELDS:
        cov[idx[f.name]] += 1
    if not (cov == 1).all():
        fails.append(f"index does not tile: {cov.tolist()}")
    read = keys_read(V1, {"assemble_from_cell", "_row", "step"})
    bad = sorted(k for k in read if k in V1.PRIVILEGED_DENYLIST)
    if bad:
        fails.append(f"PRIVILEGED ARRAY READ: {bad}")
    missing = sorted(k for k in read if k not in a.files and k not in z.files and k != "stop_run")
    if missing:
        fails.append(f"assembler reads arrays the cell lacks: {missing}")
    # V0 -> V1 alignment
    X0, idx0 = V0.assemble_from_cell(cell)
    for name in ("bearing_cam", "range_norm", "c_hat", "claim", "vf_hat", "claim_run_norm", "latched", "src_live", "src_bridge", "src_prior"):
        if not np.array_equal(X0[:, :, idx0[name]], X_off[:, :, idx[name]]):
            fails.append(f"perception field {name} differs from V0 on the same row")
    if not np.array_equal(X0[1:, :, idx0["last_action"]], X_off[:-1, :, idx["last_action"]]):
        fails.append("last_action: V1 row j != V0 row j+1 (the alignment fix is not the documented one-row shift)")
    if not np.array_equal(X0[1:, :, idx0["exec_over_cmd"]], X_off[:-1, :, idx["wall_pass_ratio"]]):
        fails.append("wall_pass_ratio: V1 row j != V0 exec_over_cmd row j+1")
    # stop_hot against an independent oracle from the raw arrays (frozen constants written here on purpose)
    vfh = np.asarray(a["vf_hat"], dtype=np.float64)
    hot_ref = np.isfinite(vfh) & (vfh >= 0.90) & (vfh <= 1.036) & np.asarray(a["claim"], dtype=bool)
    if not np.array_equal(hot_ref, X_off[:, :, idx["stop_hot"]][..., 0].astype(bool)):
        fails.append("stop_hot != the frozen (p) predicate recomputed from the raw arrays")
    # obs_v1.npz (online log) when present
    ov = cell / "obs_v1.npz"
    if ov.exists():
        o = np.load(ov)
        X_seed, _ = V1.assemble_from_cell(cell, seed_from_obs_v1=True)
        if o["X"].shape != (T + 1, N, D):
            fails.append(f"obs_v1.npz X shape {o['X'].shape} != {(T + 1, N, D)}")
        elif not np.array_equal(o["X"][1:], X_seed):
            fails.append(f"ONLINE obs_v1 X[1:] != offline assembly: {int((o['X'][1:] != X_seed).sum())} differing entries")
        if not bool(o["stop_run_checked"]) or int(o["stop_run_mismatch"]) != 0:
            fails.append(f"online stop_run check: checked={bool(o['stop_run_checked'])} mismatches={int(o['stop_run_mismatch'])}")
        print(f"  obs_v1.npz present: live-loop equivalence {'PASS' if not any('ONLINE' in f or 'obs_v1' in f or 'online stop_run' in f for f in fails) else 'FAIL'}")
    else:
        print("  obs_v1.npz absent: steps 1-2 prove assembler determinism only; live-loop equivalence awaits a --log-obs-v1 cell")
    # stop_run recount
    hot = X_off[:, :, idx["stop_hot"]][..., 0].astype(bool)
    run = np.zeros(N, np.int64); rn = np.zeros((T, N))
    for j in range(T):
        run = np.where(hot[j], run + 1, 0); rn[j] = np.minimum(run, V1.STOP_HOLD) / V1.STOP_HOLD
    if not np.array_equal(rn, X_off[:, :, idx["stop_run_norm"]][..., 0]):
        fails.append("stop_run_norm != direct recount of consecutive stop_hot")
    print(f"{V1.SPEC_VERSION} on {cell.name}: rows {T}x{N} dim {D}; arrays read {sorted(read)}; "
          f"stop_hot rows {int(hot.sum())}/{T*N}; online==offline {'YES' if not any('online' in f for f in fails) else 'NO'}")
    return fails


def main() -> int:
    cells = [Path(c) for c in sys.argv[1:]] or [ROOT / "p3_results/stage0b/k1_mixed/memory_seed12345"]
    ok = True
    for c in cells:
        fails = check_cell(c)
        if fails:
            ok = False; print("  FAIL"); [print(f"    {f}") for f in fails]
        else:
            print("  PASS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
