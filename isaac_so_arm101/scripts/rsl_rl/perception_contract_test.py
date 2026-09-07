#!/usr/bin/env python3
"""PERCEPTION SPEC v1 — the offline CONTRACT TEST (AP-3.4 B.4). No Isaac, no GPU sim.

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_contract_test.py --write   # pin
    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_contract_test.py           # CHECK

Runs the FROZEN spec over a fixed frame set (STEP45's K3 / K6 / K10 / sphere renders + the LD-1 pilot) and
compares the outputs RECOVER consumes — keypoint (u, v), c_hat, claim, vf_hat — against a reference pinned
at freeze time. Any drift fails loudly. This is the regression guard for everything downstream.

WHY THE SOURCE IS EXTRACTED, NOT IMPORTED. The deployed forward pass is
`v5s_student_adapter.student_predict(..., mask_aware=True)`, and that module cannot be imported without a
live SimulationApp. Re-implementing it here would test a copy, not the system. So its SOURCE TEXT is read
out of the module by AST and exec'd, and the sha256 of that text is pinned in the reference: edit the
deployed function and this test fails on the hash before it even runs the net. `n_red` / `n_fp_hat` come
from `ap1_common.red_mask_t` / `vf_perenv` — imported directly, the same functions the adapter calls — and
their source hashes are pinned the same way.

D1d MATTERS HERE. `mask_aware=True` leaves u, v and c_hat bit-identical (the network input is unchanged)
but moves `z`, hence `point_cam`, hence `n_fp_hat` and vf_hat. `p4_phase_c.predict_c` is therefore NOT the
deployed route for the point, and is not used.

TOLERANCE, stated: u, v, c_hat, n_fp_hat, vf_hat to 1e-5 absolute (float32 forward, same device, same
weights — bit-identical in practice; 1e-5 absorbs cuDNN algorithm selection), and their NaN patterns must
match exactly. `n_red` is a pixel COUNT and must match exactly. `claim` and `live` are GATES and must match
exactly — one flipped frame changes a stop. Checkpoint, manifest and source hashes must match exactly.

NOT COVERED HERE, by construction: the claim's FK sightline mask needs both arms' joint state, and the
in-sim renderer itself. Those are exercised in-sim. `claim` below is the c_hat AND border-margin part.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "vision"))
sys.path.insert(0, str(ROOT / "scripts" / "rsl_rl"))
REF = ROOT / "PERCEPTION_SPEC_V1_contract.npz"
REFJ = ROOT / "PERCEPTION_SPEC_V1_contract.json"
MANIFEST = ROOT / "PERCEPTION_SPEC_V1.json"
ADP = ROOT / "scripts/rsl_rl/v5s_student_adapter.py"
SETS = {"K3": "p3_results/ap0/leaf_k3/isaac_smoke.npz", "K6": "p3_results/ap0/leaf_k6/isaac_smoke.npz",
        "K10": "p3_results/ap0/leaf_k10/isaac_smoke.npz", "sphere": "p3_results/ap0/sphere/isaac_smoke.npz",
        "pilot": "/mnt/data/datasets/p4/pilot_5k_ld1/isaac_smoke.npz"}
TOL_F, N_PILOT, BS = 1e-5, 600, 128
EXACT = ("n_red", "claim", "live")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def func_source(path: Path, name: str) -> str:
    src = path.read_text()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return ast.get_source_segment(src, n)
    raise SystemExit(f"{name} not found in {path}")


def deployed_predict():
    """`student_predict` as it stands in the adapter source, exec'd — not a re-implementation."""
    txt = func_source(ADP, "student_predict")
    ns = {"torch": torch}
    exec(compile(txt, str(ADP) + "::student_predict", "exec"), ns)
    return ns["student_predict"], sha_text(txt)


def run() -> tuple[dict, dict]:
    m = json.loads(MANIFEST.read_text())
    ck = ROOT / m["network"]["checkpoint"]; sf = m["adapter_spec"]; th = m["thresholds"]
    if not sf["mask_aware"]:
        raise SystemExit("the frozen spec is not mask_aware — this test pins the D1d route")
    t_none, t_range = th["T_NONE"], th["T_RANGE"]
    live_px, claim_px = sf["live_border_px"], sf["claim_border_px"]
    bias = sf["vf_hat_bias"]

    import p4_phase_c as pc
    import ap1_common as _C
    predict, sha_predict = deployed_predict()
    net = pc.make_net_c(offset="ray").to(pc.DEV)
    net.load_state_dict(torch.load(str(ck), map_location=pc.DEV)); net.eval()

    hashes = {"checkpoint_sha256": m["network"]["sha256"], "manifest_sha256": sha_file(MANIFEST),
              "student_predict_sha256": sha_predict,
              "red_mask_t_sha256": sha_text(func_source(ROOT / "scripts/rsl_rl/ap1_common.py", "red_mask_t")),
              "vf_perenv_sha256": sha_text(func_source(ROOT / "scripts/rsl_rl/ap1_common.py", "vf_perenv"))}
    if hashes["checkpoint_sha256"] != sha_file(ck):
        raise SystemExit("checkpoint on disk does not match the manifest sha256")

    out = {}
    for name, rel in SETS.items():
        p = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        if not p.exists():
            print(f"  {name}: MISSING {p}"); continue
        z = np.load(p)
        H, W = z["rgb"].shape[1], z["rgb"].shape[2]
        K = torch.tensor(z["K"].astype(np.float32), device=pc.DEV)
        n = z["rgb"].shape[0]
        idx = np.arange(min(n, N_PILOT)) if name == "pilot" else np.arange(n)
        U, V, C, NR, NF = [], [], [], [], []
        for i in range(0, len(idx), BS):
            b = idx[i:i + BS]
            rgb_u8 = torch.from_numpy(z["rgb"][b]).to(pc.DEV)
            dep = torch.from_numpy(z["depth"][b].astype(np.float32)).to(pc.DEV)
            with torch.no_grad():
                pr = predict(net, pc, rgb_u8, dep, K, mask_aware=True)
                # the two lines `vf_hat_observables` uses, on the SAME imported functions
                nred = _C.red_mask_t(rgb_u8, dep).flatten(1).sum(1)
                nb = dep.shape[0]
                zc = torch.zeros(nb, 1, 3, dtype=torch.float64, device=pc.DEV)
                zn = zc.clone(); zn[..., 2] = 1.0
                zr = torch.zeros(nb, 1, dtype=torch.float64, device=pc.DEV)
                cam = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), W, H, _C.PAD)
                nfp = _C.vf_perenv(pr["point_cam"].double(), zc, zn, zr, cam, dtype=torch.float32)[2]
            U.append(pr["u"].cpu().numpy()); V.append(pr["v"].cpu().numpy())
            C.append(pr["c_hat"].cpu().numpy()); NR.append(nred.cpu().numpy()); NF.append(nfp.cpu().numpy())
        u, v = np.concatenate(U).astype(np.float64), np.concatenate(V).astype(np.float64)
        c = np.concatenate(C).astype(np.float64)
        n_red = np.concatenate(NR).astype(np.int64); n_fp = np.concatenate(NF).astype(np.float64)
        border = np.minimum(np.minimum(u, W - u), np.minimum(v, H - v))
        live = (c >= t_none) & (border >= live_px)
        claim = (c >= t_range) & (border >= claim_px)
        with np.errstate(divide="ignore", invalid="ignore"):
            vf_hat = np.where(live & (n_fp > 0), bias * n_red / np.maximum(n_fp, 1.0), np.nan)
        out[name] = {"u": u, "v": v, "c_hat": c, "claim": claim, "live": live,
                     "n_red": n_red, "n_fp_hat": n_fp, "vf_hat": vf_hat, "n": np.array([len(idx)])}
        print(f"  {name:>6}: n {len(idx):>4}  c_hat med {np.median(c):.4f}  live {int(live.sum()):>4}  "
              f"claims {int(claim.sum()):>4}  kp med ({np.median(u):.2f}, {np.median(v):.2f})  "
              f"vf_hat med {np.nanmedian(vf_hat) if np.isfinite(vf_hat).any() else float('nan'):.4f}")
    return out, hashes


def compare(ref, cur, hashes) -> list[str]:
    bad = []
    for k, want in json.loads(REFJ.read_text())["hashes"].items():
        if hashes.get(k) != want:
            bad.append(f"  hash {k}: frozen {want[:16]}… -> current {str(hashes.get(k))[:16]}…")
    for s, d in cur.items():
        for k, v in d.items():
            key = f"{s}/{k}"
            if key not in ref.files:
                bad.append(f"  {key}: absent from the reference"); continue
            r = ref[key]
            if r.shape != v.shape:
                bad.append(f"  {key}: shape {r.shape} -> {v.shape}"); continue
            if k in EXACT:
                nd = int((r != v).sum())
                if nd:
                    bad.append(f"  {key}: {nd} of {v.size} differ (exact match required)")
            else:
                nr, nv = ~np.isfinite(r), ~np.isfinite(v)
                if int((nr != nv).sum()):
                    bad.append(f"  {key}: NaN pattern moved on {int((nr != nv).sum())} frames"); continue
                fin = ~nr
                md = float(np.abs(r[fin] - v[fin]).max()) if fin.any() else 0.0
                if md > TOL_F:
                    bad.append(f"  {key}: max |Δ| {md:.3e} > {TOL_F:.0e}")
    for key in ref.files:
        if key.split("/")[0] not in cur:
            bad.append(f"  {key}: set missing from this run")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); a = ap.parse_args()
    print("perception contract test — the frozen spec over the fixed frame set")
    cur, hashes = run()
    if a.write:
        np.savez_compressed(REF, **{f"{s}/{k}": v for s, d in cur.items() for k, v in d.items()})
        REFJ.write_text(json.dumps(
            {"sets": {s: int(d["n"][0]) for s, d in cur.items()},
             "outputs": ["u", "v", "c_hat", "claim", "live", "n_red", "n_fp_hat", "vf_hat"],
             "tolerance": {"float": TOL_F, "exact": list(EXACT) + ["NaN pattern", "hashes"]},
             "hashes": hashes,
             "notes": "claim = c_hat >= T_RANGE AND border margin. The claim's FK sightline mask needs both "
                      "arms' joint state and is exercised in-sim, not here. The forward pass is the deployed "
                      "student_predict(mask_aware=True) source, exec'd from the adapter and hash-pinned."},
            indent=2) + "\n")
        print(f"\nWROTE {REF.name} ({REF.stat().st_size} bytes) + {REFJ.name}")
        for k, v in hashes.items():
            print(f"  {k} = {v}")
        return 0
    if not (REF.exists() and REFJ.exists()):
        print("NO REFERENCE — run with --write first"); return 2
    bad = compare(np.load(REF), cur, hashes)
    if bad:
        print("\nCONTRACT VIOLATION — the frozen perception spec no longer reproduces its outputs:")
        print("\n".join(bad)); return 1
    n = sum(int(d["n"][0]) for d in cur.values())
    print(f"\nCONTRACT OK — {n} frames across {len(cur)} sets reproduce u, v, c_hat, n_fp_hat, vf_hat to "
          f"< {TOL_F:.0e}; n_red, claim, live and all 5 hashes exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
