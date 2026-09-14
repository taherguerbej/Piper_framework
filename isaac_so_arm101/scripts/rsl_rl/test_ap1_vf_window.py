"""CPU regression for STEP84 (2026-09-14): the torch visible-fraction evaluator (`ap1_common.vf_perenv` / `_vf_core`, the reward and
stop scorer) must equal the label's numpy reference (`occluders.leaf_visible_fraction`) in fraction AND pixel counts on EVERY pose,
including the near-lens / off-axis regime where the projected bounding cube spans more than the raster cap (2*PAD + max(W, H) = 1248 px).
Before the fix the window was anchored on the projected corner minimum and truncated to the cap from there, so it could miss the label's
grid and under-count (`ap_rl_env._validate_vf_evaluator` raised `vf evaluator mismatch 0.0 26706` on scene seed 30014).

  1. the STEP84 repro pose and a table of near-lens poses: torch == numpy exactly (no leaves);
  2. 400 random poses in and around the frustum, 0-3 random leaf discs each: torch == numpy exactly, at x1 and at the x4 supersampled camera;
  3. the STEP49 tiling path (forced by a tiny element budget) equals the unchunked result exactly;
  4. no window ever exceeds the cap (the clip guarantees it).

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/test_ap1_vf_window.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import ap1_common as C  # noqa: E402
from isaac_so_arm101.perception import occluders, synthetic  # noqa: E402

SS = 4
CAMSS = (C.CAM1[0] * SS, C.CAM1[1] * SS, C.CAM1[2] * SS, C.CAM1[3] * SS, C.W_IMG * SS, C.H_IMG * SS, C.PAD * SS)
K_SS = C.K_NP.copy(); K_SS[:2] *= SS


def numpy_ref(p, discs, cam, K, HW):
    """`occluders.leaf_visible_fraction`'s rule with the camera's OWN pad: at x1 this is exactly `leaf_visible_fraction`
    (pad 512 = its default); at the x4 supersampled camera the reference must count with pad 4*512, as the torch evaluator
    does (the label's default 512 would be a different, smaller footprint box)."""
    depth = occluders.analytic_depth(K, HW, discs)
    return synthetic.visible_fraction_from_depth(synthetic.Sphere(np.asarray(p, float), C.R_T), depth, K, max_footprint_pad_px=int(cam[6]))


def torch_eval(P, D, cam, dtype=torch.float64):
    """P (B,3) poses; D list of per-pose disc tuples (centre, normal, radius) -- padded with radius-0 discs, which never hit."""
    B = len(P); K = max(1, max(len(d) for d in D))
    dc = torch.zeros(B, K, 3, dtype=torch.float64); dn = torch.zeros(B, K, 3, dtype=torch.float64); dn[..., 2] = 1.0
    dr = torch.zeros(B, K, dtype=torch.float64)
    for b, ds in enumerate(D):
        for k, (c, n, r) in enumerate(ds):
            dc[b, k] = torch.tensor(c); dn[b, k] = torch.tensor(n); dr[b, k] = r
    v, nv, nf = C.vf_perenv(torch.tensor(np.asarray(P, float)), dc, dn, dr, cam, dtype=dtype)
    return v.numpy(), nv.numpy().astype(int), nf.numpy().astype(int)


def check(P, D, cam, K, HW, label):
    v, nv, nf = torch_eval(P, D, cam)
    bad = []
    for b, (p, ds) in enumerate(zip(P, D)):
        v_, nv_, nf_ = numpy_ref(p, tuple(occluders.LeafDisc(centre=np.asarray(c), normal=np.asarray(n), radius_m=float(r)) for c, n, r in ds), cam, K, HW)
        if not (abs(v_ - v[b]) < 1e-12 and nv_ == nv[b] and nf_ == nf[b]):
            bad.append((tuple(round(float(x), 4) for x in p), (float(v[b]), int(nv[b]), int(nf[b])), (v_, nv_, nf_)))
    assert not bad, f"{label}: {len(bad)} poses differ, first {bad[:3]}"
    return v, nv, nf


def test_step84_repro_and_table():
    P = [(0, 0, 0.50), (0, 0, 0.04), (0.03, 0, 0.04), (0.05, 0.02, 0.035), (-0.08, 0.03, 0.03), (0.10, 0, 0.03), (0.02, 0.01, 0.028),
         (-0.30, -0.20, 0.03), (0.0, 0.0, 0.0251), (0.0, 0.0, 0.02), (-0.05, 0.0, 0.0)]   # last two: pupil inside / behind -> 0
    v, nv, nf = check(P, [()] * len(P), C.CAM1, C.K_NP, (C.H_IMG, C.W_IMG), "table x1")
    assert nf[4] == 103632 and nv[4] == 9, (nv[4], nf[4])          # the STEP84 pose, previously 0 / 19923
    check(P, [()] * len(P), CAMSS, K_SS, (C.H_IMG * SS, C.W_IMG * SS), "table x4")


def _random_cases(n, seed):
    rng = np.random.default_rng(seed)
    P, D = [], []
    for _ in range(n):
        z = float(rng.choice([rng.uniform(0.026, 0.06), rng.uniform(0.06, 0.4), rng.uniform(0.4, 1.5)]))
        half = z * 1.5                                          # in and well beyond the frustum
        p = (float(rng.uniform(-half, half)), float(rng.uniform(-half, half)), z)
        ds = []
        for _k in range(int(rng.integers(0, 4))):
            t = float(rng.uniform(0.3, 0.95))
            c = np.asarray(p) * t + rng.normal(0, 0.02, 3); n = rng.normal(0, 1, 3); n /= np.linalg.norm(n)
            ds.append((tuple(c), tuple(n), float(rng.uniform(0.01, 0.06))))
        P.append(p); D.append(tuple(ds))
    return P, D


def test_random_poses_with_leaves():
    P, D = _random_cases(400, 20260914)
    check(P, D, C.CAM1, C.K_NP, (C.H_IMG, C.W_IMG), "random x1")
    check(P[:60], D[:60], CAMSS, K_SS, (C.H_IMG * SS, C.W_IMG * SS), "random x4")   # the numpy reference is slow at x4


def test_tiling_path_equals_unchunked():
    P, D = _random_cases(24, 7)
    P = P + [(-0.08, 0.03, 0.03), (0.10, 0, 0.03)]; D = D + [(), ()]
    full = torch_eval(P, D, C.CAM1)
    old = C.ELEM_BUDGET
    try:
        C.ELEM_BUDGET = 20_000                                     # forces nchunk == 1 and the tile loop on every near pose
        tiled = torch_eval(P, D, C.CAM1)
    finally:
        C.ELEM_BUDGET = old
    for a, b in zip(full, tiled):
        assert np.array_equal(a, b), "tiled != unchunked"


def test_window_never_exceeds_cap():
    P, _ = _random_cases(2000, 3)
    for cam in (C.CAM1, CAMSS):
        *_, side = C._window_bounds(torch.tensor(np.asarray(P, float)), cam)
        assert int(side.max()) <= 2 * cam[6] + max(cam[4], cam[5]), int(side.max())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}", flush=True)
    print("ALL PASS test_ap1_vf_window")
