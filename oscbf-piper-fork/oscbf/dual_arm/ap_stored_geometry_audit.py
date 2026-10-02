"""Read-only AP pose audit against the exact coupled-executor sphere model.

This measures sampled geometric margins, not QP activity or physical collision.
Run with the oscbf Python environment and JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from oscbf.core.manipulator import load_piper
from oscbf.core.piper_collision_model import radii_list
from oscbf.dual_arm.ap_coupled import contract, isaac_base_offsets
from oscbf.dual_arm.dual_config import DualPiperFullConfig


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(cells, output, urdf):
    if not jax.config.x64_enabled:
        raise ValueError("JAX_ENABLE_X64=1 required")
    output.mkdir(parents=True, exist_ok=False)
    robot = load_piper(with_collision=True, zed_mirrored=False)
    offsets = np.asarray(isaac_base_offsets(urdf))
    margin = float(contract()["inter_arm_margin"])
    labels = [f"link{link}/sphere{idx}" for link, radii in enumerate(radii_list, 1)
              for idx in range(len(radii))]

    def barriers(q):
        left = robot.link_collision_data(q[:6])
        right = robot.link_collision_data(q[6:])
        distance = jnp.linalg.norm(left[:, None, :3] + offsets[0]
                                   - right[None, :, :3] - offsets[1], axis=-1)
        return distance - left[:, None, 3] - right[None, :, 3] - margin

    def minimum(q):
        h = barriers(q)
        return jnp.min(h), jnp.argmin(h)

    batch = jax.jit(jax.vmap(minimum))
    # Independently compare the full pair matrix with the production config.
    cfg = DualPiperFullConfig(robot, robot, base_offset_left=tuple(offsets[0]),
                             base_offset_right=tuple(offsets[1]), inter_arm_margin=margin)
    sources = [Path(__file__), Path(urdf), Path(__file__).with_name("dual_config.py"),
               Path(__file__).with_name("ap_coupled.py"),
               Path(__file__).with_name("ap_execution_v1.json"),
               Path(__file__).parents[1] / "core/manipulator.py",
               Path(__file__).parents[1] / "core/piper_collision_model.py",
               Path(__file__).parents[1] / "assets/piper/piper.urdf"]
    manifest = {str(p.resolve()): sha(p) for p in sources}
    rows = []
    for cell in cells:
        paths = [cell / "per_env.npz", cell / "ap2.npz"]
        manifest.update({str(p.resolve()): sha(p) for p in paths})
        with np.load(paths[0]) as pe, np.load(paths[1]) as ap:
            q = np.concatenate((pe["q_left"], pe["q_right"]), axis=-1).astype(np.float64)
            amp = ap["amp"]
            if q.ndim != 3 or q.shape[-1] != 12 or amp.shape != q.shape[:2]:
                raise ValueError(f"Unaligned arrays: {cell}")
            if not np.isfinite(q).all() or not np.isfinite(amp).all():
                raise ValueError(f"Nonfinite arrays: {cell}")
            if int(pe["ctrl_start"]) != 0:
                raise ValueError("Only directly aligned ctrl_start=0 cells supported")
            flat = q.reshape(-1, 12)
            np.testing.assert_allclose(np.asarray(barriers(flat[0])).ravel(),
                                       np.asarray(cfg.h_1(flat[0]))[-len(labels)**2:],
                                       atol=1e-12, rtol=0)
            values, pairs = [], []
            for start in range(0, len(flat), 512):
                chunk = flat[start:start + 512]
                padded = np.pad(chunk, ((0, 512 - len(chunk)), (0, 0)), mode="edge")
                h, pair = batch(padded)
                values.append(np.asarray(h)[:len(chunk)])
                pairs.append(np.asarray(pair)[:len(chunk)])
            h = np.concatenate(values).reshape(q.shape[:2])
            pair = np.concatenate(pairs).reshape(q.shape[:2])
            np.savez_compressed(output / f"{cell.name}.npz", margin=h, pair_index=pair,
                                drive=amp > 0)
            for phase, mask in (("all", np.ones(h.shape, bool)), ("drive", amp > 0),
                                ("hold", amp == 0)):
                if not mask.any():
                    continue
                t, e = np.unravel_index(np.argmin(np.where(mask, h, np.inf)), h.shape)
                i, j = divmod(int(pair[t, e]), len(labels))
                rows.append(dict(cell=cell.name, phase=phase, n=int(mask.sum()),
                                 min_margin_m=float(h[t, e]),
                                 negative_rows=int((h[mask] < 0).sum()),
                                 negative_envs=int(((h < 0) & mask).any(axis=0).sum()),
                                 p1_margin_m=float(np.percentile(h[mask], 1)),
                                 min_row=int(t), min_env=int(e),
                                 left_sphere=labels[i], right_sphere=labels[j],
                                 q_at_min=q[t, e].tolist()))
            print(cell.name, float(h.min()), flush=True)
    for path, digest in manifest.items():
        if sha(path) != digest:
            raise RuntimeError(f"Source changed during audit: {path}")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(dict(
        margin_m=margin, offsets=np.asarray(offsets).tolist(), labels=labels, rows=rows,
        interpretation="Sampled sphere-model geometry only; no QP activity or physical collision claim.",
        camera_caveat="Production model includes camera spheres on both arms; Isaac has only left camera."
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=Path(
        "/mnt/data/isaac_so_arm101/src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf"))
    args = parser.parse_args()
    cells = [args.pool / f"{driver}_seed{seed}" for driver in ("circle", "memory", "oracle")
             for seed in (12345, 12346, 12347)]
    audit(cells, args.output, args.urdf)
