"""Bench measurement protocol — source-agnostic evaluation of a `TargetEstimator`.

The protocol takes an iterator of (rgb, depth, joint_pos, surveyed_target_base)
samples and reports per-axis bias/sigma, detection rate, and a PASS/FAIL
verdict. Today the only data source is `synthetic_bench_source` (synthetic
renders + FK); a hardware source with the SAME iterator interface plugs in
later without changing `run_bench`.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from typing import NamedTuple

import numpy as np

from . import fk, geometry
from .estimator import TargetEstimator
from .synthetic import render_marker_view, sample_camera_marker_pose

BIAS_SPEC_M = 0.02  # |bias| <= 2 cm/axis
SIGMA_SPEC_M = 0.03  # sigma <= 3 cm
DETECTION_SPEC = 0.90  # detection rate >= 90%


class Sample(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    joint_pos: np.ndarray
    target_base: np.ndarray


def run_bench(estimator: TargetEstimator, samples: Iterable[Sample]) -> dict:
    """Run `estimator` over `samples`, return a bench_results.csv-ready row (dict)."""
    detected = []
    biases = []
    for sample in samples:
        est = estimator.update(sample.rgb, sample.depth, sample.joint_pos)
        detected.append(est.valid)
        if est.valid:
            biases.append(est.point_base - sample.target_base)

    n_samples = len(detected)
    detection_rate = float(np.mean(detected)) if detected else 0.0
    biases_arr = np.array(biases) if biases else np.zeros((0, 3))
    bias_per_axis = biases_arr.mean(axis=0) if len(biases_arr) else np.zeros(3)
    sigma_per_axis = biases_arr.std(axis=0) if len(biases_arr) else np.zeros(3)

    passed = (
        bool(np.all(np.abs(bias_per_axis) <= BIAS_SPEC_M))
        and bool(np.all(sigma_per_axis <= SIGMA_SPEC_M))
        and detection_rate >= DETECTION_SPEC
    )

    return {
        "n_samples": n_samples,
        "detection_rate": detection_rate,
        "bias_x_m": float(bias_per_axis[0]),
        "bias_y_m": float(bias_per_axis[1]),
        "bias_z_m": float(bias_per_axis[2]),
        "sigma_x_m": float(sigma_per_axis[0]),
        "sigma_y_m": float(sigma_per_axis[1]),
        "sigma_z_m": float(sigma_per_axis[2]),
        "verdict": "PASS" if passed else "FAIL",
    }


def synthetic_bench_source(
    n_samples: int,
    rng: np.random.Generator,
    K: np.ndarray,
    image_size: tuple[int, int],
    marker_size_m: float,
    min_dist_m: float = 0.3,
    max_dist_m: float = 1.2,
) -> Iterator[Sample]:
    """Synthetic (rgb, depth, joint_pos, target_base) source: synthetic.py renders + fk.py FK."""
    lower, upper = fk.joint_limits()
    for _ in range(n_samples):
        T_cam_marker = sample_camera_marker_pose(
            rng, marker_size_m, K, image_size, min_dist_m=min_dist_m, max_dist_m=max_dist_m
        )
        rgb, depth = render_marker_view(T_cam_marker, K, marker_size_m, image_size)

        joint_pos = rng.uniform(lower, upper)
        T_base_link6 = fk.left_base_to_link6(joint_pos)
        T_base_optical = T_base_link6 @ geometry.T_link6_optical()
        target_base = geometry.transform_point(T_base_optical, T_cam_marker[:3, 3])

        yield Sample(rgb=rgb, depth=depth, joint_pos=joint_pos, target_base=target_base)


class HardwareBenchSource:
    """Stub: same iterator interface as `synthetic_bench_source`. Hardware (ZED X) plugs in later."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "HardwareBenchSource is a stub — no ZED X driver wired up yet. Use synthetic_bench_source()."
        )

    def __iter__(self) -> Iterator[Sample]:  # pragma: no cover
        raise NotImplementedError


def write_bench_csv(row: dict, out_path: str) -> None:
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    rng = np.random.default_rng(0)
    K = np.array([[2200.0, 0.0, 960.0], [0.0, 2200.0, 540.0], [0.0, 0.0, 1.0]])
    image_size = (1080, 1920)
    marker_size_m = 0.09

    estimator = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=marker_size_m)
    samples = synthetic_bench_source(50, rng, K, image_size, marker_size_m)
    row = run_bench(estimator, samples)

    print(
        f"n={row['n_samples']} detection_rate={row['detection_rate']:.2f} "
        f"bias(mm)=[{row['bias_x_m']*1000:.2f}, {row['bias_y_m']*1000:.2f}, {row['bias_z_m']*1000:.2f}] "
        f"sigma(mm)=[{row['sigma_x_m']*1000:.2f}, {row['sigma_y_m']*1000:.2f}, {row['sigma_z_m']*1000:.2f}] "
        f"{row['verdict']}"
    )
    write_bench_csv(row, "bench_results.csv")
    print("wrote bench_results.csv")


if __name__ == "__main__":
    main()
