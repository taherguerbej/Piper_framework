"""C1 leave-one-out, at the `collect_handeye.py` integration layer.

`test_calibration.py` covers `calibration.leave_one_out_handeye` itself — that it recovers
an injected outlier, reports no verdict, survives a degenerate set. What it cannot cover is
the three seams where that measurement meets the script that ships it:

1. **Persistence.** A LOO number that does not survive `save_session` is a number that
   lived in scrollback, which is the exact failure the .npz work existed to fix.
2. **Reporting.** The block is emitted by `solve_and_report`, which is the function
   `--dry-run` (and `--solve-from`, and the live loop) all route through.
3. **`method=CHOSEN_METHOD`.** The held-out residual has to describe the transform that
   actually deploys. `leave_one_out_handeye` defaults to "park" today, so a dropped kwarg
   would be invisible until CHOSEN_METHOD changed — hence a call-site assertion rather
   than a behavioural one.

Plus the standing invariant: LOO is EVIDENCE, never a gate. `assess_result` must not move
when the LOO result is catastrophic.

`collect_handeye.py` lives in `scripts/hw/`, not in the package, so it is loaded by path.
It imports `piper_sdk`/ROS lazily (live paths only), which is what makes that safe here.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

from isaac_so_arm101.perception import calibration, geometry

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "hw" / "collect_handeye.py"


def _load_collect_handeye():
    spec = importlib.util.spec_from_file_location("collect_handeye_under_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ch = _load_collect_handeye()

# Every loo_* key save_session() is documented to write for a solved session. Asserted as a
# SET, so a field silently dropped from the payload fails here rather than surfacing as a
# missing column on the day someone re-reads a rig session.
LOO_SCALAR_KEYS = {
    "loo_method",
    "loo_n_samples",
    "loo_n_successful",
    "loo_all_folds_succeeded",
    "loo_n_failures",
    "loo_worst_pose_index",
    "loo_mean_translation_mm",
    "loo_median_translation_mm",
    "loo_max_translation_mm",
    "loo_mean_rotation_deg",
    "loo_median_rotation_deg",
    "loo_max_rotation_deg",
}
LOO_ARRAY_KEYS = {
    "loo_translation_residuals_mm",
    "loo_rotation_residuals_deg",
    "loo_x_shift_mm",
    "loo_x_shift_deg",
}


def _random_pose(rng: np.random.Generator) -> np.ndarray:
    pos = rng.uniform([-0.1, -0.3, 0.1], [0.3, 0.1, 0.4])
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    T = np.eye(4)
    T[:3, :3] = geometry.axis_angle_to_matrix(axis, rng.uniform(0.4, 1.6))
    T[:3, 3] = pos
    return T


def _pose_pairs(n: int, seed: int = 0):
    """Noiseless AX=XB pairs whose ground truth IS the nominal prior.

    Deliberately not an arbitrary transform: `solve_and_report` scores every method against
    the nominal frame and against the pre-flip negative control, so a synthetic ground truth
    far from nominal would trip the control and give these tests a NOT USABLE verdict for a
    reason that has nothing to do with leave-one-out.
    """
    rng = np.random.default_rng(seed)
    T_link6_cam_gt = geometry.T_link6_optical()
    T_base_marker = geometry.pose_to_matrix((0.40, 0.0, 0.30), (1.0, 0.0, 0.0, 0.0))

    T_base_link6_list = [_random_pose(rng) for _ in range(n)]
    T_cam_marker_list = [
        geometry.invert_transform(T_link6_cam_gt)
        @ geometry.invert_transform(T_base_link6)
        @ T_base_marker
        for T_base_link6 in T_base_link6_list
    ]
    # Distinct per-sample joint vectors: save_session stores q_rad (N,6) and validate_q_series
    # runs over it, so a shared or all-zero q would fail for unrelated reasons.
    q_list = [rng.uniform(-1.5, 1.5, size=6) for _ in range(n)]
    return T_link6_cam_gt, T_base_link6_list, T_cam_marker_list, q_list


def _solved(n: int = 8, seed: int = 0):
    _, A, B, q_list = _pose_pairs(n, seed)
    result = ch.solve_and_report(A, B)
    return A, B, q_list, result


def _capture():
    return ch._capture_provenance(marker_size_m=0.10, reproj_max_px=1.0, can="pytest")


# --------------------------------------------------------------------------------------
# 1. persistence round trip
# --------------------------------------------------------------------------------------


def test_loo_fields_survive_the_persistence_round_trip(tmp_path, capsys):
    A, B, q_list, result = _solved()
    capsys.readouterr()
    loo = result["leave_one_out"]
    assert loo is not None and loo["n_successful"] == len(A)

    path = ch.save_session(tmp_path / "session.npz", A, B, q_list,
                           result=result, capture=_capture())
    _, _, _, meta = ch.load_session(path)

    assert bool(meta["has_leave_one_out"]) is True
    assert LOO_SCALAR_KEYS | LOO_ARRAY_KEYS <= set(meta), \
        f"missing from the .npz: {sorted((LOO_SCALAR_KEYS | LOO_ARRAY_KEYS) - set(meta))}"

    # Scalars, exactly — every one of these is a float64/int/bool/str that went through
    # np.array() unchanged, so anything short of equality is a lossy write, not rounding.
    assert str(meta["loo_method"]) == loo["method"] == ch.CHOSEN_METHOD
    assert int(meta["loo_n_samples"]) == loo["n_samples"]
    assert int(meta["loo_n_successful"]) == loo["n_successful"]
    assert bool(meta["loo_all_folds_succeeded"]) is loo["all_folds_succeeded"]
    assert int(meta["loo_n_failures"]) == len(loo["failures"]) == 0
    assert int(meta["loo_worst_pose_index"]) == loo["worst_pose_index"]
    for stat in ("mean_translation_mm", "median_translation_mm", "max_translation_mm",
                 "mean_rotation_deg", "median_rotation_deg", "max_rotation_deg"):
        assert float(meta["loo_" + stat]) == loo[stat], stat

    # Per-pose arrays, bit-exact and in order: the whole point of the influence/residual
    # split is being able to name WHICH pose, so a reordered array is a wrong answer.
    for key, field in (("loo_translation_residuals_mm", "translation_residuals_mm"),
                       ("loo_rotation_residuals_deg", "rotation_residuals_deg"),
                       ("loo_x_shift_mm", "x_shift_mm"),
                       ("loo_x_shift_deg", "x_shift_deg")):
        stored = np.asarray(meta[key], dtype=float)
        assert stored.shape == (len(A),), key
        assert np.array_equal(stored, np.asarray(loo[field], dtype=float)), key

    # The stats must describe the stored per-pose column, not a stale copy of another run's.
    residuals = np.asarray(meta["loo_translation_residuals_mm"], dtype=float)
    assert float(meta["loo_max_translation_mm"]) == float(np.max(residuals))
    assert int(meta["loo_worst_pose_index"]) == int(np.argmax(residuals))


def test_loo_keys_are_exactly_what_a_solve_adds_over_a_capture(tmp_path, capsys):
    """A capture-only file must carry no LOO at all — including the has_ flag."""
    A, B, q_list, result = _solved()
    capsys.readouterr()

    capture_only = ch.save_session(tmp_path / "capture.npz", A, B, q_list, capture=_capture())
    solved = ch.save_session(tmp_path / "solved.npz", A, B, q_list,
                             result=result, capture=_capture())

    with np.load(capture_only) as data:
        capture_keys = set(data.files)
    with np.load(solved) as data:
        solved_keys = set(data.files)

    assert not [k for k in capture_keys if k.startswith("loo_")]
    assert "has_leave_one_out" not in capture_keys
    added = solved_keys - capture_keys
    assert {k for k in added if k.startswith("loo_")} == LOO_SCALAR_KEYS | LOO_ARRAY_KEYS
    assert "has_leave_one_out" in added


def test_failed_folds_persist_as_nan_and_worst_index_minus_one(tmp_path, capsys):
    """None cannot live in a float array; the encoding is NaN per pose and -1 for the index.

    A reader has to be able to tell "this fold did not solve" from "this fold scored 0.0" —
    conflating them would turn a half-failed validation into a flawless-looking one.
    """
    A, B, q_list, result = _solved()
    capsys.readouterr()
    n = len(A)

    # Mixed: fold 2 failed, the rest solved. Mutating a real result keeps every other key
    # save_session reads intact, so this tests the encoding and nothing else.
    good = result["leave_one_out"]
    mixed = dict(good)
    for field in ("translation_residuals_mm", "rotation_residuals_deg", "x_shift_mm", "x_shift_deg"):
        values = list(good[field])
        values[2] = None
        mixed[field] = values
    mixed["n_successful"] = n - 1
    mixed["all_folds_succeeded"] = False
    mixed["failures"] = [{"index": 2, "reason": "synthetic: degenerate fold"}]
    result["leave_one_out"] = mixed

    path = ch.save_session(tmp_path / "mixed.npz", A, B, q_list, result=result, capture=_capture())
    _, _, _, meta = ch.load_session(path)

    stored = np.asarray(meta["loo_translation_residuals_mm"], dtype=float)
    assert np.isnan(stored[2])
    assert np.all(np.isfinite(np.delete(stored, 2)))
    assert np.array_equal(np.delete(stored, 2),
                          np.delete(np.asarray(good["translation_residuals_mm"], dtype=float), 2))
    assert bool(meta["loo_all_folds_succeeded"]) is False
    assert int(meta["loo_n_successful"]) == n - 1
    assert int(meta["loo_n_failures"]) == 1

    # Total failure: no fold solved, every statistic is None upstream.
    dead = dict(good)
    for field in ("translation_residuals_mm", "rotation_residuals_deg", "x_shift_mm", "x_shift_deg"):
        dead[field] = [None] * n
    for stat in ("mean_translation_mm", "median_translation_mm", "max_translation_mm",
                 "mean_rotation_deg", "median_rotation_deg", "max_rotation_deg"):
        dead[stat] = None
    dead["worst_pose_index"] = None
    dead["n_successful"] = 0
    dead["all_folds_succeeded"] = False
    dead["failures"] = [{"index": i, "reason": "synthetic"} for i in range(n)]
    result["leave_one_out"] = dead

    path = ch.save_session(tmp_path / "dead.npz", A, B, q_list, result=result, capture=_capture())
    _, _, _, meta = ch.load_session(path)
    assert int(meta["loo_worst_pose_index"]) == -1
    for key in LOO_ARRAY_KEYS:
        assert np.all(np.isnan(np.asarray(meta[key], dtype=float))), key
    for stat in ("loo_mean_translation_mm", "loo_max_rotation_deg"):
        assert np.isnan(float(meta[stat])), stat


# --------------------------------------------------------------------------------------
# 2. reporting (the block --dry-run reads)
# --------------------------------------------------------------------------------------


def test_solve_and_report_emits_the_loo_block_with_its_numbers(capsys):
    """The block is emitted, and the printed values ARE the returned ones.

    Label-only assertions would pass on a block that prints a header and then zeros, so the
    fold count, the median and the worst-pose index are matched against the result dict.
    """
    n = 6
    _, A, B, _ = _pose_pairs(n, seed=3)
    result = ch.solve_and_report(A, B)
    printed = capsys.readouterr().out
    loo = result["leave_one_out"]

    header = f"--- leave-one-out validation ({ch.CHOSEN_METHOD}, {n} folds) ---"
    assert header in printed
    assert loo["n_samples"] == n
    assert "held-out translation mm" in printed
    assert "held-out rotation deg" in printed
    assert f"all {n} folds solved" in printed
    assert f"worst pose #{loo['worst_pose_index']}" in printed
    # The standing disclaimer: if this line ever stops printing, the block has quietly
    # become something an operator can read as a gate.
    assert "evidence, not a gate" in printed

    assert f"median {loo['median_translation_mm']:.4f}" in printed
    assert f"max {loo['max_translation_mm']:.4f}" in printed
    assert f"median {loo['median_rotation_deg']:.4f}" in printed
    assert f"{loo['x_shift_mm'][loo['worst_pose_index']]:.4f} mm" in printed

    # The report string is what gets persisted verbatim; it must not be a shorter story
    # than the operator saw on stdout.
    assert header in result["report"]
    assert "evidence, not a gate" in result["report"]
    assert result["report"] in printed


def test_report_records_the_skip_when_there_are_too_few_poses(tmp_path, capsys):
    """< 4 poses: the block says so, `leave_one_out` is None, and nothing loo_* is written."""
    _, A, B, q_list = _pose_pairs(3, seed=1)
    result = ch.solve_and_report(A, B)
    printed = capsys.readouterr().out

    assert result["leave_one_out"] is None
    assert "--- leave-one-out validation --- skipped: needs >= 4 poses, have 3" in printed
    assert "skipped: needs >= 4 poses" in result["report"]

    path = ch.save_session(tmp_path / "small.npz", A, B, q_list, result=result, capture=_capture())
    with np.load(path) as data:
        keys = set(data.files)
    assert bool(np.load(path)["has_leave_one_out"]) is False
    assert not [k for k in keys if k.startswith("loo_")]


def test_a_failing_loo_does_not_abort_the_solve(monkeypatch, capsys):
    """LOO is validation. If it raises, the transform above it still ships, flagged."""
    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic LOO failure")

    monkeypatch.setattr(ch.calibration, "leave_one_out_handeye", _boom)
    _, A, B, _ = _pose_pairs(6, seed=4)
    result = ch.solve_and_report(A, B)
    printed = capsys.readouterr().out

    assert result["leave_one_out"] is None
    assert "FAILED to run: RuntimeError: synthetic LOO failure" in printed
    assert "the solve above is unaffected" in printed
    assert result["T_link6_cam"] is not None and np.all(np.isfinite(result["T_link6_cam"]))


# --------------------------------------------------------------------------------------
# 3. CHOSEN_METHOD propagation
# --------------------------------------------------------------------------------------


def _canned_loo(method: str, n: int) -> dict:
    return {
        "method": method,
        "n_samples": n,
        "n_successful": n,
        "all_folds_succeeded": True,
        "failures": [],
        "translation_residuals_mm": [1.0] * n,
        "rotation_residuals_deg": [0.1] * n,
        "x_shift_mm": [0.5] * n,
        "x_shift_deg": [0.05] * n,
        "mean_translation_mm": 1.0,
        "median_translation_mm": 1.0,
        "max_translation_mm": 1.0,
        "mean_rotation_deg": 0.1,
        "median_rotation_deg": 0.1,
        "max_rotation_deg": 0.1,
        "worst_pose_index": 0,
    }


def test_leave_one_out_is_called_with_method_chosen_method_explicitly(monkeypatch, capsys):
    """The kwarg must be passed, not left to the function's default.

    `leave_one_out_handeye`'s default happens to equal CHOSEN_METHOD today, so no
    behavioural test can see a dropped kwarg — it would only surface the day CHOSEN_METHOD
    moves off "park", as a held-out residual describing a transform nobody deploys.
    """
    calls = []

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))
        return _canned_loo(kwargs.get("method", "UNSET"), len(args[0]))

    monkeypatch.setattr(ch.calibration, "leave_one_out_handeye", _spy)
    _, A, B, _ = _pose_pairs(6, seed=5)
    result = ch.solve_and_report(A, B)
    capsys.readouterr()

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert "method" in kwargs, "method was not passed as a keyword; the default would win"
    assert kwargs["method"] == ch.CHOSEN_METHOD
    assert len(args) == 2, f"method must not ride in positionally: {args[2:]}"
    assert result["leave_one_out"]["method"] == ch.CHOSEN_METHOD


def test_the_kwarg_check_is_not_redundant_with_the_default():
    """Documents WHY the call-site assertion above exists.

    While `leave_one_out_handeye`'s own default equals CHOSEN_METHOD, a dropped kwarg is
    behaviourally invisible. If this assertion ever fails the two have diverged — which is
    exactly the moment the call-site test starts catching something real, so read it as a
    signpost, not a failure to fix by editing the default back.
    """
    default = inspect.signature(calibration.leave_one_out_handeye).parameters["method"].default
    assert default == ch.CHOSEN_METHOD


def test_the_validated_method_is_the_deployed_one(capsys):
    """End to end, unmocked: the residual describes the transform that lands in the file."""
    A, B, _, result = _solved(n=6, seed=6)
    capsys.readouterr()
    assert result["chosen_method"] == ch.CHOSEN_METHOD
    assert result["leave_one_out"]["method"] == result["chosen_method"]
    assert np.array_equal(result["T_link6_cam"], result["per_method"][result["chosen_method"]])


def test_chosen_method_is_a_module_constant_not_a_flag():
    """A gate you can widen from the command line on a disappointing rig day is not a gate."""
    source = inspect.getsource(ch.main)
    assert "--chosen-method" not in source
    assert "--loo" not in source
    assert ch.CHOSEN_METHOD in ch.DEFAULT_METHODS


# --------------------------------------------------------------------------------------
# LOO stays evidence: the verdict must not move
# --------------------------------------------------------------------------------------


def test_leave_one_out_never_reaches_the_usable_verdict(capsys):
    A, B, _, result = _solved()
    capsys.readouterr()
    quality = result["quality"]
    baseline = ch.assess_result(result, quality)
    assert baseline[0] is True, baseline[1]

    catastrophic = _canned_loo(ch.CHOSEN_METHOD, len(A))
    catastrophic.update(
        translation_residuals_mm=[1.0e6] * len(A),
        rotation_residuals_deg=[90.0] * len(A),
        max_translation_mm=1.0e6,
        median_translation_mm=1.0e6,
        mean_translation_mm=1.0e6,
        max_rotation_deg=90.0,
        median_rotation_deg=90.0,
        mean_rotation_deg=90.0,
        all_folds_succeeded=False,
        n_successful=0,
        failures=[{"index": i, "reason": "synthetic"} for i in range(len(A))],
    )
    with_bad = dict(result, leave_one_out=catastrophic)
    without = {k: v for k, v in result.items() if k != "leave_one_out"}

    assert ch.assess_result(with_bad, quality) == baseline
    assert ch.assess_result(without, quality) == baseline


def test_assess_result_does_not_even_mention_leave_one_out():
    """Text canary. The separation is a design decision, so make deleting it noisy."""
    source = inspect.getsource(ch.assess_result)
    assert "leave_one_out" not in source
    assert "loo" not in source


# --------------------------------------------------------------------------------------
# --solve-from / load_session unchanged
# --------------------------------------------------------------------------------------


def test_solve_from_reproduces_the_persisted_loo(tmp_path, capsys):
    A, B, q_list, result = _solved()
    capsys.readouterr()
    path = ch.save_session(tmp_path / "session.npz", A, B, q_list,
                           result=result, capture=_capture())
    _, _, _, before = ch.load_session(path)

    ch.run_solve_from(argparse.Namespace(solve_from=str(path), no_write=False, out=None))
    capsys.readouterr()

    A2, B2, q2, after = ch.load_session(path)
    assert np.array_equal(np.asarray(A2), np.asarray(A))
    assert np.array_equal(np.asarray(B2), np.asarray(B))
    assert np.array_equal(np.asarray(q2), np.asarray(q_list))
    # The solver is deterministic on identical samples, so a re-solve that moves the
    # held-out residual means the pipeline, not the data, changed.
    for key in LOO_ARRAY_KEYS:
        assert np.allclose(np.asarray(after[key], dtype=float),
                           np.asarray(before[key], dtype=float), atol=1e-12), key
    assert str(after["loo_method"]) == str(before["loo_method"])
    assert int(after["loo_worst_pose_index"]) == int(before["loo_worst_pose_index"])
    # Capture provenance is carried through a re-solve, never restamped.
    assert str(after["created_utc"]) == str(before["created_utc"])
    assert str(after["can"]) == str(before["can"])


def test_solve_from_no_write_leaves_the_file_byte_identical(tmp_path, capsys):
    A, B, q_list, result = _solved()
    capsys.readouterr()
    path = ch.save_session(tmp_path / "session.npz", A, B, q_list,
                           result=result, capture=_capture())
    original = path.read_bytes()

    ch.run_solve_from(argparse.Namespace(solve_from=str(path), no_write=True, out=None))
    printed = capsys.readouterr().out

    assert path.read_bytes() == original
    assert "--no-write: nothing written" in printed
    # It still ran the validation it declined to persist.
    assert f"--- leave-one-out validation ({ch.CHOSEN_METHOD}, {len(A)} folds) ---" in printed


def test_load_session_still_refuses_a_malformed_capture(tmp_path):
    A, B, q_list, _ = _pose_pairs(6, seed=7)
    bad = tmp_path / "bad.npz"
    with open(bad, "wb") as handle:
        np.savez(handle,
                 T_base_link6=np.asarray(A),
                 T_cam_marker=np.asarray(B)[:-1],
                 q_rad=np.asarray(q_list))
    with pytest.raises(ValueError, match="expected T_base_link6/T_cam_marker"):
        ch.load_session(bad)
