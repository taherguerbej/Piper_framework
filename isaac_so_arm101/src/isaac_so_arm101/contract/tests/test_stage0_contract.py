"""STAGE 0 / step 3 — the §7.7 contract invariants, one test per invariant.

Spec: ``STAGE0_MODULAR_SPEC_2026-08-24.md``. NOTE the prompt for this step calls these
"the five §7.3 contract tests"; §7.3 is *joint ownership*. The invariant table is **§7.7**
("The six contract invariants that need tests before anything trains"), and it lists SIX.
Invariant 6 (the one-shot reward-weight convention) is out of scope for this step because
rewards are, so five are covered here. The mapping from the prompt's numbering is:

    prompt item 1 -> §7.7 invariant 2   adapter round trip
    prompt item 2 -> §7.7 invariant 3   ee_to_target uses the right_link6 ORIGIN
    prompt item 3 -> §7.7 invariant 1   c and s agree between sim and deploy
    prompt item 4 -> §7.7 invariant 4   two masters, two transforms
    prompt item 5 -> §7.7 invariant 5   tau_detect / N are the only confidence threshold

Every test here is runnable on its own, needs no GPU and imports no ``isaaclab``. Where a
value belongs to a module that *does* import ``isaaclab`` (the env cfg) or that needs
``jax`` (the oscbf deployment stack), it is read with ``ast`` rather than imported -- the
pattern already used by ``bridge/action_space.py`` and ``perception/tests/test_geometry.py``.

TESTS THAT ASSERT A DEFECT
--------------------------
Two invariants are NOT satisfied by the repository as it stands. Following the precedent
set by D1's ``test_left_joint6_is_the_documented_exception_...``, those are asserted as
*named, exact, expected* discrepancies rather than skipped or marked xfail: the test
passes today, pins the defect to the digit, and fails loudly the moment someone fixes it
-- which is when a human should be reading this file anyway.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import numpy as np
import pytest

from isaac_so_arm101.bridge import deploy_envelope, deploy_limit_overrides, training_envelope
from isaac_so_arm101.perception import geometry
from isaac_so_arm101.perception.estimator import DEFAULT_PRIOR_POINT_BASE
from isaac_so_arm101.perception.fk import left_base_to_link6

SRC = Path(__file__).resolve().parents[2]
TRAINING = SRC / "training"
PERCEPTION = SRC / "perception"
TEACHER_ENV_CFG = TRAINING / "dual_piper_teacher_env_cfg.py"
TEACHER_OBS = TRAINING / "mdp" / "dual_piper_teacher_obs.py"
OSCBF_ROOT = Path("/mnt/data/oscbf-piper-fork")
DEPLOY = OSCBF_ROOT / "oscbf/dual_arm/dual_policy_deploy.py"
MANIPULATOR = OSCBF_ROOT / "oscbf/core/manipulator.py"

requires_deploy = pytest.mark.skipif(
    not DEPLOY.is_file(), reason="the oscbf deployment repo is not present"
)


# --------------------------------------------------------------------- helpers


def _module_level_literal(path: Path, name: str):
    """A module-level literal assignment, by ``ast``. Raises if it is not a literal."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for stmt in tree.body:
        targets = (
            stmt.targets if isinstance(stmt, ast.Assign)
            else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
        )
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(stmt.value)
    raise AssertionError(f"{path}: no module-level literal named {name!r}")


def _command_box_centre() -> np.ndarray:
    """The centre of the right-EE command sampling box, in the ARTICULATION ROOT frame.

    This is the sim's own pre-acquisition prior. ``estimated_target_position.__init__``
    (``dual_piper_teacher_obs.py:172-186``) builds exactly this from
    ``env.cfg.commands.<name>.ranges`` and stores it as ``box_center_w`` after adding
    ``env.scene.env_origins``; the env-origin term is what makes it *world* rather than
    root, and it is per-env, so root frame is the frame in which the two sides are
    comparable at all.

    Read with ``ast`` because importing the env cfg pulls in ``isaaclab``.
    """
    tree = ast.parse(TEACHER_ENV_CFG.read_text(), filename=str(TEACHER_ENV_CFG))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            kws = {k.arg: k.value for k in node.keywords}
            if {"pos_x", "pos_y", "pos_z"} <= set(kws):
                found.append({k: ast.literal_eval(kws[k]) for k in ("pos_x", "pos_y", "pos_z")})
    assert len(found) == 1, f"expected exactly one pose-command Ranges(...), found {len(found)}"
    r = found[0]
    return np.array([0.5 * (r[k][0] + r[k][1]) for k in ("pos_x", "pos_y", "pos_z")])


def _offset_left() -> np.ndarray:
    """``OFFSET_LEFT`` as the DEPLOY module means it: left_base_link -> rig/root frame.

    ``dual_policy_deploy.py:87-95`` documents at length that ``dual_config.py``'s
    identically-named constant carries the OPPOSITE sign. §7.2 step 3 calls this out as a
    trap the adapter must name; this helper names it.
    """
    return np.asarray(_module_level_literal(DEPLOY, "OFFSET_LEFT"), dtype=np.float64)


def _source_files(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*.py")) if "/tests/" not in str(p)]


def _calls_named(node: ast.AST, name: str) -> list[int]:
    """Line numbers of real CALLS to ``name``, whether bare or attribute-qualified.

    Deliberately AST and not ``"name" in source``. This repository documents its
    invariants in prose immediately beside the code that upholds them -- ``_right_ee_world``
    opens with "Deliberately NOT Manipulator.ee_position()", ``estimator.py`` with
    "self.T_link6_cam, NOT geometry.T_link6_optical()". A substring check fails on exactly
    those comments, i.e. it punishes the documentation that makes the invariant legible.
    """
    return [
        n.lineno for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Name) and n.func.id == name)
            or (isinstance(n.func, ast.Attribute) and n.func.attr == name)
        )
    ]


# ============================================================ INVARIANT 2 (item 1)


@requires_deploy
def test_invariant_2_frame_composition_round_trip_and_the_prior_frame_defect():
    """§7.7 invariant 2 — the adapter's frame composition, round-tripped against the
    SIM'S OWN ``estimated_target_position`` computation rather than a hand-copied literal.

    WHAT DOES NOT EXIST YET
    -----------------------
    **There is no adapter.** Nothing in either repository performs §7.2 steps 1-5 as a
    unit, and step 4 (``target_pos_rightbase``) is explicitly labelled in §7.2 as a
    "recommended change from the status quo" -- the deployed observation builder
    (``dual_policy_deploy.py:305-326``) keeps the target in the ROOT frame and subtracts a
    root-frame EE position. So this test is written against the two seams that DO exist:

      (a) ``TargetEstimator._estimate_from_detection`` (``estimator.py:163-169``), which is
          §7.2 steps 1-2 exactly: ``T_base_optical = FK(left_q) @ T_link6_cam``, then
          ``transform_point``. That composition is invertible and is round-tripped here.
      (b) the PRIOR, which is the one quantity both sides already compute independently
          and is therefore the only end-to-end cross-check available today.

    Only (a)'s call site needs re-pointing when the adapter is built.

    THE DEFECT THIS CATCHES
    -----------------------
    ``DEFAULT_PRIOR_POINT_BASE`` is named ``_BASE`` (``left_base_link``) but holds the
    ROOT-frame value: it is numerically identical to the command-box centre, which is a
    root-frame quantity. ``prior_point_world`` then adds ``OFFSET_LEFT`` to it a second
    time, so the deployed pre-acquisition prior sits **0.15 m off in +y** from the one the
    policy trained against. This is §7.3 item 1's "a constant labelled as one frame that
    was numerically another", and §7.4's stated correction to ``(0.325, -0.325, 0.35)`` is
    *derived* here from the sim's own numbers rather than copied, and confirmed exact.

    Two existing tests lock the defect in --
    ``oscbf/dual_arm/tests/test_target_source.py::test_prior_before_first_frame`` and
    ``::test_prior_when_detection_fails`` (lines 45 and 53) -- because both assert the
    deploy side against ``DEFAULT_PRIOR_POINT_BASE + OFFSET_LEFT``, i.e. against its own
    composition, which is true by construction for any value of the constant. That is the
    exact failure mode §7.7 invariant 2 exists to rule out.
    """
    # ---- (a) the composition that exists, round-tripped -----------------------
    # A point in the OPTICAL frame -> left_base_link -> back. 1e-9 across a spread of
    # joint configurations, including one at the envelope edge.
    rng = np.random.default_rng(0)
    lo, hi = training_envelope("left").soft_lo, training_envelope("left").soft_hi
    configs = [np.zeros(6), lo.copy(), hi.copy(), 0.5 * (lo + hi)]
    configs += [lo + (hi - lo) * rng.uniform(size=6) for _ in range(16)]
    for q in configs:
        T_base_optical = left_base_to_link6(np.asarray(q)) @ geometry.T_link6_optical()
        point_cam = rng.uniform(-0.5, 0.5, size=3) + np.array([0.0, 0.0, 0.8])
        p_base = geometry.transform_point(T_base_optical, point_cam)
        back = geometry.transform_point(geometry.invert_transform(T_base_optical), p_base)
        assert back == pytest.approx(point_cam, abs=1e-9)
        # and the composition is a rigid motion, so it preserves range to the lens
        assert np.linalg.norm(p_base - T_base_optical[:3, 3]) == pytest.approx(
            np.linalg.norm(point_cam), abs=1e-9
        )

    # ---- (b) the prior, deploy vs the sim's own computation -------------------
    sim_prior_root = _command_box_centre()
    offset_left = _offset_left()
    deploy_prior_root = np.asarray(DEFAULT_PRIOR_POINT_BASE, dtype=np.float64) + offset_left

    discrepancy = deploy_prior_root - sim_prior_root
    assert discrepancy == pytest.approx(np.array([0.0, 0.15, 0.0]), abs=1e-12), (
        "the deploy prior no longer differs from the sim prior by exactly +0.15 m in y. "
        "If DEFAULT_PRIOR_POINT_BASE was corrected, DELETE this assertion and enable the "
        "one below it; if the command box moved, both numbers need re-deriving."
    )
    assert np.linalg.norm(discrepancy) == pytest.approx(np.linalg.norm(offset_left), abs=1e-12), (
        "the discrepancy is exactly one OFFSET_LEFT, i.e. the constant is root-frame and "
        "is being shifted into root frame a second time"
    )

    # The correction §7.4 asks for, DERIVED (never typed): the value of
    # DEFAULT_PRIOR_POINT_BASE that makes `+ offset_left` reproduce the sim prior exactly.
    corrected = sim_prior_root - offset_left
    assert corrected == pytest.approx(np.array([0.325, -0.325, 0.35]), abs=1e-12), (
        "§7.4 states the correction is (0.325, -0.325, 0.35); the value derived from the "
        f"sim's own command box is {corrected}"
    )

    # What the assertion becomes once the constant is fixed. Kept executable so the target
    # state is unambiguous rather than described in prose.
    assert (corrected + offset_left) == pytest.approx(sim_prior_root, abs=1e-12)


# ============================================================ INVARIANT 3 (item 2)


@requires_deploy
def test_invariant_3_ee_to_target_uses_the_right_link6_origin_never_ee_position():
    """§7.7 invariant 3 — the reacher-facing EE position is the ``right_link6`` ORIGIN.

    ``Manipulator.ee_position()`` (``oscbf/core/manipulator.py:497``) returns
    ``(joint_to_world_transforms(q)[-1] @ ee_offset)[:3, 3]``, and ``load_piper()``
    (``:948-954``) sets ``ee_offset`` to a pure +0.20 m translation along link6's z --
    the TCP between the open fingertips. Training's EE term is the raw link origin, so
    using ``ee_position()`` biases ``ee_to_target`` by 20 cm. It already happened once and
    was caught in ``--mode dry`` (``dual_policy_deploy.py:269-274``).

    The 20 cm claim is asserted NUMERICALLY, not just read off the source, so this test
    is not vacuously comparing a function to itself: ``ee_offset`` is a translation in the
    link6 frame, so ``||ee_position(q) - link6_origin(q)|| == 0.20`` for EVERY q. That is
    evaluated over real FK from ``perception/fk.py`` -- pure numpy, no ``jax`` needed
    (``jax`` is not installed in this venv, which is why the oscbf stack is read rather
    than imported).
    """
    # ---- the offset itself, from load_piper's own literal ---------------------
    src = MANIPULATOR.read_text()
    tree = ast.parse(src, filename=str(MANIPULATOR))
    fn = next(
        (n for n in ast.walk(tree)
         if isinstance(n, ast.FunctionDef) and n.name == "load_piper"), None
    )
    assert fn is not None, f"{MANIPULATOR}: no load_piper()"
    # The literal is the argument of `np.array(...)`, so walk for the list node itself
    # rather than trying to literal_eval the enclosing Call. Exactly one 3-element
    # numeric list exists in load_piper; the other list literals in the np.block are the
    # homogeneous row (4 elements) and a row of Calls.
    vecs = [
        [e.value for e in n.elts]
        for n in ast.walk(fn)
        if isinstance(n, ast.List) and len(n.elts) == 3
        and all(isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                for e in n.elts)
    ]
    assert len(vecs) == 1, f"expected one 3-vector literal in load_piper, found {vecs}"
    ee_offset_xyz = np.asarray(vecs[0], dtype=np.float64)
    assert ee_offset_xyz == pytest.approx(np.array([0.0, 0.0, 0.20]), abs=1e-12)
    assert np.linalg.norm(ee_offset_xyz) == pytest.approx(0.20, abs=1e-12)

    # ---- and it really is applied past the last link -------------------------
    assert "joint_transforms[-1] @ jnp.asarray(self.ee_offset)" in src, (
        "Manipulator._ee_transform no longer composes ee_offset onto the last joint "
        "transform; the 20 cm claim below needs re-deriving"
    )

    # ---- NUMERIC: the two differ by exactly 0.20 m at every configuration -----
    # Same Piper chain on both arms, so the left-arm FK is a valid stand-in for the
    # geometry of the offset; what is being measured is the ee_offset, not the arm.
    rng = np.random.default_rng(1)
    env = training_envelope("left")
    T_offset = np.eye(4)
    T_offset[:3, 3] = ee_offset_xyz
    for _ in range(32):
        q = env.soft_lo + (env.soft_hi - env.soft_lo) * rng.uniform(size=6)
        T_link6 = left_base_to_link6(q)
        origin = T_link6[:3, 3]
        tcp = (T_link6 @ T_offset)[:3, 3]
        assert np.linalg.norm(tcp - origin) == pytest.approx(0.20, abs=1e-9)
        assert np.linalg.norm(tcp - origin) > 0.19  # proves the two are not the same call

    # ---- the reacher-facing functions are origin-based ------------------------
    # deploy: _right_ee_world takes the last transform's translation directly.
    deploy_src = DEPLOY.read_text()
    dtree = ast.parse(deploy_src, filename=str(DEPLOY))
    right_ee = next(
        (n for n in ast.walk(dtree)
         if isinstance(n, ast.FunctionDef) and n.name == "_right_ee_world"), None
    )
    assert right_ee is not None, f"{DEPLOY}: no _right_ee_world()"
    seg = ast.get_source_segment(deploy_src, right_ee) or ""
    assert "joint_to_world_transforms" in seg and "[-1][:3, 3]" in seg
    assert _calls_named(right_ee, "joint_to_world_transforms"), (
        "_right_ee_world must take the link6 transform directly"
    )
    assert not _calls_named(right_ee, "ee_position"), (
        "_right_ee_world must never call ee_position()"
    )

    # sim: estimated_ee_to_target reads body_pos_w for right_link6.
    obs_src = TEACHER_OBS.read_text()
    otree = ast.parse(obs_src, filename=str(TEACHER_OBS))
    sim_fn = next(
        (n for n in ast.walk(otree)
         if isinstance(n, ast.FunctionDef) and n.name == "estimated_ee_to_target"), None
    )
    assert sim_fn is not None, f"{TEACHER_OBS}: no estimated_ee_to_target()"
    sim_seg = ast.get_source_segment(obs_src, sim_fn) or ""
    assert "body_pos_w" in sim_seg, "the sim EE term must read the link body origin"
    defaults = {
        a.arg: ast.literal_eval(d)
        for a, d in zip(sim_fn.args.args[-len(sim_fn.args.defaults):], sim_fn.args.defaults)
        if isinstance(d, ast.Constant)
    }
    assert defaults.get("ee_body_name") == "right_link6"

    # and nothing under training/ calls ee_position at all.
    offenders = {
        str(p.relative_to(SRC)): lines
        for p in _source_files(TRAINING)
        if (lines := _calls_named(ast.parse(p.read_text(), filename=str(p)), "ee_position"))
    }
    assert not offenders, f"ee_position() reached the training path: {offenders}"


# ============================================================ INVARIANT 1 (item 3)


def test_invariant_1_c_and_s_agree_between_sim_and_deploy_with_one_named_exception():
    """§7.7 invariant 1 — one test, two arms, two different expected outcomes.

    ALREADY COVERED, CITED NOT DUPLICATED (``bridge/tests/test_action_space.py``):
      * ``test_sim_soft_limits_agree_with_the_shared_module`` -- the live articulation's
        ``soft_joint_pos_limits`` against this module, at 1e-6. D1's hand-back records
        why 1e-9 is unreachable there: the sim stores them as float32 (~2.4e-7 resolution
        at 2.36 rad), and the measured 3.0e-7 residue is entirely the URDF->USD conversion
        -- Isaac's formula re-run in float32 on the sim's own hard limits is BIT-EXACT.
      * ``test_deploy_and_training_envelopes_agree_on_every_joint_without_an_override``
      * ``test_left_joint6_is_the_documented_exception_to_2_1s_same_box_claim``
      * ``test_right_arm_training_box_is_fully_deployment_legal``

    WHAT THIS ADDS: the two-arm statement as one assertion, at the 1e-9 bar §7.7 asks
    for. The 1e-9 bar IS achievable here and in fact exact, because both sides are
    float64 derivations from the same URDF -- it is only the float32 SIM readback that
    cannot meet it. So §7.7 invariant 1's tolerance is right for the sim-vs-deploy pair it
    names, and D1's 1e-6 is right for the pair that involves the live articulation. Both
    are true; they are different comparisons.
    """
    right_t, right_d = training_envelope("right"), deploy_envelope("right")

    # RIGHT ARM: agreement on all six joints, exactly.
    assert deploy_limit_overrides("right") == {}, "the right arm has acquired an override"
    assert right_t.c == pytest.approx(right_d.c, abs=1e-9)
    assert right_t.s == pytest.approx(right_d.s, abs=1e-9)
    assert right_t.c == pytest.approx(right_d.c, abs=0.0)  # in fact bit-identical
    assert right_t.s == pytest.approx(right_d.s, abs=0.0)

    # LEFT ARM: agreement on j1..j5, a NAMED exception on j6.
    left_t, left_d = training_envelope("left"), deploy_envelope("left")
    ov = deploy_limit_overrides("left")
    if not DEPLOY.is_file():
        pytest.skip("the oscbf deployment repo is not present; the left-arm case needs it")
    # NOT `if not ov: skip`. An empty dict with the repo PRESENT means the rig clamp was
    # removed, which is a real change to the contract and must fail rather than vanish
    # into a skip. (Caught by mutation: the earlier skip-on-empty form reported "1 skipped"
    # when the override was deleted, i.e. the test silently stopped testing anything.)
    assert ov == {5: (None, 1.30)}, (
        "the left_joint6 rig clamp (the ZED cable, ARM_JOINT_LIMIT_OVERRIDES in "
        "oscbf/robot_ops/config.py:84-86) changed; the expected exception below is stale"
    )
    assert left_t.c[:5] == pytest.approx(left_d.c[:5], abs=1e-9)
    assert left_t.s[:5] == pytest.approx(left_d.s[:5], abs=1e-9)

    # j6 is EXPECTED to disagree, by exactly this much. §2.1's "identical for both arms"
    # and "numerically the same box the deployment filter enforces" are both false here.
    assert abs(left_t.c[5] - left_d.c[5]) > 1e-9, (
        "left_joint6 now agrees -- the override was removed or mirrored into the URDF. "
        "That is good news, but this expected-exception test must be retired, not relaxed."
    )
    assert left_t.c[5] == pytest.approx(0.0, abs=1e-12)
    assert left_d.c[5] == pytest.approx(0.5 * (-2.0944 + 1.30), abs=1e-12)
    assert left_t.s[5] == pytest.approx(0.9 * 2.0944, abs=1e-12)
    assert left_d.s[5] == pytest.approx(0.45 * (1.30 + 2.0944), abs=1e-12)
    overhang = left_t.soft_hi[5] - left_d.soft_hi[5]
    assert overhang == pytest.approx(0.7547, abs=1e-3), (
        "the training box for left_joint6 reaches this far past the deployment filter"
    )
    # Harmless only while §6.3 keeps left_joint6 out of the searcher's 5-D action.
    assert left_t.soft_lo[5] <= 0.0 <= left_d.soft_hi[5], (
        "left_joint6's held default must itself be deployment-legal"
    )


# ============================================================ INVARIANT 4 (item 4)


def test_invariant_4_two_masters_still_two_transforms():
    """§7.7 invariant 4 / STRATEGY_V2 §16.1 — nominal and measured come from different code.

    ALREADY COVERED, CITED NOT DUPLICATED: the import-graph scan
    ``perception/tests/test_runtime_calibration.py::
    test_runtime_calibration_is_not_imported_by_the_training_or_sim_path`` (line 397)
    asserts nothing under ``training/`` can even see ``runtime_calibration`` /
    ``RuntimeCalibration``. Confirmed passing as of this commit (24 tests in that file).
    Its companion ``test_training_camera_constant_is_still_the_estimator_s_nominal``
    asserts the nominal constant has not drifted from the training env cfg's
    ``ZED_OPTICAL_OFFSET_*``.

    WHAT THIS ADDS: the positive half. The existing test proves the measured transform
    cannot reach ``training/``; it does not prove the two transforms are *distinct
    sources*. A single constant read by both would pass the import scan and still violate
    the invariant.

    P0.6: **the frustum labeller does not exist.** No module under ``src/`` or ``scripts/``
    implements it -- the only occurrences of "frustum" in code are two prose comments
    (``tasks/reach/dual_piper_visual_reach_env_cfg.py:93``,
    ``scripts/analysis/static_depth_test.py:937``). §7.7 calls it "the third master"; the
    invariant is asserted below for the two masters that exist and must be extended to the
    labeller when it is written. That extension is flagged, not silently skipped.
    """
    # NOMINAL: a pair of module constants in perception/geometry.py, no runtime input.
    geom_src = (PERCEPTION / "geometry.py").read_text()
    assert "def T_link6_optical()" in geom_src
    for const in ("LEFT_LINK6_TO_OPTICAL_POS", "LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ"):
        assert isinstance(_module_level_literal(PERCEPTION / "geometry.py", const), tuple)
    assert "runtime_calibration" not in geom_src and "RuntimeCalibration" not in geom_src, (
        "geometry.py is the NOMINAL master; it must not reach for the measured mount"
    )
    nominal = geometry.T_link6_optical()
    assert nominal.shape == (4, 4)

    # MEASURED: resolved by RuntimeCalibration, a different module, and reached only
    # through an instance attribute the estimator resolves once in __init__.
    est_src = (PERCEPTION / "estimator.py").read_text()
    assert "from .runtime_calibration import RuntimeCalibration" in est_src
    assert "self.T_link6_cam = self.calibration.resolve_T_link6_cam()" in est_src
    assert "T_base_optical = T_base_link6 @ self.T_link6_cam" in est_src, (
        "the deployment chain must follow the MEASURED mount"
    )
    est_tree = ast.parse(est_src, filename=str(PERCEPTION / "estimator.py"))
    assert not _calls_named(est_tree, "T_link6_optical"), (
        "the estimator must never fall back to the nominal constant"
    )

    # THE INVARIANT IS DIRECTIONAL, and it is worth stating why, because the naive
    # symmetric version is wrong. `runtime_calibration` legitimately evaluates
    # `geometry.T_link6_optical()` twice -- at `:112` as the fallback when nothing was
    # measured, and at `:131` to report the measured mount's deviation from nominal in a
    # deploy log. Both are correct and neither collapses the two masters. What must never
    # happen is the reverse: the NOMINAL side reaching for a measured value. That is
    # asserted above (geometry.py mentions neither name) and by the training/ scan below.
    #
    # So the runtime side is checked BEHAVIOURALLY instead: a measured transform must win
    # for the runtime consumer, and nominal must be reached only in its absence. A
    # structural check cannot tell those two call sites apart; this can.
    from isaac_so_arm101.perception.runtime_calibration import RuntimeCalibration

    assert RuntimeCalibration().resolve_T_link6_cam() == pytest.approx(nominal, abs=0.0), (
        "with nothing measured, the runtime consumer must get exactly the nominal transform"
    )
    measured = nominal.copy()
    measured[0, 3] += 0.0123  # 12.3 mm, larger than any real mount tolerance
    resolved = RuntimeCalibration(T_link6_cam=measured, source="test").resolve_T_link6_cam()
    assert resolved == pytest.approx(measured, abs=0.0), (
        "a measured T_link6_cam must reach the runtime consumer unchanged"
    )
    assert abs(resolved[0, 3] - nominal[0, 3]) == pytest.approx(0.0123, abs=1e-12), (
        "resolve_T_link6_cam silently fell back to nominal despite a measurement"
    )

    # The negative half, re-run rather than re-implemented, so this test is a complete
    # statement of the invariant when run alone.
    offenders = [
        p for p in TRAINING.rglob("*.py")
        if "runtime_calibration" in p.read_text() or "RuntimeCalibration" in p.read_text()
    ]
    assert not offenders, f"measured calibration reached the training path: {offenders}"

    # P0.6 HAS LANDED (2026-08-30, P3 step 3) and the tripwire is now the extension it
    # asked for rather than the absence check it was. The labeller is §7.7's THIRD master
    # and must read the NOMINAL transform, never RuntimeCalibration.
    labellers = [
        p for p in _source_files(SRC)
        if re.search(r"\bdef\s+\w*frustum\w*\s*\(|\bclass\s+\w*Frustum\w*\b", p.read_text())
    ]
    assert [p.name for p in labellers] == ["labels.py"], (
        f"the frustum labeller set changed: {[str(p) for p in labellers]}. Every frustum "
        "labeller is a master of the mount transform and has to be listed here deliberately."
    )
    for lab in labellers:
        # Checked on the AST, not by substring: the module's own docstring explains WHY it
        # does not import `runtime_calibration`, and a grep would trip on the explanation.
        lab_tree = ast.parse(lab.read_text(), filename=str(lab))
        imported = set()
        for node in ast.walk(lab_tree):
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
                imported |= {a.name for a in node.names}
        used = {n.id for n in ast.walk(lab_tree) if isinstance(n, ast.Name)}
        used |= {n.attr for n in ast.walk(lab_tree) if isinstance(n, ast.Attribute)}
        offenders = {x for x in imported | used
                     if "runtime_calibration" in x or "RuntimeCalibration" in x}
        assert not offenders, (
            f"{lab} is the labelling master and reaches for the measured mount ({offenders}). "
            "estimator.py may follow a measurement; the dataset label may not, or the "
            "measured mount is baked into the trained weights."
        )
    # ... and it must not silently BE the circular cone. §P0.6's exit criterion is that the
    # rectangular test DISAGREES with v5-S's 55 deg cone where geometry says it should; a
    # labeller that agreed everywhere would be broken. Checked behaviourally, not by grep.
    from isaac_so_arm101.perception import labels as _labels

    _K = _labels.default_intrinsics()
    _p_vert = np.array([0.0, math.tan(math.radians(50.0)) * 0.5, 0.5])
    assert _labels.in_view_cone(_p_vert) and not _labels.in_frustum(_p_vert, _K), (
        "the frustum labeller agrees with the 55 deg cone at 50 deg vertical -- it has "
        "either become the cone or lost the derived 46.09 deg vertical field"
    )


# ============================================================ INVARIANT 5 (item 5)


# Every threshold-shaped constant or parameter default under the four packages that could
# plausibly gate a detection. A BASELINE recorded 2026-08-25, not a specification: the
# point is that a NEW entry is a deliberate decision someone has to make, because §7.4
# says tau_detect is the only threshold confidence may ever pass through.
#
# Found by pattern, not listed by hand, so an addition under a name nobody predicted is
# still caught. (Verified by mutation: an inventory keyed on known names alone did not
# notice a rename, and would not have noticed an addition.)
THRESHOLD_NAME_PATTERN = re.compile(
    r"(thresh|score|gate|_max_|_max$|^max_|_min_|_min$|^min_|tau_|^TAU|_cap$|_CAP$"
    r"|fov|_prob$|conf)",
    re.IGNORECASE,
)

# Scoped to the DETECTION PATH, not all of src/. Widening the name pattern far enough to
# catch `min_score` also catches `synthetic.py`'s `max_tilt_deg`, `bench.py`'s
# `min_dist_m` and `calibration.py`'s `min_axis_diversity` -- pose-sampling bounds and
# offline quality metrics that cannot gate a detection at runtime. Pinning those would
# make this test fire on unrelated work, and a baseline people update without reading is
# a baseline that has stopped working. These four modules plus training/mdp are where a
# confidence gate could actually land.
#
# KNOWN BLIND SPOT, stated rather than papered over: a threshold added to a module
# outside this set, or named nothing like any of the patterns above, is not caught by the
# inventory. The `confidence` / `tau_detect` scans earlier in the test run over ALL of
# src/ and have no such scope limit, so the invariant that actually matters -- nothing
# thresholds *confidence* -- is checked everywhere.
SCANNED_FILES = (
    "perception/estimator.py",
    "perception/detector.py",
    "perception/geometry.py",
    "perception/fk.py",
    "training/mdp",
)

EXPECTED_THRESHOLD_SITES = {
    "perception/estimator.py": ["ROUTE_DISAGREEMENT_MAX_M"],
    "training/mdp/dual_piper_left_exogenous_action.py": ["ANCHOR_MIN_LINK_Z"],
    "training/mdp/dual_piper_v5r_j5_probe.py": ["INTERIOR_THRESHOLD"],
    # CHANGED 2026-09-01 by the HALF_FOV_DEG split. The inventory SHRANK, deliberately:
    # `__call__(half_fov_deg=)` and `left_camera_pointing_cone(half_fov_deg=)` used to be two
    # independent numeric literals (55.0 each) and are now references to the single named
    # constant below, so the scanner -- which inventories numeric literals -- no longer sees
    # them. That is the point of the split, not a loss of coverage: the cone's VALUE is
    # pinned directly further down (`cone == [55.0]`), and having one definition site instead
    # of three literals is strictly stronger. `POINTING_CONE_HALF_FOV_DEG` moved from
    # `dual_piper_v5s_obs.py` to `dual_piper_teacher_obs.py`, which is now its one home;
    # `v5s_obs` imports it. It does NOT gate confidence -- it gates geometric visibility.
    "training/mdp/dual_piper_teacher_obs.py": [
        "POINTING_CONE_HALF_FOV_DEG",
        "__call__(extra_dropout_prob=)",
    ],
    "training/mdp/dual_piper_v5s_obs.py": [
        "ZED_HALF_FOV_H_DEG",
        "ZED_HALF_FOV_V_DEG",
    ],
}
"""What each of those is, and whether it GATES anything:

* ``ROUTE_DISAGREEMENT_MAX_M`` (1 cm) -- thresholds ``||depth route - PnP route||``.
  Does NOT gate: ``estimator.py:31-43`` states it reports and never rejects, and the
  route-selection assertion at the end of this test holds it to that.
* ``half_fov_deg`` (55.0) -- thresholds the angle between the optical +Z axis and the ray
  to the true target. **This one DOES gate**: it produces the boolean ``visible`` that
  drives the staleness machine. See the test docstring.
* ``extra_dropout_prob`` (0.0) -- a per-step probability, not a threshold. Included
  because the pattern catches it and dropping it by hand would weaken the scan.
* ``ANCHOR_MIN_LINK_Z`` (0.08 m) -- added 2026-08-25 by Stage 1. Thresholds the height of
  a left link ORIGIN above the ground plane when rejection-sampling the exogenous left
  arm's per-episode posture anchor. Does NOT gate: it never sees a detection, a
  confidence or an estimate; it decides which postures are physically valid to spawn.
  Recorded here because this scan caught it, which is what it is for.
* ``INTERIOR_THRESHOLD`` (0.7) -- added 2026-08-25 by Stage 1d. Thresholds ``|a_j5|``,
  the applied action magnitude on ``right_joint5``, to count how many of the 4096 envs
  are inside the interior basin D1 proved exists (``|a| <= 0.636`` for the whole target
  box). **Does NOT gate anything.** It lives in an observation term in the ``metrics``
  group that returns a zero scalar and that ``obs_groups`` never references, so no
  network reads it; it feeds ``env.extras["log"]`` and nothing else. It never sees a
  detection, a confidence, or an estimate. It is a measurement of the POLICY, on the
  action side of the MDP, which is the opposite end from the perception contract this
  invariant protects.

  Recorded rather than avoided: inlining the literal ``0.7`` would have made this scan
  pass while hiding a real named threshold, which is precisely the failure mode the
  inventory exists to prevent.
* ``POINTING_CONE_HALF_FOV_DEG`` (55.0, named ``HALF_FOV_DEG`` until 2026-09-01) -- added
  2026-08-28 by Stage 3. **The same threshold that
  already gates**, not a second one: it is the value of ``half_fov_deg`` hoisted to a
  module constant so the searcher's observation, its three shaping rewards and its
  headline metric read ONE definition of "in view" instead of three copies of a default
  argument. Its numeric agreement with the two ``dual_piper_teacher_obs.py`` sites is
  asserted below, and ``scripts/analysis/v5s_smoke.py`` additionally checks the two
  INDEPENDENT implementations agree to 1e-6 on live states before any training runs.
* ``ZED_HALF_FOV_H_DEG`` (52.7) / ``ZED_HALF_FOV_V_DEG`` (37.3) -- added 2026-08-28 by
  Stage 3. **These DO NOT gate anything.** They describe the REAL ZED's rectangular image
  (from the published ``camera_info`` at 480x270, fx = fy = 183.23) and are used at
  exactly one site: a log line in ``v5s_diagnostics``, an observation term in the
  ``metrics`` group that returns a zero scalar and that ``obs_groups`` never references.
  No network reads it, no reward reads it, and the headline gate does not read it.

  They exist because the training visibility definition is a CIRCULAR 55 deg cone while
  the sensor is a 16:9 rectangle: only 75% of the solid angle inside the cone is inside
  the real image, and the shortfall is almost entirely vertical. Keeping the cone as the
  pre-registered gate and logging the rectangle beside it was the decision taken on
  2026-08-26; making the rectangle a reward or a gate would be a discontinuous indicator
  and would pre-empt the P0.6 labeller, which §7.7 invariant 4 already reserves.
"""


def _scanned_files() -> list[Path]:
    out: list[Path] = []
    for entry in SCANNED_FILES:
        target = SRC / entry
        if target.is_dir():
            out += _source_files(target)
        else:
            assert target.is_file(), f"{target} is in SCANNED_FILES but does not exist"
            out.append(target)
    return sorted(set(out))


def _threshold_sites() -> dict[str, list[str]]:
    """Module-level threshold-shaped constants + threshold-shaped parameter defaults."""
    sites: dict[str, list[str]] = {}
    for path in _scanned_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        names: list[str] = []
        for stmt in tree.body:  # module-level constants only
            targets = (
                stmt.targets if isinstance(stmt, ast.Assign)
                else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
            )
            names += [
                t.id for t in targets
                if isinstance(t, ast.Name) and THRESHOLD_NAME_PATTERN.search(t.id)
            ]
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            args, defaults = fn.args.args, fn.args.defaults
            for a, d in zip(args[len(args) - len(defaults):], defaults):
                if THRESHOLD_NAME_PATTERN.search(a.arg) and isinstance(d, ast.Constant):
                    names.append(f"{fn.name}({a.arg}=)")
        if names:
            sites[str(path.relative_to(SRC))] = sorted(set(names))
    return sites


def test_invariant_5_tau_detect_and_N_do_not_exist_yet_and_nothing_else_thresholds_confidence():
    """§7.7 invariant 5 — the only place ``confidence`` is thresholded.

    WHAT DOES NOT EXIST YET, precisely:
      * ``confidence`` **does not appear as an identifier anywhere in the repository's
        Python.** It is a field of the §4.2 perception contract, and the perception module
        has not been built. ``perception/estimator.py``'s ``Estimate`` has ``valid``,
        ``staleness``, ``route``, ``disagreement_m`` and ``quality`` -- no ``confidence``.
      * ``tau_detect`` / ``τ_detect`` and the sustained-acquisition length ``N`` do not
        exist as named parameters, in any spelling.

    So the numeric form of this invariant cannot be asserted. What CAN be asserted, and is
    the strongest available statement, is a **clean baseline**: there is exactly ZERO
    confidence-thresholding today, so when ``tau_detect`` is introduced the count must go
    to exactly one, and any second site is provably new. The inventory of thresholds on
    *neighbouring* quantities is pinned above so a new one cannot slip in unremarked.

    §7.4 SAYS SOMETHING THAT IS ALREADY FALSE, AND THIS TEST RECORDS IT: "This is the only
    place confidence is thresholded, and tau_detect is the only threshold." The sim
    already gates the staleness machine on ``half_fov_deg = 55.0`` -- a hard geometric
    cone test that fills exactly the role ``confidence > tau_detect`` is specified to fill
    (``dual_piper_teacher_obs.py:270``: ``visible = cos_angle > cos(half_fov_deg)``). It is
    not a confidence threshold, but it IS a detection threshold, and the two must be
    reconciled rather than allowed to coexist.
    """
    files = _source_files(SRC)

    # ---- confidence, tau_detect, N: absent -----------------------------------
    # `confidence` EXISTS as of Stage 1 (2026-08-25). It was introduced by the v5-R
    # reacher as a PROVISIONAL stand-in for P1's learned confidence
    # (`training/mdp/dual_piper_v5r_obs.py::target_confidence`,
    # `confidence = ever_fresh * exp(-staleness/10)`), and it is observation-only.
    #
    # The clean-zero baseline this test used to assert is therefore spent, and the real
    # §7.4 invariant takes over: `tau_detect` is the ONLY threshold `confidence` may ever
    # pass through, and it does not exist yet -- so the permitted number of thresholding
    # sites is still exactly ZERO. Asserted STRUCTURALLY below rather than by absence of
    # the word, which is a strictly stronger statement than the one it replaces.
    conf_files = {
        p: p.read_text() for p in files if re.search(r"confidence", p.read_text(), re.IGNORECASE)
    }
    assert conf_files, "`confidence` vanished; if v5-R was reverted, restore the zero-baseline scan"

    thresholded = []
    for p, text in conf_files.items():
        for node in ast.walk(ast.parse(text, filename=str(p))):
            if not isinstance(node, ast.Compare):
                continue
            rendered = " ".join(
                ast.unparse(x) for x in [node.left, *node.comparators]
            )
            if re.search(r"conf", rendered, re.IGNORECASE):
                thresholded.append(f"{p.relative_to(SRC)}:{node.lineno}: {ast.unparse(node)}")
    assert not thresholded, (
        "confidence is being COMPARED against something. §7.4 permits exactly one such "
        "site, `confidence > tau_detect`, in the staleness state machine -- and "
        "`tau_detect` does not exist yet, so the permitted count is zero.\n"
        + "\n".join(thresholded)
    )

    # AST, not substring: `dual_piper_v5r_obs.py` names `tau_detect` in PROSE, to say the
    # threshold does not exist and that its term must not be compared against anything. A
    # line scan flags that docstring -- punishing the documentation that records the
    # invariant, the same trap the `_calls_named` helper exists to avoid.
    TAU_NAMES = {"tau_detect", "τ_detect", "confidence_threshold", "min_confidence",
                 "detection_threshold", "visibility_threshold"}
    tau_hits = []
    for p in files:
        for node in ast.walk(ast.parse(p.read_text(), filename=str(p))):
            found = None
            if isinstance(node, ast.Name) and node.id in TAU_NAMES:
                found = node.id
            elif isinstance(node, ast.arg) and node.arg in TAU_NAMES:
                found = node.arg
            elif isinstance(node, ast.Attribute) and node.attr in TAU_NAMES:
                found = node.attr
            elif isinstance(node, ast.Constant) and node.value in TAU_NAMES:
                found = node.value            # a dict key or params entry
            elif isinstance(node, ast.Name) and re.match(r"conf_thresh", node.id):
                found = node.id
            if found:
                tau_hits.append(f"{p.relative_to(SRC)}:{node.lineno}: {found}")
    assert not tau_hits, (
        "a confidence/detection threshold parameter now exists; §7.4 requires it to be "
        "tuned on the searcher's false-acquisition metric (§6.8 metric 3) and to live in "
        "exactly one module.\n" + "\n".join(tau_hits)
    )

    # ---- the neighbouring thresholds that DO exist, pinned --------------------
    found = _threshold_sites()
    assert found == EXPECTED_THRESHOLD_SITES, (
        "the threshold inventory changed.\n"
        f"  expected: {EXPECTED_THRESHOLD_SITES}\n"
        f"  found:    {found}\n"
        "Update EXPECTED_THRESHOLD_SITES deliberately, and say in its docstring whether "
        "the new entry GATES anything -- §7.4 permits exactly one gate on confidence."
    )

    # The VALUE of the one that gates, pinned too: the sites must agree, or the visibility
    # flag and the pointing reward disagree about what "in view" means.
    #
    # REWRITTEN 2026-09-01. These used to be literal `55.0` in the dicts and were read with
    # `ast.literal_eval`. They now reference `POINTING_CONE_HALF_FOV_DEG`, which was split out of
    # the old shared `HALF_FOV_DEG` so that the CAMERA's optical field could move to 52.640
    # deg (the real ZED's, HANDOFF_STEP10) WITHOUT moving the reward cone `model_399` was
    # trained against. The pin is therefore two-part now: every site must reference the one
    # name, and that name's value must still be 55.0.
    fov_refs = [
        v.attr if isinstance(v, ast.Attribute) else (v.id if isinstance(v, ast.Name) else v)
        for node in ast.walk(ast.parse(TEACHER_ENV_CFG.read_text()))
        if isinstance(node, ast.Dict)
        for k, v in zip(node.keys, node.values)
        if isinstance(k, ast.Constant) and k.value == "half_fov_deg"
    ]
    assert fov_refs == ["POINTING_CONE_HALF_FOV_DEG", "POINTING_CONE_HALF_FOV_DEG"], (
        f"half_fov_deg sites no longer reference the one named constant: {fov_refs}")

    cone = [
        ast.literal_eval(node.value)
        for node in ast.walk(ast.parse(TEACHER_OBS.read_text()))
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        and node.target.id == "POINTING_CONE_HALF_FOV_DEG"
    ]
    assert cone == [55.0], (
        f"the pointing cone moved to {cone} -- v5-S's published gate (static in-view 0.7786, "
        "overall 1.0379) was measured at 55.0 and is no longer comparable")

    # half_fov_deg gates the staleness machine -- the fact that makes §7.4 already false.
    obs_src = TEACHER_OBS.read_text()
    assert "visible = cos_angle > math.cos(math.radians(half_fov_deg))" in obs_src

    # ROUTE_DISAGREEMENT_MAX_M reports, never gates: the route choice must not read it.
    est_src = (PERCEPTION / "estimator.py").read_text()
    route_block = est_src[est_src.index("disagreement_m = None"):est_src.index("if disagreement_m is None")]
    assert "ROUTE_DISAGREEMENT_MAX_M" not in route_block, (
        "route selection now depends on the disagreement threshold; estimator.py:31-43 "
        "promises the quality signal reports and never rejects"
    )
