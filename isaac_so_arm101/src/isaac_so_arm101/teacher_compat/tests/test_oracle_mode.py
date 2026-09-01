"""Guards on the P0.2 evaluation-only estimator controls (STRATEGY_V2 §7.2).

``force_visible`` (ORACLE_ESTIMATE) and the correlated-dropout parameters are *test
controls*. They exist so an experiment can hold estimate quality fixed while left-arm
ownership varies. If either ever leaked into a training config it would silently change
what a policy is trained against — the estimate would stop going stale, the pointing
reward would lose its purpose, and the resulting checkpoint would be trained on a
perception model that cannot exist on hardware.

These are source-level scans rather than behavioural tests for the reason given at the
bottom of ``contract.py``: the estimator lives under ``training/`` and imports
``isaaclab``, which cannot be imported without a live ``SimulationApp``. The same
idiom is already used for the two-master rule in
``perception/tests/test_runtime_calibration.py:397``, and it is stronger than a
behavioural test here — it fails the moment someone wires the control into sim, rather
than only when a particular env is instantiated.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_PKG = Path(__file__).resolve().parents[2]
_ESTIMATOR = _PKG / "training" / "mdp" / "dual_piper_teacher_obs.py"
_TRAINING = _PKG / "training"
_HARNESS = _PKG.parents[1] / "scripts" / "rsl_rl" / "eval_frozen_teacher_compat.py"

#: Estimator parameters that are evaluation controls, with their required OFF value.
EVAL_ONLY_PARAMS = {
    "force_visible": False,
    "burst_mean_visible_steps": None,
    "burst_mean_occluded_steps": None,
}


def _estimator_call() -> ast.FunctionDef:
    tree = ast.parse(_ESTIMATOR.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "estimated_target_position":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__call__":
                    return item
    raise AssertionError("estimated_target_position.__call__ not found")


def _default_for(fn: ast.FunctionDef, param: str):
    args = fn.args.args + fn.args.kwonlyargs
    defaults = ([None] * (len(fn.args.args) - len(fn.args.defaults)) + list(fn.args.defaults)) + list(
        fn.args.kw_defaults
    )
    for arg, default in zip(args, defaults):
        if arg.arg == param:
            assert default is not None, f"'{param}' has no default — it must default to OFF"
            return ast.literal_eval(default)
    raise AssertionError(f"parameter '{param}' not found on estimated_target_position.__call__")


# --- the controls are OFF by default ----------------------------------------


def test_the_estimator_file_exists_where_this_test_expects_it():
    assert _ESTIMATOR.is_file(), f"expected the estimator at {_ESTIMATOR}"
    assert _HARNESS.is_file(), f"expected the P0.2 harness at {_HARNESS}"


@pytest.mark.parametrize("param, off_value", sorted(EVAL_ONLY_PARAMS.items(), key=lambda kv: kv[0]))
def test_eval_only_parameter_defaults_to_off(param, off_value):
    assert _default_for(_estimator_call(), param) == off_value


def test_oracle_mode_defaults_to_false_specifically():
    """Spelled out separately because this is the one that would fake a P0.2 pass."""
    assert _default_for(_estimator_call(), "force_visible") is False


# --- the controls cannot reach training -------------------------------------


#: The ONE training config allowed to set these, and why.
#:
#: STAGE0_MODULAR_SPEC_2026-08-24.md §5.7 (D4) REQUIRES `force_visible=True` together with
#: the burst chain for the v5-R reacher: "availability must not be a function of where the
#: scripted left arm points, or the reward becomes non-stationary in left-arm behaviour and
#: the coupling is rebuilt inside the objective."
#:
#: Every clause of this module's original rationale was written about v3 and none of it
#: holds for v5-R:
#:   * "the estimate would stop going stale" — it does not. The burst chain supplies
#:     dropout from an independent process and REACHES the 30-step staleness cap, which
#:     `extra_dropout_prob`'s i.i.d. coin flip provably never can (`dropout.py:8-15`).
#:   * "the pointing reward would lose its purpose" — v5-R has no pointing reward. Its
#:     left arm is exogenous and owns nothing.
#:   * "trained on a perception model that cannot exist on hardware" — the opposite.
#:     Availability driven by an independent process rather than by left-arm geometry is
#:     exactly what a separate perception module provides.
#:
#: The guard itself is NOT relaxed. The dangerous configuration is `force_visible=True`
#: with NO dropout — "always available" silently becoming "perfect" — and
#: `test_force_visible_is_never_enabled_without_dropout` below now asserts against that
#: directly, for every training config including the exempt one. That is a stronger
#: statement than the blanket ban it replaces.
_V5R_EXEMPT = _TRAINING / "dual_piper_v5r_env_cfg.py"


@pytest.mark.parametrize("param", sorted(EVAL_ONLY_PARAMS))
def test_no_training_config_sets_the_eval_only_parameters(param):
    """No env cfg — training or PLAY — may enable these, except v5-R (see `_V5R_EXEMPT`).

    The estimator's own module is excluded because it is where the parameter is
    *declared*; everything else under training/ would be enabling it.
    """
    offenders = [
        py
        for py in _TRAINING.rglob("*.py")
        if py not in (_ESTIMATOR, _V5R_EXEMPT) and param in py.read_text()
    ]
    assert not offenders, (
        f"'{param}' is an evaluation-only control and must never appear in a training config; "
        f"found it in: {[str(p) for p in offenders]}"
    )


def test_the_estimator_is_the_only_place_in_training_that_mentions_oracle_mode():
    hits = [py for py in _TRAINING.rglob("*.py") if "force_visible" in py.read_text()]
    assert hits == [_ESTIMATOR, _V5R_EXEMPT] or hits == [_V5R_EXEMPT, _ESTIMATOR], (
        f"force_visible may appear only in the estimator and the v5-R cfg; found {hits}"
    )


def test_force_visible_is_never_enabled_without_dropout():
    """The invariant that actually matters, asserted for EVERY training config.

    `force_visible=True` makes the estimate always AVAILABLE. Combined with a dropout
    process it is a contract-level availability model (§5.7 D4). Without one it is
    PERFECT perception, which no hardware can supply and which would quietly delete the
    staleness regime a policy is supposed to learn to tolerate. This is the failure the
    blanket ban was really protecting against, and unlike the ban it stays true as more
    modules are added.
    """
    for py in _TRAINING.rglob("*.py"):
        if py == _ESTIMATOR:
            continue
        text = py.read_text()
        if "force_visible" not in text:
            continue
        tree = ast.parse(text, filename=str(py))
        enabled = any(
            isinstance(n, ast.Constant) and n.value is True
            for d in ast.walk(tree)
            if isinstance(d, ast.Dict)
            for k, v in zip(d.keys, d.values)
            if isinstance(k, ast.Constant) and k.value == "force_visible"
            for n in [v]
        )
        if not enabled:
            continue
        assert "burst_mean_visible_steps" in text and "burst_mean_occluded_steps" in text, (
            f"{py} enables force_visible without a burst-dropout process: that is not an "
            f"availability contract, it is perfect perception"
        )


# --- oracle mode changes the visibility flag and nothing else ---------------


def test_force_visible_is_used_exactly_once_and_only_to_set_visible():
    """Structural proof that the oracle cannot quietly disable noise, bias or the delay.

    If ``force_visible`` were readable anywhere else in ``__call__`` it could gate more
    than the cone test, and ORACLE_ESTIMATE would stop being 'always available' and start
    being 'perfect' — which would make the P0.2 oracle rows measure the wrong thing.
    """
    fn = _estimator_call()
    reads = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Name) and n.id == "force_visible" and isinstance(n.ctx, ast.Load)
    ]
    assert len(reads) == 1, f"expected exactly one read of force_visible, found {len(reads)}"

    guards = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "force_visible"
    ]
    assert len(guards) == 1, "force_visible must be read as a plain `if force_visible:` guard"
    guard = guards[0]
    assert not guard.orelse, "the oracle guard must have no else branch"
    targets = [
        t.id
        for stmt in guard.body
        if isinstance(stmt, ast.Assign)
        for t in stmt.targets
        if isinstance(t, ast.Name)
    ]
    assert targets == ["visible"], f"the oracle guard may only assign `visible`, it assigns {targets}"


def test_noise_bias_and_delay_are_not_conditional_on_the_oracle():
    """The oracle bypasses the FOV cone only; the estimate stays noisy, biased and delayed."""
    src = _ESTIMATOR.read_text()
    for marker in ("self._bias", "noise_std", "self._delayed_estimate"):
        assert marker in src
    fn = _estimator_call()
    guards = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "force_visible"
    ]
    guarded = ast.dump(ast.Module(body=guards[0].body, type_ignores=[]))
    for forbidden in ("_bias", "noise", "_delayed"):
        assert forbidden not in guarded, f"the oracle guard must not touch {forbidden}"


# --- the harness exposes it as an explicit opt-in ---------------------------


def test_harness_exposes_oracle_mode_as_an_explicit_store_true_flag():
    """No default-on, and no numeric argument that could be set from a config by accident."""
    tree = ast.parse(_HARNESS.read_text())
    found = False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"):
            continue
        if not (node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--oracle_estimate"):
            continue
        found = True
        kwargs = {k.arg: k.value for k in node.keywords}
        assert "action" in kwargs and ast.literal_eval(kwargs["action"]) == "store_true"
        assert "default" not in kwargs, "store_true already defaults to False; an explicit default invites drift"
    assert found, "the P0.2 harness must expose --oracle_estimate"


def test_harness_sets_force_visible_only_from_the_flag():
    """The estimator parameter must be driven by the CLI flag, never hardcoded to True."""
    tree = ast.parse(_HARNESS.read_text())
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == "force_visible"
            for t in node.targets
        )
    ]
    assert len(assignments) == 1, f"expected one assignment of force_visible, found {len(assignments)}"
    value = assignments[0].value
    assert isinstance(value, ast.Attribute) and value.attr == "oracle_estimate", (
        "force_visible must come from args_cli.oracle_estimate, not a literal"
    )
