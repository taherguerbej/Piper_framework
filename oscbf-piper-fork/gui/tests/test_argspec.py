"""Assert the GUI's argparse introspection against each script's real --help.

These are the guard against the failure mode the GUI is most prone to: showing
operators a flag list that has silently drifted from the scripts. If a script
adds, removes or renames a flag, the parsed spec changes and these tests are
what notice.

Run:  gui/.venv/bin/python -m pytest gui/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argspec  # noqa: E402


@pytest.fixture(scope="module")
def specs():
    return {
        "dual_enable": argspec.describe(["-m", "oscbf.dual_arm.dual_enable"]),
        "dual_home": argspec.describe(["-m", "oscbf.dual_arm.dual_home"]),
        "replay": argspec.describe(
            ["-m", "oscbf.dual_arm.dual_policy_record_replay", "replay"]),
        "deploy": argspec.describe(["-m", "oscbf.dual_arm.dual_policy_deploy"]),
    }


def test_every_parsed_flag_appears_in_real_help(specs):
    """No invented flags: everything we render must exist in --help."""
    for name, spec in specs.items():
        assert spec.flags, f"{name}: parsed no flags at all"
        for f in spec.flags:
            assert f.name in spec.raw_help, f"{name}: {f.name} not in --help"


def test_no_flag_is_missed(specs):
    """No hidden flags: every --flag in --help must be parsed (except --help)."""
    import re
    for name, spec in specs.items():
        in_help = {m for m in re.findall(r"^  (--[a-zA-Z0-9][\w-]*)",
                                         spec.raw_help, re.M)}
        parsed = {f.name for f in spec.flags}
        missing = in_help - parsed - {"--help"}
        assert not missing, f"{name}: parsed no entry for {sorted(missing)}"


def test_mode_choices_match_the_ladder(specs):
    """The ladder is the safety story; its choices must be read, not assumed."""
    assert specs["replay"].flag("--mode").choices == ["sim", "dry", "hold", "live"]
    assert specs["deploy"].flag("--mode").choices == ["dry", "hold", "live"]
    assert specs["deploy"].flag("--backend").choices == ["real", "sim"]
    assert specs["dual_home"].flag("--mode").choices == ["dry", "hold", "live"]


def test_required_flag_detected(specs):
    """--target-pos is required by deploy; a missed 'required' means a bad argv."""
    assert specs["deploy"].flag("--target-pos").required is True
    assert specs["deploy"].flag("--duration").required is False


def test_replay_positional_detected(specs):
    """replay takes the trajectory as a positional — the GUI must render it."""
    assert [p.name for p in specs["replay"].positionals] == ["traj"]


def test_store_true_flags_detected(specs):
    for name, flag in (("deploy", "--no-gui"), ("deploy", "--shadow-sim"),
                       ("replay", "--from-real"), ("dual_enable", "--yes")):
        f = specs[name].flag(flag)
        assert f is not None and f.is_store_true, f"{name} {flag}"


def test_build_command_shapes_argv(specs):
    spec = specs["replay"]
    cmd = argspec.build_command(
        spec,
        {"--mode": "sim", "--from-real": True, "--no-gui": False,
         "--qdot-max": "", "--alpha-gain": "15.0"},
        positionals=["traj_v5.npz"],
    )
    assert cmd[1] == "-u"
    assert cmd[2:5] == ["-m", "oscbf.dual_arm.dual_policy_record_replay", "replay"]
    assert cmd[5] == "traj_v5.npz"           # positional leads
    assert "--mode" in cmd and "sim" in cmd
    assert "--from-real" in cmd              # true toggle present
    assert "--no-gui" not in cmd             # false toggle omitted
    assert "--qdot-max" not in cmd           # blank omitted
    assert "--alpha-gain" in cmd


def test_target_pos_triple_is_split(specs):
    cmd = argspec.build_command(specs["deploy"],
                                {"--target-pos": "0.325 -0.175 0.35"})
    i = cmd.index("--target-pos")
    assert cmd[i + 1:i + 4] == ["0.325", "-0.175", "0.35"]


# --- introspection must never EXECUTE a script to find out its flags --------
# mirror_dual_in_sim.py has no argparse, so `--help` runs main(), which
# connects to CAN. Caught at GUI startup 2026-08-04.

def test_refuses_to_introspect_a_module_without_argparse():
    with pytest.raises(argspec.NotIntrospectable) as e:
        argspec.describe(["-m", "oscbf.dual_arm.mirror_dual_in_sim"])
    assert "argparse" in str(e.value)


def test_module_source_resolves_without_importing():
    p = argspec.module_source(["-m", "oscbf.dual_arm.dual_home"])
    assert p is not None and p.name == "dual_home.py"
    assert argspec.module_source(["-m", "oscbf.nope.nothing"]) is None


def test_introspectable_modules_pass_the_guard():
    for argv in (["-m", "oscbf.dual_arm.dual_home"],
                 ["-m", "oscbf.dual_arm.dual_policy_deploy"]):
        argspec.assert_introspectable(argv)      # must not raise
