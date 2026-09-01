"""The rsl_rl per-dimension noise-std patches (Stage 3k).

No SimulationApp and no GPU: `rsl_rl` is pure torch, so both patches are exercised
against the real `ActorCritic` and the real `OnPolicyRunner.log` on CPU. This file is
what keeps the patches alive across a venv rebuild -- it fails loudly if an rsl_rl
upgrade moves `update_distribution`, renames the `std` parameter, or changes the
signature of `log`.

    env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/rsl_rl_patches/tests/ -q
"""

import math

import pytest
import torch
from rsl_rl.modules import ActorCritic
from rsl_rl.runners import on_policy_runner as runner_mod

from isaac_so_arm101.rsl_rl_patches import noise_check, noise_std as patch

ACTION_DIM = 6


class _Writer:
    """Captures `add_scalar` the way SummaryWriter would receive it."""

    def __init__(self):
        self.scalars = []

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, value, step))


class _Runner:
    """The three attributes `log_per_dim_noise_std` actually reads."""

    def __init__(self, policy, writer):
        self.writer = writer
        self.alg = type("Alg", (), {"policy": policy})()


def _actor_critic(noise_std_type="scalar", init_noise_std=1.0):
    obs = {"policy": torch.zeros(2, 8)}
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    return ActorCritic(
        obs,
        obs_groups,
        num_actions=ACTION_DIM,
        actor_hidden_dims=[8],
        critic_hidden_dims=[8],
        init_noise_std=init_noise_std,
        noise_std_type=noise_std_type,
    )


def test_importing_the_module_installs_both_patches():
    """The wiring contract: `from . import rsl_rl_noise_std` is the whole installation."""
    assert getattr(runner_mod.OnPolicyRunner.log, patch._MARK, False)
    assert getattr(ActorCritic.update_distribution, patch._MARK, False)


def test_install_is_idempotent():
    before_log = runner_mod.OnPolicyRunner.log
    before_upd = ActorCritic.update_distribution
    assert patch.install() is False
    assert runner_mod.OnPolicyRunner.log is before_log
    assert ActorCritic.update_distribution is before_upd


def test_the_log_wrapper_delegates_to_upstream():
    """Upstream's own logging must still run -- this is additive, not a replacement."""
    assert runner_mod.OnPolicyRunner.log.__wrapped__ is not None
    assert "locs" in runner_mod.OnPolicyRunner.log.__wrapped__.__code__.co_varnames


def test_one_scalar_per_action_dimension_matching_the_parameter():
    policy = _actor_critic()
    with torch.no_grad():
        policy.std.copy_(torch.tensor([0.081, 1.498, 0.129, 0.178, 0.195, 0.098]))
    writer = _Writer()

    assert patch.log_per_dim_noise_std(_Runner(policy, writer), it=1499) == ACTION_DIM

    tags = [s[0] for s in writer.scalars]
    assert tags == [f"Policy/noise_std_dim{i}" for i in range(ACTION_DIM)]
    assert [s[2] for s in writer.scalars] == [1499] * ACTION_DIM
    for i, (_, value, _) in enumerate(writer.scalars):
        assert value == pytest.approx(policy.std[i].item(), abs=1e-9)


def test_the_aggregate_is_what_hides_the_runaway():
    """The defect this exists for: dim 1 at 1.498 barely moves the mean of the six."""
    std = torch.tensor([0.081, 1.498, 0.129, 0.178, 0.195, 0.098])
    assert std.mean().item() == pytest.approx(0.363, abs=5e-4)
    assert std.max().item() / std.mean().item() > 4.0


def test_per_dim_logging_handles_the_log_noise_std_type():
    policy = _actor_critic(noise_std_type="log", init_noise_std=0.5)
    writer = _Writer()
    assert patch.log_per_dim_noise_std(_Runner(policy, writer), it=0) == ACTION_DIM
    for _, value, _ in writer.scalars:
        assert value == pytest.approx(0.5, abs=1e-6)


def test_a_policy_without_a_noise_parameter_is_skipped_not_crashed():
    """`RGBDActorCritic` and any future custom policy must not break the runner."""
    writer = _Writer()
    assert patch.log_per_dim_noise_std(_Runner(object(), writer), it=0) == 0
    assert writer.scalars == []


def test_ceiling_unset_is_bit_identical_upstream_behaviour():
    assert patch._STD_CEILING is None, "RSL_RL_STD_CEILING must be unset in the test env"
    policy = _actor_critic()
    with torch.no_grad():
        policy.std.copy_(torch.full((ACTION_DIM,), 1.5))
    policy.act({"policy": torch.zeros(2, 8)})
    assert torch.allclose(policy.std, torch.full((ACTION_DIM,), 1.5))
    assert policy.action_std.max().item() == pytest.approx(1.5, abs=1e-6)


def test_ceiling_clamps_the_parameter_in_place(monkeypatch):
    """In place: the runaway is in the PARAMETER, so clamping the sample is not enough."""
    monkeypatch.setattr(patch, "_STD_CEILING", 0.5)
    policy = _actor_critic()
    with torch.no_grad():
        policy.std.copy_(torch.tensor([0.081, 1.498, 0.129, 0.178, 0.195, 0.098]))

    policy.act({"policy": torch.zeros(2, 8)})

    assert policy.std.max().item() == pytest.approx(0.5, abs=1e-9)
    assert policy.action_std.max().item() == pytest.approx(0.5, abs=1e-6)
    # only the dimension above the ceiling moves (float32, hence 1e-6)
    assert policy.std[0].item() == pytest.approx(0.081, abs=1e-6)
    assert policy.std[5].item() == pytest.approx(0.098, abs=1e-6)


def test_ceiling_clamps_the_log_parameterisation_too(monkeypatch):
    monkeypatch.setattr(patch, "_STD_CEILING", 0.5)
    policy = _actor_critic(noise_std_type="log", init_noise_std=1.5)
    policy.act({"policy": torch.zeros(2, 8)})
    assert policy.log_std.max().item() == pytest.approx(math.log(0.5), abs=1e-6)


def test_the_env_var_is_the_only_switch(monkeypatch):
    monkeypatch.delenv("RSL_RL_STD_CEILING", raising=False)
    assert patch._read_ceiling() is None
    monkeypatch.setenv("RSL_RL_STD_CEILING", "")
    assert patch._read_ceiling() is None
    monkeypatch.setenv("RSL_RL_STD_CEILING", "0.5")
    assert patch._read_ceiling() == 0.5


def test_a_real_log_call_emits_both_the_aggregate_and_the_per_dim_tags():
    """End-to-end through the actual wrapped `OnPolicyRunner.log`, on CPU.

    This is the claim that matters for a training run: upstream's own
    `Policy/mean_noise_std` still lands, and the six per-dimension tags land beside it,
    from one call. Everything the upstream body touches is stubbed; nothing here needs a
    SimulationApp.
    """
    policy = _actor_critic()
    with torch.no_grad():
        policy.std.copy_(torch.tensor([0.081, 1.498, 0.129, 0.178, 0.195, 0.098]))
    policy.act({"policy": torch.zeros(2, 8)})  # populate the distribution for action_std

    writer = _Writer()
    runner = type(
        "Stub",
        (),
        {
            "writer": writer,
            "num_steps_per_env": 24,
            "env": type("Env", (), {"num_envs": 4096})(),
            "gpu_world_size": 1,
            "tot_timesteps": 0,
            "tot_time": 1.0,
            "device": "cpu",
            "logger_type": "tensorboard",
            "alg": type("Alg", (), {"policy": policy, "learning_rate": 1e-3})(),
        },
    )()
    locs = {
        "it": 1499,
        "tot_iter": 1500,
        "start_iter": 0,
        "num_learning_iterations": 1500,
        "collection_time": 0.5,
        "learn_time": 0.2,
        "ep_infos": [],
        "loss_dict": {"value_function": 0.1, "surrogate": 0.2, "entropy": 0.3},
        "rewbuffer": [1.0, 2.0],
        "lenbuffer": [100.0, 120.0],
    }

    runner_mod.OnPolicyRunner.log(runner, locs)

    tags = {t for t, _, _ in writer.scalars}
    assert "Policy/mean_noise_std" in tags, "upstream logging must survive the wrapper"
    assert {f"Policy/noise_std_dim{i}" for i in range(ACTION_DIM)} <= tags
    by_tag = {t: v for t, v, _ in writer.scalars}
    assert by_tag["Policy/noise_std_dim1"] == pytest.approx(1.498, abs=1e-6)
    # the exact reason the per-dim tags exist: the aggregate does not show it
    assert by_tag["Policy/mean_noise_std"] < 0.4 < by_tag["Policy/noise_std_dim1"]


def test_the_end_of_run_report_can_never_break_a_finished_run(monkeypatch, capsys):
    """Item 2 of the brief: warning only. A defect in the check must not fail a run."""
    sentinel = object()

    def boom(_history):
        raise RuntimeError("check is broken")

    monkeypatch.setattr(noise_check, "analyse", boom)
    original = runner_mod.OnPolicyRunner.learn.__wrapped__
    wrapped = patch._wrap_learn(lambda self, *a, **k: sentinel)
    stub = type("Stub", (), {patch._HISTORY: [(0, [1.0] * 6)], "log_dir": "x"})()

    assert wrapped(stub) is sentinel, "learn's return value must survive"
    out = capsys.readouterr().out
    assert "skipped: RuntimeError" in out
    assert original is not None  # upstream learn is still reachable


def test_logging_accumulates_the_history_the_report_reads():
    policy = _actor_critic()
    runner = _Runner(policy, _Writer())
    for it in range(3):
        patch.log_per_dim_noise_std(runner, it=it)
    history = getattr(runner, patch._HISTORY)
    assert [it for it, _ in history] == [0, 1, 2]
    assert len(history[0][1]) == ACTION_DIM
    assert patch.report_after_training(runner).startswith("[noise-std check]")


def test_learn_is_wrapped_too():
    assert getattr(runner_mod.OnPolicyRunner.learn, patch._MARK, False)
    assert runner_mod.OnPolicyRunner.learn.__wrapped__ is not None


def test_a_ceiling_below_init_noise_std_binds_immediately_on_every_dim(monkeypatch):
    """Stage 3l: the trap. init_noise_std=1.0 with ceiling 0.5 is a global cut, not a
    targeted one -- this is why a from-scratch run needs a warmup."""
    monkeypatch.setattr(patch, "_STD_CEILING", 0.5)
    monkeypatch.setattr(patch, "_STD_CEILING_AFTER", 0)
    monkeypatch.setattr(patch, "_ITER", 0)
    policy = _actor_critic(init_noise_std=1.0)
    policy.act({"policy": torch.zeros(2, 8)})
    assert policy.std.max().item() == pytest.approx(0.5, abs=1e-6)
    assert policy.std.min().item() == pytest.approx(0.5, abs=1e-6)  # ALL of them


def test_the_warmup_leaves_early_iterations_untouched(monkeypatch):
    monkeypatch.setattr(patch, "_STD_CEILING", 0.5)
    monkeypatch.setattr(patch, "_STD_CEILING_AFTER", 200)
    policy = _actor_critic(init_noise_std=1.0)

    monkeypatch.setattr(patch, "_ITER", 0)
    policy.act({"policy": torch.zeros(2, 8)})
    assert policy.std.min().item() == pytest.approx(1.0, abs=1e-6), "must not bind yet"

    monkeypatch.setattr(patch, "_ITER", 199)
    policy.act({"policy": torch.zeros(2, 8)})
    assert policy.std.min().item() == pytest.approx(1.0, abs=1e-6), "still not armed"

    monkeypatch.setattr(patch, "_ITER", 200)
    policy.act({"policy": torch.zeros(2, 8)})
    assert policy.std.max().item() == pytest.approx(0.5, abs=1e-6), "armed at the warmup"


def test_the_logger_advances_the_clamp_clock():
    policy = _actor_critic()
    runner = _Runner(policy, _Writer())
    patch.log_per_dim_noise_std(runner, it=137)
    assert patch._ITER == 137
