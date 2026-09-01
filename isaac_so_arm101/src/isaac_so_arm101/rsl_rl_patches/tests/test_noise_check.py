"""The end-of-training runaway check (Stage 3k).

Two layers: synthetic trajectories that pin the statistic and its guards, and a
regression against the real runs on disk -- the ones the threshold was chosen from, so a
change to `RISE_THRESHOLD` that would reclassify a known run fails here. The real-data
tests skip when `logs/` is absent (logs are machine-local, not in git).

    env -u PYTHONPATH .venv/bin/python -m pytest src/isaac_so_arm101/rsl_rl_patches/tests/ -q
"""

from pathlib import Path

import pytest

from isaac_so_arm101.rsl_rl_patches import noise_check

LOGS = Path(__file__).resolve().parents[4] / "logs" / "rsl_rl"


def decay(start, end, n=10):
    """A healthy dimension: monotone decay from `start` to `end`."""
    return [start + (end - start) * i / (n - 1) for i in range(n)]


def runaway(start, floor, end, n=10):
    """Decay to `floor`, then climb to `end` -- the signature."""
    half = n // 2
    return decay(start, floor, half) + decay(floor, end, n - half)


def history(columns):
    return [(i * 50, [c[i] for c in columns]) for i in range(len(columns[0]))]


def test_a_healthy_run_is_silent():
    rep = noise_check.analyse(history([decay(1.0, 0.1 + 0.05 * d) for d in range(6)]))
    assert rep.verdict and rep.flagged == []
    assert "OK:" in noise_check.format_report(rep)
    assert "WARNING" not in noise_check.format_report(rep)


def test_one_climbing_dimension_is_flagged_and_named():
    cols = [decay(1.0, 0.1) for _ in range(6)]
    cols[1] = runaway(1.0, 0.34, 1.50)
    rep = noise_check.analyse(history(cols))
    assert rep.flagged == [1]
    assert rep.rise[1] == pytest.approx(1.50 / 0.34, rel=1e-6)
    text = noise_check.format_report(rep)
    assert "WARNING" in text and "d1" in text and "RUNAWAY" in text


def test_anisotropy_alone_is_not_flagged():
    """The whole reason the criterion is not the cross-dim spread."""
    cols = [decay(1.0, 0.30)] + [decay(1.0, 0.002) for _ in range(5)]
    rep = noise_check.analyse(history(cols))
    assert rep.spread > 100          # enormous spread ...
    assert rep.flagged == []         # ... and nothing wrong


def test_a_tiny_dimension_that_doubles_is_ignored():
    """0.002 -> 0.006 is noise, not a runaway: the MIN_FINAL_STD guard."""
    cols = [decay(1.0, 0.1) for _ in range(6)]
    cols[3] = runaway(1.0, 0.002, 0.006)
    rep = noise_check.analyse(history(cols))
    assert rep.rise[3] > noise_check.RISE_THRESHOLD
    assert rep.flagged == []


def test_too_few_checkpoints_gives_no_verdict_rather_than_a_wrong_one():
    rep = noise_check.analyse([(0, [1.0] * 6), (50, [0.4] * 6)])
    assert rep.verdict is False and rep.flagged == []
    assert "no verdict" in noise_check.format_report(rep)


def test_empty_history_is_handled():
    rep = noise_check.analyse([])
    assert rep.flagged == [] and rep.n_points == 0
    assert "nothing to check" in noise_check.format_report(rep)


def test_the_cli_never_signals_failure_on_a_finding(tmp_path, monkeypatch):
    """A warning must not become a non-zero exit that a chain would treat as a crash."""
    cols = [decay(1.0, 0.1) for _ in range(6)]
    cols[1] = runaway(1.0, 0.34, 1.50)
    monkeypatch.setattr(noise_check, "from_run_dir", lambda d: history(cols))
    assert noise_check.main([str(tmp_path)]) == 0


# ---------------------------------------------------------------- real data --

REAL = {
    # run directory                                            expect a flag?
    "dual_piper_search_v5s_vel15/2026-08-28_15-23-06": False,       # healthy, 300 iters
    "dual_piper_search_v5s/2026-08-29_13-39-57": False,            # the SHIPPED standard
    "dual_piper_search_v5s/2026-08-29_16-39-48_3j_ceiling": False,  # the ceiling working
    "dual_piper_search_v5s/2026-08-29_16-24-55_3j_entropy0": False,  # sigma collapsed
    "dual_piper_search_v5s/2026-08-28_14-46-16": True,             # THE collapse run
    "dual_piper_search_v5s/2026-08-29_16-10-04_3j_control": True,  # runaway reproduced
    "dual_piper_reach_v5r/2026-08-25_13-38-38": True,              # runaway, harmless
    "dual_piper_reach_v5r_j5clip/2026-08-25_17-04-21": True,       # tighter clip, worse
}


@pytest.mark.parametrize("run,expected", sorted(REAL.items()))
def test_known_runs_are_classified_as_measured(run, expected):
    run_dir = LOGS / run
    if not run_dir.is_dir():
        pytest.skip(f"{run_dir} not on this machine")
    rep = noise_check.analyse(noise_check.from_run_dir(str(run_dir)))
    assert rep.verdict, "every one of these runs has enough checkpoints"
    assert bool(rep.flagged) is expected, (
        f"{run}: rise={[round(r, 2) for r in rep.rise]} spread={rep.spread:.2f}"
    )
