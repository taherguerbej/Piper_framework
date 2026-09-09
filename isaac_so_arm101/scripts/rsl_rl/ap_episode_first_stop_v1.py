"""Pure CPU episode scoring. Only NumPy and the Python standard library are required.

Times are elapsed transitions. See AP_EPISODE_CONTRACT_first_stop_v1.md.
The scorer intentionally does not accept the harness's overwritten exit_step scalar.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

SCORER_VERSION = "1.0.0"


class IntegrityError(ValueError):
    """Evidence is insufficient or inconsistent; never convert this to failure."""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_contract(path):
    path = Path(path)
    contract = json.loads(path.read_text())
    freeze = json.loads(path.with_suffix(".freeze.json").read_text())
    for name, expected in freeze["files"].items():
        if sha256(path.parent / name) != expected:
            raise IntegrityError(f"Frozen contract changed: {name}")
    supported = {
        "contract_id": "first_stop_v1", "budget_transitions": 300,
        "report_horizons": [150, 300], "true_clear_threshold": 0.9,
        "stop_at_budget_is_eligible": True, "stop_precedes_timeout": True,
        "include_start_truth": True, "include_terminal_truth": True,
        "allow_reentry": False, "clock": "elapsed_control_transitions",
    }
    for key, value in supported.items():
        if contract.get(key) != value:
            raise IntegrityError(f"Unsupported contract {key}: {contract.get(key)!r}")
    return contract


@dataclass(frozen=True)
class Outcome:
    first_stop_step: int | None
    first_stop_true_vf: float | None
    first_true_clear_step: int | None
    first_correct_stop_step: int | None
    termination_step: int
    termination_reason: str
    true_clear_before_or_at_termination: bool
    correct_stop_at_150: bool
    correct_stop_at_300: bool
    true_clear_at_150: bool
    true_clear_at_300: bool

    def to_dict(self):
        return asdict(self)


def score_episode(start_vf, post_vf, exited, contract):
    """Score one recorded prefix, validating only truth needed through termination.

    post_vf[j] is s_(j+1); exited[j] is the decision at s_j. A complete
    live prefix may have one more decision than post-action rows. A legacy
    fixed loop has the same count of each. Later values never affect scoring.
    """
    vf = np.asarray(post_vf, dtype=np.float64)
    stop = np.asarray(exited)
    if vf.ndim != 1 or stop.ndim != 1 or stop.dtype.kind != "b":
        raise IntegrityError("Expected one-dimensional truth and boolean stop arrays")
    if len(stop) not in (len(vf), len(vf) + 1):
        raise IntegrityError("Inconsistent truth/decision lengths")
    if np.asarray(start_vf).ndim != 0:
        raise IntegrityError("Expected scalar accepted-start truth")
    budget = contract["budget_transitions"]
    threshold = contract["true_clear_threshold"]
    hits = np.flatnonzero(stop[:budget + 1])
    first_stop = int(hits[0]) if hits.size else None
    if first_stop is None and len(stop) < budget + 1:
        raise IntegrityError(f"Missing stop-decision evidence through s_{budget}")
    terminal = budget if first_stop is None else first_stop
    if len(vf) < terminal:
        raise IntegrityError("Missing truth at/before termination")
    states = np.concatenate(([float(start_vf)], vf[:terminal]))
    if not np.isfinite(states).all():
        raise IntegrityError("Non-finite required truth at/before termination")
    if ((states < 0) | (states > 1)).any():
        raise IntegrityError("Required analytic visibility outside [0, 1]")
    clear_hits = np.flatnonzero(states >= threshold)
    first_clear = int(clear_hits[0]) if clear_hits.size else None
    stop_truth = float(states[terminal]) if first_stop is not None else None
    correct = first_stop is not None and stop_truth >= threshold
    reason = "CORRECT_STOP" if correct else ("FALSE_STOP" if first_stop is not None else "TIMEOUT")
    flags = {}
    for h in contract["report_horizons"]:
        flags[f"correct_stop_at_{h}"] = bool(correct and first_stop <= h)
        flags[f"true_clear_at_{h}"] = bool(first_clear is not None and first_clear <= h)
        if flags[f"correct_stop_at_{h}"] and not flags[f"true_clear_at_{h}"]:
            raise IntegrityError("Correct stop without CLEAR")
    return Outcome(first_stop, stop_truth, first_clear, first_stop if correct else None,
                   terminal, reason, first_clear is not None, **flags)


def trace_events(exited):
    stop = np.asarray(exited, dtype=bool)
    previous = np.r_[False, stop[:-1]]
    return np.flatnonzero(stop & ~previous), np.flatnonzero(~stop & previous)


def legacy_episode(post_vf, exit_step, true_exit_step, v_cmd, v_exec, amp, budget):
    """Reproduce aggregate_stage0_k1.buckets, including its historical quirks.

    Final overwritten stop; full recorded window; k=0 clamped to post row 0;
    CLEAR from stored true_exit_step; original STALL exclusion from C.
    """
    ex, tex = int(exit_step), int(true_exit_step)
    stopped = ex >= 0
    stop_vf = float(post_vf[min(max(ex - 1, 0), len(post_vf) - 1)]) if stopped else None
    if stopped and not np.isfinite(stop_vf):
        raise IntegrityError("Non-finite legacy stop truth")
    bad = (v_cmd[:budget] > .020) & (v_exec[:budget] < .002) & (amp[:budget] > 0)
    run = 0
    stall = False
    for value in bad:
        run = run + 1 if value else 0
        stall |= run >= 20
    bucket = ("A" if stop_vf >= .90 else "B") if stopped else ("D" if stall else "C")
    return {
        "legacy_final_stop_step": ex if stopped else None,
        "legacy_final_stop_true_vf": stop_vf,
        "legacy_first_true_clear_step": tex if tex >= 0 else None,
        "legacy_bucket": bucket,
        "legacy_true_clear_at_150": bool(0 <= tex <= 150),
        "legacy_true_clear_at_300": bool(0 <= tex <= budget),
    }


def paired_counts(rows_a, rows_b):
    """Descriptive matched-scene counts only: no CI, test, or adoption decision."""
    def index(rows):
        result = {}
        for row in rows:
            key = row["scene_seed"], row["env_id"]
            if key in result:
                raise IntegrityError(f"Duplicate pairing ID {key}")
            if row["status"] != "ok":
                raise IntegrityError(f"Unresolved paired outcome {key}")
            result[key] = bool(row["correct_stop_at_300"])
        return result
    a, b = index(rows_a), index(rows_b)
    if a.keys() != b.keys() or not a:
        raise IntegrityError("Pairing IDs differ or are empty")
    both = sum(a[k] and b[k] for k in a)
    a_only = sum(a[k] and not b[k] for k in a)
    b_only = sum(b[k] and not a[k] for k in a)
    neither = len(a) - both - a_only - b_only
    return dict(n=len(a), both=both, a_only=a_only, b_only=b_only, neither=neither,
                discordant=a_only + b_only, net_a_minus_b=a_only - b_only,
                difference_percentage_points=100 * (a_only - b_only) / len(a))
