"""Phase C — the AP episode's ONLINE termination and reward, as pure numpy, so they can be tested on CPU against the
frozen offline scorer (`rescore_ap_first_stop_v1.score_episode`) before any policy exists.

Contract (PHASE_B_PREREG_2026-09-13.md §4, AP_EPISODE_CONTRACT_first_stop_v1.json):
  clock         k = 0..300 control decisions; decision k reads perception of state s_k (post-step k-1; s_0 = the accepted start)
  stop          the frozen (p): hot_k = isfinite(vf_hat_k) & 0.90 <= vf_hat_k <= 1.036 & claim_k; run_k = run_{k-1}+1 if hot else 0;
                the stop FIRES at decision k when run_k >= 10 (first time). Scored on the TRUE vf of s_k (= ap2.vf[k-1], or start vf at k=0).
  buckets       A CORRECT_STOP: fires and vf_true(s_k) >= 0.90;  B FALSE_STOP: fires and vf_true(s_k) < 0.90 (terminal);
                C TIMEOUT: k == 300 reached with no stop (the stop at k = 300 is still eligible: checked BEFORE the timeout).
  reward        per transition k -> k+1 (an env that acts at decision k):  w_dense * (vf_true(s_{k+1}) - vf_true(s_k)) - w_time
                terminal at the firing decision: +1 for A, 0 for B (neutral, pinned), 0 for C. No action cost.
  in the VecEnv the terminal reward is paid on the transition that ENDS in the firing decision (the last env.step of the
  episode), i.e. the reward of transition k-1 -> k includes +1 if the stop fires at decision k. The dense term of that
  transition is still paid (it is vf_true(s_k) - vf_true(s_{k-1})).
  A, B and C are all TRUE terminals for the learner (PHASE_B §8, 2026-09-13): the VecEnv returns time_outs all-False, so
  rsl_rl never bootstraps gamma*V onto the budget's end.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STOP_VF_LO, STOP_VF_HI, STOP_HOLD, CLEAR = 0.90, 1.036, 10, 0.90
BUDGET = 300
A, B, C = "CORRECT_STOP", "FALSE_STOP", "TIMEOUT"


def stop_hot(vf_hat, claim):
    v = np.asarray(vf_hat, dtype=np.float64)
    return np.isfinite(v) & (v >= STOP_VF_LO) & (v <= STOP_VF_HI) & np.asarray(claim, dtype=bool)


def advance_run(run, vf_hat, claim):
    """run_k from run_{k-1} and the perception at decision k."""
    hot = stop_hot(vf_hat, claim)
    return np.where(hot, np.asarray(run) + 1, 0).astype(np.int64), hot


def decide(k, run, vf_true_sk):
    """At decision k (after advance_run): (done, bucket) per env. bucket in {A, B, C, None}."""
    k = np.asarray(k); run = np.asarray(run); vf = np.asarray(vf_true_sk, dtype=np.float64)
    fires = run >= STOP_HOLD
    bucket = np.where(fires, np.where(vf >= CLEAR, A, B), np.where(k >= BUDGET, C, "")).astype(object)
    done = fires | (k >= BUDGET)
    return done, bucket


def reward(vf_prev, vf_next, w_dense, w_time, terminal_bucket=None):
    """Reward of ONE transition. `terminal_bucket` (per env, "" if the episode continues) pays +1 at A."""
    r = w_dense * (np.asarray(vf_next, dtype=np.float64) - np.asarray(vf_prev, dtype=np.float64)) - w_time
    if terminal_bucket is not None:
        r = r + (np.asarray(terminal_bucket, dtype=object) == A).astype(np.float64)
    return r


@dataclass
class EpisodeSim:
    """Runs the online rule over ONE env's stored per-decision traces and returns what the VecEnv would record.
    vf_hat[k], claim[k]: perception at decision k (k = 0..T-1); vf_true[k] = true vf of s_k, k = 0..T."""

    def run(self, vf_hat, claim, vf_true):
        run = np.zeros(1, np.int64); T = len(vf_hat)
        for k in range(T):
            run, _ = advance_run(run, vf_hat[k:k + 1], claim[k:k + 1])
            done, bucket = decide(np.array([k]), run, vf_true[k:k + 1])
            if bool(done[0]):
                return k, str(bucket[0])
        return None, ""
