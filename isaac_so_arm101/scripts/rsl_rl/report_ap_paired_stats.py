#!/usr/bin/env python3
"""The repaired paired comparison for AP drivers -- replaces stage0b_paired_drivers.py.

    cd /mnt/data/isaac_so_arm101
    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/report_ap_paired_stats.py [--root DIR]

Differences from the tool it replaces, all of them deliberate:

  * Endpoint is first_stop_v1 correct-stop@300 (the frozen primary), scored through
    ap_episode_first_stop_v1.score_episode -- not the retired "ever reached true CLEAR"
    computed over the whole recorded window.
  * The interval is Tango's score interval for the paired risk difference, with the
    Nam/Tango one-sided score test at the margin.  The old conditional interval is printed
    beside it, labelled, so historical rows stay checkable.
  * Pairing is verified against the per-scene start_state fingerprint, not assumed.
  * Repeat runs of the SAME scenes are NOT pooled as independent pairs.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]

from ap_episode_first_stop_v1 import load_contract, score_episode  # noqa: E402
from ap_paired_stats import (  # noqa: E402
    agresti_min_ci, legacy_conditional_ci, mcnemar_asymptotic, mcnemar_exact_p,
    nam_tango_ni_test, newcombe10_ci, paired_table, replicate_pooling_check,
    tango_score_ci, wald_paired_ci, zero_event_upper_bound,
)

SEEDS = (12345, 12346, 12347)
DRIVERS = ("circle", "memory", "oracle")
SCENE_KEYS = ("vf", "range_m", "clearance_m", "nearest_clear_m", "left_q")


def scene_fingerprint(cell: Path) -> np.ndarray:
    """One string per scene, from the invariants a scene is defined by."""
    s = np.load(cell / "start_state.npz")
    parts = []
    for k in SCENE_KEYS:
        if k not in s:
            continue
        a = np.asarray(s[k])
        parts.append(a.reshape(a.shape[0], -1))
    stacked = np.concatenate(parts, axis=1)
    return np.array([np.asarray(row).tobytes().hex() for row in stacked])


def correct_stop_vector(cell: Path, contract) -> np.ndarray:
    z = np.load(cell / "ap2.npz")
    s = np.load(cell / "start_state.npz")
    n = z["vf"].shape[1]
    return np.array([score_episode(s["vf"][e], z["vf"][:, e], z["exited"][:, e], contract)
                     .correct_stop_at_300 for e in range(n)], dtype=bool)


def row(label, t, alpha=0.05):
    n = t.n
    tl, tu = tango_score_ci(t.b, t.c, n, alpha)
    nl, nu = newcombe10_ci(t.a, t.b, t.c, t.d, alpha)
    al, au = agresti_min_ci(t.a, t.b, t.c, t.d, alpha)
    wl, wu = wald_paired_ci(t.b, t.c, n, alpha)
    ll, lu = legacy_conditional_ci(t.b, t.c, alpha)
    z, _ = mcnemar_asymptotic(t.b, t.c)
    return dict(label=label, n=n, a=t.a, b=t.b, c=t.c, d=t.d, disc=t.n_discordant,
                net=t.net_envs, pp=100 * t.delta_hat,
                tango=(100 * tl, 100 * tu), tango_envs=(n * tl, n * tu),
                newcombe=(100 * nl, 100 * nu), agresti=(100 * al, 100 * au),
                wald=(100 * wl, 100 * wu), legacy_envs=(ll, lu),
                exact_p=mcnemar_exact_p(t.b, t.c), z=z)


def show(rows, title):
    print(f"\n{title}")
    print("| pair | n | both | A-only | B-only | neither | disc | A-B envs | diff pp | "
          "TANGO 95% pp (PRIMARY) | Newcombe10 pp | Agresti-Min pp | legacy CI envs | exact p |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['label']} | {r['n']} | {r['a']} | {r['b']} | {r['c']} | {r['d']} | {r['disc']} | "
              f"**{r['net']:+d}** | {r['pp']:+.3f} | "
              f"**[{r['tango'][0]:+.3f}, {r['tango'][1]:+.3f}]** | "
              f"[{r['newcombe'][0]:+.3f}, {r['newcombe'][1]:+.3f}] | "
              f"[{r['agresti'][0]:+.3f}, {r['agresti'][1]:+.3f}] | "
              f"[{r['legacy_envs'][0]:+.2f}, {r['legacy_envs'][1]:+.2f}] | {r['exact_p']:.4g} |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "p3_results/stage0b/k1_mixed")
    ap.add_argument("--aa-root", type=Path, default=ROOT / "p3_results/stage0/k1_direct")
    ap.add_argument("--margins", type=float, nargs="*", default=[0.03, 0.05, 0.10])
    args = ap.parse_args()

    contract = load_contract(ROOT / "AP_EPISODE_CONTRACT_first_stop_v1.json")
    print(f"AP paired statistics -- endpoint: first_stop_v1 correct-stop@300")
    print(f"root {args.root}")

    V, F = {}, {}
    for d in DRIVERS:
        for s in SEEDS:
            cell = args.root / f"{d}_seed{s}"
            V[(d, s)] = correct_stop_vector(cell, contract)
            F[(d, s)] = scene_fingerprint(cell)

    print("\nper-cell correct-stop@300")
    for d in DRIVERS:
        per = [int(V[(d, s)].sum()) for s in SEEDS]
        print(f"  {d:<8} {per}  pooled {sum(per)}/{sum(len(V[(d,s)]) for s in SEEDS)} "
              f"({100*sum(per)/sum(len(V[(d,s)]) for s in SEEDS):.2f}%)")

    rows = []
    for A, B in (("memory", "circle"), ("oracle", "memory"), ("oracle", "circle")):
        va = np.concatenate([V[(A, s)] for s in SEEDS])
        vb = np.concatenate([V[(B, s)] for s in SEEDS])
        ka = np.concatenate([F[(A, s)] for s in SEEDS])
        kb = np.concatenate([F[(B, s)] for s in SEEDS])
        t = paired_table(va, vb, ka, kb)          # raises if the scenes are not the same
        rows.append(row(f"{A} vs {B}, POOLED", t))
    show(rows, "CROSS-DRIVER, 384 DISTINCT matched scenes (3 seeds x 128, verified disjoint)")

    print("\n\nNON-INFERIORITY (Nam/Tango one-sided score test, alpha = 0.025)")
    print("A is the candidate, B the comparator; H0: delta <= -M.  No margin is adopted.")
    print("\n| pair | M | statistic | one-sided p | decision | Tango lower pp |")
    print("|---|---|---|---|---|---|")
    for A, B in (("memory", "circle"), ("oracle", "memory")):
        va = np.concatenate([V[(A, s)] for s in SEEDS])
        vb = np.concatenate([V[(B, s)] for s in SEEDS])
        t = paired_table(va, vb)
        for m in args.margins:
            r = nam_tango_ni_test(t.b, t.c, t.n, margin=m)
            assert r["interval_agrees"]
            print(f"| {A} vs {B} | {m:.2f} | {r['statistic']:+.4f} | {r['p_value']:.4g} | "
                  f"{'non-inferior' if r['non_inferior'] else 'NOT shown'} | "
                  f"{100*r['tango_lower']:+.3f} |")

    # ---------------------------------------------------------------- A/A control
    aa_cells = ["memory_seed12345", "aa_memory_seed12345_rep1", "aa_memory_seed12345_rep2"]
    have = [c for c in aa_cells if (args.aa_root / c / "ap2.npz").exists()]
    print(f"\n\nA/A CONTROL -- {args.aa_root}")
    if len(have) < 2:
        print("  (no repeat cells on this root)")
        return 0
    S = {c: correct_stop_vector(args.aa_root / c, contract) for c in have}
    K = {c: scene_fingerprint(args.aa_root / c) for c in have}
    n_scenes = len(S[have[0]])
    print(f"  {len(have)} runs of the SAME {n_scenes} scenes (fingerprints verified identical)")
    aa_rows = []
    for x, y in combinations(have, 2):
        t = paired_table(S[x], S[y], K[x], K[y])
        aa_rows.append(row(f"{x} vs {y}", t))
    show(aa_rows, f"  each pair separately -- the correct unit is {n_scenes} scenes, NOT the pooled 384")

    pc = replicate_pooling_check(n_runs=len(have), n_scenes=n_scenes)
    print(f"\n  WHY THE POOLED ROW IS NOT REPORTED HERE:")
    print(f"    rows the old tool called 'envs'   : {pc['rows_reported_as_envs']}")
    print(f"    distinct scenes                   : {pc['distinct_scenes']}  ({pc['inflation_factor']:.2f}x inflation)")
    print(f"    net contrast weights over runs    : {pc['net_contrast_weights']}"
          f"  -> run(s) {pc['runs_with_zero_weight']} contribute nothing")
    print(f"    max achievable pooled discordance : {pc['max_achievable_discordance']} (not {pc['rows_reported_as_envs']})")
    print(f"    independent matched pairs         : {pc['independent_pairs']}")

    disc = [r["disc"] for r in aa_rows]
    if set(disc) == {0}:
        zb = zero_event_upper_bound(n_scenes)
        lo, hi = tango_score_ci(0, 0, n_scenes)
        print(f"\n  ZERO discordance observed on every pair.  That is NOT a churn floor of zero:")
        print(f"    exact one-sided 95% upper bound on the per-scene flip probability : "
              f"{zb['exact_one_sided_upper']*100:.3f}%  ({zb['expected_events_at_bound']:.2f} scenes of {n_scenes})")
        print(f"    Tango 95% interval for the A/A risk difference                    : "
              f"[{100*lo:+.3f}, {100*hi:+.3f}] pp = [{n_scenes*lo:+.2f}, {n_scenes*hi:+.2f}] envs")
        print(f"    the old tool printed                                              : [0, 0] envs, p = 1.0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
