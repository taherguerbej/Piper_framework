"""STAGE 1 / v5-R — render the PRE-REGISTERED acceptance table from the eval JSONs.

Pure Python: no Isaac, no torch, no GPU. Reads one `v5r_acceptance.json` per seed (the
output of `scripts/rsl_rl/eval_v5r.py`) and prints the table with PASS/FAIL per line,
metric 3 -- the inverted-P0.2 gate -- first.

The bars are those PRE-REGISTERED IN THE TASK BRIEF, which is a 12-line list. The spec's
own §5.8 is a 14-line list; the two differ (the brief drops the spec's metric 11
`settled p95 |q_des-q|` and metric 13 `Pearson r` as gates, and renumbers). The brief's
list is what was pre-registered for this run, so it is what carries PASS/FAIL; the two
spec-only metrics are computed and printed BELOW the table as reported extras, never
silently folded in.

WHICH CONDITION EACH METRIC IS READ FROM, stated because the brief does not say:

* metrics 1 and 2 -> **static_left**. Metric 3 divides by "its static-left value", so
  static-left is the brief's own baseline condition; reading 1 and 2 there makes the
  three lines one coherent story (capability quiet, then retention under disturbance).
  Every condition is printed anyway, so nothing is hidden by the choice.
* metric 3 -> the four named moving conditions, each divided by static_left. The GATE is
  the WORST of the four, not the mean: a ratio that holds for three sweeps and collapses
  for RandomSearch has not demonstrated decoupling.
* metrics 4-9 -> the WORST value over all conditions. These are safety/quality
  bars; passing them on average while failing them under one disturbance is a fail.
* metric 10 -> the MINIMUM over all conditions, which is what "all steps, all left
  sources" asks for literally.

Across seeds the gate is applied to the MEAN, with the per-seed spread printed beside it
and a warning emitted whenever the seeds straddle the bar.

Run::

    python3 scripts/analysis/v5r_acceptance_table.py p05_results/v5r/seed*/v5r_acceptance.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

METRIC3_CONDITIONS = ("sweep_0.15", "sweep_0.30", "sweep_0.50", "random_search")
NOISE_ROWS = ("noise_bias2cm_sigma3cm", "noise_burst_occl120")


def _fmt(v: float, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.{nd}f}"


def _spread(vals: list[float]) -> str:
    vals = [v for v in vals if not math.isnan(v)]
    if len(vals) < 2:
        return ""
    return f"  [seeds {min(vals):.4f}..{max(vals):.4f}]"


def _straddles(vals: list[float], bar: float, cmp: str) -> bool:
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return False
    ok = [(v <= bar) if cmp == "<=" else (v >= bar) for v in vals]
    return any(ok) and not all(ok)


class Table:
    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.warnings: list[str] = []

    def gate(self, num, name, per_seed, bar, cmp, nd=4, unit=""):
        vals = [v for v in per_seed if v is not None]
        mean = sum(vals) / len(vals) if vals else float("nan")
        if math.isnan(mean):
            verdict = "n/a"
        elif cmp == "<=":
            verdict = "PASS" if mean <= bar else "FAIL"
        elif cmp == ">=":
            verdict = "PASS" if mean >= bar else "FAIL"
        else:                       # exact equality, metric 6
            verdict = "PASS" if abs(mean - bar) < 1e-9 else "FAIL"
        if _straddles(vals, bar, cmp):
            self.warnings.append(
                f"metric {num}: seeds STRADDLE the bar ({_spread(vals).strip()}) — "
                f"the mean verdict '{verdict}' is not unanimous"
            )
        self.rows.append((num, name, _fmt(mean, nd) + unit,
                          f"{cmp} {bar}", verdict, _spread(vals)))

    def report(self, num, name, per_seed, nd=4, unit=""):
        vals = [v for v in per_seed if v is not None and not math.isnan(v)]
        mean = sum(vals) / len(vals) if vals else float("nan")
        self.rows.append((num, name, _fmt(mean, nd) + unit, "reported", "—",
                          _spread(vals)))

    def render(self) -> str:
        w_name = max(len(r[1]) for r in self.rows)
        w_val = max(len(r[2]) for r in self.rows)
        w_bar = max(len(r[3]) for r in self.rows)
        out = []
        head = (f"| {'#':>3} | {'metric':<{w_name}} | {'value':>{w_val}} | "
                f"{'bar':<{w_bar}} | verdict |")
        out.append(head)
        out.append("|" + "-" * (len(head) - 2) + "|")
        for num, name, val, bar, verdict, spread in self.rows:
            out.append(f"| {str(num):>3} | {name:<{w_name}} | {val:>{w_val}} | "
                       f"{bar:<{w_bar}} | {verdict:<7} |{spread}")
        return "\n".join(out)


def main(paths: list[str]) -> int:
    seeds = []
    for p in paths:
        seeds.append((Path(p), json.loads(Path(p).read_text())))
    if not seeds:
        print("no input JSONs", file=sys.stderr)
        return 2

    conds = [c for c in seeds[0][1] if c not in NOISE_ROWS]

    def per_seed(cond: str, key: str) -> list[float]:
        return [d.get(cond, {}).get(key, float("nan")) for _, d in seeds]

    def worst(key: str, how: str) -> list[float]:
        """Worst over conditions, per seed."""
        out = []
        for _, d in seeds:
            vals = [d[c][key] for c in conds if c in d and key in d[c]]
            vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
            out.append((max(vals) if how == "max" else min(vals)) if vals else float("nan"))
        return out

    # ---- metric 3, the headline -------------------------------------------
    ratios = {}
    for c in METRIC3_CONDITIONS:
        ratios[c] = [
            (d[c]["success_at_3cm"] / d["static_left"]["success_at_3cm"])
            if d.get("static_left", {}).get("success_at_3cm") else float("nan")
            for _, d in seeds
        ]
    worst_ratio = [min(ratios[c][i] for c in METRIC3_CONDITIONS)
                   for i in range(len(seeds))]

    print("=" * 100)
    print("STAGE 1 / v5-R — PRE-REGISTERED ACCEPTANCE TABLE")
    print(f"seeds: {len(seeds)}  ({', '.join(str(p.parent.name) for p, _ in seeds)})")
    print("=" * 100)
    print()
    print("METRIC 3 — THE INVERTED-P0.2 GATE (the metric that carries the research claim)")
    print("-" * 100)
    print(f"  static_left success_at_3cm (denominator): "
          f"{_fmt(sum(per_seed('static_left', 'success_at_3cm')) / len(seeds))}")
    for c in METRIC3_CONDITIONS:
        m = sum(ratios[c]) / len(ratios[c])
        print(f"    {c:<16} success {_fmt(sum(per_seed(c, 'success_at_3cm')) / len(seeds))}"
              f"   ratio {_fmt(m)}   {'PASS' if m >= 0.95 else 'FAIL'}"
              f"{_spread(ratios[c])}")
    print()

    t = Table()
    t.gate(3, "success_at_3cm ratio vs static-left (WORST condition)",
           worst_ratio, 0.95, ">=")
    t.gate(1, "settled mean EE error (static_left)",
           [v * 100 for v in per_seed("static_left", "settled_err_m")], 2.0, "<=",
           nd=3, unit=" cm")
    t.gate(2, "success_at_3cm (static_left)",
           per_seed("static_left", "success_at_3cm"), 0.85, ">=")
    t.gate(4, "RMS |a| per joint (worst joint, worst condition)",
           worst("rms_a_max", "max"), 0.7, "<=")
    t.gate(5, "mean |a_j6| (worst condition)",
           worst("mean_abs_a_j6", "max"), 0.1, "<=")
    t.gate(6, "max_abs_action (worst condition)",
           worst("max_abs_action", "max"), 1.0, "==")
    t.gate(7, "frac_steps_outside_soft_envelope (worst condition)",
           worst("frac_outside_envelope_right", "max"), 0.01, "<=")
    t.gate(8, "settled-phase p95 commanded joint rate (worst)",
           worst("p95_settled_rate", "max"), 0.15, "<=", unit=" rad/s")
    t.gate(9, "action_sign_reversal_rate (worst condition)",
           worst("action_sign_reversal_rate", "max"), 0.05, "<=")
    t.gate(10, "min inter_arm_min_distance (all steps, all sources)",
           worst("min_inter_arm_dist", "min"), 0.05, ">=", unit=" m")
    t.report("10b", "  ^ same, EXCLUDING the 1 s spawn transient (diagnostic)",
             worst("min_inter_arm_after_1s", "min"), unit=" m")
    t.report(12, "EE travel while staleness == 1.0 (worst condition)",
             worst("ee_travel_while_stale_m_per_step", "max"), nd=6, unit=" m/step")

    print("FULL TABLE (metric 3 first, then in brief order)")
    print("-" * 100)
    print(t.render())
    print()

    # ---- metric 11: the noise-envelope sweep, reported only ---------------
    print("METRIC 11 — noise-envelope sweep (REPORTED, NOT GATED)")
    print("-" * 100)
    any_noise = False
    for row in NOISE_ROWS:
        if row not in seeds[0][1]:
            continue
        any_noise = True
        print(f"  {row:<26} settled_err "
              f"{_fmt(sum(per_seed(row, 'settled_err_m')) / len(seeds) * 100, 3)} cm"
              f"   success {_fmt(sum(per_seed(row, 'success_at_3cm')) / len(seeds))}"
              f"   min_inter_arm {_fmt(sum(per_seed(row, 'min_inter_arm_dist')) / len(seeds))} m")
    if not any_noise:
        print("  (not run — pass --noise-sweep to eval_v5r.py)")
    print()

    # ---- spec-only extras --------------------------------------------------
    print("SPEC §5.8 METRICS NOT IN THE BRIEF'S PRE-REGISTERED LIST (reported, not gated)")
    print("-" * 100)
    lead = worst("settled_p95_lead_rad", "max")
    print(f"  spec-11  settled-phase p95 |q_des - q|   "
          f"{_fmt(sum(lead) / len(lead))} rad   (spec bar <= 0.10)"
          f"   {'would PASS' if sum(lead) / len(lead) <= 0.10 else 'would FAIL'}"
          f"{_spread(lead)}")
    pear = [max(abs(d[c]["pearson_r_err_vs_target_dist"]) for c in conds
                if c in d and not math.isnan(d[c].get("pearson_r_err_vs_target_dist", float("nan"))))
            for _, d in seeds]
    print(f"  spec-13  |Pearson r| err vs target dist  {_fmt(sum(pear) / len(pear))}"
          f"        (spec bar <= 0.20)"
          f"   {'would PASS' if sum(pear) / len(pear) <= 0.20 else 'would FAIL'}"
          f"{_spread(pear)}")
    print()

    # ---- metric 7 diagnostic ----------------------------------------------
    print("METRIC 10 DIAGNOSTIC — is the minimum the POLICY, or the SPAWN?")
    print("-" * 100)
    print("  Step 0 is read one policy step after the arms are placed, so it is still")
    print("  spawn geometry. `sample_ground_clear_anchors` screens left-arm anchors for")
    print("  ground clearance and left-arm self-collision, but NEVER for clearance")
    print("  against the right arm, whose reset pose is itself randomised.")
    for c in conds:
        raw = [d[c]["min_inter_arm_dist"] for _, d in seeds if c in d]
        aft = [d[c]["min_inter_arm_after_1s"] for _, d in seeds if c in d]
        stp = [d[c]["min_inter_arm_step"] for _, d in seeds if c in d]
        print(f"  {c:<16} incl spawn {min(raw):.4f} m (argmin step {min(stp)})"
              f"   after 1 s {min(aft):.4f} m")
    cells = [(c, i, d[c]["min_inter_arm_after_1s"])
             for i, (_, d) in enumerate(seeds) for c in conds]
    bad = [x for x in cells if x[2] < 0.05]
    print(f"  -> {len(bad)}/{len(cells)} condition x seed cells below 0.05 m after the "
          f"spawn transient" + (": " + ", ".join(f"{c}/seed{i} {v:.4f}" for c, i, v in bad)
                                if bad else ""))
    print()
    print("METRIC 7 DIAGNOSTIC — which joint, and by how much")
    print("-" * 100)
    for c in conds:
        pj = [d[c]["frac_outside_per_joint"] for _, d in seeds if c in d]
        if not pj:
            continue
        mean_pj = [sum(x[j] for x in pj) / len(pj) for j in range(6)]
        mx = [d[c].get("max_excess_rad", float("nan")) for _, d in seeds if c in d]
        o1 = [d[c].get("frac_outside_over_1mrad", float("nan")) for _, d in seeds if c in d]
        print(f"  {c:<16} per-joint frac [" + ", ".join(f"{v:.3f}" for v in mean_pj)
              + f"]  max_excess {_fmt(sum(mx) / len(mx), 6)} rad"
              + f"  frac>1mrad {_fmt(sum(o1) / len(o1))}")
    print()

    if t.warnings:
        print("WARNINGS")
        print("-" * 100)
        for w in t.warnings:
            print(f"  ! {w}")
        print()

    fails = [r for r in t.rows if r[4] == "FAIL"]
    m3 = [r for r in t.rows if r[0] == 3][0]
    print("=" * 100)
    print(f"METRIC 3 (headline): {m3[4]}   value {m3[2]}   bar {m3[3]}")
    print(f"gated metrics: {len([r for r in t.rows if r[4] in ('PASS', 'FAIL')])}  "
          f"PASS {len([r for r in t.rows if r[4] == 'PASS'])}  FAIL {len(fails)}")
    if fails:
        print("FAILING: " + ", ".join(f"#{r[0]} {r[1]}" for r in fails))
    print("=" * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
