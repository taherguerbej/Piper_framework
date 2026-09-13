"""F1 — why did the (p) stop not fire on CLEAR-but-TIMEOUT episodes? (design §2.1). CPU only.

For every k1_mixed cell and env: the frozen outcome. For TIMEOUT episodes that reached true CLEAR,
every CLEAR state k in 1..300 (states[k] >= 0.90, adapter row k-1) is classified by the FIRST failing
conjunct of the (p) chain, in this order (LIVE = c_hat >= 0.10 AND border >= 20 px, so 'not LIVE' is split
into its two causes; adapter :716-718 with live_border_px = claim_border_px = 20 for the -diag spec):
  c_hat_none (< 0.10) | border (< 20 px) | c_hat_low (< 0.90) | fk_blocked | claim_other | vf_hat_low | vf_hat_high | hot
'hot' is not a failure: it is a hold in progress that never reached 10. Per episode: t_first_CLEAR, 300 - t,
n CLEAR states, longest CLEAR run, longest hot run, dominant cause (ties -> the earliest conjunct in the chain),
class in {late_clear (300 - t < 9: a 10-decision hold cannot complete), unstable (longest CLEAR run < 10),
run_broken (a hot run of 1..9 existed), stop_blind (CLEAR >= 10 consecutive and NEVER hot)}.
Self-check: A/B/C counts must reproduce STEP69 (correct-stop 149/178/170; CLEAR-timeouts 56/55/56).

  env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phasea_f1_timeout_decomposition.py
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from phasea_common import (CLAIM_BORDER_PX, CLEAR_THRESHOLD, OUT_ROOT, STOP_HOLD, STOP_VF_HI, STOP_VF_LO, T_NONE, T_RANGE,
                           cell_seed, k1_mixed_cells, load_cell, load_contract_frozen, longest_run, md_table,
                           outcomes, quantiles, states_of, stop_hot_rows, write_csv)

CAUSES = ("c_hat_none", "border", "c_hat_low", "fk_blocked", "claim_other", "vf_hat_low", "vf_hat_high", "not_live_other", "hot")
FAILING = CAUSES[:-1]
EXPECTED = {"circle": (149, 56), "memory": (178, 55), "oracle": (170, 56)}   # (correct-stop@300, CLEAR-timeouts) STEP69
BUDGET = 300
LATE_STEPS = STOP_HOLD - 1   # a 10-decision hold needs 9 transitions after the first CLEAR state (decisions k-9..k)


def first_failing_conjunct(a, j, e) -> str:
    c = float(a["c_hat"][j, e])
    if c < T_NONE:
        return "c_hat_none"
    if float(a["border_px"][j, e]) < CLAIM_BORDER_PX:
        return "border"
    if int(a["src"][j, e]) != 0:
        return "not_live_other"          # would contradict LIVE = c_hat >= 0.10 AND border >= 20; reported if it ever occurs
    if c < T_RANGE:
        return "c_hat_low"
    if not bool(a["fk_clear"][j, e]):
        return "fk_blocked"
    if not bool(a["claim"][j, e]):
        return "claim_other"
    v = float(a["vf_hat"][j, e])
    if not np.isfinite(v) or v < STOP_VF_LO:
        return "vf_hat_low"
    if v > STOP_VF_HI:
        return "vf_hat_high"
    return "hot"


def main():
    contract = load_contract_frozen()
    out = OUT_ROOT / "F1"
    rows, per_driver = [], {}
    for cell in k1_mixed_cells():
        d = load_cell(cell)
        drv = cell.name.split("_seed")[0]
        seed = cell_seed(d)
        z, s, a = d["ap2"], d["start_state"], d["adapter"]
        hot_rows = stop_hot_rows(a)
        outs = outcomes(d, contract)
        pd = per_driver.setdefault(drv, {"correct": 0, "false": 0, "timeout": 0, "clear_timeout": 0, "rows": []})
        for e, o in enumerate(outs):
            pd["correct"] += int(o.correct_stop_at_300)
            pd["false"] += int(o.termination_reason == "FALSE_STOP")
            pd["timeout"] += int(o.termination_reason == "TIMEOUT")
            if not (o.termination_reason == "TIMEOUT" and o.true_clear_before_or_at_termination):
                continue
            pd["clear_timeout"] += 1
            st = states_of(z, s, e)                       # s_0..s_360
            clear = st[:BUDGET + 1] >= CLEAR_THRESHOLD     # states 0..300
            ks = np.flatnonzero(clear)
            t_first = int(ks[0])
            causes = Counter()
            for k in ks:
                if k == 0:
                    causes["s0_no_row"] += 1              # s_0's adapter row is not archived
                    continue
                causes[first_failing_conjunct(a, k - 1, e)] += 1
            # hot rows aligned to decisions 1..300 -> adapter rows 0..299
            hot_dec = hot_rows[:BUDGET, e]
            lcr = longest_run(clear[1:])                  # over s_1..s_300
            lhr = longest_run(hot_dec)
            # dominant FAILING conjunct; ties -> earliest in the chain; all-hot episodes -> run_broken
            fail_counts = {c: causes.get(c, 0) for c in FAILING if causes.get(c, 0) > 0}
            if fail_counts:
                top = max(fail_counts.values()); dom = next(c for c in FAILING if fail_counts.get(c, 0) == top)
            else:
                dom = "run_broken"
            if BUDGET - t_first < LATE_STEPS:
                cls = "late_clear"
            elif lcr < STOP_HOLD:
                cls = "unstable"
            elif lhr >= 1:
                cls = "run_broken"
            else:
                cls = "stop_blind"
            if lhr >= STOP_HOLD:
                cls = "INCONSISTENT_hot_run_ge_10"
            r = {"driver": drv, "scene_seed": seed, "env_id": e, "t_first_clear": t_first,
                 "budget_left": BUDGET - t_first, "n_clear_states": int(clear[1:].sum()),
                 "longest_clear_run": lcr, "longest_hot_run": lhr, "clear_at_s300": bool(clear[BUDGET]),
                 "dominant_cause": dom, "class": cls}
            for c in CAUSES:
                r[f"n_{c}"] = int(causes.get(c, 0))
            rows.append(r); pd["rows"].append(r)
    cols = ["driver", "scene_seed", "env_id", "t_first_clear", "budget_left", "n_clear_states", "longest_clear_run",
            "longest_hot_run", "clear_at_s300", "dominant_cause", "class"] + [f"n_{c}" for c in CAUSES]
    write_csv(out / "per_episode.csv", rows, cols)

    summary, md = {}, ["# F1 — CLEAR-but-TIMEOUT decomposition (k1_mixed, 3 seeds, frozen first_stop_v1)", ""]
    check_ok = True
    md.append("## Self-check against STEP69")
    tab = []
    for drv, pd in per_driver.items():
        exp = EXPECTED[drv]
        ok = (pd["correct"], pd["clear_timeout"]) == exp
        check_ok &= ok
        tab.append([drv, pd["correct"], exp[0], pd["clear_timeout"], exp[1], "PASS" if ok else "FAIL"])
    md.append(md_table(["driver", "correct@300", "expected", "CLEAR-timeouts", "expected", "check"], tab)); md.append("")
    md.append("## Classes and dominant causes")
    for drv, pd in per_driver.items():
        R = pd["rows"]
        cls = Counter(r["class"] for r in R); dom = Counter(r["dominant_cause"] for r in R)
        tf = quantiles([r["t_first_clear"] for r in R]); bl = quantiles([r["budget_left"] for r in R])
        lcr = quantiles([r["longest_clear_run"] for r in R]); lhr = quantiles([r["longest_hot_run"] for r in R])
        cause_steps = Counter()
        for r in R:
            for c in CAUSES:
                cause_steps[c] += r[f"n_{c}"]
        n_at300 = sum(r["clear_at_s300"] for r in R)
        summary[drv] = {"n_clear_timeout": len(R), "classes": dict(cls), "dominant_cause": dict(dom),
                        "cause_steps_total": dict(cause_steps), "t_first_clear": tf, "budget_left": bl,
                        "longest_clear_run": lcr, "longest_hot_run": lhr, "clear_at_s300": n_at300}
        md.append(f"### {drv}: {len(R)} CLEAR-but-TIMEOUT episodes, {n_at300} still CLEAR at s_300")
        md.append(md_table(["class", "n"], [[k, v] for k, v in cls.most_common()]))
        md.append("")
        md.append(md_table(["dominant cause (episodes)", "n"], [[k, v] for k, v in dom.most_common()]))
        md.append("")
        md.append(md_table(["first-failing conjunct (CLEAR states, pooled)", "n"], [[k, v] for k, v in cause_steps.most_common()]))
        md.append("")
        md.append(md_table(["quantity", "min", "p10", "p50", "p90", "max"],
                           [["t_first_CLEAR", tf["p0"], tf["p10"], tf["p50"], tf["p90"], tf["p100"]],
                            ["300 - t_first_CLEAR", bl["p0"], bl["p10"], bl["p50"], bl["p90"], bl["p100"]],
                            ["longest CLEAR run", lcr["p0"], lcr["p10"], lcr["p50"], lcr["p90"], lcr["p100"]],
                            ["longest hot run", lhr["p0"], lhr["p10"], lhr["p50"], lhr["p90"], lhr["p100"]]]))
        md.append("")
    md.append("Classes: late_clear = fewer than 9 transitions left after the first CLEAR state; unstable = longest CLEAR run < 10; "
              "run_broken = a hot run of 1..9 existed (the hold started and broke); stop_blind = CLEAR >= 10 consecutive and never hot. "
              "'hot' in the pooled table is a hold in progress, not a failing conjunct.")
    md.append("## D2 reading rule (pre-declared in the design)")
    md.append("The time-cost hypothesis is supported only if `late_clear` dominates; if `stop_blind` dominates, "
              "the lever is the stop's sensitivity (which conjunct fails is in the tables above), not time.")
    summary["self_check_pass"] = check_ok
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("SELF-CHECK", "PASS" if check_ok else "FAIL")
    return 0 if check_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
