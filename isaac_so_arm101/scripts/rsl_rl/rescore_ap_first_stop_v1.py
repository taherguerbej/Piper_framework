#!/usr/bin/env python3
"""Rescore the nine fixed mixed-pool cells without importing Isaac or CUDA.

python3 scripts/rsl_rl/rescore_ap_first_stop_v1.py --project-root . --out NEW_DIRECTORY
Outputs never overwrite an existing directory. Integrity failures retain planned IDs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from ap_episode_first_stop_v1 import (
    IntegrityError, SCORER_VERSION, legacy_episode, load_contract,
    paired_counts, score_episode, sha256, trace_events,
)

ARTIFACT_ROOT = Path(__file__).resolve().parents[2]
INPUT_NAMES = ("ap2.npz", "start_state.npz", "adapter.npz", "per_env.npz", "ap1_osc.json", "log.txt")
SOURCE_NAMES = (
    "scripts/rsl_rl/ap1_osc.py", "scripts/rsl_rl/v5s_student_adapter.py",
    "scripts/rsl_rl/aggregate_stage0_k1.py", "scripts/rsl_rl/run_stage0b_mixed.sh",
    "scripts/rsl_rl/stage0b_paired_drivers.py",
)
METRICS = ("correct_stop_at_300", "true_clear_at_300", "correct_stop_at_150",
           "true_clear_at_150", "false_stop_at_300", "timeout_at_300", "clear_without_correct_stop")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (z.files if keys is None else keys)}


def equal(a, b):
    return np.array_equal(a, b, equal_nan=np.asarray(a).dtype.kind in "fc")


def cell_evidence(cell, driver, seed, contract):
    z = read_npz(cell / "ap2.npz")
    start = read_npz(cell / "start_state.npz")
    adapter = read_npz(cell / "adapter.npz", ["vf_hat", "claim"])
    per = read_npz(cell / "per_env.npz", ["vf", "seed", "dt", "ctrl_start", "amplitude", "q_right_cmd"])
    j = json.loads((cell / "ap1_osc.json").read_text())
    log = (cell / "log.txt").read_text()
    n = contract["population"]["envs_per_cell"]
    budget = contract["budget_transitions"]
    expected = {"mode": "ap2", "amplitude": .30, "j6": "free", "leaf_k": 1,
                "leaf_place": "ray", "ray_band": "train", "reset_mode": "direct",
                "ctrl_start": 0, "seed": seed, "num_envs": n, "range_barrier_frac": .05}
    for key, value in expected.items():
        require(j[key] == value, f"Unexpected metadata {key}: {j[key]!r}")
    require(j["gains"]["kp"] == 1.0 and j["gains"]["wmax"] == .12, "Frozen gain mismatch")
    frozen = dict(contract["frozen_stop"], driver=driver, exit_vf=.9, drive_steps=budget,
                  horizon=150, post_steps=60, reenter_vf_hat=.8, reenter_hold=10,
                  post_stop_hold="joint", wall_aware=True)
    for key, value in frozen.items():
        require(j["ap2"][key] == value, f"Unexpected ap2 metadata {key}")
    require(int(z["ctrl_start"]) == int(per["ctrl_start"]) == 0, "Not a direct-start trace")
    require(int(per["seed"]) == seed, "Archive seed mismatch")
    require(int(z["drive_steps"]) == budget and int(z["horizon"]) == 150, "Archive horizon mismatch")
    require(str(z["stop_rule"]) == "vf_hat", "Archive stop rule mismatch")
    require(float(z["dt"]) == float(per["dt"]) == j["dt"] and j["dt"] > 0, "dt mismatch")
    require(float(per["amplitude"]) == .3, "Archive amplitude mismatch")
    t = budget + j["ap2"]["post_steps"]
    for key in ("vf", "exited", "amp", "v_cmd", "v_exec"):
        require(z[key].shape == (t, n), f"Bad {key} shape: {z[key].shape}")
    require(z["exited"].dtype.kind == "b", "Stop trace is not boolean")
    for key in ("start_vf", "exit_step", "true_exit_step"):
        require(z[key].shape == (n,), f"Bad {key} shape")
    require(z["exit_step"].dtype.kind in "iu" and z["true_exit_step"].dtype.kind in "iu", "Non-integer event times")
    require(z["target_root"].shape == (n, 3) and np.isfinite(z["target_root"]).all(), "Invalid target coordinates")
    for key, array in start.items():
        require(array.shape == ((n, 6) if key == "left_q" else (n,)), f"Bad start {key} shape")
    require(equal(start["vf"], z["start_vf"]), "Accepted-start truth differs between archives")
    require(equal(per["vf"], z["vf"]), "Post-action truth differs between archives")
    require(adapter["vf_hat"].shape == adapter["claim"].shape == (t, n), "Adapter timing/length mismatch")
    require(adapter["claim"].dtype.kind == "b", "Adapter claim must be boolean")
    # Audit the logged predicate at first stops, without using it to replace the trace.
    # s_0's adapter frame is not archived. For k<10, record that window limitation.
    stop_windows_checked = 0
    stop_windows_with_unarchived_start = 0
    for env_id in range(n):
        stop_hits = np.flatnonzero(z["exited"][:, env_id])
        if not stop_hits.size:
            continue
        k = int(stop_hits[0])
        if k < contract["frozen_stop"]["stop_hold"]:
            stop_windows_with_unarchived_start += 1
            continue
        values = adapter["vf_hat"][k-10:k, env_id]
        claims = adapter["claim"][k-10:k, env_id]
        require(bool((np.isfinite(values) & (values >= .9) & (values <= 1.036) & claims).all()),
                f"First stop's preceding 10-frame predicate window invalid, env {env_id}")
        stop_windows_checked += 1
    require(j["start_state"]["n_accepted"] == n, "Incomplete accepted-start population")
    quotas = [int((start["exec_frac"] < .7).sum()),
              int(((start["exec_frac"] >= .7) & (start["exec_frac"] < .9)).sum()),
              int((start["exec_frac"] >= .9).sum())]
    require(quotas == contract["population"]["stratum_quotas_per_cell"], "Achieved stratum quotas differ")
    quota_line = "[strata] target [19, 19, 90] envs in [<0.7, 0.7-0.9, >=0.9]"
    require(quota_line in log, "Missing logged stratum assignment")
    student_line = next((line for line in log.splitlines() if line.startswith("[student]")), None)
    require(student_line is not None and "student-gate-base-rd1d-diag" in student_line, "Missing frozen-student log evidence")
    require("phasec_seed20260901" in student_line, "Unexpected student checkpoint label")
    require(per["q_right_cmd"].shape == (t, n, 6), "Right command shape mismatch")
    require(np.array_equal(per["q_right_cmd"], np.broadcast_to(per["q_right_cmd"][0], (t, n, 6))), "Right command not constant")
    common = {k: j[k] for k in ("mode", "amplitude", "j6", "leaf_k", "leaf_place", "ray_band", "reset_mode", "gains",
                                "limits_lo", "limits_hi", "dt", "range_barrier_frac", "barrier_alpha")}
    common["stop_and_hold"] = {k: v for k, v in frozen.items() if k != "driver"}
    common["student_log"] = student_line
    common["right_command"] = j["right_static"]["cmd_vector"]
    common["right_anchor"] = j["right_static"]["anchor"]
    common["start_validity"] = {k: j["start_state"][k] for k in ("band", "clearance_bar_m", "range_band_m", "exec_bar", "max_tries")}
    audit = {"rows": t, "envs": n, "dt_seconds": j["dt"], "achieved_stratum_counts": quotas,
             "first_stop_predicate_windows_checked": stop_windows_checked,
             "first_stop_windows_involving_unarchived_start": stop_windows_with_unarchived_start,
             "configuration": common, "student_provenance_limit": "logged spec/checkpoint label; checkpoint bytes not archived with cell",
             "shape_dtype": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in z.items()}}
    return z, start, audit


def episode_row(z, start, driver, seed, env_id, contract):
    n, budget = env_id, contract["budget_transitions"]
    require(bool(start["accepted"][n]) and bool(start["obs_finite"][n]), "Unaccepted or non-finite start observation")
    require(bool(start["in_fov"][n]), "Start failed FOV validity")
    ex = z["exited"][:, n]
    vf = z["vf"][:, n]
    expected_amp = np.where((~ex) & (np.arange(len(ex)) < budget), .3, 0.)
    require(np.array_equal(z["amp"][:, n], expected_amp), "Stop/hold amplitude mismatch")
    stops, reentries = trace_events(ex)
    final = int(stops[-1]) if len(stops) else -1
    require(final == int(z["exit_step"][n]), "Final exit_step inconsistent with chronological stop trace")
    require(not (reentries >= budget).any(), "Re-entry at/after budget contrary to source")
    # Legacy true-exit logging reads states s_0..s_(T-1), not the last post-action state s_T.
    state_truth = np.r_[float(start["vf"][n]), vf.astype(np.float64)]
    # Validate ONLY the states the legacy audit actually reads, s_0..s_(T-1). Requiring the whole
    # column would let a post-terminal row -- s_T, which no metric consumes -- turn a fully
    # reconstructable episode into `unresolved`, contrary to first_stop_v1's post-terminal invariance.
    require(np.isfinite(state_truth[:len(ex)]).all(), "Non-finite full-record truth needed for legacy audit")
    hits = np.flatnonzero(state_truth[:len(ex)] >= contract["true_clear_threshold"])
    legacy_clear = int(hits[0]) if len(hits) else -1
    require(legacy_clear == int(z["true_exit_step"][n]), "Stored true_exit_step differs from source-aligned reconstruction")
    outcome = score_episode(start["vf"][n], vf, ex, contract).to_dict()
    legacy = legacy_episode(vf, z["exit_step"][n], z["true_exit_step"][n], z["v_cmd"][:, n],
                            z["v_exec"][:, n], z["amp"][:, n], budget)
    first = int(stops[0]) if len(stops) else None
    dt = float(z["dt"])
    row = dict(driver=driver, scene_seed=seed, env_id=n, status="ok", integrity_error=None,
               contract_id=contract["contract_id"], dt_seconds=dt, **outcome, **legacy)
    row.update(
        false_stop_at_300=outcome["termination_reason"] == "FALSE_STOP",
        timeout_at_300=outcome["termination_reason"] == "TIMEOUT",
        clear_without_correct_stop=outcome["true_clear_at_300"] and not outcome["correct_stop_at_300"],
        legacy_first_recorded_stop_step=first, legacy_stop_event_count=len(stops),
        legacy_reentry_event_count=len(reentries),
        legacy_final_stop_differs_from_first=first is not None and final != first,
        legacy_stop_events_after_300=int((stops > budget).sum()),
        legacy_final_stop_after_300=final > budget,
        legacy_first_clear_after_termination=legacy_clear > outcome["termination_step"],
        legacy_first_clear_after_termination_by_300=outcome["termination_step"] < legacy_clear <= budget,
        first_stop_exactly_300=outcome["first_stop_step"] == budget,
        first_true_clear_exactly_300=outcome["first_true_clear_step"] == budget,
        start_already_clear=bool(start["vf"][n] >= contract["true_clear_threshold"]),
    )
    for event in ("first_true_clear", "first_correct_stop"):
        step = outcome[f"{event}_step"]
        row[f"{event}_seconds"] = None if step is None else step * dt
    clear, correct = outcome["first_true_clear_step"], outcome["first_correct_stop_step"]
    delay = correct - clear if correct is not None else None
    row["clear_to_correct_stop_delay_steps"] = delay
    row["clear_to_correct_stop_delay_seconds"] = None if delay is None else delay * dt
    return row


def timings(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return dict(conditioning=f"reconstructable episodes with non-null {field}", n=len(values),
                median=float(np.median(values)) if values else None,
                p90=float(np.percentile(values, 90)) if values else None)


def summarize(rows):
    good = [r for r in rows if r["status"] == "ok"]
    complete = len(rows) == len(good)
    rates = {}
    for key in METRICS:
        count = sum(r[key] for r in good)
        rates[key] = dict(numerator=count, denominator=len(rows), percentage=100 * count / len(rows) if complete else None)
    counts = {letter: sum(r["termination_reason"] == reason for r in good)
              for letter, reason in zip("ABC", ("CORRECT_STOP", "FALSE_STOP", "TIMEOUT"))}
    require(sum(counts.values()) == len(good), "A/B/C partition failure")
    legacy = {f"bucket_{b}": sum(r["legacy_bucket"] == b for r in good) for b in "ABCD"}
    for h in (150, 300):
        legacy[f"true_clear_at_{h}"] = sum(r[f"legacy_true_clear_at_{h}"] for r in good)
    audit_keys = ("legacy_final_stop_differs_from_first", "legacy_final_stop_after_300",
                  "legacy_first_clear_after_termination", "legacy_first_clear_after_termination_by_300",
                  "first_stop_exactly_300", "first_true_clear_exactly_300", "start_already_clear")
    audits = {k: sum(r[k] for r in good) for k in audit_keys}
    audits["legacy_scenes_with_reentry"] = sum(r["legacy_reentry_event_count"] > 0 for r in good)
    audits["legacy_reentry_events"] = sum(r["legacy_reentry_event_count"] for r in good)
    audits["legacy_scenes_with_stop_after_300"] = sum(r["legacy_stop_events_after_300"] > 0 for r in good)
    audits["legacy_stop_events_after_300"] = sum(r["legacy_stop_events_after_300"] for r in good)
    timing = {field: timings(good, field) for field in (
        "first_true_clear_step", "first_true_clear_seconds", "first_correct_stop_step",
        "first_correct_stop_seconds", "clear_to_correct_stop_delay_steps", "clear_to_correct_stop_delay_seconds")}
    return dict(planned=len(rows), reconstructable=len(good), unresolved=len(rows)-len(good),
                rates=rates, ABC=counts, legacy_reentry=legacy, audit=audits, timings=timing)


def report_text(summary, pairs, checks):
    lines = ["# AP first_stop_v1 — offline rescoring of existing trajectories", "",
             "Primary: correct-stop@300. Fixed mixed pool; 384 planned scene cases per driver.",
             "Counts below are descriptive. No CI, significance or NI decision is made.", "",
             "## Episode outcomes", "",
             "| Driver / scene seed | Correct stop @300 | True CLEAR @300 | Correct stop @150 | True CLEAR @150 | False stop @300 | Timeout @300 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for driver, groups in summary.items():
        for seed, s in groups.items():
            rates = []
            for key in METRICS[:6]:
                r = s["rates"][key]
                pct = f"{r['percentage']:.2f}%" if r["percentage"] is not None else "UNRESOLVED"
                rates.append(f"{r['numerator']}/{r['denominator']} ({pct})")
            lines.append(f"| {driver} / {seed} | " + " | ".join(rates) + " |")
    lines += ["", "## Historical comparison", "",
              "Legacy A/B/C/D use the final assigned stop across the full recorded window; they are not first-stop@300 outcomes.", "",
              "| Driver | Legacy CLEAR @150 / @300 | New CLEAR @150 / @300 | Legacy A / B / C / D | New A / B / C | CLEAR without correct stop |",
              "|---|---:|---:|---:|---:|---:|"]
    for driver, groups in summary.items():
        s = groups["pooled"]
        l, r = s["legacy_reentry"], s["rates"]
        lines.append(f"| {driver} | {l['true_clear_at_150']} / {l['true_clear_at_300']} | "
                     f"{r['true_clear_at_150']['numerator']} / {r['true_clear_at_300']['numerator']} | "
                     + " / ".join(str(l[f"bucket_{b}"]) for b in "ABCD") + " | "
                     + " / ".join(str(s["ABC"][b]) for b in "ABC") + f" | {r['clear_without_correct_stop']['numerator']} |")
    lines += ["", "## Timing, conditioned on the named event", "",
              "All times are elapsed steps; dt=1/30 s in these cells. Percentiles pool individual episodes.", "",
              "| Driver | First CLEAR: n, median / p90 steps | Correct stop: n, median / p90 steps | CLEAR-to-correct-stop delay: n, median / p90 steps |",
              "|---|---:|---:|---:|"]
    for driver, groups in summary.items():
        cells = []
        for field in ("first_true_clear_step", "first_correct_stop_step", "clear_to_correct_stop_delay_steps"):
            t = groups["pooled"]["timings"][field]
            value = f"{t['median']:.1f} / {t['p90']:.1f}" if t["n"] else "absent"
            cells.append(f"{t['n']}, {value}")
        lines.append(f"| {driver} | " + " | ".join(cells) + " |")
    lines += ["", "Per-seed timings and exact seconds are in summary.json. CLEAR timings condition on CLEAR before termination;",
              "correct-stop and delay timings condition on A episodes. Timeouts are not imputed as event times.", "",
              "## Trace audit", "", "| Driver | Re-entry scenes / events | Final stop differs from first | Stop events >300 | First CLEAR after termination, by 300 | Stop exactly 300 | CLEAR exactly 300 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for driver, groups in summary.items():
        a = groups["pooled"]["audit"]
        lines.append(f"| {driver} | {a['legacy_scenes_with_reentry']} / {a['legacy_reentry_events']} | "
                     f"{a['legacy_final_stop_differs_from_first']} | {a['legacy_stop_events_after_300']} | "
                     f"{a['legacy_first_clear_after_termination_by_300']} | {a['first_stop_exactly_300']} | {a['first_true_clear_exactly_300']} |")
    lines += ["", "## Paired descriptive counts on correct-stop@300", "",
              "A/B below denote the compared drivers, not termination buckets.", "",
              "| Pair / scene seed | N | Both | A only | B only | Neither | A minus B (pp) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for pair, groups in pairs.items():
        for seed, p in groups.items():
            if "error" in p:
                lines.append(f"| {pair} / {seed} | unresolved | | | | | |")
            else:
                lines.append(f"| {pair} / {seed} | {p['n']} | {p['both']} | {p['a_only']} | {p['b_only']} | {p['neither']} | {p['difference_percentage_points']:+.3f} |")
    lines += ["", "## Integrity and scope", "", f"Run status: **{checks['status']}**. See validation.json for individual checks.",
              "All planned IDs are in per_env.json and per_env.csv; missing events use JSON null / empty CSV fields.",
              "Matching covers all saved start fields and target_root. Placed leaf geometry is not archived, so its identity is unverified.",
              "Configuration and student labels are checked against cell metadata/logs; current source hashes are not run-time build attestations.",
              "Historical summaries are reproduced through the unchanged aggregator and compared to independently reconstructed rows.",
              "This result does not validate a live terminal/reset wrapper or transfer to a newly trained student.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, default=ARTIFACT_ROOT / "AP_EPISODE_CONTRACT_first_stop_v1.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    began = time.monotonic()
    project, out = args.project_root.resolve(), args.out.resolve()
    contract = load_contract(args.contract)
    require(not out.exists(), f"Output directory already exists: {out}")
    require(not out.is_relative_to(project / contract["population"]["relative_root"]), "Output cannot be inside historical input root")
    out.mkdir(parents=True)
    pop = contract["population"]
    cells = [(driver, seed, project / pop["relative_root"] / f"{driver}_seed{seed}")
             for driver in pop["drivers"] for seed in pop["scene_seeds"]]
    files = [cell / name for _, _, cell in cells for name in INPUT_NAMES]
    files += [project / name for name in SOURCE_NAMES]
    files += [args.contract.resolve(), args.contract.with_suffix(".md").resolve(), args.contract.with_suffix(".freeze.json").resolve()]
    files += [Path(__file__).resolve(), Path(__file__).with_name("ap_episode_first_stop_v1.py").resolve(),
              Path(__file__).with_name("test_ap_episode_first_stop_v1.py").resolve()]
    hashes = {str(p): sha256(p) if p.is_file() else None for p in files}
    manifest = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                    source_head=subprocess.check_output(["git", "-C", str(project), "rev-parse", "HEAD"], text=True).strip(),
                    worktree_tracked_changes=subprocess.check_output(["git", "-C", str(project), "status", "--short", "--untracked-files=no"], text=True).splitlines(),
                    source_provenance_limit="Current source review plus saved metadata/logs; historical cells have no full source/checkpoint-byte attestation",
                    scorer_version=SCORER_VERSION, python_version=platform.python_version(), numpy_version=np.__version__,
                    contract_id=contract["contract_id"], contract_sha256=sha256(args.contract),
                    invocation=sys.argv, inputs_and_sources_sha256=hashes, cells={})
    dump(out / "manifest.json", manifest)
    rows, evidence, errors, validations = [], {}, [], {}
    for driver, seed, cell in cells:
        label = cell.name
        try:
            z, start, audit = cell_evidence(cell, driver, seed, contract)
            manifest["cells"][label] = audit
            evidence[(driver, seed)] = (start, z["target_root"], audit["configuration"])
            for env_id in range(pop["envs_per_cell"]):
                identity = dict(driver=driver, scene_seed=seed, env_id=env_id, contract_id=contract["contract_id"])
                try:
                    rows.append(episode_row(z, start, driver, seed, env_id, contract))
                except (IntegrityError, KeyError, ValueError) as exc:
                    rows.append(dict(identity, status="unresolved", integrity_error=str(exc)))
                    errors.append(dict(identity, error=str(exc)))
        except (IntegrityError, OSError, KeyError, ValueError) as exc:
            errors.append(dict(cell=label, error=str(exc)))
            rows.extend(dict(driver=driver, scene_seed=seed, env_id=n, contract_id=contract["contract_id"],
                             status="unresolved", integrity_error=str(exc)) for n in range(pop["envs_per_cell"]))
    pairing_ok = {}
    configs = [value[2] for value in evidence.values()]
    config_equal = bool(configs) and all(cfg == configs[0] for cfg in configs)
    validations["common_configuration_across_all_cells"] = dict(status="PASS" if config_equal else "FAIL")
    if not config_equal:
        errors.append(dict(check="common_configuration_across_all_cells", error="Configurations differ across the fixed population"))
    for seed in pop["scene_seeds"]:
        try:
            ref, target, config = evidence[("circle", seed)]
            for driver in ("memory", "oracle"):
                other, tgt, cfg = evidence[(driver, seed)]
                require(ref.keys() == other.keys(), "Different start archive fields")
                for k in ref:
                    require(equal(ref[k], other[k]), f"Pairing mismatch: seed {seed}, {driver}, start {k}")
                require(equal(target, tgt), f"Pairing mismatch: seed {seed}, target_root")
                require(config == cfg, f"Paired driver configuration mismatch at seed {seed}")
            pairing_ok[seed] = True
            validations[f"pairing_seed_{seed}"] = dict(status="PASS", all_saved_start_fields_identical=True,
                                                      target_root_identical=True, common_configuration_identical=True,
                                                      leaf_geometry_identity="unverified: not archived")
        except (IntegrityError, KeyError) as exc:
            pairing_ok[seed] = False
            errors.append(dict(pairing_seed=seed, error=str(exc)))
    summary = {}
    for driver in pop["drivers"]:
        r = [x for x in rows if x["driver"] == driver]
        summary[driver] = {str(seed): summarize([x for x in r if x["scene_seed"] == seed]) for seed in pop["scene_seeds"]}
        summary[driver]["pooled"] = summarize(r)
    pairs = {}
    for a, b in (("memory", "circle"), ("oracle", "memory")):
        groups = {}
        for seed in [*pop["scene_seeds"], "pooled"]:
            try:
                require(config_equal and (all(pairing_ok.values()) if seed == "pooled" else pairing_ok[seed]), "Saved pairing evidence failed")
                select = lambda driver: [r for r in rows if r["driver"] == driver and (seed == "pooled" or r["scene_seed"] == seed)]
                groups[str(seed)] = paired_counts(select(a), select(b))
            except IntegrityError as exc:
                groups[str(seed)] = dict(error=str(exc))
        pairs[f"{a}_vs_{b}"] = groups
    # Cross-check all historical bucket and CLEAR counts using the untouched historical implementation.
    try:
        spec = importlib.util.spec_from_file_location("legacy_aggregate", project / "scripts/rsl_rl/aggregate_stage0_k1.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old = {}
        for driver, seed, cell in cells:
            original = module.buckets(cell)
            old[cell.name] = {k: original[k] for k in ("n", "sA", "sB", "sC", "sD", "s150", "s300")}
            s = summary[driver][str(seed)]
            require(s["unresolved"] == 0, f"Unresolved outcomes in {cell.name}")
            for b in "ABCD":
                require(original[f"s{b}"] == s["legacy_reentry"][f"bucket_{b}"], f"Historical bucket {b} mismatch in {cell.name}")
            for h in (150, 300):
                require(original[f"s{h}"] == s["legacy_reentry"][f"true_clear_at_{h}"], f"Historical CLEAR mismatch in {cell.name}")
        validations["unchanged_historical_aggregator"] = dict(status="PASS", cells=old)
    except (IntegrityError, OSError, KeyError, ValueError) as exc:
        errors.append(dict(check="unchanged_historical_aggregator", error=str(exc)))
    anchors = {"circle": (180, 227, 210), "memory": (197, 264, 240), "oracle": (207, 260, 233)}
    for driver, (h150, h300, newclear) in anchors.items():
        s = summary[driver]["pooled"]
        actual = [s["legacy_reentry"]["true_clear_at_150"], s["legacy_reentry"]["true_clear_at_300"], s["rates"]["true_clear_at_300"]["numerator"]]
        validations[f"audit_anchors_{driver}"] = dict(expected=[h150, h300, newclear], actual=actual,
                                                     status="PASS" if actual == [h150, h300, newclear] else "INVESTIGATE")
        if actual != [h150, h300, newclear]:
            errors.append(dict(check=f"audit_anchors_{driver}", error="Mismatch; inspect timing/episode IDs, do not coerce scores"))
    changed = [p for p, digest in hashes.items() if digest is not None and (not Path(p).is_file() or sha256(p) != digest)]
    validations["input_and_source_immutability"] = dict(status="PASS" if not changed else "FAIL", changed_paths=changed, hashed_files=len(hashes))
    if changed:
        errors.append(dict(check="immutability", changed_paths=changed))
    validations["population"] = dict(planned_records=1152, actual_records=len(rows),
                                      reconstructable=sum(r["status"] == "ok" for r in rows),
                                      distinct_scene_ids=len({(r["scene_seed"], r["env_id"]) for r in rows}),
                                      interpretation="384 cases per driver, not 1152 independent scenes")
    validations["status"] = "PASS" if not errors else "INCOMPLETE_OR_INVESTIGATE"
    validations["errors"] = errors
    validations["cpu_wall_seconds"] = time.monotonic() - began
    dump(out / "manifest.json", manifest)
    dump(out / "per_env.json", rows)
    with (out / "per_env.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    dump(out / "summary.json", summary)
    dump(out / "paired_descriptive.json", pairs)
    dump(out / "validation.json", validations)
    (out / "REPORT.md").write_text(report_text(summary, pairs, validations))
    print((out / "REPORT.md").read_text())
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
