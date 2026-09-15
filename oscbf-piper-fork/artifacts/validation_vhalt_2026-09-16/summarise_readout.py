"""Print the V-HALT table from the frozen readout (read-only)."""
import json, sys
r = json.load(open(sys.argv[1]))
print("pool", r["pool"], "| V_HALT:", r.get("V_HALT"), "| confirmation", r["confirmation"]["status"])
refs = r["comparators"]
for name, ref in refs.items():
    print(f"  {name:7s} correct@300 {ref['correct_stop_at_300']:3d}/384  A/B/C {ref['buckets']}  per-seed {[c['correct_stop_at_300'] for c in ref['by_scene_seed']]}")
print(f"{'seed':4s} {'A':>3s} {'B':>3s} {'C':>3s} | {'vs circle Δ':>11s} {'Tango95':>18s} lb>0 | {'vs random Δ':>11s} {'Tango95':>18s} lb>0 | clear@300 | stall envs | loc p50 mm | pen>2x")
for seed, p in sorted(r["policies"].items()):
    b = p["buckets"]; c = p["paired"]["circle"]["correct_stop_at_300"]; d = p["paired"]["random"]["correct_stop_at_300"]
    loc = p["localisation_at_first_stop_mm"]
    print(f"{seed:4s} {b['A']:3d} {b['B']:3d} {b['C']:3d} | {c['delta_hat']:+11.4f} [{c['tango95'][0]:+.4f},{c['tango95'][1]:+.4f}] {str(c['lower_gt_zero']):5s} | "
          f"{d['delta_hat']:+11.4f} [{d['tango95'][0]:+.4f},{d['tango95'][1]:+.4f}] {str(d['lower_gt_zero']):5s} | {p['true_clear_at_300']:9d} | "
          f"{p['stall_diagnostic']['envs']:10d} | {loc['p50']:10.2f} | {p['penetration_flag_gt_2x_circle']}")
    tc = p["paired"]["circle"]["true_clear_at_300"]
    print(f"     true-clear@300 vs circle Δ {tc['delta_hat']:+.4f} [{tc['tango95'][0]:+.4f},{tc['tango95'][1]:+.4f}]  discordant b/c {c['b']}/{c['c']} (correct-stop vs circle)")
    flags = [k for spec in ("v1",) for k, v in p["observation_shift_vs_circle"][spec].items() if v["flag"]]
    print(f"     obs-shift flags vs validation circle (V1): {len(flags)} {flags[:6]}")
