"""P0.2 aggregation. Reads the 9 per-(mode,seed) CSVs, prints per-seed and aggregate tables."""
import csv, glob, math, os
import numpy as np

SP = os.path.dirname(os.path.abspath(__file__))
MODES = [("oracle", "ORACLE_ESTIMATE"), ("real", "REAL_ESTIMATE"), ("realburst", "REAL_ESTIMATE + bursty dropout")]
SEEDS = [0, 1, 2]
N_ENVS = 128

def load(mode, seed):
    with open(f"{SP}/{mode}_seed{seed}.csv") as f:
        return list(csv.DictReader(f))

def f(row, k):
    return float(row[k])

def cohen_h(p1, p2):
    """Effect size for two proportions. 0.2 small / 0.5 medium / 0.8 large."""
    return 2*math.asin(math.sqrt(p1)) - 2*math.asin(math.sqrt(p2))

def wilson(p, n, z=1.96):
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return c-h, c+h

for mode, title in MODES:
    print("="*100)
    print(f"{title}   (128 envs x 3 episodes per seed; success computed per-env over the trailing 1 s)")
    print("="*100)
    runs = {s: load(mode, s) for s in SEEDS}
    labels = [r["label"] for r in runs[0]]
    print(f"{'condition':<26}{'seed':>5}{'succ@3cm':>10}{'succ@5cm':>10}{'p95 cm':>8}{'mean cm':>9}"
          f"{'stale':>7}{'maxrun':>7}{'acq':>6}{'t_acq':>7}{'clr_min':>8}")
    for lab in labels:
        for s in SEEDS:
            r = next(x for x in runs[s] if x["label"] == lab)
            print(f"{lab:<26}{s:>5}{f(r,'success_at_3cm'):>10.3f}{f(r,'success_at_5cm'):>10.3f}"
                  f"{f(r,'p95_error_true')*100:>8.2f}{f(r,'mean_error_true')*100:>9.2f}"
                  f"{f(r,'stale_frac'):>7.2f}{int(r['max_consec_stale_steps']):>7d}"
                  f"{f(r,'acq_frac'):>6.2f}{f(r,'t_first_acq_s'):>7.2f}{f(r,'inter_arm_min_m'):>8.3f}")
        vals = {k: np.array([f(next(x for x in runs[s] if x["label"]==lab), k) for s in SEEDS])
                for k in ("success_at_3cm","success_at_5cm","p95_error_true","mean_error_true",
                          "stale_frac","acq_frac","inter_arm_min_m")}
        print(f"{'  AGGREGATE mean+/-std':<26}{'':>5}"
              f"{vals['success_at_3cm'].mean():>10.3f}{vals['success_at_5cm'].mean():>10.3f}"
              f"{vals['p95_error_true'].mean()*100:>8.2f}{vals['mean_error_true'].mean()*100:>9.2f}"
              f"{vals['stale_frac'].mean():>7.2f}{'':>7}{vals['acq_frac'].mean():>6.2f}{'':>7}"
              f"{vals['inter_arm_min_m'].min():>8.3f}")
        print(f"{'  (std)':<26}{'':>5}{vals['success_at_3cm'].std(ddof=1):>10.3f}"
              f"{vals['success_at_5cm'].std(ddof=1):>10.3f}{vals['p95_error_true'].std(ddof=1)*100:>8.2f}"
              f"{vals['mean_error_true'].std(ddof=1)*100:>9.2f}\n")

    # --- exit criterion + effect size, per seed and aggregate
    print(f"--- exit criterion  C >= 0.80 * A  (success@3cm)  [{title}] ---")
    a_by_seed = {s: f(next(x for x in runs[s] if x["condition"]=="A"), "success_at_3cm") for s in SEEDS}
    for lab in labels[1:]:
        per_seed = []
        for s in SEEDS:
            c = f(next(x for x in runs[s] if x["label"]==lab), "success_at_3cm")
            bar = 0.80*a_by_seed[s]
            per_seed.append((s, a_by_seed[s], c, bar, c >= bar))
        agg_a = np.mean([p[1] for p in per_seed]); agg_c = np.mean([p[2] for p in per_seed])
        h = cohen_h(agg_a, agg_c)
        n = N_ENVS*len(SEEDS)
        lo_a, hi_a = wilson(agg_a, n); lo_c, hi_c = wilson(agg_c, n)
        print(f"  {lab}")
        for s, a, c, bar, ok in per_seed:
            print(f"    seed {s}: A={a:.3f}  C={c:.3f}  bar={bar:.3f}  ratio={c/a if a else float('nan'):.3f}  "
                  f"{'PASS' if ok else 'FAIL'}")
        print(f"    AGGREGATE: A={agg_a:.3f} [{lo_a:.3f},{hi_a:.3f}]  C={agg_c:.3f} [{lo_c:.3f},{hi_c:.3f}]  "
              f"ratio={agg_c/agg_a if agg_a else float('nan'):.3f}  "
              f"{'PASS' if agg_c >= 0.80*agg_a else 'FAIL'}   Cohen's h={h:.2f} "
              f"({'large' if abs(h)>=0.8 else 'medium' if abs(h)>=0.5 else 'small' if abs(h)>=0.2 else 'negligible'})")
    print()
    print(f"--- observation-group deviation from A (mean L2 per step, seed-averaged) [{title}] ---")
    groups = [k[len('obs_l2_'):] for k in runs[0][0] if k.startswith("obs_l2_")]
    print(f"{'condition':<26}" + "".join(f"{g[:13]:>15}" for g in groups))
    for lab in labels[1:]:
        vals = [np.mean([f(next(x for x in runs[s] if x["label"]==lab), f"obs_l2_{g}") for s in SEEDS]) for g in groups]
        print(f"{lab:<26}" + "".join(f"{v:>15.3f}" for v in vals))
    print()
