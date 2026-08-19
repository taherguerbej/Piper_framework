"""P0.2 mechanism-isolation aggregation (B1/B2/B3, ORACLE_ESTIMATE, amp 0.15)."""
import csv, math, os
import numpy as np

SP = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2]
VARIANTS = [("B1", "external action in the slot (= P0.2 condition C)"),
            ("B2", "v3's own native action in the slot"),
            ("B3", "native actions permuted across envs")]
N = 128

def rows(tag, seed):
    with open(f"{SP}/p02_B_oracle_mechanism_{tag}_seed{seed}.csv") as f:
        return list(csv.DictReader(f))

def get(tag, seed, cond):
    return next(r for r in rows(tag, seed) if (r["condition"] == "A" if cond == "A" else r["condition"] == "C"))

def col(tag, cond, key):
    return np.array([float(get(tag, s, cond)[key]) for s in SEEDS])

def cohen_h(p1, p2):
    return 2*math.asin(math.sqrt(p1)) - 2*math.asin(math.sqrt(p2))

print("="*104)
print("P0.2 MECHANISM ISOLATION — ORACLE_ESTIMATE, condition C amp=0.15 rad, 128 envs x 3 episodes x 3 seeds")
print("="*104)

A3 = col("B1", "A", "success_at_3cm")
print(f"\nA-oracle reference (identical in all variants; substitution never applied to the control):")
print(f"  success@3cm {A3.mean():.3f} +/- {A3.std(ddof=1):.3f} | mean err "
      f"{col('B1','A','mean_error_true').mean()*100:.2f} cm | p95 {col('B1','A','p95_error_true').mean()*100:.2f} cm")

print(f"\n{'variant':<6}{'seed':>5}{'succ@3cm':>10}{'succ@5cm':>10}{'mean cm':>9}{'med cm':>8}{'p95 cm':>8}"
      f"{'acq':>6}{'stale':>7}{'maxrun':>8}{'clr_min':>9}")
for tag, _ in VARIANTS:
    for s in SEEDS:
        r = get(tag, s, "C")
        print(f"{tag:<6}{s:>5}{float(r['success_at_3cm']):>10.3f}{float(r['success_at_5cm']):>10.3f}"
              f"{float(r['mean_error_true'])*100:>9.2f}{float(r['median_error_true'])*100:>8.2f}"
              f"{float(r['p95_error_true'])*100:>8.2f}{float(r['acq_frac']):>6.2f}{float(r['stale_frac']):>7.2f}"
              f"{int(r['max_consec_stale_steps']):>8d}{float(r['inter_arm_min_m']):>9.3f}")
    s3, s5 = col(tag,"C","success_at_3cm"), col(tag,"C","success_at_5cm")
    me, p95 = col(tag,"C","mean_error_true"), col(tag,"C","p95_error_true")
    print(f"{'  mean':<6}{'':>5}{s3.mean():>10.3f}{s5.mean():>10.3f}{me.mean()*100:>9.2f}"
          f"{col(tag,'C','median_error_true').mean()*100:>8.2f}{p95.mean()*100:>8.2f}"
          f"{col(tag,'C','acq_frac').mean():>6.2f}{col(tag,'C','stale_frac').mean():>7.2f}{'':>8}"
          f"{col(tag,'C','inter_arm_min_m').min():>9.3f}")
    print(f"{'  std':<6}{'':>5}{s3.std(ddof=1):>10.3f}{s5.std(ddof=1):>10.3f}{me.std(ddof=1)*100:>9.2f}"
          f"{col(tag,'C','median_error_true').std(ddof=1)*100:>8.2f}{p95.std(ddof=1)*100:>8.2f}\n")

print("--- RECOVERY (paired by seed) ---")
b1_3, b2_3, b3_3 = col("B1","C","success_at_3cm"), col("B2","C","success_at_3cm"), col("B3","C","success_at_3cm")
b1_e, b2_e, b3_e = col("B1","C","mean_error_true"), col("B2","C","mean_error_true"), col("B3","C","mean_error_true")
b1_p, b2_p, b3_p = col("B1","C","p95_error_true"), col("B2","C","p95_error_true"), col("B3","C","p95_error_true")
for name, x1, x2 in (("B1->B2", b1_3, b2_3), ("B1->B3", b1_3, b3_3)):
    d = x2 - x1
    print(f"  {name} success@3cm: per-seed {['%+.3f'%v for v in d]}  mean {d.mean():+.3f} +/- {d.std(ddof=1):.3f}")
for name, x1, x2 in (("B1->B2", b1_e, b2_e), ("B1->B3", b1_e, b3_e)):
    d = (x2 - x1)*100
    print(f"  {name} mean error: per-seed {['%+.2f'%v for v in d]} cm  mean {d.mean():+.2f} +/- {d.std(ddof=1):.2f} cm")
for name, x1, x2 in (("B1->B2", b1_p, b2_p), ("B1->B3", b1_p, b3_p)):
    d = (x2 - x1)*100
    print(f"  {name} p95 error : per-seed {['%+.2f'%v for v in d]} cm  mean {d.mean():+.2f} +/- {d.std(ddof=1):.2f} cm")

gap = A3.mean() - b1_3.mean()
print(f"\n--- FRACTION OF THE A-B1 GAP CLOSED  (gap = {gap:.3f} success@3cm) ---")
for tag, x in (("B2", b2_3), ("B3", b3_3)):
    print(f"  {tag}: {(x.mean()-b1_3.mean())/gap*100:5.1f}%   (reaches {x.mean():.3f} of A's {A3.mean():.3f}; "
          f"Cohen's h vs A = {cohen_h(A3.mean(), x.mean()):.2f}, vs B1 = {cohen_h(x.mean(), b1_3.mean()):.2f})")
print(f"  exit-criterion bar 0.80*A = {0.80*A3.mean():.3f} -> "
      + ", ".join(f"{t} {'PASS' if x.mean()>=0.8*A3.mean() else 'FAIL'}" for t,x in (("B1",b1_3),("B2",b2_3),("B3",b3_3))))

print("\n--- observation deviation from A-oracle (mean L2 per step, seed-averaged) ---")
groups = ["left_proprio","left_last_action","camera_pose","right_proprio","right_last_action","estimate","inter_arm"]
print(f"{'variant':<8}" + "".join(f"{g[:15]:>17}" for g in groups))
for tag, _ in VARIANTS:
    print(f"{tag:<8}" + "".join(f"{col(tag,'C',f'obs_l2_{g}').mean():>17.3f}" for g in groups))
print("\nNOTE: left_proprio and camera_pose are PHYSICAL — identical left-arm trajectory in all")
print("three variants, so they are invariant by construction. Only the slot content differs.")
