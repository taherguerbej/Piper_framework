"""P0.2 left-proprioception decomposition: POSITION vs VELOCITY.

Gap definition is O's: gap = mean_error(C) - mean_error(A), per seed, paired.
"""
import csv, os
import numpy as np

SP = os.path.dirname(os.path.abspath(__file__)); SEEDS = [0, 1, 2]

FILES = {
    "A":     ("p02_O_base_seed{s}.csv",       "A"),   # native baseline
    "C":     ("p02_O_base_seed{s}.csv",       "C"),   # no spoof
    "P":     ("p02_posvel_Ponly_seed{s}.csv", "C"),   # left_joint_pos_rel <- A
    "V":     ("p02_posvel_Vonly_seed{s}.csv", "C"),   # left_joint_vel_rel <- A
    "P+V":   ("p02_O_Eprop_seed{s}.csv",      "C"),   # both (from O)
}

def col(key, metric):
    fname, cond = FILES[key]
    out = []
    for s in SEEDS:
        with open(f"{SP}/{fname.format(s=s)}") as f:
            out.append(float(next(r for r in csv.DictReader(f) if r["condition"] == cond)[metric]))
    return np.array(out)

print("=" * 104)
print("P0.2 LEFT-PROPRIOCEPTION DECOMPOSITION — POSITION vs VELOCITY")
print("ORACLE_ESTIMATE | C physical trajectory (sweep amp 0.15 rad, j1) unchanged in every condition")
print("128 envs x 3 episodes x seeds {0,1,2} | observation-level spoof to A's step-aligned values")
print("=" * 104)

print(f"\n{'condition':<34}{'mean cm':>16}{'median cm':>12}{'p95 cm':>11}{'succ@3cm':>17}{'succ@5cm':>11}")
print("-" * 104)
LABEL = {
    "A": "A  native baseline",
    "C": "C  no spoof",
    "P": "P-only   pos_rel <- A",
    "V": "V-only   vel_rel <- A",
    "P+V": "P+V      both <- A",
}
for k in ("A", "C", "P", "V", "P+V"):
    me, md, p9 = col(k, "mean_error_true"), col(k, "median_error_true"), col(k, "p95_error_true")
    s3, s5 = col(k, "success_at_3cm"), col(k, "success_at_5cm")
    print(f"{LABEL[k]:<34}{me.mean()*100:>9.2f} +/-{me.std(ddof=1)*100:>5.2f}{md.mean()*100:>12.2f}"
          f"{p9.mean()*100:>11.2f}{s3.mean():>10.3f} +/-{s3.std(ddof=1):>5.3f}{s5.mean():>11.3f}")

print("\n--- per-seed mean error (cm) ---")
for k in ("A", "C", "P", "V", "P+V"):
    print(f"  {LABEL[k]:<32}{[f'{v*100:.2f}' for v in col(k,'mean_error_true')]}")
print("\n--- per-seed success@3cm ---")
for k in ("A", "C", "P", "V", "P+V"):
    print(f"  {LABEL[k]:<32}{[f'{v:.3f}' for v in col(k,'success_at_3cm')]}")

# ---- paired differences vs C, and gap fractions (paired per seed, then averaged)
a, c = col("A", "mean_error_true"), col("C", "mean_error_true")
gap_C = c - a
print(f"\n--- paired per-seed differences vs C, mean error (cm) ---")
for k in ("P", "V", "P+V"):
    d = (col(k, "mean_error_true") - c) * 100
    print(f"  C -> {LABEL[k]:<28}{[f'{v:+.2f}' for v in d]}   mean {d.mean():+.2f} +/- {d.std(ddof=1):.2f}")
print(f"\n  gap_C = mean(C) - mean(A) per seed: {[f'{v*100:.2f}' for v in gap_C]} cm  "
      f"(mean {gap_C.mean()*100:.2f} cm)")

print(f"\n--- CONTRIBUTIONS (paired per seed: gap_X / gap_C) ---")
frac = {}
for k in ("P", "V", "P+V"):
    gap_X = c - col(k, "mean_error_true")
    f_seed = gap_X / gap_C
    frac[k] = f_seed
    print(f"  {LABEL[k]:<30} per-seed {[f'{v*100:5.1f}%' for v in f_seed]}   "
          f"mean {f_seed.mean()*100:5.1f}% +/- {f_seed.std(ddof=1)*100:.1f}%")

print(f"\n--- INTERACTION (mean-error gap fractions) ---")
sum_indep = frac["P"].mean() + frac["V"].mean()
joint = frac["P+V"].mean()
print(f"  P-only + V-only (if additive) : {sum_indep*100:5.1f}%")
print(f"  P+V measured jointly          : {joint*100:5.1f}%")
print(f"  interaction (joint - sum)     : {(joint - sum_indep)*100:+5.1f} percentage points")

# same in success@3cm
a3, c3 = col("A", "success_at_3cm"), col("C", "success_at_3cm")
gap3 = a3 - c3
print(f"\n--- same decomposition in success@3cm (secondary) ---")
for k in ("P", "V", "P+V"):
    f_seed = (col(k, "success_at_3cm") - c3) / gap3
    print(f"  {LABEL[k]:<30} mean {f_seed.mean()*100:5.1f}% of the success gap")

print("\n--- kinematic-consistency check on the spoofed conditions ---")
print("P-only and V-only each present A's value for one half of the (q, qdot) pair and C's for the")
print("other, so the policy receives a pair that violates qdot ~ dq/dt and could not occur in any")
print("rollout. P+V and the unspoofed rows are internally consistent. Read the single-channel rows")
print("as an upper bound on confounding, not as a clean channel attribution.")
