"""P0.2 follow-up: does the left-arm STATE distribution separate condition A from condition C?"""
import csv, os
import numpy as np
from isaac_so_arm101.teacher_compat.left_state_stats import LeftStateStats

SP = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2]
JN = [f"left_joint{j+1}" for j in range(6)]

def load(seed):
    with open(f"{SP}/p02_leftstate_seed{seed}.csv.leftstate.csv") as f:
        return list(csv.DictReader(f))

def rows(seed, cond):
    return sorted((r for r in load(seed) if r["condition"] == cond), key=lambda r: int(r["joint"]))

def hist(r):
    return [float(v) for k, v in r.items() if k.startswith("hist_bin_")]

def col(cond, key):
    return np.array([[float(r[key]) for r in rows(s, cond)] for s in SEEDS])  # (seeds, joints)

print("="*112)
print("LEFT-ARM STATE DISTRIBUTION — ORACLE_ESTIMATE, A (native v3) vs C (scripted sweep amp 0.15)")
print("128 envs x 3 episodes x 3 seeds; measured joint_pos, valid steps only; instrumentation is read-only")
print("="*112)
print("\nsoft envelope = Isaac Lab soft_joint_pos_limits = mean +/- 0.5*range*0.9 (the 0.9 factor is")
print("already applied). dist-to-limit is normalised by the HARD range: 0 = on a hard stop, 0.5 = mid.\n")

hdr = f"{'joint':<14}{'cond':>5}{'mean_dist':>11}{'min_dist':>10}{'max_dist':>10}{'mean_pos':>10}" \
      f"{'in_0.9':>9}{'out_0.9':>9}{'max_exc_rad':>13}{'q_min':>9}{'q_max':>9}"
print(hdr)
print("-"*len(hdr))
for j in range(6):
    for cond in ("A", "C"):
        md = col(cond,"mean_dist_to_limit_norm")[:,j]; mn = col(cond,"min_dist_to_limit_norm")[:,j]
        mx = col(cond,"max_dist_to_limit_norm")[:,j]; mp = col(cond,"mean_norm_pos")[:,j]
        fi = col(cond,"frac_inside_soft_envelope")[:,j]; fo = col(cond,"frac_outside_soft_envelope")[:,j]
        ex = col(cond,"max_excursion_beyond_soft_rad")[:,j]
        qmn = col(cond,"q_min_rad")[:,j]; qmx = col(cond,"q_max_rad")[:,j]
        print(f"{JN[j] if cond=='A' else '':<14}{cond:>5}{md.mean():>11.4f}{mn.min():>10.4f}{mx.max():>10.4f}"
              f"{mp.mean():>10.4f}{fi.mean():>9.4f}{fo.mean():>9.4f}{ex.max():>13.5f}{qmn.min():>9.3f}{qmx.max():>9.3f}")
    print()

print("--- per-seed spread of the two headline quantities (mean_dist / frac_outside_0.9) ---")
for j in range(6):
    a_d, c_d = col("A","mean_dist_to_limit_norm")[:,j], col("C","mean_dist_to_limit_norm")[:,j]
    a_o, c_o = col("A","frac_outside_soft_envelope")[:,j], col("C","frac_outside_soft_envelope")[:,j]
    print(f"{JN[j]:<14} A dist {['%.4f'%v for v in a_d]}  out {['%.4f'%v for v in a_o]}")
    print(f"{'':<14} C dist {['%.4f'%v for v in c_d]}  out {['%.4f'%v for v in c_o]}")

print("\n--- DISTRIBUTION SEPARATION: overlap of the A and C normalised-position histograms ---")
print("(1.00 = identical occupancy of the joint's range, 0.00 = completely disjoint; descriptive only)")
print(f"{'joint':<14}" + "".join(f"{'seed '+str(s):>10}" for s in SEEDS) + f"{'mean':>10}")
for j in range(6):
    ov = [LeftStateStats.histogram_overlap(hist(rows(s,"A")[j]), hist(rows(s,"C")[j])) for s in SEEDS]
    print(f"{JN[j]:<14}" + "".join(f"{v:>10.3f}" for v in ov) + f"{np.mean(ov):>10.3f}")

print("\n--- occupancy of left_joint1 (the swept joint), 20 bins over the hard range, seed 0 ---")
for cond in ("A", "C"):
    h = hist(rows(0, cond)[0])
    bar = "".join("#" if v > 0.10 else "+" if v > 0.02 else "." if v > 0.001 else " " for v in h)
    print(f"  {cond}: |{bar}|  peak bin {int(np.argmax(h))}/20, peak mass {max(h):.3f}")

print("\n--- reach metrics from the same runs (context, not new) ---")
def main_col(cond, key):
    out=[]
    for s in SEEDS:
        with open(f"{SP}/p02_leftstate_seed{s}.csv") as f:
            r = next(x for x in csv.DictReader(f) if x["condition"]==cond)
        out.append(float(r[key]))
    return np.array(out)
for cond in ("A","C"):
    print(f"  {cond}: success@3cm {main_col(cond,'success_at_3cm').mean():.3f} | "
          f"mean err {main_col(cond,'mean_error_true').mean()*100:.2f} cm | "
          f"p95 {main_col(cond,'p95_error_true').mean()*100:.2f} cm | "
          f"obs_l2 left_proprio {main_col(cond,'obs_l2_left_proprio').mean():.3f}")
