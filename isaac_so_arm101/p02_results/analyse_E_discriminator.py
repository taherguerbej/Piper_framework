"""P0.2 causal discriminator: 2x2 over left-arm STATE (in-distribution vs OOD) and
left_last_action SLOT content (native vs external)."""
import csv, os
import numpy as np
from isaac_so_arm101.teacher_compat.left_state_stats import LeftStateStats

SP = os.path.dirname(os.path.abspath(__file__)); SEEDS = [0, 1, 2]
JN = [f"left_joint{j+1}" for j in range(6)]

def main_rows(f):
    with open(f"{SP}/{f}") as fh: return list(csv.DictReader(fh))
def cell(fname, cond, key):
    return np.array([float(next(r for r in main_rows(fname.format(s=s)) if r["condition"] == cond)[key]) for s in SEEDS])
def state_rows(seed, cond):
    with open(f"{SP}/p02_E1_indist_seed{seed}.csv.leftstate.csv") as fh:
        return sorted((r for r in csv.DictReader(fh) if r["condition"] == cond), key=lambda r: int(r["joint"]))
def hist(r): return [float(v) for k, v in r.items() if k.startswith("hist_bin_")]

E, C_, A = "p02_E1_indist_seed{s}.csv", "p02_E1_indist_seed{s}.csv", "p02_E1_indist_seed{s}.csv"
B1, B2 = "p02_B_oracle_mechanism_B1_seed{s}.csv", "p02_B_oracle_mechanism_B2_seed{s}.csv"

print("="*104)
print("P0.2 CAUSAL DISCRIMINATOR — ORACLE_ESTIMATE, 128 envs x 3 episodes x 3 seeds (0,1,2)")
print("="*104)

cells = [
    ("A  ", "in-distribution", "native (its own)",   A,  "A", None),
    ("B1 ", "OOD (sweep)",     "external",           B1, "C", None),
    ("B2 ", "OOD (sweep)",     "native (shadowed)",  B2, "C", None),
    ("E  ", "in-distribution", "external",           E,  "E", None),
]
print(f"\n{'cell':<5}{'left-arm STATE':<18}{'left_last_action slot':<22}{'succ@3cm':>18}{'mean cm':>10}{'p95 cm':>9}"
      f"{'obs_l2 lproprio':>17}{'obs_l2 slot':>13}")
for tag, state, slot, fname, cond, _ in cells:
    s3 = cell(fname, cond, "success_at_3cm"); me = cell(fname, cond, "mean_error_true")
    p95 = cell(fname, cond, "p95_error_true"); lp = cell(fname, cond, "obs_l2_left_proprio")
    sl = cell(fname, cond, "obs_l2_left_last_action")
    print(f"{tag:<5}{state:<18}{slot:<22}{s3.mean():>10.3f} +/-{s3.std(ddof=1):>5.3f}{me.mean()*100:>10.2f}"
          f"{p95.mean()*100:>9.2f}{lp.mean():>17.3f}{sl.mean():>13.3f}")
print(f"\nper-seed success@3cm:")
for tag, _, _, fname, cond, _ in cells:
    print(f"  {tag} {[f'{v:.3f}' for v in cell(fname, cond, 'success_at_3cm')]}")

a3 = cell(A, "A", "success_at_3cm").mean(); b1 = cell(B1, "C", "success_at_3cm").mean()
b2 = cell(B2, "C", "success_at_3cm").mean(); e3 = cell(E, "E", "success_at_3cm").mean()
print(f"\n--- MAIN EFFECTS (success@3cm), gap to close = A - B1 = {a3-b1:.3f} ---")
print(f"  hold slot EXTERNAL, fix the STATE   B1 -> E : {b1:.3f} -> {e3:.3f}  = {e3-b1:+.3f}  "
      f"({(e3-b1)/(a3-b1)*100:5.1f}% of the gap)")
print(f"  hold state OOD,     fix the SLOT    B1 -> B2: {b1:.3f} -> {b2:.3f}  = {b2-b1:+.3f}  "
      f"({(b2-b1)/(a3-b1)*100:5.1f}% of the gap)")
print(f"\n  DECISIVE ORDERING: B2 has the BEST slot match (obs_l2 {cell(B2,'C','obs_l2_left_last_action').mean():.2f}) "
      f"and scores {b2:.3f};")
print(f"                     E  has a WORSE slot match (obs_l2 {cell(E,'E','obs_l2_left_last_action').mean():.2f}) "
      f"and scores {e3:.3f}.")
print("                     A slot-driven mechanism cannot produce that ordering.")
print(f"\n  exit criterion 0.80*A = {0.80*a3:.3f}  ->  "
      + ", ".join(f"{t.strip()} {'PASS' if v>=0.8*a3 else 'FAIL'}" for t, v in (("B1",b1),("B2",b2),("E",e3))))

print("\n--- VALIDITY CHECK: did E actually reach A's state distribution? ---")
print("normalised-position histogram overlap vs A (1.00 = identical occupancy, 0.00 = disjoint)")
print(f"{'joint':<14}{'C vs A':>10}{'E vs A':>10}")
for j in range(6):
    ca = np.mean([LeftStateStats.histogram_overlap(hist(state_rows(s,"A")[j]), hist(state_rows(s,"C")[j])) for s in SEEDS])
    ea = np.mean([LeftStateStats.histogram_overlap(hist(state_rows(s,"A")[j]), hist(state_rows(s,"E")[j])) for s in SEEDS])
    print(f"{JN[j]:<14}{ca:>10.3f}{ea:>10.3f}")
print(f"\n{'joint':<14}{'cond':>5}{'mean_dist':>11}{'in_0.9':>9}{'out_0.9':>9}{'max_exc_rad':>13}")
for j in range(6):
    for cond in ("A", "C", "E"):
        md = np.mean([float(state_rows(s,cond)[j]["mean_dist_to_limit_norm"]) for s in SEEDS])
        fi = np.mean([float(state_rows(s,cond)[j]["frac_inside_soft_envelope"]) for s in SEEDS])
        ex = max(float(state_rows(s,cond)[j]["max_excursion_beyond_soft_rad"]) for s in SEEDS)
        print(f"{JN[j] if cond=='A' else '':<14}{cond:>5}{md:>11.4f}{fi:>9.4f}{1-fi:>9.4f}{ex:>13.5f}")
