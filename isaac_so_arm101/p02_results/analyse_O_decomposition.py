"""O — observation vs physical decomposition of the A->C degradation."""
import csv, os
import numpy as np

SP = os.path.dirname(os.path.abspath(__file__)); SEEDS=[0,1,2]
TAGS = [("base","none (= condition C)"),("Eprop","left_joint_pos_rel + vel_rel"),
        ("Ecam","left_camera_frame_pose"),("Eact","left_last_action"),
        ("Eclear","inter_arm_min_distance"),("Eall","all four")]

def rows(tag,s):
    with open(f"{SP}/p02_O_{tag}_seed{s}.csv") as f: return list(csv.DictReader(f))
def v(tag,cond,key):
    return np.array([float(next(r for r in rows(tag,s) if r["condition"]==cond)[key]) for s in SEEDS])

print("="*112)
print("O — OBSERVATION vs PHYSICAL DECOMPOSITION.  ORACLE_ESTIMATE, C physical trajectory (amp 0.15),")
print("    observation groups spoofed to condition A's step-aligned values. 128 envs x 3 ep x 3 seeds.")
print("="*112)
a_e, a_s = v("base","A","mean_error_true"), v("base","A","success_at_3cm")
print(f"\nA (native) reference: mean {a_e.mean()*100:.2f} cm | median {v('base','A','median_error_true').mean()*100:.2f}"
      f" | p95 {v('base','A','p95_error_true').mean()*100:.2f} | succ@3cm {a_s.mean():.3f} | succ@5cm {v('base','A','success_at_5cm').mean():.3f}")

print(f"\n{'spoofed group':<34}{'mean cm':>18}{'median cm':>12}{'p95 cm':>11}{'succ@3cm':>18}{'succ@5cm':>10}")
print("-"*112)
base_e = v("base","C","mean_error_true")
for tag,desc in TAGS:
    me,md,p9 = v(tag,"C","mean_error_true"), v(tag,"C","median_error_true"), v(tag,"C","p95_error_true")
    s3,s5 = v(tag,"C","success_at_3cm"), v(tag,"C","success_at_5cm")
    print(f"{desc:<34}{me.mean()*100:>11.2f} +/-{me.std(ddof=1)*100:>4.2f}{md.mean()*100:>12.2f}{p9.mean()*100:>11.2f}"
          f"{s3.mean():>11.3f} +/-{s3.std(ddof=1):>5.3f}{s5.mean():>10.3f}")

print(f"\n--- fraction of the A<-C gap closed (PRIMARY = mean error; gap = "
      f"{(base_e.mean()-a_e.mean())*100:.2f} cm) ---")
for tag,desc in TAGS[1:]:
    me = v(tag,"C","mean_error_true"); s3 = v(tag,"C","success_at_3cm")
    fe = (base_e.mean()-me.mean())/(base_e.mean()-a_e.mean())*100
    fs = (s3.mean()-v("base","C","success_at_3cm").mean())/(a_s.mean()-v("base","C","success_at_3cm").mean())*100
    print(f"  {desc:<34} mean-error gap closed {fe:6.1f}%   |   succ@3cm gap closed {fs:6.1f}%")
print(f"\n  per-seed succ@3cm:")
for tag,desc in TAGS:
    print(f"    {desc:<34}{[f'{x:.3f}' for x in v(tag,'C','success_at_3cm')]}")

print("\n--- RIGHT-ARM PHYSICAL PATH (A vs C, unspoofed) ---")
print("NOTE: there is NO OSCBF filter in this loop. Isaac Lab applies joint position targets straight")
print("to the articulation, so 'intervention fraction' and 'barrier activation' have no referent here;")
print("position-tracking deflection is the sim analogue of physical interference.")
print(f"\n{'quantity':<38}{'A':>14}{'C':>14}{'C-A':>14}")
for k,lab in (("right_deflection_mean_rad","right deflection mean (rad)"),
              ("right_deflection_max_rad","right deflection max (rad)"),
              ("right_joint_speed_mean_rad_s","right joint speed mean (rad/s)"),
              ("inter_arm_min_m","inter-arm min distance (m)"),
              ("inter_arm_mean_m","inter-arm mean distance (m)")):
    a,c = v("base","A",k), v("base","C",k)
    print(f"{lab:<38}{a.mean():>14.4f}{c.mean():>14.4f}{c.mean()-a.mean():>+14.4f}")

print("\n--- PHYSICS-UNCHANGED CHECK (obs_l2 vs A, measured BEFORE the spoof is applied) ---")
print("These are the RAW divergences, so they do not reflect the spoof; their constancy across every")
print("run is the check that spoofing changed only the observation and left the physics identical.")
print("That the spoof reached the policy is shown by the results themselves: C = 3.40 cm, all-four = 1.15 cm.")
groups=["left_proprio","left_last_action","camera_pose","inter_arm"]
print(f"{'run':<34}" + "".join(f"{g[:15]:>18}" for g in groups))
for tag,desc in TAGS:
    print(f"{desc:<34}" + "".join(f"{v(tag,'C',f'obs_l2_{g}').mean():>18.4f}" for g in groups))
