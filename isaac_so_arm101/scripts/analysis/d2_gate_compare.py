"""STAGE 0 / D2 gate — leg (a) vs leg (b), the pre-registered comparison.

Reads two traces and applies §2.2's three criteria. Neither leg is produced here; this
script only compares, so the criteria cannot be quietly re-tuned by re-running a sim.

  leg (a)  scripts/analysis/bridge_step_response.py --modes command
           -> p05_results/d2_bridge/step_right_joint2_command_60hz.csv
  leg (b)  python -m oscbf.dual_arm.dual_policy_deploy --backend sim --mode dry \
               --q-init default --no-gui --target-pos 0.33 -0.15 0.35 --duration 25 \
               --inject-q-des -1.0 0.8 -1.2 0.0 -0.6 0.0  0.0 1.3 -1.2 0.0 -0.6 0.0 \
               --log p05_results/d2_bridge/gate_leg_b/deploy_step.npz
           (run from the oscbf fork, in the oscbf conda env)

Result on 2026-08-24: PASS (4.93% / 0.0003 mm / 0.0098 mm / both saturate at 0.1500).
Full write-up: p05_results/d2_bridge/D2_RESULTS_2026-08-24.md §9.
"""
import csv
import numpy as np

J_ISAAC, J_DEPLOY = 3, 7          # right_joint2 in each ordering
QDOT_MAX, K_BRIDGE = 0.15, 5.0
SETTLED_WINDOW_S, LEVER = 0.5, 0.4753   # m/rad, measured on the Isaac side

def rise(t, q, q0, qd):
    travel = qd - q0
    def cross(level):
        for i in range(len(q) - 1):
            a, b = q[i], q[i+1]
            if (a - level) * (b - level) <= 0 and b != a:
                return t[i] + (level - a) / (b - a) * (t[i+1] - t[i])
        return None
    return cross(q0 + 0.10*travel), cross(q0 + 0.90*travel)

def report(name, t, q, qcmd_vel, q_des, dt):
    q0 = q[0]
    t10, t90 = rise(t, q, q0, q_des)
    w = int(SETTLED_WINDOW_S / dt)
    q_settled = q[-w:].mean()
    err = q_des - q_settled
    drift = abs(q[-1] - q[-int(2.0/dt)])
    peak = np.abs(qcmd_vel).max()
    sat = np.abs(qcmd_vel) >= 0.999 * QDOT_MAX
    exit_i = np.max(np.where(sat)[0]) if sat.any() else None
    print(f"\n=== {name} ===")
    print(f"  start q        {q0:+.6f}   q_des {q_des:+.6f}   travel {q_des-q0:+.6f}")
    print(f"  t10 / t90      {t10:.4f} / {t90:.4f} s")
    print(f"  RISE 10-90     {t90-t10:.4f} s")
    print(f"  settled q      {q_settled:+.6f}   err {err*1e3:+.4f} mrad = "
          f"{abs(err)*LEVER*1e3:.4f} mm      (tail drift {drift*1e3:.4f} mrad/2s)")
    print(f"  commanded peak |qdot| {peak:.4f} rad/s   saturation reached: "
          f"{'YES' if sat.any() else 'NO'} ({100*sat.mean():.1f}% of steps)")
    if exit_i is not None:
        print(f"  leaves the 0.15 clamp at t={t[exit_i]:.3f}s, |q_des-q|="
              f"{abs(q_des-q[exit_i]):.4f} rad")
    # The bridge's own saturation criterion, independent of anything downstream of it:
    # |q_des - q| > qdot_max/K_BRIDGE. On leg (b) the QP shaves qdot_safe slightly, which
    # makes the "last sample at 0.15" test fire early; this one is not affected by that.
    inband = np.where(np.abs(q_des - q) <= QDOT_MAX / K_BRIDGE)[0]
    if len(inband):
        print(f"  bridge leaves saturation (|q_des-q| < {QDOT_MAX/K_BRIDGE:.4f}) at "
              f"t={t[inband[0]]:.3f}s, |q_des-q|={abs(q_des-q[inband[0]]):.4f} rad")
    return dict(rise=t90-t10, err_mm=abs(err)*LEVER*1e3, peak=peak, sat=sat.any(),
                sat_exit_err=abs(q_des-q[exit_i]) if exit_i is not None else None)

# ---- leg (a): Isaac, bridge emulator, 60 Hz ----
rows = list(csv.DictReader(open("/mnt/data/isaac_so_arm101/p05_results/d2_bridge/"
                                "step_right_joint2_command_60hz.csv")))
ta = np.array([float(r["t"]) for r in rows])
qa = np.array([float(r["q"]) for r in rows])
va = np.array([float(r["qdot_cmd"]) for r in rows])
A = report("LEG (a)  Isaac + BridgeEmulatedJointPositionAction, 60 Hz physics",
           ta, qa, va, 1.3, 1/60)

# ---- leg (b): dual_policy_deploy --backend sim --inject-q-des, 100 Hz ----
d = np.load("/mnt/data/isaac_so_arm101/p05_results/d2_bridge/gate_leg_b/deploy_step.npz")
tb = d["t"]; qb = d["q"][:, J_DEPLOY]; vb = d["qdot_safe"][:, J_DEPLOY]
B = report("LEG (b)  dual_policy_deploy --backend sim (real bridge + CBF QP), 100 Hz",
           tb, qb, vb, float(d["q_des"][-1, J_DEPLOY]), 0.01)
print(f"\n  QP work on this joint: max |qdot_des - qdot_safe| = "
      f"{np.abs(d['qdot_des'][:, J_DEPLOY] - vb).max():.5f} rad/s; "
      f"barrier_defl max {d['barrier_defl'].max():.5f} rad/s (12-DOF norm)")

# ---- the gate ----
print("\n" + "="*78 + "\nPRE-REGISTERED CRITERIA — not adjusted after seeing the numbers\n" + "="*78)
rel = abs(A["rise"] - B["rise"]) / ((A["rise"] + B["rise"]) / 2)
c1 = rel <= 0.15
print(f"  (1) 10-90% rise times agree within 15%")
print(f"      (a) {A['rise']:.4f} s   (b) {B['rise']:.4f} s   "
      f"difference {rel*100:.2f}%   -> {'PASS' if c1 else 'FAIL'}")
c2 = A["err_mm"] < 1.0 and B["err_mm"] < 1.0
print(f"  (2) settled position error < 1 mm in both")
print(f"      (a) {A['err_mm']:.4f} mm   (b) {B['err_mm']:.4f} mm   "
      f"-> {'PASS' if c2 else 'FAIL'}")
# Tolerance is float32 REPRESENTATION, not a relaxed criterion: both legs command the
# literal constant 0.15, which stores as float32 0.150000005960464. eps at 0.15 is 1.5e-8;
# 1e-7 rad/s is 0.00007% of the clamp and cannot hide any physical overshoot.
F32 = 1e-7
c3 = all(x["peak"] <= QDOT_MAX + F32 and x["sat"] for x in (A, B))
print(f"  (3) commanded |qdot| <= 0.15 and saturation actually reached, in both")
print(f"      (a) peak {A['peak']:.4f}, saturated {A['sat']}   "
      f"(b) peak {B['peak']:.4f}, saturated {B['sat']}   -> {'PASS' if c3 else 'FAIL'}")
print(f"\n  GATE: {'PASS' if (c1 and c2 and c3) else 'FAIL'}")
