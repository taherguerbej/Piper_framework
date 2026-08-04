"""Plot raw policy vs. filtered vs. real joint signals, plus tracking error.

Two views (select with --view):

  velocity   : per-joint joint velocities
                 - qdot_des   raw random-policy action
                 - qdot_safe  OSCBF-filtered action (certified + commanded)
                 - qdot_real  finite-difference of MEASURED position

  position   : per-joint tracking
                 - q_setpoint  commanded position (filter's desired position,
                               reconstructed by integrating qdot_safe)
                 - q_meas      measured position
                 - error       q_setpoint - q_meas  (on a twin axis)

Usage:
    python plot_filter_actions.py run_log.npz                 # velocity view
    python plot_filter_actions.py run_log.npz --view position
    python plot_filter_actions.py run_log.npz --view position --save track.png
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt


def reconstruct_setpoint(q_meas, qdot_safe, dt, leash=0.05):
    """Rebuild the bridge's commanded setpoint by integrating qdot_safe.

    Mirrors PiperRealEnv.apply_control: q_setpoint += qdot_safe*dt, anchored at
    the first measured pose, with the same leash clamp around the measured
    position. (If the leash never engaged, this is exact.)
    """
    T = q_meas.shape[0]
    sp = np.zeros_like(q_meas)
    sp[0] = q_meas[0]
    for t in range(1, T):
        cand = sp[t-1] + qdot_safe[t-1] * dt
        # leash around the measured position at this step
        cand = np.clip(cand, q_meas[t] - leash, q_meas[t] + leash)
        sp[t] = cand
    return sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--view", choices=["velocity", "position"],
                    default="velocity")
    ap.add_argument("--save", default=None)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--leash", type=float, default=0.05)
    args = ap.parse_args()

    data = np.load(args.log)
    qdot_des = data["qdot_des"]
    qdot_safe = data["qdot_safe"]
    q_meas = data["q_meas"]
    dt = float(data["dt"]) if "dt" in data else args.dt
    # If a true setpoint was logged, prefer it; else reconstruct.
    if "q_setpoint" in data.files:
        q_set = data["q_setpoint"]
        sp_src = "logged"
    else:
        q_set = reconstruct_setpoint(q_meas, qdot_safe, dt, args.leash)
        sp_src = "reconstructed"

    T = qdot_des.shape[0]
    t = np.arange(T) * dt

    if args.view == "velocity":
        qdot_real = np.zeros_like(q_meas)
        qdot_real[1:] = (q_meas[1:] - q_meas[:-1]) / dt
        fig, axes = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
        for j in range(6):
            ax = axes[j]
            ax.plot(t, qdot_des[:, j],  color="0.7", lw=0.8,
                    label="raw policy")
            ax.plot(t, qdot_safe[:, j], color="C0", lw=1.2, label="filtered")
            ax.plot(t, qdot_real[:, j], color="C3", lw=0.8, alpha=0.8,
                    label="real (meas.)")
            ax.set_ylabel(f"j{j}\n[rad/s]"); ax.grid(alpha=0.3)
            if j == 0:
                ax.legend(loc="upper right", ncol=3, fontsize=8)
        axes[-1].set_xlabel("time [s]")
        fig.suptitle("Safe Sinusoidal policy -> OSCBF filter -> sim arm (velocities)",
                     y=0.995)

    else:  # position view: setpoint vs measured + error
        err = q_set - q_meas
        fig, axes = plt.subplots(6, 1, figsize=(11, 13), sharex=True)
        for j in range(6):
            ax = axes[j]
            ax.plot(t, q_set[:, j],  color="C0", lw=1.2,
                    label="commanded (setpoint)")
            ax.plot(t, q_meas[:, j], color="C3", lw=1.0, alpha=0.85,
                    label="measured")
            ax.set_ylabel(f"j{j}\n[rad]"); ax.grid(alpha=0.3)
            axr = ax.twinx()
            axr.plot(t, err[:, j], color="0.6", lw=0.7, alpha=0.7)
            axr.axhline(0, color="0.6", lw=0.4)
            axr.set_ylabel("err [rad]", color="0.5", fontsize=8)
            axr.tick_params(axis="y", labelsize=7, colors="0.5")
            if j == 0:
                ax.legend(loc="upper right", ncol=2, fontsize=8)
        axes[-1].set_xlabel("time [s]")
        rms = np.sqrt(np.mean(err**2, axis=0))
        fig.suptitle(f"Commanded vs. measured position ({sp_src} setpoint)  "
                     f"| per-joint RMS err [rad]: "
                     f"{np.array2string(rms, precision=3)}", y=0.997,
                     fontsize=10)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=140, bbox_inches="tight")
        print(f"saved {args.save}")
        # also print the error stats to the console
        if args.view == "position":
            err = q_set - q_meas
            print("per-joint tracking error (rad):")
            print(f"  RMS  : {np.round(np.sqrt(np.mean(err**2,axis=0)),4)}")
            print(f"  max| |: {np.round(np.max(np.abs(err),axis=0),4)}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
