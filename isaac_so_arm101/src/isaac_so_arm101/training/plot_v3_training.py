"""Export dual_piper_reach_est_v3 training curves to PNG plots.

Usage (from repo root):
    .venv/bin/python plot_v3_training.py [--logdir logs/rsl_rl/dual_piper_reach_est_v3] [--smooth 10]

Outputs: v3_training_curves.png and v3_training_curves.pdf next to the script,
plus a CSV dump of all scalars (v3_scalars.csv).
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def find_latest_run(logdir: str) -> str:
    runs = sorted(glob.glob(os.path.join(logdir, "*")))
    runs = [r for r in runs if os.path.isdir(r)]
    if not runs:
        raise FileNotFoundError(f"No run directories under {logdir}")
    return runs[-1]


def load_scalars(run_dir: str) -> dict:
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    data = {}
    for tag in acc.Tags()["scalars"]:
        events = acc.Scalars(tag)
        steps = np.array([e.step for e in events])
        vals = np.array([e.value for e in events])
        data[tag] = (steps, vals)
    return data


def smooth(vals: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(vals) < k:
        return vals
    kernel = np.ones(k) / k
    return np.convolve(vals, kernel, mode="valid")


def find_tag(data: dict, *substrings: str):
    """Return first tag containing all substrings (case-insensitive)."""
    for tag in data:
        low = tag.lower()
        if all(s.lower() in low for s in substrings):
            return tag
    return None


def plot_panel(ax, data, tag, k, label=None, color=None, scale=1.0, hline=None, hlabel=None):
    if tag is None or tag not in data:
        ax.text(0.5, 0.5, "tag not found", ha="center", va="center", transform=ax.transAxes)
        return
    steps, vals = data[tag]
    vals = vals * scale
    sv = smooth(vals, k)
    ss = steps[len(steps) - len(sv):]
    if color:
        ax.plot(steps, vals, alpha=0.2, color=color)
        ax.plot(ss, sv, color=color, label=label or tag)
    else:
        ax.plot(steps, vals, alpha=0.2)
        ax.plot(ss, sv, label=label or tag)
    if hline is not None:
        ax.axhline(hline, ls="--", lw=1, color="gray")
        if hlabel:
            ax.text(0.99, hline, hlabel, ha="right", va="bottom",
                    transform=ax.get_yaxis_transform(), fontsize=8, color="gray")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("iteration")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", default="logs/rsl_rl/dual_piper_reach_est_v3")
    p.add_argument("--smooth", type=int, default=10)
    args = p.parse_args()

    run_dir = find_latest_run(args.logdir)
    print(f"Reading: {run_dir}")
    data = load_scalars(run_dir)
    print(f"Found {len(data)} scalar tags:")
    for t in sorted(data):
        print(f"  {t}")

    # dump everything to CSV for the report
    import csv
    with open("v3_scalars.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "step", "value"])
        for tag, (steps, vals) in data.items():
            for s, v in zip(steps, vals):
                w.writerow([tag, int(s), float(v)])
    print("Wrote v3_scalars.csv")

    k = args.smooth
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    fig.suptitle("dual_piper_reach_est_v3 — training curves", fontsize=14)

    # 1. mean reward
    plot_panel(axes[0, 0], data, find_tag(data, "mean_reward") or find_tag(data, "reward", "mean"),
               k, label="mean reward", color="tab:blue")
    axes[0, 0].set_title("Mean episode reward")

    # 2. position error: true vs estimate (the noise-floor plot)
    t_true = find_tag(data, "position_error") or find_tag(data, "pose", "error")
    t_est = find_tag(data, "ee_error_to_estimate")
    ax = axes[0, 1]
    plot_panel(ax, data, t_true, k, label="error to TRUE target", color="tab:red",
               scale=100.0, hline=3.0, hlabel="3 cm target")
    plot_panel(ax, data, t_est, k, label="error to ESTIMATE", color="tab:orange", scale=100.0)
    ax.set_title("Position error (cm)")
    ax.set_ylabel("cm")

    # 3. estimate error (perception sim quality)
    plot_panel(axes[0, 2], data, find_tag(data, "estimate_error"), k,
               label="estimate vs truth", color="tab:purple", scale=100.0)
    axes[0, 2].set_title("Estimate error (cm) — noise floor")
    axes[0, 2].set_ylabel("cm")

    # 4. camera pointing
    plot_panel(axes[1, 0], data, find_tag(data, "camera_pointing"), k,
               label="pointing reward", color="tab:green", hline=0.40, hlabel="0.40 target")
    axes[1, 0].set_title("Camera pointing (episode mean)")

    # 5. staleness
    ax = axes[1, 1]
    plot_panel(ax, data, find_tag(data, "stale_fraction"), k,
               label="stale fraction", color="tab:brown", hline=0.10, hlabel="10%")
    plot_panel(ax, data, find_tag(data, "mean_staleness"), k,
               label="mean staleness (raw)", color="tab:gray")
    ax.set_title("Estimate staleness")

    # 6. collision penalty
    plot_panel(axes[1, 2], data, find_tag(data, "collision"), k,
               label="inter-arm collision", color="tab:red")
    axes[1, 2].set_title("Collision penalty (episode)")

    # 7. value function loss (the divergence watch)
    plot_panel(axes[2, 0], data, find_tag(data, "value_function") or find_tag(data, "value", "loss"),
               k, label="value loss", color="tab:blue")
    axes[2, 0].set_title("Value function loss")
    axes[2, 0].set_yscale("log")

    # 8. learning rate (adaptive KL trace)
    plot_panel(axes[2, 1], data, find_tag(data, "learning_rate") or find_tag(data, "lr"),
               k=1, label="lr", color="tab:olive")
    axes[2, 1].set_title("Learning rate (adaptive KL)")
    axes[2, 1].set_yscale("log")

    # 9. action noise std
    plot_panel(axes[2, 2], data, find_tag(data, "noise_std") or find_tag(data, "std"),
               k, label="action std", color="tab:cyan")
    axes[2, 2].set_title("Policy action std (exploration decay)")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig("v3_training_curves.png", dpi=160)
    fig.savefig("v3_training_curves.pdf")
    print("Wrote v3_training_curves.png / .pdf")


if __name__ == "__main__":
    main()
