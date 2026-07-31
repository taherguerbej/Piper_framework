#!/usr/bin/env python
"""Turn a `dual_policy_deploy --log` trace into oscillation numbers.

The point: the closed-loop deploy limit cycle has been assessed by eyeballing
distance printouts. This makes the A/B (baseline vs --ema vs --policy-hz)
comparable — same three numbers every time.

    python tools/plot_deploy_log.py deploy_baseline.npz
    python tools/plot_deploy_log.py deploy_*.npz            # side-by-side
    python tools/plot_deploy_log.py deploy_baseline.npz --save osc.png

WHAT IT REPORTS, and how each is defined:
  closest approach  min EE-distance over the whole run.
  first convergence the first time EE-distance reaches `--converge-factor` x
                    (closest approach). Everything before it is the approach
                    transient and is EXCLUDED from the oscillation stats —
                    otherwise the initial 0.2 m -> 0.02 m sweep dominates the
                    autocorrelation and reports a meaningless "period".
  amplitude         peak-to-peak and RMS of EE-distance about its mean, after
                    first convergence. This is the number that should shrink
                    if --ema or a slower policy rate is working.
  period            dominant peak of the autocorrelation of the post-convergence
                    EE-distance, ignoring lag 0. Reported as NaN if no interior
                    peak exists (i.e. no periodic component -> not oscillating).

Matplotlib is optional; only --save needs it.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

MIN_SAMPLES = 20      # below this, post-convergence stats are meaningless


def _first_convergence(dist: np.ndarray, factor: float) -> int | None:
    """Index where the approach transient ends. None if it never converges."""
    threshold = float(dist.min()) * factor
    hits = np.flatnonzero(dist <= threshold)
    return int(hits[0]) if hits.size else None


def _detrend(x: np.ndarray) -> np.ndarray:
    """Remove the linear trend.

    REQUIRED, not cosmetic: after first convergence the EE distance still drifts
    substantially (measured 0.017 -> 0.055 m over ~8 s while rippling at ~0.5 s).
    That drift dominates both the autocorrelation and the peak-to-peak, so
    without detrending the tool reports the DRIFT and misses the oscillation
    entirely — it returned 5-7 s periods with autocorrelation peaks of ~0.00
    (i.e. no real periodicity) against a visibly ~0.5 s ripple.
    """
    x = np.asarray(x, float)
    if x.size < 3:
        return x - x.mean()
    t = np.arange(x.size, dtype=float)
    slope, intercept = np.polyfit(t, x, 1)
    return x - (slope * t + intercept)


def _dominant_period(x: np.ndarray, dt: float,
                     max_period_frac: float = 0.25) -> tuple[float, float]:
    """(period_s, spectral_fraction) of the dominant ripple. NaN if aperiodic.

    SPECTRAL, not autocorrelation. The autocorrelation version this replaced
    picked the largest peak after the first zero crossing, which for this signal
    sits at long lag — it reported 17-20 s periods against a visibly ~0.5 s
    ripple, because residual low-frequency content dominates the peak height
    even after detrending.

    Only components with period <= `max_period_frac` x the window are
    considered: anything slower than that is settling behaviour, not a limit
    cycle, and cannot be estimated reliably from one window anyway.

    The second return value is the dominant bin's share of total in-band power
    — a rough "how periodic is this really" figure. Low values (< ~0.1) mean
    broadband wander rather than a limit cycle.
    """
    x = _detrend(x)
    n = x.size
    if n < MIN_SAMPLES or np.allclose(x, 0.0):
        return float("nan"), float("nan")
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=dt)
    min_freq = 1.0 / (max_period_frac * n * dt)
    band = freqs >= min_freq
    if not band.any() or spec[band].sum() <= 0:
        return float("nan"), float("nan")
    idx = int(np.flatnonzero(band)[np.argmax(spec[band])])
    if freqs[idx] <= 0:
        return float("nan"), float("nan")
    return float(1.0 / freqs[idx]), float(spec[idx] / spec[band].sum())


def analyse(path: str, factor: float) -> dict:
    d = np.load(path, allow_pickle=False)
    t, dist = np.asarray(d["t"]), np.asarray(d["ee_dist"])
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.01

    out = {
        "path": path,
        "n": int(t.size),
        "duration": float(t[-1]) if t.size else 0.0,
        "closest": float(dist.min()) if dist.size else float("nan"),
        "closest_t": float(t[int(dist.argmin())]) if dist.size else float("nan"),
        "final": float(dist[-1]) if dist.size else float("nan"),
        "loop_ms_med": float(np.median(d["loop_ms"])) if "loop_ms" in d.files else float("nan"),
        "loop_ms_max": float(np.max(d["loop_ms"])) if "loop_ms" in d.files else float("nan"),
        "policy_hz": float(d["policy_hz"]) if "policy_hz" in d.files else float("nan"),
        "ema": float(d["ema"]) if "ema" in d.files else float("nan"),
        "barrier_med": float(np.median(d["barrier_defl"])) if "barrier_defl" in d.files else float("nan"),
    }

    i0 = _first_convergence(dist, factor)
    if i0 is None or dist.size - i0 < MIN_SAMPLES:
        out.update(converged_t=float("nan"), p2p=float("nan"), rms=float("nan"),
                   drift=float("nan"), period=float("nan"), peak=float("nan"),
                   note="never converged, or too few post-convergence samples")
        return out

    tail = dist[i0:]
    ripple = _detrend(tail)          # oscillation only, drift removed
    period, peak = _dominant_period(tail, dt)
    out.update(
        converged_t=float(t[i0]),
        p2p=float(ripple.max() - ripple.min()),
        rms=float(np.sqrt(np.mean(ripple ** 2))),
        drift=float(tail[-1] - tail[0]),   # reported separately, not as amplitude
        period=period, peak=peak,
        note="",
    )

    # Limiting-group breakdown after convergence, if logged.
    if "limiting_group" in d.files and "group_names" in d.files:
        names = [str(s) for s in d["group_names"]]
        codes = np.asarray(d["limiting_group"])[i0:]
        counts = {}
        for c in np.unique(codes):
            label = names[int(c)] if 0 <= int(c) < len(names) else "none"
            counts[label] = 100.0 * float(np.mean(codes == c))
        out["groups"] = counts
    return out


def report(r: dict) -> None:
    print(f"\n=== {r['path']} ===")
    print(f"  {r['n']} steps, {r['duration']:.1f} s"
          f"   policy {r['policy_hz']:.4g} Hz   ema {r['ema']:.4g}")
    print(f"  closest approach : {r['closest']:.4f} m  at t={r['closest_t']:.2f} s")
    print(f"  final distance   : {r['final']:.4f} m")
    if r["note"]:
        print(f"  oscillation      : {r['note']}")
    else:
        print(f"  first convergence: t={r['converged_t']:.2f} s "
              f"(oscillation stats measured after this)")
        print(f"  ripple amplitude : {r['p2p']:.4f} m peak-to-peak, "
              f"{r['rms']:.4f} m RMS   (linear drift removed)")
        print(f"  post-conv drift  : {r['drift']:+.4f} m "
              "(slow settle, reported separately — NOT oscillation)")
        if np.isnan(r["period"]):
            print("  period           : none detected — not periodic "
                  "(good: converged, not limit-cycling)")
        else:
            print(f"  period           : {r['period']:.2f} s "
                  f"({1.0/r['period']:.2f} Hz, {100*r['peak']:.0f}% of in-band power)")
    print(f"  barrier_defl med : {r['barrier_med']:.4f}")
    print(f"  loop time        : median {r['loop_ms_med']:.2f} ms, "
          f"max {r['loop_ms_max']:.2f} ms"
          + ("   ⚠ OVER the 10 ms budget" if r["loop_ms_med"] > 10 else ""))
    if r.get("groups"):
        top = sorted(r["groups"].items(), key=lambda kv: -kv[1])
        print("  limiting group   : "
              + ", ".join(f"{k} {v:.0f}%" for k, v in top))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="npz file(s) from --log")
    ap.add_argument("--converge-factor", type=float, default=1.5,
                    help="first convergence = first time EE dist <= this x the "
                         "closest approach (default 1.5)")
    ap.add_argument("--save", default=None, metavar="PNG",
                    help="also write an EE-distance plot (needs matplotlib)")
    args = ap.parse_args()

    results = []
    for path in args.logs:
        try:
            r = analyse(path, args.converge_factor)
        except (OSError, KeyError) as e:
            print(f"[plot_deploy_log] cannot read {path}: {e}", file=sys.stderr)
            continue
        results.append(r)
        report(r)

    if len(results) > 1:
        print("\n=== comparison ===")
        print(f"{'run':<28} {'policy':>7} {'ema':>5} {'closest':>9} "
              f"{'p2p':>8} {'rms':>8} {'period':>8}")
        for r in results:
            per = "none" if np.isnan(r["period"]) else f"{r['period']:.2f}s"
            print(f"{r['path'][-28:]:<28} {r['policy_hz']:>6.4g}H "
                  f"{r['ema']:>5.2g} {r['closest']:>9.4f} "
                  f"{r['p2p']:>8.4f} {r['rms']:>8.4f} {per:>8}")

    if args.save:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[plot_deploy_log] matplotlib not installed; skipping --save",
                  file=sys.stderr)
            return 0
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for path in args.logs:
            d = np.load(path, allow_pickle=False)
            hz = float(d["policy_hz"]) if "policy_hz" in d.files else float("nan")
            ax.plot(d["t"], d["ee_dist"], lw=1.2,
                    label=f"{path} ({hz:g} Hz)")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("right-EE distance to target [m]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.save, dpi=130)
        print(f"[plot_deploy_log] wrote {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
