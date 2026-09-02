"""P4 Phase C -- POST-HOC calibration of `c_hat`. Existing checkpoints only, no training.

Asks one question the gates cannot: when the confidence head says 0.7, is it right 70 % of the
time? Gc1 only checks the far right tail (`c_hat >= T_range`), so a head could pass it while
carrying no usable probability anywhere else.

PINS (STEP25 task spec, not improvised here):
  * "correct" == 3-D error <= 10 mm -- the SAME definition Gc1 uses. One definition of
    correctness across the pipeline.
  * Two populations, both on the TEST split at range < 1.0 m (Gc1's population):
      POOLED         -- all regimes, matching Gc1 exactly.
      NOMINAL-CLEAR  -- vf >= 0.90 and NOT one of the known LD-1 frames. Pooled calibration is
                        dominated by the trivial CLEAR/HIDDEN separation (CLEAR mean c_hat is
                        already ~0.99); this population asks whether `c_hat` resolves anything
                        WITHIN clean frames, which is what would catch a future LD-1-shaped
                        problem before memorised errors confirm it.
  * 10 equal-width bins over c_hat in [0, 1]. Near-empty middle bins are a FINDING, reported.

Temperature scaling is fitted on VAL and REPORTED ONLY. `T_range` / `T_none` / `T_bearing` are
not touched by this script; it measures whether calibration would help, it does not apply it.

Run:  python scripts/vision/p4_calibration.py
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import p4_smoke_p2 as p4                                          # noqa: E402
import p4_phase_c as pc                                           # noqa: E402

ERR_BAR_MM = 10.0          # == Gc1's bar. The one definition of "correct".
NEAR_M = 1.0
VF_CLEAN = 0.90
N_BINS = 10

#: The 15 LD-1 frames -- old CLEAR at vf = 1.000 with the robot's own link in front
#: (STEP22 s2.4 criterion, reproduced exactly in STEP24 s3.1). Excluded from NOMINAL-CLEAR
#: because their label is wrong, not because their prediction is.
LD1_FRAMES = (393, 602, 608, 977, 1589, 1641, 2014, 2292, 2294,
              2763, 2768, 3252, 3665, 4277, 4955)

#: The 7 FURTHER self-occluded frames STEP24 s3.2 found -- the same defect, missed by s2.4's
#: single-GT-pixel test because the occlusion is peripheral. Reported as a sensitivity, never
#: swapped into the pinned population.
LD1_EXTRA = (883, 1647, 1781, 2362, 3891, 4279, 4378)

CKPTS = {
    20260901: "p3_results/p4_smoke_p2/20260902_161605_phasec_seed20260901/phaseC_seed20260901_selected.pt",
    20260902: "p3_results/p4_smoke_p2/20260902_162126_phasec_seed20260902/phaseC_seed20260902_selected.pt",
    20260903: "p3_results/p4_smoke_p2/20260902_162647_phasec_seed20260903/phaseC_seed20260903_selected.pt",
}


# ---------------------------------------------------------------- inference
@torch.no_grad()
def predict_logits(net, idx, bs=256):
    """`predict_c`, but returning the RAW confidence logit as well -- temperature scaling is
    defined on the logit, and recovering it from a rounded `c_hat` would lose the tails."""
    net.eval()
    XYZ, LG = [], []
    Kt = torch.tensor(pc.D.K, dtype=torch.float32, device=pc.DEV)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x, d = pc.D.batch(b)
        o = net(x.to(pc.DEV), d.to(pc.DEV), Kt)
        u, v, zz = o["u"].cpu().numpy(), o["v"].cpu().numpy(), o["z"].cpu().numpy()
        XYZ.append(np.stack([pc.geometry.backproject((u[j], v[j]), zz[j], pc.D.K)
                             for j in range(len(b))]))
        LG.append(o["conf_logit"].cpu().numpy())
    return np.concatenate(XYZ), np.concatenate(LG).astype(np.float64)


def split_table(net, split):
    idx = pc.D.where(split)
    xyz, logit = predict_logits(net, idx)
    return {"idx": idx,
            "err_mm": np.linalg.norm(xyz - pc.D.PC[idx], axis=-1) * 1000.0,
            "logit": logit,
            "c_hat": 1.0 / (1.0 + np.exp(-logit)),
            "vf": pc.D.VF[idx].astype(np.float64),
            "regime": pc.D.REG[idx],
            "range_m": np.linalg.norm(pc.D.PC[idx], axis=-1)}


def population(tab, kind):
    """POOLED or NOMINAL-CLEAR mask over one split's table."""
    m = tab["range_m"] < NEAR_M
    if kind == "clean":
        m &= (tab["vf"] >= VF_CLEAN) & ~np.isin(tab["idx"], LD1_FRAMES)
    return m


# ---------------------------------------------------------------- metrics
def reliability(c, y, n_bins=N_BINS):
    """Equal-width bins over [0, 1]; the last bin is closed so c_hat == 1.0 has a home."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        m = (c >= lo) & (c < hi) if k < n_bins - 1 else (c >= lo) & (c <= hi)
        rows.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                     "mean_c_hat": float(c[m].mean()) if m.any() else float("nan"),
                     "frac_correct": float(y[m].mean()) if m.any() else float("nan")})
    return rows


def ece(rows, n_total):
    """n-weighted mean |mean c_hat - empirical fraction| over NON-EMPTY bins."""
    if n_total == 0:
        return float("nan")
    return float(sum(r["n"] * abs(r["mean_c_hat"] - r["frac_correct"])
                     for r in rows if r["n"]) / n_total)


def auroc(score, y):
    """Rank-based AUROC with tie-averaged ranks. NaN if either class is empty."""
    y = y.astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _nll(logit, y, T):
    """Mean binary NLL of sigmoid(logit / T). `logaddexp(0, -z)` IS -log sigmoid(z), so this
    is already the NEGATIVE log-likelihood -- do not negate it again."""
    z = logit / T
    return float(np.mean(np.where(y, np.logaddexp(0.0, -z), np.logaddexp(0.0, z))))


def _check_temperature_fit():
    """Guard on the objective's SIGN and the search bracket: a perfectly calibrated synthetic
    set must return T ~ 1. A sign slip here rails the golden section at a bracket end and
    reports a temperature that makes ECE worse, which is what it did on first run."""
    rng = np.random.default_rng(0)
    p_ = rng.uniform(0.01, 0.99, 20_000)
    y_ = rng.random(20_000) < p_
    T = fit_temperature(np.log(p_ / (1 - p_)), y_)
    assert abs(T - 1.0) < 0.05, f"temperature fit is broken: calibrated synth gave T={T}"
    T2 = fit_temperature(np.log(p_ / (1 - p_)) * 3.0, y_)      # 3x overconfident -> T ~ 3
    assert abs(T2 - 3.0) < 0.20, f"temperature fit is broken: 3x-overconfident gave T={T2}"


def fit_temperature(logit, y, lo=0.01, hi=100.0):
    """Golden-section on log T. Deterministic, no optimiser state, no SciPy."""
    if len(y) == 0 or y.all() or not y.any():
        return float("nan")
    a, b = math.log(lo), math.log(hi)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(200):
        if _nll(logit, y, math.exp(c)) < _nll(logit, y, math.exp(d)):
            b, d = d, c
            c = b - gr * (b - a)
        else:
            a, c = c, d
            d = a + gr * (b - a)
    return float(math.exp(0.5 * (a + b)))


# ---------------------------------------------------------------- report
def fmt_reliability(rows, n):
    L = ["| bin | n | mean c_hat | frac correct | gap |", "|---|---|---|---|---|"]
    for r in rows:
        if r["n"] == 0:
            L.append(f"| [{r['lo']:.1f}, {r['hi']:.1f}) | 0 | -- | -- | -- |")
        else:
            L.append(f"| [{r['lo']:.1f}, {r['hi']:.1f}) | {r['n']} | {r['mean_c_hat']:.4f} | "
                     f"{r['frac_correct']:.4f} | {r['mean_c_hat'] - r['frac_correct']:+.4f} |")
    L.append(f"| **total** | **{n}** | | | |")
    return L


def main():
    P = argparse.ArgumentParser(description=__doc__)
    P.add_argument("--data", default="p3_results/p4_pilot_5k/isaac_smoke.npz")
    P.add_argument("--out-root", default="p3_results/p4_smoke_p2")
    P.add_argument("--launch-id", default="")
    args = P.parse_args()

    lid = args.launch_id or f"{datetime.now():%Y%m%d_%H%M%S}_phasecalib"
    out = Path(args.out_root) / lid
    assert not out.exists(), out
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    _check_temperature_fit()

    pc.D = p4.Data(args.data)
    pc.D.VF = pc.D.z["visible_fraction"].astype(np.float32)
    pc.D.INFR = pc.D.z["in_frustum"].astype(bool)
    p4.D = pc.D
    (out / "config.json").write_text(json.dumps(
        {"launch_id": lid, "args": vars(args), "git_head": p4.git_head(), "device": pc.DEV,
         "host": socket.gethostname(), "torch": torch.__version__,
         "err_bar_mm": ERR_BAR_MM, "near_m": NEAR_M, "vf_clean": VF_CLEAN, "n_bins": N_BINS,
         "ld1_frames": list(LD1_FRAMES), "ld1_extra_step24": list(LD1_EXTRA),
         "note": "REPORT ONLY -- no threshold, no checkpoint and no label is modified here.",
         "started": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"[calib] {out}  device {pc.DEV}  git {p4.git_head()}")

    summary, L = {}, [
        "# P4 Phase C -- post-hoc calibration of `c_hat` (REPORT ONLY, nothing applied)", "",
        f"`correct` = 3-D error <= {ERR_BAR_MM:.0f} mm, the same definition Gc1 uses. "
        f"Populations are the TEST split at range < {NEAR_M:.1f} m: **POOLED** (all regimes, "
        f"Gc1's own population) and **NOMINAL-CLEAR** (`vf` >= {VF_CLEAN:.2f}, the "
        f"{len(LD1_FRAMES)} known LD-1 frames removed). {N_BINS} equal-width bins.", ""]

    for seed, ck in CKPTS.items():
        net = pc.make_net_c(offset="ray").to(pc.DEV)
        net.load_state_dict(torch.load(ck, map_location=pc.DEV))
        tabs = {s: split_table(net, s) for s in ("val", "test", "train", "ood")}
        summary[seed] = {}
        L += [f"## seed {seed}", ""]

        for kind, label in (("pooled", "POOLED"), ("clean", "NOMINAL-CLEAR")):
            te, va = tabs["test"], tabs["val"]
            mt, mv = population(te, kind), population(va, kind)
            c, y = te["c_hat"][mt], te["err_mm"][mt] <= ERR_BAR_MM
            rows = reliability(c, y)
            e, a = ece(rows, int(mt.sum())), auroc(c, y)

            T = fit_temperature(va["logit"][mv], va["err_mm"][mv] <= ERR_BAR_MM)
            c_T = 1.0 / (1.0 + np.exp(-te["logit"][mt] / T)) if np.isfinite(T) else c
            rows_T = reliability(c_T, y)
            e_T = ece(rows_T, int(mt.sum()))

            summary[seed][kind] = {
                "n_test": int(mt.sum()), "n_correct": int(y.sum()), "frac_correct": float(y.mean()),
                "reliability": rows, "ECE": e, "AUROC": a,
                "n_val_fit": int(mv.sum()), "T_fitted_on_val": T,
                "ECE_after_T": e_T, "reliability_after_T": rows_T,
                "n_nonempty_bins": int(sum(1 for r in rows if r["n"])),
                "n_in_outer_bins": int(sum(r["n"] for r in rows if r["lo"] < 0.1 or r["lo"] >= 0.9)),
            }
            L += [f"### {label} -- n = {int(mt.sum())}, correct {int(y.sum())} "
                  f"({100*float(y.mean()):.1f} %)", ""]
            L += fmt_reliability(rows, int(mt.sum()))
            L += ["", f"**ECE {e:.4f} · AUROC {a:.4f}** · non-empty bins "
                  f"{summary[seed][kind]['n_nonempty_bins']}/{N_BINS} · "
                  f"{summary[seed][kind]['n_in_outer_bins']}/{int(mt.sum())} frames "
                  f"({100*summary[seed][kind]['n_in_outer_bins']/max(int(mt.sum()),1):.1f} %) "
                  f"sit in the two outer bins", "",
                  f"Temperature fitted on VAL (n {int(mv.sum())}, bracket [0.01, 100]): "
                  f"**T = {T:.4f}** -> "
                  f"TEST ECE {e:.4f} -> **{e_T:.4f}** "
                  f"({'improves' if e_T < e else 'does not improve'}). REPORT ONLY.", ""]

        # ---- LD-1 cross-reference, all splits, using each frame's own split table
        L += ["### LD-1 frames -- where they land", "",
              "| frame | split | vf(label) | 3-D err mm | c_hat | bin | correct |",
              "|---|---|---|---|---|---|---|"]
        ld1_rows = []
        for fr in LD1_FRAMES + LD1_EXTRA:
            sp = str(pc.D.SPLIT[fr])
            if sp not in tabs:
                continue
            t = tabs[sp]
            j = int(np.nonzero(t["idx"] == fr)[0][0])
            cc, ee = float(t["c_hat"][j]), float(t["err_mm"][j])
            b = min(int(cc * N_BINS), N_BINS - 1)
            tag = "" if fr in LD1_FRAMES else " *"
            ld1_rows.append({"frame": fr, "split": sp, "vf": float(t["vf"][j]), "err_mm": ee,
                             "c_hat": cc, "bin": b, "correct": bool(ee <= ERR_BAR_MM),
                             "step24_extra": fr in LD1_EXTRA})
            L.append(f"| {fr}{tag} | {sp} | {float(t['vf'][j]):.3f} | {ee:.1f} | {cc:.4f} | "
                     f"[{b/10:.1f}, {(b+1)/10:.1f}) | {'yes' if ee <= ERR_BAR_MM else 'NO'} |")
        L += ["", "`*` = one of the 7 further self-occluded frames STEP24 found; NOT in the "
              "pinned 15 and NOT excluded from NOMINAL-CLEAR above.", ""]
        summary[seed]["ld1"] = ld1_rows

    wall = time.perf_counter() - t0
    L += [f"", f"Wall-clock {wall:.1f} s (inference on 3 saved checkpoints + arithmetic; "
          f"device {pc.DEV}). No training, no new data, no threshold changed."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(L))
    print(f"\n[done] {out}  wall {wall:.1f} s")


if __name__ == "__main__":
    main()
