#!/usr/bin/env python3
"""P4 PHASE C -- the output contract: confidence on the adopted head, HIDDEN frames in training.

    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_phase_c.py --phase step0
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_phase_c.py --phase c       --seed N
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_phase_c.py --phase control --seed N
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_phase_c.py --phase report    --runs DIR...
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_phase_c.py --phase spotcheck --runs DIR...

Successor to `p4_smoke_p2.py` (STEP20/21), which is IMPORTED here rather than copied: the
backbone, the geometric head, the D1a reduction, the D1c ray offset, the three equivalence
asserts and `Data` all come from that module, so there is exactly ONE implementation of the
adopted route and a change to it cannot silently diverge between the two scripts.

DECISIONS (task text, echoed verbatim):
  section 4.3 HEAD DECISION -- CLOSED. Geometric head under D1a+D1b+D1c adopted;
  direct-MSE-XYZ the recorded rejected alternative (STEP21 section 4, pre-registered
  rule met). Not reopened.

  OUTPUT CONTRACT OC-1 (spec addition; route unchanged): the student emits
  (1) bearing, always, from the keypoint; (2) range with confidence c_hat;
  (3) a no-target state. Bearing steers the searcher in every regime (via the
  FRESH/HOLD/PRIOR gate, keyed on T_bearing); range is consumed by the reacher
  ONLY when c_hat >= T_range; c_hat < T_none means explore.

  D2 -- confidence head:
  D2a target = raw visible_fraction from the npz (NOT the section 4.4 table's 1.0/0.0
       -- they differ on 30 train frames; state it). Loss = section 4.4 term 5,
       L_conf = BCE(conf, vf), weight 1.0 as section 4.4 states.
  D2b = the spec's EXISTING head_sc logit (GlobalAvgPool(128) -> MLP(128->128->2)
       -> [z_learned_raw, confidence_logit]), which HeadGeom already computes and
       discards. ZERO new parameters; 406,861 byte-identical to Phase B. No
       separate MLP.
  D2c thresholds: T_range = 0.90 (== "predicted CLEAR": PARTIAL vf <= 0.90 by
       the contract's tau_hi), T_none = 0.10, T_bearing = 0.15. All reported as
       sweeps, none tuned here. PRE-REGISTERED EXPECTATION (STEP22 section 2.5): route
       correctness has a cliff at vf 0.5-0.75, not at 0.9 -- the sweep will show
       T_range conservative by one bin. Expected, not a discovery.
  D2d HIDDEN frames TRAIN: L_conf on all 3,590 train frames; position/keypoint/
       heat terms MASKED BY ROW INDEXING (wgt > 0), never by weight
       multiplication -- 98 train HIDDEN frames carry NaN uv_star BY DESIGN and
       NaN*0 = NaN kills the batch. Do NOT nan_to_num the labels. Same masking
       in the control run.

  LD-1 (filed, not fixed here): the visibility label counts scene occluders only,
  not the robot's own links -- 15 CLEAR pilot frames (0.5%) have the target
  behind the arm at 4-28 cm with vf = 1.0; test frame 2014 is a false claim by
  construction (>200 mm on all Phase B runs). Fix belongs to the label generator
  before the main set. Phase C proceeds with it inside Gc1's budget.

  DEPLOYMENT ENVELOPE: target < 1.0 m at deployment. Pilot spans 0.29-2.58 m,
  not regenerated. EVERY metric reported twice: aggregate, and GT range < 1.0 m.
  Gates judged on < 1.0 m; aggregate is context. Range bins [0.25,.5) [.5,.75)
  [.75,1.0) [1.0,2.6) for CLEAR error and PARTIAL bearing. Range histogram
  already in STEP22 section 2.1 -- cite, don't recompute.

STANDING RULES: STEP21 section 6 (per-launch directories, equivalence asserts, one-axis
controls), plus -- a 3-run min-max band is NOT a tolerance; the only admissible 3-run
test is NON-OVERLAPPING RANGES (STEP19 section 4 rule).

THE ONE-AXIS CHAIN, one axis per link:
  Phase B (STEP21)  = 2,640 position-loss frames, no L_conf
  control (here)    = + 950 HIDDEN frames in the batch stream, row-indexed masking
  Phase C (here)    = + L_conf trained on the existing logit
A Gc2 failure is therefore attributable: if the control moves too, it is the HIDDEN
frames; if only Phase C moves, it is L_conf.

PRE-REGISTERED BEFORE PHASE C:
  * L_conf starts at ~0.69 (BCE at logit 0) against position terms ~1e-3 at the Phase B
    plateau -- it will be the largest term on the shared backbone by ~2 orders. Same
    caveat class as L_heat's 97.5% dominance (D1 block); Gc2 is its monitor, the control
    run its attribution. NOT rebalanced here.
  * Gc1's ceiling under a PERFECT confidence oracle is 0.988-0.992 (STEP22 section 2.3),
    spent by the POSITION head's tail, which the confidence head cannot act on. Frame
    2014 is a certain false claim (LD-1).
  * Route correctness vs vf has its cliff at 0.5-0.75, not at 0.90 (STEP22 section 2.5).

WHAT IS NOT CHANGED: the route (no mask head, no sphere fit), section 4.4's other weights,
LD-1's label fix, the thresholds, the checkpoint-selection rule (best val CLEAR 3-D median).
"""
from __future__ import annotations

import argparse, importlib.util, json, socket, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# --- the canonical adopted route, IMPORTED not copied -------------------------------------
_SPEC = importlib.util.spec_from_file_location(
    "p4_smoke_p2", str(Path(__file__).resolve().parent / "p4_smoke_p2.py"))
p4 = importlib.util.module_from_spec(_SPEC)
sys.modules["p4_smoke_p2"] = p4
_SPEC.loader.exec_module(p4)

sys.path.insert(0, "src")
from isaac_so_arm101.perception import geometry  # noqa: E402

DEV = p4.DEV
T_RANGE, T_NONE, T_BEARING = 0.90, 0.10, 0.15          # D2c, reported as sweeps, never tuned
BEARING_BAR_DEG = 5.0                                   # Gc3, report-only
ERR_BAR_MM = 10.0                                       # Gc1
SPEC_BUDGET_MM = 20.0                                   # section 4.5 deployment bias budget
NEAR_M = 1.0                                            # deployment envelope
VF_BINS = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 0.9001)]
RANGE_BINS = [(0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 2.6)]
REGIMES = ["CLEAR", "PARTIAL", "HIDDEN"]

# Phase B head (b) reference, < 1.0 m CLEAR test, three runs (STEP22 section 2.2)
PHASE_B_NEAR_MED = [1.47, 1.54, 1.63]
PHASE_B_NEAR_P95 = [5.11, 5.26, 5.71]
PHASE_B_SEED_02_CKPT = ("p3_results/p4_smoke_p2/20260902_115529_phaseb_headb_seed20260902/"
                        "phaseB_headb_seed20260902_selected.pt")

DEC_TEXT = __doc__[__doc__.index("DECISIONS (task text"):__doc__.index("STANDING RULES")]
D = None


# ---------------------------------------------------------------- D2b: the existing logit
class HeadGeomConf(p4.HeadGeom):
    """D2b -- the spec's EXISTING `head_sc` logit, now RETURNED.

    `HeadGeom.forward` computes `self.sc(GAP(f))` and unbinds it into
    `[z_learned_raw, confidence_logit]`, then DISCARDS the second ("conf unused: L_conf out
    of scope"). This subclass re-reads the same `self.sc` module. ZERO new parameters, the
    module list is unchanged, and a Phase B state_dict loads into it unmodified -- which is
    what `--phase step0` relies on.
    """

    def forward(self, f, depth, valid, K):
        o = super().forward(f, depth, valid, K)
        o["conf_logit"] = self.sc(f.mean((2, 3)))[:, 1]
        return o


def make_net_c(offset="ray"):
    return p4.Net(HeadGeomConf(reduction="core_percentile", offset=offset))


# ---------------------------------------------------------------- D2d: row-indexed masking
def loss_geom_conf(o, pc, uv, wgt, vf, Kt, *, train_conf=True):
    """section 4.4, with D2d's masking.

    IDENTICAL to `p4_smoke_p2.loss_geom` on any batch with no HIDDEN row (asserted by
    `check_loss_equivalence`), except that the position/keypoint/heat terms are gathered by
    ROW INDEX rather than multiplied by a zero weight. That is not cosmetic: 98 of the 950
    train HIDDEN frames carry NaN `uv_star` deliberately (`labels.py::regression_target`),
    and NaN * 0 = NaN would poison L_kp, the Gaussian target and L_heat for the whole batch.
    `check_nan_tripwire` demonstrates both halves.

    L_conf is section 4.4 term 5 at its stated weight 1.0, over ALL rows including HIDDEN.
    """
    rows = torch.nonzero(wgt > 0, as_tuple=True)[0]
    wn = wgt.sum().clamp(min=1e-6)
    w, u, v = wgt[rows], o["u"][rows], o["v"][rows]
    z, uvr, pcr = o["z"][rows], uv[rows], pc[rows]
    p = p4.backproject_t(u, v, z, Kt)
    L_pos = (F.huber_loss(p, pcr, reduction="none", delta=p4.DELTA).sum(-1) * w).sum() / wn
    L_z = (F.huber_loss(z, pcr[:, 2], reduction="none", delta=p4.DELTA) * w).sum() / wn
    L_kp = (((u - uvr[:, 0]).abs() + (v - uvr[:, 1]).abs()) / D.W * w).sum() / wn
    tgt = p4.gauss_target(uvr, *o["logit"].shape[-2:])
    L_h = F.binary_cross_entropy_with_logits(o["logit"][rows].squeeze(1), tgt,
                                             reduction="none").mean((1, 2))
    L_h = (L_h * w).sum() / wn
    L_conf = F.binary_cross_entropy_with_logits(o["conf_logit"], vf, reduction="mean")
    L = L_pos + L_z + L_kp + 0.1 * L_h + (L_conf if train_conf else 0.0)
    return L, {"L_pos": float(L_pos), "L_z": float(L_z), "L_kp": float(L_kp),
               "L_heat": float(L_h), "L_conf": float(L_conf), "n_pos_rows": int(len(rows))}


def check_loss_equivalence(n_draws=3):
    """On a HIDDEN-free batch, D2d's row-indexed loss == `p4_smoke_p2.loss_geom` (Phase B)."""
    net = make_net_c(offset="ray").to(DEV)
    idx = D.where("train", weighted=True)                  # CLEAR + PARTIAL only, no NaN
    rg = np.random.default_rng(7)
    Kt = torch.tensor(D.K, dtype=torch.float32, device=DEV)
    worst = 0.0
    for _ in range(n_draws):
        b = rg.choice(idx, 32, replace=False)
        x, d = D.batch(b)
        o = net(x.to(DEV), d.to(DEV), Kt)
        pc = torch.from_numpy(D.PC[b]).to(DEV)
        uv = torch.from_numpy(D.UV[b]).to(DEV)
        wg = torch.from_numpy(D.PW[b]).to(DEV)
        vf = torch.from_numpy(D.VF[b]).to(DEV)
        a, _ = p4.loss_geom(o, pc, uv, wg, Kt)
        c, _ = loss_geom_conf(o, pc, uv, wg, vf, Kt, train_conf=False)
        worst = max(worst, abs(float(a) - float(c)) / max(1.0, abs(float(a))))
    assert worst < 1e-6, worst
    print(f"[check] D2d row-indexed loss == p4_smoke_p2.loss_geom on HIDDEN-free batches "
          f"({n_draws} draws of 32, worst relative diff {worst:.2e})")


def check_nan_tripwire():
    """The pin, demonstrated: a NaN-uv HIDDEN row makes Phase B's loss NaN and D2d's finite."""
    nan_rows = np.nonzero((D.SPLIT == "train") & (D.REG == 2) & ~np.isfinite(D.UV).all(1))[0]
    # The COUNT is a property of the dataset, not of the pin (the LD-1 pilot has 98). What the
    # tripwire demonstrates is the behaviour of the two losses on such a row, so the assert is on
    # the row existing at all -- a set with none would make the demonstration vacuous, silently.
    assert len(nan_rows) > 0, "no NaN-uv HIDDEN train row: the tripwire cannot be demonstrated"
    b = np.concatenate([D.where("train", regime=0)[:31], nan_rows[:1]])
    net = make_net_c(offset="ray").to(DEV)
    Kt = torch.tensor(D.K, dtype=torch.float32, device=DEV)
    x, d = D.batch(b)
    o = net(x.to(DEV), d.to(DEV), Kt)
    pc = torch.from_numpy(D.PC[b]).to(DEV)
    uv = torch.from_numpy(D.UV[b]).to(DEV)
    wg = torch.from_numpy(D.PW[b]).to(DEV)
    vf = torch.from_numpy(D.VF[b]).to(DEV)
    a, _ = p4.loss_geom(o, pc, uv, wg, Kt)                 # weight-multiplied: NaN * 0
    c, _ = loss_geom_conf(o, pc, uv, wg, vf, Kt)           # D2d: row-indexed
    assert not np.isfinite(float(a)), float(a)
    assert np.isfinite(float(c)), float(c)
    print(f"[check] NaN tripwire: {len(nan_rows)} train HIDDEN rows carry NaN uv_star; weight-multiplied "
          f"loss = {float(a)} (NaN, as pinned), D2d row-indexed loss = {float(c):.4f} (finite)")


def check_zero_params_added():
    a = sum(p.numel() for p in p4.make_net("b", offset="ray").parameters())
    b = sum(p.numel() for p in make_net_c(offset="ray").parameters())
    assert a == b == 406861, (a, b)
    sd_b = p4.make_net("b", offset="ray").state_dict().keys()
    assert set(sd_b) == set(make_net_c(offset="ray").state_dict().keys())
    print(f"[check] D2b adds ZERO parameters: Phase B {a:,} == Phase C {b:,}, state_dict keys identical")


# ---------------------------------------------------------------- metrics
@torch.no_grad()
def predict_c(net, idx, bs=128):
    """3-D point through the CANONICAL backprojection, plus c_hat and the raw keypoint."""
    net.eval()
    XYZ, C, U, V = [], [], [], []
    Kt = torch.tensor(D.K, dtype=torch.float32, device=DEV)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x, d = D.batch(b)
        o = net(x.to(DEV), d.to(DEV), Kt)
        u, v, zz = (o["u"].cpu().numpy(), o["v"].cpu().numpy(), o["z"].cpu().numpy())
        XYZ.append(np.stack([geometry.backproject((u[j], v[j]), zz[j], D.K) for j in range(len(b))]))
        C.append(torch.sigmoid(o["conf_logit"]).cpu().numpy())
        U.append(u); V.append(v)
    net.train()
    return np.concatenate(XYZ), np.concatenate(C), np.concatenate(U), np.concatenate(V)


def bearing_deg(u, v, pc_gt, K):
    """OC-1's bearing: angle between the back-projected KEYPOINT ray and the GT centre
    direction. Depends on (u, v) only, never on z, so it is defined wherever
    `point_cam_star` is -- i.e. on every frame including the 98 with NaN `uv_star`."""
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    g = pc_gt / np.linalg.norm(pc_gt, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((d * g).sum(-1), -1.0, 1.0)))


def frame_table(net, idx):
    """Per-frame arrays for one split -- everything the report phase needs, no net required."""
    xyz, c, u, v = predict_c(net, idx)
    return {"idx": idx.tolist(),
            "err_mm": (np.linalg.norm(xyz - D.PC[idx], axis=-1) * 1000.0).tolist(),
            "c_hat": c.tolist(),
            "bearing_deg": bearing_deg(u, v, D.PC[idx], D.K).tolist(),
            "u": u.tolist(), "v": v.tolist(),
            "regime": D.REG[idx].tolist(), "vf": D.VF[idx].tolist(),
            "in_frustum": D.INFR[idx].tolist(),
            "range_m": np.linalg.norm(D.PC[idx], axis=-1).tolist()}


def _arr(fr):
    return {k: np.asarray(v) for k, v in fr.items()}


def med_p95(e):
    return ({"n": int(len(e)), "med": float(np.median(e)), "p95": float(np.percentile(e, 95))}
            if len(e) else {"n": 0, "med": float("nan"), "p95": float("nan")})


def gate_metrics(fr):
    """Gc1 / Gc2 / Gc3 and every report-only number, aggregate and < 1.0 m."""
    a = _arr(fr)
    out = {}
    for scope, sel in (("aggregate", np.ones(len(a["err_mm"]), bool)), ("near", a["range_m"] < NEAR_M)):
        e, c, bg, rg, vf = (a["err_mm"][sel], a["c_hat"][sel], a["bearing_deg"][sel],
                            a["regime"][sel], a["vf"][sel])
        s = {"n": int(sel.sum()), "n_by_regime": [int((rg == k).sum()) for k in range(3)]}
        claim = c >= T_RANGE
        s["Gc1"] = {"T_range": T_RANGE, "n_claims": int(claim.sum()),
                    "precision_10mm": float((e[claim] <= ERR_BAR_MM).mean()) if claim.any() else float("nan"),
                    "n_false_10mm": int((e[claim] > ERR_BAR_MM).sum()),
                    "precision_20mm": float((e[claim] <= SPEC_BUDGET_MM).mean()) if claim.any() else float("nan"),
                    "n_false_20mm": int((e[claim] > SPEC_BUDGET_MM).sum()),
                    "false_by_regime_10mm": [int(((e > ERR_BAR_MM) & claim & (rg == k)).sum()) for k in range(3)],
                    "recall_true_clear": float((claim & (rg == 0)).sum() / max((rg == 0).sum(), 1))}
        s["Gc2"] = {"clear": med_p95(e[rg == 0])}
        s["Gc2"]["clear_by_range"] = {f"[{lo},{hi})": med_p95(e[(rg == 0) & (a["range_m"][sel] >= lo)
                                                               & (a["range_m"][sel] < hi)])
                                      for lo, hi in RANGE_BINS}
        bc = c >= T_BEARING
        s["Gc3"] = {"T_bearing": T_BEARING, "n": int(bc.sum()),
                    "frac_within_5deg": float((bg[bc] <= BEARING_BAR_DEG).mean()) if bc.any() else float("nan")}
        s["Gc3"]["curve"] = [{"T": float(t), "n": int((c >= t).sum()),
                              "frac_within_5deg": float((bg[c >= t] <= BEARING_BAR_DEG).mean())
                              if (c >= t).any() else float("nan")}
                             for t in [0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 0.90]]
        s["no_target"] = {"T_none": T_NONE,
                          "n_predicted_none": int((c < T_NONE).sum()),
                          "precision": float((rg[c < T_NONE] == 2).mean()) if (c < T_NONE).any() else float("nan"),
                          "recall_on_hidden": float((c[rg == 2] < T_NONE).mean()) if (rg == 2).any() else float("nan"),
                          "false_high_conf_on_hidden": float((c[rg == 2] >= T_RANGE).mean()) if (rg == 2).any() else float("nan")}
        s["range_curve"] = [{"T": float(t), "n_claims": int((c >= t).sum()),
                             "precision_10mm": float((e[c >= t] <= ERR_BAR_MM).mean()) if (c >= t).any() else float("nan"),
                             "recall_true_clear": float(((c >= t) & (rg == 0)).sum() / max((rg == 0).sum(), 1))}
                            for t in [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99]]
        s["mean_c_hat"] = [float(c[rg == k].mean()) if (rg == k).any() else float("nan") for k in range(3)]
        s["partial_bearing_by_vf"] = {f"[{lo},{hi})": med_p95(bg[(rg == 1) & (vf >= lo) & (vf < hi)])
                                      for lo, hi in VF_BINS}
        s["clear_bearing"] = med_p95(bg[rg == 0])
        out[scope] = s
    return out


# ---------------------------------------------------------------- train
def train_c(idx, val_idx, args, tag, *, train_conf):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    net = make_net_c(offset=args.offset).to(DEV)
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    Kt = torch.tensor(D.K, dtype=torch.float32, device=DEV)
    rg = np.random.default_rng(args.seed)
    curve, val_curve = [], []
    best = {"val_med": float("inf"), "step": None, "state": None}
    best_gate = {"prec": -1.0, "step": None, "state": None}
    t_train, t0 = 0.0, time.perf_counter()
    for s in range(args.steps):
        ts = time.perf_counter()
        b = rg.choice(idx, size=min(args.batch, len(idx)), replace=len(idx) < args.batch)
        x, d = D.batch(b)
        o = net(x.to(DEV), d.to(DEV), Kt)
        L, parts = loss_geom_conf(o, torch.from_numpy(D.PC[b]).to(DEV),
                                  torch.from_numpy(D.UV[b]).to(DEV),
                                  torch.from_numpy(D.PW[b]).to(DEV),
                                  torch.from_numpy(D.VF[b]).to(DEV), Kt, train_conf=train_conf)
        assert torch.isfinite(L), f"non-finite loss at step {s}: {parts}"
        opt.zero_grad(set_to_none=True); L.backward(); opt.step()
        if DEV == "cuda": torch.cuda.synchronize()
        t_train += time.perf_counter() - ts
        last = (s == args.steps - 1)
        if s % 100 == 0 or last:
            sub = D.where("train", regime=0)[:256]
            e = p4.err_mm(predict_c(net, sub)[0], sub)
            curve.append({"step": s, "loss": float(L), "train_med_mm": float(np.median(e)), **parts})
            print(f"  [{tag}] step {s:>5}  loss {float(L):9.5f}  L_conf {parts['L_conf']:7.4f}  "
                  f"train med {np.median(e):8.3f} mm", flush=True)
        if (s + 1) % args.eval_every == 0 or last:
            fr = frame_table(net, val_idx)
            a = _arr(fr)
            ce = a["err_mm"][a["regime"] == 0]
            vm, vp = float(np.median(ce)), float(np.percentile(ce, 95))
            g = gate_metrics(fr)["near"]["Gc1"]
            gp = g["precision_10mm"]
            val_curve.append({"step": s + 1, "val_clear_med_mm": vm, "val_clear_p95_mm": vp,
                              "val_near_Gc1_precision": gp, "val_near_n_claims": g["n_claims"]})
            if vm < best["val_med"]:                       # SELECTION RULE UNCHANGED
                best = {"val_med": vm, "step": s + 1,
                        "state": {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}}
            if np.isfinite(gp) and gp > best_gate["prec"]:  # context only, ALSO val-selected
                best_gate = {"prec": float(gp), "step": s + 1,
                             "state": {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}}
            print(f"  [{tag}] step {s + 1:>5}  VAL CLEAR med {vm:8.3f}  p95 {vp:8.3f} mm   "
                  f"val<1m Gc1 {gp:.4f} on {g['n_claims']:3d} claims"
                  f"{'   <- best val' if best['step'] == s + 1 else ''}", flush=True)
    wall = time.perf_counter() - t0
    log = {"params": n_par, "wall_s": wall, "steps": args.steps, "lr": args.lr, "batch": args.batch,
           "seed": args.seed, "train_conf": train_conf, "n_train_frames": int(len(idx)),
           "step_ms_train_only": 1000 * t_train / args.steps, "step_ms_incl_eval": 1000 * wall / args.steps,
           "curve": curve, "val_curve": val_curve,
           "selected_step": best["step"], "selected_val_clear_med_mm": best["val_med"],
           "best_gate_step_valselected": best_gate["step"], "best_gate_val_precision": best_gate["prec"]}
    return net, log, best["state"], best_gate["state"]


# ---------------------------------------------------------------- launch bookkeeping
def open_launch(args):
    lid = args.launch_id or (f"{datetime.now():%Y%m%d_%H%M%S}_phase{args.phase}" +
                             (f"_seed{args.seed}" if args.phase in ("c", "control") else ""))
    out = Path(args.out_root) / lid
    assert not out.exists(), f"launch dir exists, refusing to share it: {out}"
    out.mkdir(parents=True)
    cfg = {"launch_id": lid, "phase": args.phase, "args": vars(args), "git_head": p4.git_head(),
           "host": socket.gethostname(), "device": DEV, "torch": torch.__version__,
           "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
           "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
           "optimizer": "Adam, constant LR, no schedule, no warmup, no augmentation",
           "reduction": "core_percentile", "core_radius_px": p4.CORE_R_PX,
           "core_percentile": p4.CORE_PCT, "offset": args.offset, "r_offset_m": p4.R_OFFSET,
           "huber_delta_m": p4.DELTA,
           "thresholds": {"T_range": T_RANGE, "T_none": T_NONE, "T_bearing": T_BEARING},
           "checkpoint_selection": "best VAL CLEAR 3-D median, every --eval-every steps; gates "
                                   "reported at that step; best-gate step is ALSO val-selected "
                                   "and is context only",
           "phase_b_reference_near_clear_test": {"med": PHASE_B_NEAR_MED, "p95": PHASE_B_NEAR_P95},
           "D1": p4.D1_TEXT, "DECISIONS": DEC_TEXT,
           "started": datetime.now().isoformat(timespec="seconds")}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[launch] {out}")
    return out, cfg


# ---------------------------------------------------------------- phase: step 0
def phase_step0(args, out):
    """FREE MEASUREMENT: what the searcher will have to steer by, BEFORE L_conf exists."""
    net = make_net_c(offset=args.offset).to(DEV)
    net.load_state_dict(torch.load(PHASE_B_SEED_02_CKPT, map_location=DEV))
    net.eval()
    print(f"\nSTEP 0 -- Phase B head (b) seed 20260902, {PHASE_B_SEED_02_CKPT}")
    print("c_hat from this checkpoint is an UNTRAINED logit (Phase B never trained it); "
          "reported for the record only, NOT to be read as a confidence.\n")
    res = {"checkpoint": PHASE_B_SEED_02_CKPT, "splits": {}}
    pooled = {}
    for sp in ("train", "val", "test", "ood"):
        fr = frame_table(net, D.where(sp))
        res["splits"][sp] = fr
        for k, v in fr.items():
            pooled.setdefault(k, []).extend(v)
    res["pooled"] = pooled
    lines = ["# STEP 0 -- bearing error of the Phase B keypoint (deg), seed 20260902", "",
             "Bearing = angle between the back-projected keypoint ray and the GT centre direction "
             "from `point_cam_star`. Defined on every frame (it never touches `uv_star`, so the 98 "
             "NaN-label frames are included).", ""]

    def block(a, title):
        L = [f"## {title}", ""]
        for scope, sel in (("aggregate", np.ones(len(a["regime"]), bool)), ("< 1.0 m", a["range_m"] < NEAR_M)):
            bg, rg, vf, infr = a["bearing_deg"][sel], a["regime"][sel], a["vf"][sel], a["in_frustum"][sel]
            L += [f"**{scope}**", "", "| population | n | median deg | p95 deg |", "|---|---|---|---|"]
            c = med_p95(bg[rg == 0]); L.append(f"| CLEAR (reference) | {c['n']} | {c['med']:.3f} | {c['p95']:.3f} |")
            for lo, hi in VF_BINS:
                m = (rg == 1) & (vf >= lo) & (vf < hi); s = med_p95(bg[m])
                L.append(f"| PARTIAL vf [{lo:.2f},{hi:.2f}) | {s['n']} | {s['med']:.3f} | {s['p95']:.3f} |")
            s = med_p95(bg[rg == 1]); L.append(f"| PARTIAL all | {s['n']} | {s['med']:.3f} | {s['p95']:.3f} |")
            for nm, m in (("HIDDEN in-frustum", (rg == 2) & infr), ("HIDDEN out-of-frustum", (rg == 2) & ~infr)):
                s = med_p95(bg[m]); L.append(f"| {nm} | {s['n']} | {s['med']:.3f} | {s['p95']:.3f} |")
            L.append("")
        return L

    lines += block(_arr({k: np.asarray(v) for k, v in pooled.items()}), "Pooled over all four splits")
    lines += block(_arr(res["splits"]["test"]), "Test split only")
    a = _arr(res["splits"]["test"])
    lines += ["## Test CLEAR bearing by range bin", "", "| range m | n | median deg | p95 deg |", "|---|---|---|---|"]
    for lo, hi in RANGE_BINS:
        m = (a["regime"] == 0) & (a["range_m"] >= lo) & (a["range_m"] < hi); s = med_p95(a["bearing_deg"][m])
        lines.append(f"| [{lo},{hi}) | {s['n']} | {s['med']:.3f} | {s['p95']:.3f} |")
    lines += ["", "## Test PARTIAL bearing by range bin", "", "| range m | n | median deg | p95 deg |", "|---|---|---|---|"]
    for lo, hi in RANGE_BINS:
        m = (a["regime"] == 1) & (a["range_m"] >= lo) & (a["range_m"] < hi); s = med_p95(a["bearing_deg"][m])
        lines.append(f"| [{lo},{hi}) | {s['n']} | {s['med']:.3f} | {s['p95']:.3f} |")
    (out / "step0.md").write_text("\n".join(lines) + "\n")
    (out / "step0.json").write_text(json.dumps(res, indent=2))
    print("\n".join(lines))


# ---------------------------------------------------------------- phase: c / control
def _run_training(args, out, *, train_conf):
    idx = D.where("train")                                  # D2d: ALL train frames (the LD-1 pilot's 3,590)
    val_idx = D.where("val")                                # all val frames: c_hat needs HIDDEN too
    # D2d's point is that NO frame is dropped: train == every train row of the loaded set, val ==
    # every val row. The pilot's counts (3,590 / 440) are a property of that set, not of the pin.
    assert len(idx) == int((D.SPLIT == "train").sum()) and len(val_idx) == int((D.SPLIT == "val").sum()), (len(idx), len(val_idx))
    assert len(idx) > 0 and len(val_idx) > 0, (len(idx), len(val_idx))
    n_hidden = int((D.REG[idx] == 2).sum())
    label = "PHASE C (L_conf TRAINED)" if train_conf else "CONTROL (HIDDEN frames, L_conf NOT trained)"
    print(f"\n{label} -- seed {args.seed}: {len(idx)} train frames "
          f"({int((D.REG[idx] == 0).sum())} CLEAR + {int((D.REG[idx] == 1).sum())} PARTIAL + "
          f"{n_hidden} HIDDEN), {args.steps} steps, LR {args.lr}, batch {args.batch}\n")
    tag = f"phase-{'c' if train_conf else 'ctl'} s{args.seed}"
    net, log, best_state, best_gate_state = train_c(idx, val_idx, args, tag, train_conf=train_conf)
    log["frames_final_step"] = {sp: frame_table(net, D.where(sp)) for sp in ("test",)}
    net.load_state_dict(best_state)
    log["frames"] = {sp: frame_table(net, D.where(sp)) for sp in ("val", "test", "ood")}
    log["gates"] = {sp: gate_metrics(log["frames"][sp]) for sp in ("val", "test", "ood")}
    if best_gate_state is not None:
        n2 = make_net_c(offset=args.offset).to(DEV); n2.load_state_dict(best_gate_state)
        log["gates_at_best_gate_step_valselected"] = gate_metrics(frame_table(n2, D.where("test")))
    for scope in ("aggregate", "near"):
        t = log["gates"]["test"][scope]["Gc2"]["clear"]; o_ = log["gates"]["ood"][scope]["Gc2"]["clear"]
        log.setdefault("ood_over_test", {})[scope] = {"med": o_["med"] / t["med"], "p95": o_["p95"] / t["p95"]}
    log["budget_binding"] = (log["selected_step"] == args.steps)
    torch.save(best_state, out / f"phase{'C' if train_conf else 'CTL'}_seed{args.seed}_selected.pt")
    (out / "result.json").write_text(json.dumps({"phase": args.phase, **log}, indent=2))
    g = log["gates"]["test"]["near"]
    print(f"\n  [{tag}] selected step {log['selected_step']}"
          f"{'  (BUDGET BINDING)' if log['budget_binding'] else ''}"
          f"   test<1m CLEAR {g['Gc2']['clear']['med']:.2f}/{g['Gc2']['clear']['p95']:.2f} mm"
          f"   Gc1 {g['Gc1']['precision_10mm']:.4f} on {g['Gc1']['n_claims']} claims")


def phase_c(args, out):
    _run_training(args, out, train_conf=True)


def phase_control(args, out):
    _run_training(args, out, train_conf=False)


# ---------------------------------------------------------------- LD-1 population
#: The 22 LD-1 frames (STEP24 sections 3.1-3.2a): old-label CLEAR at vf = 1.0 with a robot
#: link between camera and target. 15 found by STEP22's centre-pixel criterion, 7 more
#: occluded at the periphery only. (split, group). Frame index = 10 * episode + step.
LD1_FRAMES = {
    393: ("train", "step22"), 602: ("train", "step22"), 608: ("train", "step22"),
    977: ("train", "step22"), 1589: ("ood", "step22"), 1641: ("train", "step22"),
    2014: ("test", "step22"), 2292: ("train", "step22"), 2294: ("train", "step22"),
    2763: ("train", "step22"), 2768: ("train", "step22"), 3252: ("train", "step22"),
    3665: ("val", "step22"), 4277: ("val", "step22"), 4955: ("train", "step22"),
    883: ("ood", "periphery"), 1647: ("train", "periphery"), 1781: ("train", "periphery"),
    2362: ("train", "periphery"), 3891: ("train", "periphery"), 4279: ("val", "periphery"),
    4378: ("train", "periphery"),
}
#: STEP23 section 5 named these: the confidence head claimed them at c_hat 0.95-1.00 with
#: 777-913 mm error (memorised train frames), 1589 claimed at 0.9999 / 15.8 mm, 2014 the
#: test false claim that set Gc1's floor.
LD1_NAMED = (2763, 2768, 3252, 1589, 2014)


def ld1_rows(run):
    """Predict the 22 LD-1 frames with a run's val-selected checkpoint. Train frames are
    not in result.json, so this is the only way to see them."""
    net = make_net_c(offset=run.get("offset", "ray")).to(DEV)
    net.load_state_dict(torch.load(next(Path(run["dir"]).glob("phaseC_*_selected.pt")), map_location=DEV))
    frames = np.array(sorted(LD1_FRAMES))
    xyz, c, u, v = predict_c(net, frames)
    err = np.linalg.norm(xyz - D.PC[frames], axis=-1) * 1000.0
    bg = bearing_deg(u, v, D.PC[frames], D.K)
    return [{"frame": int(f), "split": LD1_FRAMES[int(f)][0], "group": LD1_FRAMES[int(f)][1],
             "vf": float(D.VF[f]), "regime": REGIMES[D.REG[f]], "in_frustum": bool(D.INFR[f]),
             "range_m": float(np.linalg.norm(D.PC[f])), "c_hat": float(c[j]),
             "claimed": bool(c[j] >= T_RANGE), "err_mm": float(err[j]), "bearing_deg": float(bg[j]),
             "named": int(f) in LD1_NAMED}
            for j, f in enumerate(frames)]


# ---------------------------------------------------------------- phase: report
def load_runs(dirs):
    runs = []
    for d in dirs:
        p = Path(d) / "result.json"
        if p.exists():
            r = json.loads(p.read_text()); r["dir"] = str(d); runs.append(r)
    return runs


def non_overlap_worse(new, ref):
    """The ONLY admissible 3-run test (STEP19 section 4): every new run worse than every old."""
    return bool(min(new) > max(ref))


def phase_report(args, out):
    runs = load_runs(args.runs)
    C = sorted([r for r in runs if r["phase"] == "c"], key=lambda r: r["seed"])
    K = sorted([r for r in runs if r["phase"] == "control"], key=lambda r: r["seed"])
    assert C, "no phase-c result.json under --runs"
    L = ["# P4 Phase C -- gates at the val-selected step (best VAL CLEAR 3-D median)", "",
         f"Gates judged on the **< 1.0 m** test population; aggregate is context. "
         f"T_range {T_RANGE}, T_none {T_NONE}, T_bearing {T_BEARING}, none tuned here.", ""]

    def gsel(r, sp="test", scope="near"):
        return r["gates"][sp][scope]

    # ---- Gc1
    L += ["## Gc1 -- precision of the range claim (PASS >= 0.98), < 1.0 m test population", "",
          "| seed | sel. step | claims | prec @10 mm | verdict | false @10 mm | of which CLEAR / PARTIAL / HIDDEN | prec @20 mm | recall (true CLEAR) |",
          "|---|---|---|---|---|---|---|---|---|"]
    gc1 = []
    for r in C:
        g = gsel(r)["Gc1"]; gc1.append(g["precision_10mm"])
        fb = g["false_by_regime_10mm"]
        L.append(f"| {r['seed']} | {r['selected_step']}{' (binding)' if r['budget_binding'] else ''} | "
                 f"{g['n_claims']} | **{g['precision_10mm']:.4f}** | "
                 f"**{'PASS' if g['precision_10mm'] >= 0.98 else 'FAIL'}** | {g['n_false_10mm']} | "
                 f"{fb[0]} / {fb[1]} / {fb[2]} | {g['precision_20mm']:.4f} | {g['recall_true_clear']:.4f} |")
    L += ["", f"Pre-registered ceiling under a PERFECT confidence oracle: **0.988-0.992** "
              f"(STEP22 section 2.3), spent by the position head's tail. Observed Gc1 min/max "
              f"**{min(gc1):.4f} / {max(gc1):.4f}**.", ""]
    L += ["**Aggregate (context, all ranges):**", "",
          "| seed | claims | prec @10 mm | false @10 mm | CLEAR / PARTIAL / HIDDEN | prec @20 mm |", "|---|---|---|---|---|---|"]
    for r in C:
        g = gsel(r, scope="aggregate")["Gc1"]; fb = g["false_by_regime_10mm"]
        L.append(f"| {r['seed']} | {g['n_claims']} | {g['precision_10mm']:.4f} | {g['n_false_10mm']} | "
                 f"{fb[0]} / {fb[1]} / {fb[2]} | {g['precision_20mm']:.4f} |")

    # ---- Gc2
    med = [gsel(r)["Gc2"]["clear"]["med"] for r in C]
    p95 = [gsel(r)["Gc2"]["clear"]["p95"] for r in C]
    kmed = [gsel(r)["Gc2"]["clear"]["med"] for r in K]
    kp95 = [gsel(r)["Gc2"]["clear"]["p95"] for r in K]
    L += ["", "## Gc2 -- no CLEAR regression, < 1.0 m test CLEAR", "",
          f"Reference (Phase B head (b), STEP22 section 2.2): median {PHASE_B_NEAR_MED}, p95 {PHASE_B_NEAR_P95}.",
          "Trigger = NON-OVERLAPPING RANGES IN THE WORSE DIRECTION. Anything short of that is "
          "*within noise, reported*.", "",
          "| run set | median mm (3 runs) | p95 mm (3 runs) | median non-overlap worse? | p95 non-overlap worse? |",
          "|---|---|---|---|---|",
          f"| Phase B (reference) | {PHASE_B_NEAR_MED} | {PHASE_B_NEAR_P95} | -- | -- |"]
    verdicts = {}
    for nm, m, p in (("control (+HIDDEN frames)", kmed, kp95), ("Phase C (+HIDDEN +L_conf)", med, p95)):
        if not m:
            continue
        vm, vp = non_overlap_worse(m, PHASE_B_NEAR_MED), non_overlap_worse(p, PHASE_B_NEAR_P95)
        verdicts[nm] = (vm, vp)
        L.append(f"| {nm} | {[round(x, 2) for x in m]} | {[round(x, 2) for x in p]} | "
                 f"**{'YES -> INVESTIGATE' if vm else 'no'}** | **{'YES -> INVESTIGATE' if vp else 'no'}** |")
    fired = any(v[0] or v[1] for v in verdicts.values())
    L += ["", f"**Gc2 verdict vs Phase B reference: {'FIRES' if fired else 'PASS -- within noise'}.**", ""]

    # ---- Gc2 against a PHASE C reference run set (STEP32 / Phase 0: the labels moved, so
    # the Phase B reference above is context only and the comparator is STEP23's Phase C).
    R = sorted([r for r in load_runs(args.gc2_ref_runs) if r["phase"] == "c"], key=lambda r: r["seed"])
    gc2_ref_verdict = None
    if R:
        rmed = [gsel(r)["Gc2"]["clear"]["med"] for r in R]
        rp95 = [gsel(r)["Gc2"]["clear"]["p95"] for r in R]
        vm, vp = non_overlap_worse(med, rmed), non_overlap_worse(p95, rp95)
        gc2_ref_verdict = {"ref_dirs": [r["dir"] for r in R], "ref_med": rmed, "ref_p95": rp95,
                           "new_med": med, "new_p95": p95, "med_worse": vm, "p95_worse": vp}
        L += ["## Gc2 vs the STEP23 Phase C reference (< 1.0 m test CLEAR; worse direction only)", "",
              "The Phase B reference no longer applies once the labels move; this is the comparator.", "",
              "| run set | median mm (per seed) | p95 mm (per seed) | n CLEAR (< 1.0 m test) |", "|---|---|---|---|",
              f"| STEP23 Phase C (reference) | {[round(x, 3) for x in rmed]} | {[round(x, 3) for x in rp95]} | "
              f"{[gsel(r)['Gc2']['clear']['n'] for r in R]} |",
              f"| this run set | {[round(x, 3) for x in med]} | {[round(x, 3) for x in p95]} | "
              f"{[gsel(r)['Gc2']['clear']['n'] for r in C]} |", "",
              f"median non-overlap worse: **{vm}**   p95 non-overlap worse: **{vp}**", "",
              f"**Gc2 verdict vs STEP23 Phase C: {'FIRES -> INVESTIGATE' if (vm or vp) else 'PASS -- within noise'}.**", ""]

    # ---- Gc1 leaks as k / N per regime, with attribution (never "zero")
    L += ["## Gc1 leaks as k / N per regime, < 1.0 m test population, with attribution", "",
          "claims = frames of that regime with c_hat >= T_range; false = claimed AND 3-D error > 10 mm. "
          "N_frames is the regime's size in the < 1.0 m test population.", "",
          "| seed | N test <1m | CLEAR claims/N_frames (false) | PARTIAL claims/N_frames (false) | HIDDEN claims/N_frames (false) |",
          "|---|---|---|---|---|"]
    leak_rows = {}
    for r in C:
        a = _arr(r["frames"]["test"]); sel = a["range_m"] < NEAR_M
        e, c_, rg, vf, ix = a["err_mm"][sel], a["c_hat"][sel], a["regime"][sel], a["vf"][sel], a["idx"][sel]
        claim = c_ >= T_RANGE
        cells = []
        for k in range(3):
            n_fr = int((rg == k).sum()); n_cl = int((claim & (rg == k)).sum())
            n_fa = int((claim & (rg == k) & (e > ERR_BAR_MM)).sum())
            cells.append(f"{n_cl} / {n_fr} ({n_fa})")
        L.append(f"| {r['seed']} | {int(sel.sum())} | " + " | ".join(cells) + " |")
        bad = np.where(claim & ((rg != 0) | (e > ERR_BAR_MM)))[0]
        leak_rows[r["seed"]] = [{"frame": int(ix[j]), "regime": REGIMES[int(rg[j])], "vf": float(vf[j]),
                                 "err_mm": float(e[j]), "c_hat": float(c_[j]),
                                 "ld1": int(ix[j]) in LD1_FRAMES} for j in bad]
    L += ["", "Every claim that is either on a non-CLEAR frame or wrong by > 10 mm (attribution):", "",
          "| seed | frame | regime | vf | err mm | c_hat | LD-1 frame? |", "|---|---|---|---|---|---|---|"]
    n_attr = 0
    for sd, rows in leak_rows.items():
        for q in rows:
            n_attr += 1
            L.append(f"| {sd} | {q['frame']} | {q['regime']} | {q['vf']:.3f} | {q['err_mm']:.1f} | {q['c_hat']:.4f} | {'YES' if q['ld1'] else 'no'} |")
    if n_attr == 0:
        L.append("| -- | (no such claim in any seed) | | | | | |")

    # ---- the 22 LD-1 frames, per seed
    L += ["", "## LD-1 table -- all 22 frames, per seed, val-selected checkpoint", "",
          "Question: with honest labels, does the head stop claiming them? `named` = STEP23 section 5 frames.", ""]
    ld1_all = {}
    for r in C:
        rows = ld1_rows(r); ld1_all[r["seed"]] = rows
        L += [f"### seed {r['seed']}", "",
              "| frame | split | group | named | label vf | regime | range m | c_hat | claim | err mm | bearing deg |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for q in rows:
            L.append(f"| {q['frame']} | {q['split']} | {q['group']} | {'**Y**' if q['named'] else ''} | "
                     f"{q['vf']:.3f} | {q['regime']} | {q['range_m']:.2f} | {q['c_hat']:.4f} | "
                     f"{'**CLAIMED**' if q['claimed'] else 'withheld'} | {q['err_mm']:.1f} | {q['bearing_deg']:.2f} |")
        n_claim = sum(q["claimed"] for q in rows); n_named_claim = sum(q["claimed"] for q in rows if q["named"])
        L += ["", f"seed {r['seed']}: claimed {n_claim} / 22; named frames claimed {n_named_claim} / {len(LD1_NAMED)}", ""]

    if K:
        cm, cp = non_overlap_worse(med, kmed), non_overlap_worse(p95, kp95)
        L += [f"One-axis attribution, Phase C vs the control (isolating L_conf): median "
              f"non-overlap worse = {cm}, p95 = {cp}.", ""]

    L += ["### CLEAR test error by range bin (median / p95 mm)", "",
          "| seed | set | " + " | ".join(f"[{lo},{hi})" for lo, hi in RANGE_BINS) + " | < 1.0 m | aggregate |",
          "|---|---|" + "---|" * (len(RANGE_BINS) + 2)]
    for nm, rs in (("C", C), ("ctl", K)):
        for r in rs:
            by = gsel(r, scope="aggregate")["Gc2"]["clear_by_range"]   # the far bin exists only here
            cells = " | ".join(f"{by[f'[{lo},{hi})']['med']:.2f}/{by[f'[{lo},{hi})']['p95']:.2f}"
                               f" (n={by[f'[{lo},{hi})']['n']})" for lo, hi in RANGE_BINS)
            n_ = gsel(r)["Gc2"]["clear"]; ag = gsel(r, scope="aggregate")["Gc2"]["clear"]
            L.append(f"| {r['seed']} | {nm} | {cells} | {n_['med']:.2f}/{n_['p95']:.2f} | {ag['med']:.2f}/{ag['p95']:.2f} |")

    # ---- control table
    if K:
        L += ["", "## One-axis control -- HIDDEN frames in the batch stream, L_conf NOT trained", "",
              "| seed | sel. step | < 1.0 m CLEAR med/p95 | aggregate CLEAR med/p95 | L_conf (monitored, untrained) |",
              "|---|---|---|---|---|"]
        for r in K:
            lc = r["curve"][-1]["L_conf"]
            L.append(f"| {r['seed']} | {r['selected_step']}{' (binding)' if r['budget_binding'] else ''} | "
                     f"{gsel(r)['Gc2']['clear']['med']:.2f} / {gsel(r)['Gc2']['clear']['p95']:.2f} | "
                     f"{gsel(r, scope='aggregate')['Gc2']['clear']['med']:.2f} / "
                     f"{gsel(r, scope='aggregate')['Gc2']['clear']['p95']:.2f} | {lc:.4f} |")

    # ---- Gc3 + report-only
    L += ["", "## Gc3 -- bearing claim (report-only; the searcher-side bar is not yet set)", "",
          f"Of frames with c_hat >= {T_BEARING}, fraction with bearing error <= {BEARING_BAR_DEG} deg.", "",
          "| seed | scope | n | frac <= 5 deg |", "|---|---|---|---|"]
    for r in C:
        for scope in ("near", "aggregate"):
            g = gsel(r, scope=scope)["Gc3"]
            L.append(f"| {r['seed']} | {scope} | {g['n']} | {g['frac_within_5deg']:.4f} |")
    L += ["", "### T_bearing curve (< 1.0 m test)", "",
          "| seed | " + " | ".join(f"T={c['T']}" for c in gsel(C[0])["Gc3"]["curve"]) + " |",
          "|---|" + "---|" * len(gsel(C[0])["Gc3"]["curve"])]
    for r in C:
        L.append(f"| {r['seed']} | " + " | ".join(f"{c['frac_within_5deg']:.3f} (n={c['n']})"
                                                  for c in gsel(r)["Gc3"]["curve"]) + " |")

    L += ["", "## Precision / recall over T_range (< 1.0 m test); precision = 3-D error <= 10 mm, "
              "recall = fraction of true-CLEAR frames claimed", "",
          "| seed | " + " | ".join(f"T={c['T']}" for c in gsel(C[0])["range_curve"]) + " |",
          "|---|" + "---|" * len(gsel(C[0])["range_curve"])]
    for r in C:
        L.append(f"| {r['seed']} | " + " | ".join(f"{c['precision_10mm']:.3f} / {c['recall_true_clear']:.2f}"
                                                  for c in gsel(r)["range_curve"]) + " |")

    L += ["", "## No-target state at T_none = 0.10, and the section 4.7 metric-5 safety number", "",
          "| seed | scope | predicted-none n | precision (truly HIDDEN) | recall on HIDDEN | false-high-conf on HIDDEN (bar <= 0.01) |",
          "|---|---|---|---|---|---|"]
    for r in C:
        for scope in ("near", "aggregate"):
            g = gsel(r, scope=scope)["no_target"]
            L.append(f"| {r['seed']} | {scope} | {g['n_predicted_none']} | {g['precision']:.4f} | "
                     f"{g['recall_on_hidden']:.4f} | **{g['false_high_conf_on_hidden']:.4f}** |")

    L += ["", "## Mean c_hat per regime (< 1.0 m test / aggregate)", "",
          "| seed | CLEAR | PARTIAL | HIDDEN |", "|---|---|---|---|"]
    for r in C:
        n_, a_ = gsel(r)["mean_c_hat"], gsel(r, scope="aggregate")["mean_c_hat"]
        L.append(f"| {r['seed']} | {n_[0]:.3f} / {a_[0]:.3f} | {n_[1]:.3f} / {a_[1]:.3f} | {n_[2]:.3f} / {a_[2]:.3f} |")

    L += ["", "## PARTIAL bearing by vf bin, Phase C beside step 0 (test split)", "",
          "| seed | " + " | ".join(f"vf [{lo:.2f},{hi:.2f})" for lo, hi in VF_BINS) + " |",
          "|---|" + "---|" * len(VF_BINS)]
    for r in C:
        by = gsel(r, scope="aggregate")["partial_bearing_by_vf"]
        L.append(f"| {r['seed']} | " + " | ".join(f"{by[f'[{lo},{hi})']['med']:.2f}/{by[f'[{lo},{hi})']['p95']:.2f}"
                                                  f" (n={by[f'[{lo},{hi})']['n']})" for lo, hi in VF_BINS) + " |")

    L += ["", "## OOD ratio (CLEAR median, ood / test) -- section 4.6 trigger is > 2x", "",
          "| seed | < 1.0 m | aggregate |", "|---|---|---|"]
    for r in C:
        L.append(f"| {r['seed']} | {r['ood_over_test']['near']['med']:.3f} | {r['ood_over_test']['aggregate']['med']:.3f} |")

    L += ["", "## Best-gate step (context only; ALSO val-selected, never test)", "",
          "| seed | val-selected step | best-gate step | Gc1 at best-gate step (< 1.0 m test) |", "|---|---|---|---|"]
    for r in C:
        bg = r.get("gates_at_best_gate_step_valselected", {}).get("near", {}).get("Gc1", {})
        L.append(f"| {r['seed']} | {r['selected_step']} | {r.get('best_gate_step_valselected')} | "
                 f"{bg.get('precision_10mm', float('nan')):.4f} on {bg.get('n_claims', 0)} claims |")

    L += ["", "## Wall-clock", "", "| run | phase | wall s | ms/step |", "|---|---|---|---|"]
    for r in C + K:
        L.append(f"| {r['seed']} | {r['phase']} | {r['wall_s']:.0f} | {r['step_ms_train_only']:.1f} |")

    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(
        {"phase_c": [{k: r[k] for k in ("dir", "seed", "selected_step", "budget_binding", "gates",
                                        "ood_over_test", "val_curve", "wall_s", "params")} for r in C],
         "control": [{k: r[k] for k in ("dir", "seed", "selected_step", "budget_binding", "gates",
                                        "val_curve", "wall_s")} for r in K],
         "gc2_reference": {"med": PHASE_B_NEAR_MED, "p95": PHASE_B_NEAR_P95},
         "gc2_verdicts": {k: {"med_worse": v[0], "p95_worse": v[1]} for k, v in verdicts.items()},
         "gc2_vs_phase_c_reference": gc2_ref_verdict,
         "gc1_leaks_attributed": leak_rows,
         "ld1_table": ld1_all}, indent=2))
    print("\n".join(L))


# ---------------------------------------------------------------- phase: spotcheck
def phase_spotcheck(args, out):
    import imageio.v3 as iio
    runs = [r for r in load_runs(args.runs) if r["phase"] == "c"]
    best = min(runs, key=lambda r: r["selected_val_clear_med_mm"])
    net = make_net_c(offset=args.offset).to(DEV)
    net.load_state_dict(torch.load(next(Path(best["dir"]).glob("phaseC_*_selected.pt")), map_location=DEV))
    net.eval()
    te = D.where("test")
    clear = D.where("test", regime=0)
    partial = D.where("test", regime=1)
    hid = D.where("test", regime=2)
    top_vf = partial[np.argsort(-D.VF[partial])][:2]
    # 4 CLEAR (incl. LD-1's frame 2014), 6 PARTIAL (incl. 0212, 0217 and the two highest-vf),
    # 4 HIDDEN (2 in-frustum, 2 out) -- deduped, then topped up so each quota is met exactly.
    def take(seq, want, have):
        return [int(i) for i in seq if int(i) not in have][:want]
    cl = list(dict.fromkeys([int(i) for i in clear[:3]] + [2014]))
    pa = list(dict.fromkeys([212, 217] + [int(i) for i in top_vf]))
    pa += take(partial[np.argsort(-D.VF[partial])], 6 - len(pa), set(pa))
    hi = [int(i) for i in hid[D.INFR[hid]][:2]] + [int(i) for i in hid[~D.INFR[hid]][:2]]
    frames = cl + pa + hi
    assert 2014 in frames and 212 in frames and 217 in frames
    assert (len(cl), len(pa), len(hi)) == (4, 6, 4), (len(cl), len(pa), len(hi))
    assert set(frames) <= set(te.tolist()), "spot-check frames must be in the test split"
    # STEP32: plus the three TRAIN frames STEP23 section 5 found memorised (c_hat 0.95-1.00,
    # 777-913 mm). Kept OUTSIDE the test-only assert and labelled as a separate group.
    memorised = [2763, 2768, 3252]
    group = {**{f: "test" for f in frames}, **{f: "TRAIN-memorised" for f in memorised}}
    frames = frames + memorised
    od = out / "spotcheck"; od.mkdir()
    xyz, c, u, v = predict_c(net, np.array(frames))
    bg = bearing_deg(u, v, D.PC[frames], D.K)
    rows = []

    def mark(img, x, y, col, k=6, r=8, t=1):
        H, W = img.shape[:2]
        if not (np.isfinite(x) and np.isfinite(y)):
            return
        for dd in range(-r, r + 1):
            for tt in range(-t, t + 1):
                for (a, b) in ((int(y * k) + dd, int(x * k) + tt), (int(y * k) + tt, int(x * k) + dd)):
                    if 0 <= a < H and 0 <= b < W:
                        img[a, b] = col
    for j, i in enumerate(frames):
        img = np.kron(D.z["rgb"][i], np.ones((6, 6, 1), np.uint8))
        mark(img, D.UV[i, 0], D.UV[i, 1], np.array([255, 255, 255], np.uint8))       # GT white
        mark(img, u[j], v[j], np.array([255, 215, 0], np.uint8))                     # pred gold
        claimed = bool(c[j] >= T_RANGE)
        row = {"frame": int(i), "group": group[int(i)], "regime": REGIMES[D.REG[i]], "vf": float(D.VF[i]),
               "in_frustum": bool(D.INFR[i]), "range_m": float(np.linalg.norm(D.PC[i])),
               "err_mm": float(np.linalg.norm(xyz[j] - D.PC[i]) * 1000), "c_hat": float(c[j]),
               "bearing_deg": float(bg[j]),
               "range_claim": "CLAIMED" if claimed else "WITHHELD",
               "no_target": bool(c[j] < T_NONE),
               "uv_pred": [float(u[j]), float(v[j])],
               "uv_gt": [float(D.UV[i, 0]), float(D.UV[i, 1])]}
        row["png"] = (("TRAIN_" if row["group"] != "test" else "") +
                      f"{row['regime']}_frame{i:04d}_vf{row['vf']:.2f}_c{row['c_hat']:.2f}_{row['range_claim']}.png")
        iio.imwrite(od / row["png"], img)
        rows.append(row)
    (out / "spotcheck.json").write_text(json.dumps({"best_run": best["dir"], "seed": best["seed"],
                                                    "T_range": T_RANGE, "T_none": T_NONE,
                                                    "frames": rows}, indent=2))
    print(f"best run by VAL: {best['dir']} (seed {best['seed']})")
    print("GT = white +   prediction = gold +   6x upscale\n")
    print(f"{'frame':>6} {'group':<15} {'regime':<8} {'vf':>5} {'range':>6} {'err mm':>9} {'c_hat':>6} "
          f"{'bearing':>8}  claim")
    for r in rows:
        print(f"{r['frame']:>6} {r['group']:<15} {r['regime']:<8} {r['vf']:>5.2f} {r['range_m']:>6.2f} "
              f"{r['err_mm']:>9.2f} {r['c_hat']:>6.3f} {r['bearing_deg']:>8.2f}  {r['range_claim']}"
              + ("  [NO-TARGET]" if r["no_target"] else ""))
    print(f"\nwrote {len(rows)} overlays -> {od}")


# ---------------------------------------------------------------- main
def main():
    global D
    P = argparse.ArgumentParser(description="P4 Phase C (see module docstring)")
    P.add_argument("--phase", choices=["step0", "c", "control", "report", "spotcheck"], required=True)
    P.add_argument("--data", default="p3_results/p4_pilot_5k/isaac_smoke.npz")
    P.add_argument("--out-root", default="p3_results/p4_smoke_p2")
    P.add_argument("--launch-id", default="")
    P.add_argument("--seed", type=int, default=20260901)
    P.add_argument("--lr", type=float, default=3e-4)
    P.add_argument("--steps", type=int, default=6000)
    P.add_argument("--batch", type=int, default=32)
    P.add_argument("--eval-every", type=int, default=250)
    P.add_argument("--offset", choices=["z", "ray"], default="ray")
    P.add_argument("--runs", nargs="*", default=[])
    P.add_argument("--gc2-ref-runs", nargs="*", default=[],
                   help="report: Phase C launch dirs to use as the Gc2 comparator (STEP23's)")
    args = P.parse_args()
    out, _cfg = open_launch(args)
    D = p4.Data(args.data)
    D.VF = D.z["visible_fraction"].astype(np.float32)        # D2a: the RAW label, not 1.0/0.0
    D.INFR = D.z["in_frustum"].astype(bool)
    p4.D = D                                                  # the imported module's global
    print(f"[data] {D.H}x{D.W}  K fx={D.K[0,0]:.4f}  train frames {len(D.where('train'))} "
          f"(position-loss {len(D.where('train', weighted=True))})  git {p4.git_head()}  device {DEV}")
    p4.check_backproject()
    p4.check_core_percentile()
    p4.check_centre_route()
    check_zero_params_added()
    check_loss_equivalence()
    check_nan_tripwire()
    t0 = time.perf_counter()
    {"step0": phase_step0, "c": phase_c, "control": phase_control,
     "report": phase_report, "spotcheck": phase_spotcheck}[args.phase](args, out)
    print(f"\n[done] {out}  wall {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
