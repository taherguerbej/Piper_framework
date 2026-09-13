#!/usr/bin/env python3
"""RL_AP_OBS_SPEC_V1 -- the TARGET-observation contract for the AP policy (Phase A item A1).

VOCABULARY (Hu et al. ICLR 2024 "Privileged Sensing Scaffolds RL"; Hu et al. NeurIPS 2025 AAWR):
  target observations      o^-  what the deployed policy reads -- everything in FIELDS below
  privileged observations  o^p  training-time-only signals (the analytic visible fraction, the true
                                target, leaf geometry, ...) -- allowed in REWARD, the asymmetric critic,
                                curriculum and evaluation; NEVER here (PRIVILEGED_DENYLIST, exact names)
  scaffolded observations  o^+ = [o^-, o^p]  what the critic may see

ALIGNMENT (the V0 defect this file fixes, HANDOFF_STEP72 critic 2026-09-12):
  o_k, the vector the policy reads at control decision k, is
      ( perception AFTER action k-1,  action k-1,  the executor's report on action k-1,  stop state at k )
  In a stored ap2 cell adapter row j and ap2 row j are both post-step-j (ap1_osc.py:1032 resets the
  adapter before env.step at :1110; :1143 appends after; the harness asserts `latched` identical),
  so  o_(j+1) = ( adapter[j], ap2.dirs[j], ap2.v_cmd[j] / ap2.v_exec[j], ... )  -- SAME row index.
  V0 paired adapter row t with ap2 row t-1 (rl_ap_obs_spec_v0.py:116-123); no online vector could equal it.
  o_0 (the accepted start s_0) is NOT reconstructible from a stored cell (no s_0 adapter row); it is
  logged by `--log-obs-v1`: obs_v1.npz X has T+1 rows o_0..o_T, and online X[1:] == assemble_from_cell(cell)
  (o_1..o_T from the stored arrays, stop-run seeded from row 0). o_0 is the ONE row where `claim` may be 1
  with `claim_run_norm` 0: the k = 0 reset zeroes the adapter's run counter but not the s_0 claim, so the
  invariant claim => claim_run >= 1 that every later row satisfies does not hold at o_0. A training pipeline
  should know this (exclude o_0 or accept the one-off).

MISSING DATA. No NaN ever. `vf_hat` is 0.0 on every non-LIVE frame (the adapter writes NaN there,
v5s_student_adapter.py:852) and `src_live` is the validity bit that disambiguates 0.0. `wall_pass_ratio`
is 1.0 when nothing was commanded (k = 0, or a held env after the stop) -- under first_stop_v1 a held
env is post-terminal and never observed by a policy.

CLIP. `vf_hat` is clipped to [0, 1.5] (VF_HAT_CLIP). 1.036 is the frozen stop's UPPER GATE
(ap1_osc.py:1048, perception_spec_v1.py:121-123), not an observation clip: a value in (1.036, 1.5]
tells the policy the stop will not fire, and `stop_hot` encodes the whole predicate directly.

FRAME STACK. FRAME_STACK is the Phase-C wrapper contract (P8 stacked 4, P1's sim task 3; neither
measured an effect). This file fixes the PER-STEP vector; stacking is the wrapper's job.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPEC_VERSION = "RL_AP_OBS_SPEC_V1"
RANGE_NORM_M = 2.0            #: == v5s_student_adapter.RANGE_NORM_M
CLAIM_RUN_NORM = 10.0         #: == the latch's N
VF_HAT_CLIP = (0.0, 1.5)      #: vf_hat is a RATIO and can exceed 1 on a bad footprint (env 90: 4.98)
STOP_VF_LO, STOP_VF_HI, STOP_HOLD = 0.90, 1.036, 10   #: the frozen (p) predicate, PERCEPTION_SPEC_V1 §4
FRAME_STACK = 4               #: Phase-C wrapper contract (operator decision O1: 4 or 1)


@dataclass(frozen=True)
class Field:
    name: str
    dim: int
    units: str
    norm: str
    source: str
    freq: str
    missing: str


#: The per-step target observation, in order. OBS_DIM = 17.
FIELDS: tuple[Field, ...] = (
    Field("bearing_cam", 3, "unit vector", "already unit; camera optical frame",
          "adapter b_out (LIVE K^-1[u,v,1] | BRIDGE re-projection | PRIOR box centre); adapter.npz b_fed",
          "every control step (30 Hz)", "never missing; src_* says which"),
    Field("range_norm", 1, "m / 2.0", f"r / {RANGE_NORM_M}, clipped [0, 1]",
          "adapter r_out (last claimed range | re-projected | prior distance); adapter.npz r_fed",
          "every control step", "carries the last claimed range, else the prior distance"),
    Field("c_hat", 1, "probability", "already [0, 1]", "student sigmoid(conf_logit); adapter.npz c_hat",
          "every control step", "0.0 when the image is blank"),
    Field("claim", 1, "bool", "0/1", "the (p) gate: c_hat >= 0.90 AND border >= 20 px AND FK-clear; adapter.npz claim",
          "every control step", "0"),
    Field("vf_hat", 1, "ratio", f"nan -> 0.0, clipped {VF_HAT_CLIP}", "n_red / n_fp_hat on LIVE frames; adapter.npz vf_hat",
          "every control step", "0.0 on a non-LIVE frame -- src_live is the validity bit"),
    Field("claim_run_norm", 1, "steps / 10", f"min(run, {CLAIM_RUN_NORM}) / {CLAIM_RUN_NORM}",
          "the adapter's consecutive-claim counter; ap2.npz claim_run", "every control step", "0"),
    Field("latched", 1, "bool", "0/1", "the base-frame latch; adapter.npz latched", "every control step", "0"),
    Field("wall_pass_ratio", 1, "ratio", "clipped [0, 1]",
          "|wall-projected tangential command| / |raw tangential command| of the PREVIOUS step "
          "(ap1_osc.py:320-336, NOT a realised velocity); ap2.npz v_exec / v_cmd",
          "every control step, one step latent", "1.0 at k = 0 and when nothing was commanded"),
    Field("last_action", 2, "unit vector", "the previous 2-D tangent command as emitted; ap2.npz dirs",
          "the policy's own previous output", "every control step", "(0, 0) at k = 0"),
    Field("src_live", 1, "bool", "0/1", "bearing source indicator; adapter.npz src == 0", "every control step", "0"),
    Field("src_bridge", 1, "bool", "0/1", "bearing source indicator; adapter.npz src == 1", "every control step", "0"),
    Field("src_prior", 1, "bool", "0/1", "bearing source indicator; adapter.npz src == 2", "every control step", "0"),
    Field("stop_hot", 1, "bool", "0/1",
          f"the frozen (p) predicate on this perception: isfinite(vf_hat) AND {STOP_VF_LO} <= vf_hat <= {STOP_VF_HI} AND claim",
          "every control step", "0"),
    Field("stop_run_norm", 1, "steps / 10", f"min(consecutive stop_hot, {STOP_HOLD}) / {STOP_HOLD}",
          "the assembler's own counter (== the stop's hold counter vfh_run, ap1_osc.py:1051)", "every control step", "0"),
)

OBS_DIM = sum(f.dim for f in FIELDS)

#: EXACT array names that must NEVER be read into the observation (matched exactly, never as substring).
PRIVILEGED_DENYLIST: tuple[str, ...] = (
    "vf", "true_vf", "vf_aligned", "p_cam_true", "target_root", "target_w", "r_true",
    "point_err_mm", "b_err_fed_deg", "b_err_student_deg", "occ_sector", "occ_n", "ap0_discs_w", "leaf", "disc",
    "nearest_clear", "exit_step", "true_exit_step", "start_vf", "q_right", "oracle", "probe", "theta_true_deg", "in_frustum",
)


def field_index() -> dict[str, slice]:
    out, i = {}, 0
    for f in FIELDS:
        out[f.name] = slice(i, i + f.dim); i += f.dim
    return out


IDX = field_index()


def stop_hot(vf_hat, claim) -> np.ndarray:
    v = np.asarray(vf_hat, dtype=np.float64)
    return np.isfinite(v) & (v >= STOP_VF_LO) & (v <= STOP_VF_HI) & np.asarray(claim, dtype=bool)


def _f64(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _row(b_out, r_out, c_hat, claim, vf_hat, claim_run, latched, src, prev_dirs, prev_v_cmd, prev_v_exec, stop_run):
    """One observation row (N, OBS_DIM) from the raw quantities. Every numeric path is float64 numpy so the
    online (per-step) and offline (batch) assemblies are bit-identical by construction."""
    b = _f64(b_out); N = b.shape[0]
    X = np.zeros((N, OBS_DIM), dtype=np.float64)
    X[:, IDX["bearing_cam"]] = b
    X[:, IDX["range_norm"]] = np.clip(_f64(r_out) / RANGE_NORM_M, 0, 1)[:, None]
    X[:, IDX["c_hat"]] = _f64(c_hat)[:, None]
    cl = np.asarray(_f64(claim), dtype=bool)
    X[:, IDX["claim"]] = cl[:, None].astype(np.float64)
    vfh = _f64(vf_hat)
    X[:, IDX["vf_hat"]] = np.clip(np.nan_to_num(vfh, nan=0.0), *VF_HAT_CLIP)[:, None]
    X[:, IDX["claim_run_norm"]] = (np.minimum(_f64(claim_run), CLAIM_RUN_NORM) / CLAIM_RUN_NORM)[:, None]
    X[:, IDX["latched"]] = np.asarray(_f64(latched), dtype=bool)[:, None].astype(np.float64)
    if prev_dirs is None:
        X[:, IDX["wall_pass_ratio"]] = 1.0
    else:
        vc, ve = _f64(prev_v_cmd), _f64(prev_v_exec)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(vc > 1e-9, ve / np.maximum(vc, 1e-9), 1.0)
        X[:, IDX["wall_pass_ratio"]] = np.clip(ratio, 0, 1)[:, None]
        X[:, IDX["last_action"]] = _f64(prev_dirs)
    s = np.asarray(_f64(src), dtype=np.int64)
    X[:, IDX["src_live"]] = (s == 0)[:, None].astype(np.float64)
    X[:, IDX["src_bridge"]] = (s == 1)[:, None].astype(np.float64)
    X[:, IDX["src_prior"]] = (s == 2)[:, None].astype(np.float64)
    hot = stop_hot(vfh, cl)
    stop_run = np.where(hot, stop_run + 1, 0).astype(np.int64)
    X[:, IDX["stop_hot"]] = hot[:, None].astype(np.float64)
    X[:, IDX["stop_run_norm"]] = (np.minimum(stop_run, STOP_HOLD) / STOP_HOLD)[:, None]
    return X, stop_run


class ObsV1Online:
    """Stateful per-step assembler. Call step(...) once at the top of every control decision k with the
    adapter's live attributes (post-step k-1) and the previous step's action/executor report (None at k = 0).
    Its `stop_run` must equal the stop's hold counter (ap1_osc.py:1051) under the frozen (p) rule."""

    def __init__(self, N: int):
        self.N = int(N); self.reset()

    def reset(self):
        self.stop_run = np.zeros(self.N, dtype=np.int64); self.k = 0

    def step(self, b_out, r_out, c_hat, claim, vf_hat, claim_run, latched, src,
             prev_dirs=None, prev_v_cmd=None, prev_v_exec=None) -> np.ndarray:
        if vf_hat is None:
            raise ValueError(f"{SPEC_VERSION}: vf_hat is None -- the student spec must have vf_hat_diag")
        X, self.stop_run = _row(b_out, r_out, c_hat, claim, vf_hat, claim_run, latched, src,
                                prev_dirs, prev_v_cmd, prev_v_exec, self.stop_run)
        assert np.isfinite(X).all(), f"{SPEC_VERSION}: non-finite observation at k = {self.k}"
        self.k += 1
        return X


def assemble_from_cell(cell, seed_from_obs_v1: bool = True) -> tuple[np.ndarray, dict[str, slice]]:
    """(T, N, OBS_DIM) with X[j] = o_(j+1): adapter row j + ap2 row j (same index). If the cell carries
    obs_v1.npz (logged online), its row 0 (o_0) seeds the stop-run counter so X matches the online log;
    otherwise the run starts at 0 and the first <= 9 rows may under-count `stop_run_norm` by one hot step."""
    cell = Path(cell)
    a = np.load(cell / "adapter.npz"); z = np.load(cell / "ap2.npz")
    if "b_fed" not in a.files:
        raise KeyError(f"{cell.name} predates b_fed logging (STAGE-0 item 7) -- re-run the cell")
    if "vf_hat" not in a.files:
        raise KeyError(f"{cell.name} carries no vf_hat (student spec without vf_hat_diag) -- re-run the cell")
    T, N = a["c_hat"].shape
    asm = ObsV1Online(N)
    ov = cell / "obs_v1.npz"
    if seed_from_obs_v1 and ov.exists():
        o = np.load(ov)
        asm.stop_run = np.asarray(o["stop_run"][0], dtype=np.int64).copy()
    X = np.zeros((T, N, OBS_DIM), dtype=np.float64)
    for j in range(T):
        X[j] = asm.step(a["b_fed"][j], a["r_fed"][j], a["c_hat"][j], a["claim"][j], a["vf_hat"][j],
                        z["claim_run"][j], a["latched"][j], a["src"][j],
                        z["dirs"][j], z["v_cmd"][j], z["v_exec"][j])
    assert np.isfinite(X).all(), f"{SPEC_VERSION} produced a non-finite observation"
    return X, IDX


if __name__ == "__main__":
    print(f"{SPEC_VERSION}: {len(FIELDS)} fields, OBS_DIM = {OBS_DIM}, FRAME_STACK = {FRAME_STACK}")
    for f in FIELDS:
        print(f"  {f.name:16} dim {f.dim}  {f.units:14} norm: {f.norm}")
    print(f"\nprivileged denylist ({len(PRIVILEGED_DENYLIST)}): {', '.join(PRIVILEGED_DENYLIST)}")
