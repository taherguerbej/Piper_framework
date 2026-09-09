#!/usr/bin/env python3
"""RL_AP_OBS_SPEC_V0 -- the DEPLOYABLE observation contract for the Stage-1 AP policy.

STAGE-0 item 7. This file is the contract: the env builds the policy's observation from `FIELDS` and
nothing else, so replacing the perception stack later is an edit to this file plus a contract test, not
a change to the env. Stage-0 does not train anything -- it RECORDS these fields on the baseline cells so
the V0 -> V1 input-distribution shift can be measured rather than guessed when the main-set student lands.

THE RULE THIS FILE ENFORCES. No privileged quantity may appear here. Not the true visible fraction, not
the leaf pose, not the oracle direction, not the true target coordinates, not any hidden geometry.
Privileged quantities remain available for REWARD, curriculum bookkeeping, success labels, diagnostics
and evaluation -- `PRIVILEGED_DENYLIST` names the ones that exist in this codebase so the contract test
can prove none of them is wired in.

MISSING DATA. There is no NaN in this vector, ever. Perception is missing in three distinct ways and the
policy is told WHICH: `src_live` / `src_bridge` / `src_prior` is a one-hot of where the bearing came from
(a LIVE student keypoint, a re-projected held point, or the box-centre prior). A field that has no
meaning under the active source carries its documented neutral value, never NaN -- a NaN reaching a
policy is a silent training failure, and the P4 tripwire (`p4_phase_c.check_nan_tripwire`) is the
precedent for treating that as a hard error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEC_VERSION = "RL_AP_OBS_SPEC_V0"
RANGE_NORM_M = 2.0            #: == v5s_student_adapter.RANGE_NORM_M; range is reported as r / this
CLAIM_RUN_NORM = 10.0         #: == the latch's N; the run counter saturates there
VF_HAT_CLIP = (0.0, 1.5)      #: vf_hat is a RATIO and can exceed 1 on a bad footprint (env 90: 4.98)


@dataclass(frozen=True)
class Field:
    name: str
    dim: int
    units: str
    norm: str
    source: str               #: which logged array it comes from, and from which module
    freq: str                 #: update frequency
    missing: str              #: the value carried when the quantity has no meaning this step


#: The observation, in order. Total dimension = sum(f.dim) = OBS_DIM (15).
FIELDS: tuple[Field, ...] = (
    Field("bearing_cam", 3, "unit vector", "already unit; camera optical frame",
          "v5s_student_adapter b_out (LIVE K^-1[u,v,1] | BRIDGE re-projection | PRIOR box centre)",
          "every control step (30 Hz)", "never missing -- the PRIOR always resolves; src_* says which"),
    Field("range_norm", 1, "m / 2.0", f"r / {RANGE_NORM_M}, clipped [0, 1]",
          "v5s_student_adapter r_out (student range | re-projected | last claimed | box-centre distance)",
          "every control step", "carries the last claimed range, else the prior distance"),
    Field("c_hat", 1, "probability", "already [0, 1]", "student head_sc sigmoid(conf_logit)",
          "every control step", "0.0 when the image is blank (induced gap)"),
    Field("claim", 1, "bool", "0/1", "the (p) gate: c_hat >= 0.90 AND border >= 20 px AND FK-clear",
          "every control step", "0"),
    Field("vf_hat", 1, "ratio", f"clipped {VF_HAT_CLIP}", "n_red / n_fp_hat, the deployable stop's own signal",
          "every control step", "0.0 on a non-claim frame (the stop only counts claim frames anyway)"),
    Field("claim_run_norm", 1, "steps / 10", f"min(run, {CLAIM_RUN_NORM}) / {CLAIM_RUN_NORM}",
          "the adapter's consecutive-claim counter", "every control step", "0"),
    Field("latched", 1, "bool", "0/1", "the base-frame latch (10 claims, < 10 mm diameter)",
          "every control step", "0"),
    Field("exec_over_cmd", 1, "ratio", "clipped [0, 1]",
          "the (o) executor's executed/commanded tangential speed, PREVIOUS step",
          "every control step, one step latent", "1.0 on the first step (nothing commanded yet)"),
    Field("last_action", 2, "unit vector", "the previous 2-D tangent command as emitted",
          "the policy's own previous output", "every control step", "(0, 0) on the first step"),
    Field("src_live", 1, "bool", "0/1", "bearing source indicator", "every control step", "0"),
    Field("src_bridge", 1, "bool", "0/1", "bearing source indicator", "every control step", "0"),
    Field("src_prior", 1, "bool", "0/1", "bearing source indicator", "every control step", "0"),
)

OBS_DIM = sum(f.dim for f in FIELDS)

#: EXACT array names that must NEVER appear as an observation source. Matched exactly, never as a
#: substring: `vf` (the analytic label) is privileged, `vf_hat` (n_red / n_fp_hat, from the rendered
#: image) is the deployable stop signal and IS an input -- a substring test conflates the two.
PRIVILEGED_DENYLIST: tuple[str, ...] = (
    "vf", "true_vf", "vf_aligned", "p_cam_true", "target_root", "target_w", "r_true",
    "point_err_mm", "b_err_fed_deg", "occ_sector", "occ_n", "ap0_discs_w", "leaf", "disc",
    "nearest_clear", "exit_step", "true_exit_step", "start_vf", "q_right", "oracle", "probe",
)


def field_index() -> dict[str, slice]:
    out, i = {}, 0
    for f in FIELDS:
        out[f.name] = slice(i, i + f.dim); i += f.dim
    return out


def assemble_from_cell(cell) -> tuple[np.ndarray, dict[str, slice]]:
    """Build the (T, N, OBS_DIM) observation a Stage-1 policy WOULD have seen, from a Stage-0 cell's
    logs. Stage-0 does not feed this to anything; it exists so the per-field distribution table is
    computed from the contract rather than from an ad-hoc list."""
    from pathlib import Path
    cell = Path(cell)
    a = np.load(cell / "adapter.npz"); z = np.load(cell / "ap2.npz")
    T, N = a["c_hat"].shape
    idx = field_index()
    X = np.zeros((T, N, OBS_DIM), dtype=np.float64)
    if "b_fed" not in a.files:
        raise KeyError(f"{cell.name} predates b_fed logging (STAGE-0 item 7) -- re-run the cell; "
                       "reconstructing the bearing from uv would silently drop the BRIDGE and PRIOR rows.")
    b = a["b_fed"].astype(np.float64)                               # (T, N, 3) exactly what was fed
    src = a["src"].astype(np.int64)                                 # 0 LIVE, 1 BRIDGE, 2 PRIOR
    r = a["r_fed"].astype(np.float64)                               # the range that was fed, metres
    X[..., idx["bearing_cam"]] = b
    X[..., idx["range_norm"]] = np.clip(r / RANGE_NORM_M, 0, 1)[..., None]
    X[..., idx["c_hat"]] = a["c_hat"][..., None]
    X[..., idx["claim"]] = a["claim"][..., None].astype(np.float64)
    X[..., idx["vf_hat"]] = np.clip(np.nan_to_num(a["vf_hat"], nan=0.0), *VF_HAT_CLIP)[..., None]
    cr = z["claim_run"][:T]
    X[..., idx["claim_run_norm"]] = (np.minimum(cr, CLAIM_RUN_NORM) / CLAIM_RUN_NORM)[..., None]
    X[..., idx["latched"]] = a["latched"][..., None].astype(np.float64)
    eoc = np.ones((T, N))
    vc, ve = z["v_cmd"][:T], z["v_exec"][:T]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(vc > 1e-9, ve / np.maximum(vc, 1e-9), 1.0)
    eoc[1:] = np.clip(ratio[:-1], 0, 1)
    X[..., idx["exec_over_cmd"]] = eoc[..., None]
    d = z["dirs"][:T]
    X[1:, :, idx["last_action"]] = d[:-1]
    X[..., idx["src_live"]] = (src == 0)[..., None].astype(np.float64)
    X[..., idx["src_bridge"]] = (src == 1)[..., None].astype(np.float64)
    X[..., idx["src_prior"]] = (src == 2)[..., None].astype(np.float64)
    assert np.isfinite(X).all(), "RL_AP_OBS_SPEC_V0 produced a non-finite observation"
    return X, idx


if __name__ == "__main__":
    print(f"{SPEC_VERSION}: {len(FIELDS)} fields, OBS_DIM = {OBS_DIM}")
    for f in FIELDS:
        print(f"  {f.name:16} dim {f.dim}  {f.units:14} norm: {f.norm}")
    print(f"\nprivileged denylist ({len(PRIVILEGED_DENYLIST)}): {', '.join(PRIVILEGED_DENYLIST)}")
