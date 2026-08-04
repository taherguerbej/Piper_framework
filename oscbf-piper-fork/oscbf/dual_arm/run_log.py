"""One per-step run log, written identically by every loop.

WHY A SHARED CLASS: replay, record and deploy each used to log slightly
different fields, so comparing them meant reconciling schemas by hand. The
comparison is the whole point of the instrumentation, so the schema is defined
once here and the loops call `add()`. If a field is missing from one loop it is
written as NaN rather than omitted, so `tools/compare_runs.py` can always index
the same names.

Fields (T = number of steps):
    t              (T,)     seconds since loop start
    q              (T, 12)  measured joint positions
    q_des          (T, 12)  commanded target. For deploy/record this is the
                            policy's Q_DEFAULT + scale*a; for replay it is the
                            recorded reference q_ref[i]. Directly comparable —
                            both are "where the controller wants the arm".
    qdot_des       (T, 12)  pre-filter velocity command
    qdot_safe      (T, 12)  post-filter velocity actually applied
    action         (T, 12)  raw policy output. NaN for replay (no policy).
    sat            (T,)     ||qdot_des - clip(qdot_des)||  (benign clamp)
    barrier_defl   (T,)     ||clip(qdot_des) - qdot_safe|| (real filter work)
    limiting_group (T,)     int code; decode via `group_names`
    ee_dist        (T,)     right-EE distance to target [m]
    loop_ms        (T,)     wall time for the step
plus scalar metadata and `group_names` as the code legend.
"""

from __future__ import annotations

import numpy as np

from oscbf.dual_arm.filter_diag import GROUP_CODE, GROUP_NAMES

N = 12
NAN12 = np.full(N, np.nan)


class RunLogger:
    """Collects per-step rows and writes the shared npz schema."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._rows: list[dict] = []

    def __bool__(self) -> bool:
        return self.enabled

    def add(self, t, q, q_des, qdot_des, qdot_safe, diag, ee_dist, loop_ms,
            action=None):
        if not self.enabled:
            return
        self._rows.append(dict(
            t=float(t),
            q=np.asarray(q, float).reshape(N),
            q_des=np.asarray(q_des, float).reshape(N),
            qdot_des=np.asarray(qdot_des, float).reshape(N),
            qdot_safe=np.asarray(qdot_safe, float).reshape(N),
            action=(NAN12 if action is None
                    else np.asarray(action, float).reshape(N)),
            sat=float(diag.sat_norm),
            barrier_defl=float(diag.barrier_norm),
            limiting_group=float(GROUP_CODE.get(diag.dominant, -1)),
            ee_dist=float(ee_dist) if ee_dist is not None else np.nan,
            loop_ms=float(loop_ms),
        ))

    def __len__(self) -> int:
        return len(self._rows)

    def save(self, path: str, **meta) -> int:
        if not self._rows:
            print(f"[run_log] nothing to write to {path}")
            return 0
        r = self._rows
        cols = {k: np.asarray([row[k] for row in r])
                for k in ("t", "sat", "barrier_defl", "limiting_group",
                          "ee_dist", "loop_ms")}
        for k in ("q", "q_des", "qdot_des", "qdot_safe", "action"):
            cols[k] = np.stack([row[k] for row in r])
        np.savez(path, group_names=np.asarray(GROUP_NAMES), **cols, **meta)
        print(f"[run_log] wrote {path} ({len(r)} steps, schema v1)")
        return len(r)
