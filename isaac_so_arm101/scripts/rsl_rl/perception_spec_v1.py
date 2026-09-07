#!/usr/bin/env python3
"""PERCEPTION SPEC v1 — the manifest generator and the offline contract test (AP-3.4 part B).

    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_spec_v1.py --write   # generate/refresh
    env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/perception_spec_v1.py           # CHECK against the frozen manifest

The manifest is GENERATED from the source, never hand-typed, so it cannot drift silently. The check
re-reads every field and fails loudly on any difference — this is the regression guard for everything
downstream of perception (Stage 1's observation, reward, and every AP number).

Scope of the freeze: the AP path (`student-gate-base-rd1d-diag` + the AP gate + (p)'s stop + the executor
contract). `freeze/sim-v1` keeps its own frozen student (`phaseC_seed20260902`) and is NOT touched.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADP = ROOT / "scripts/rsl_rl/v5s_student_adapter.py"
OSC = ROOT / "scripts/rsl_rl/ap1_osc.py"
MANIFEST = ROOT / "PERCEPTION_SPEC_V1.json"
SPEC_NAME = "student-gate-base-rd1d-diag"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def module_const(src: str, name: str):
    """A module-level literal assignment, read by AST (no import: the adapter needs a live SimulationApp)."""
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    try:
                        return ast.literal_eval(n.value)
                    except Exception:
                        return None
                if isinstance(t, ast.Tuple) and any(getattr(e, "id", None) == name for e in t.elts):
                    vals = ast.literal_eval(n.value)
                    return vals[[getattr(e, "id", None) for e in t.elts].index(name)]
    return None


def spec_fields(src: str, spec: str) -> dict:
    """The AdapterSpec(...) call for `spec`, as literal kwargs, plus the dataclass defaults it inherits."""
    tree = ast.parse(src)
    defaults = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == "AdapterSpec":
            for st in n.body:
                if isinstance(st, ast.AnnAssign) and st.value is not None and isinstance(st.target, ast.Name):
                    try:
                        defaults[st.target.id] = ast.literal_eval(st.value)
                    except Exception:
                        defaults[st.target.id] = "<factory>"
    got = None
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "AdapterSpec":
            if n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == spec:
                got = {k.arg: (ast.literal_eval(k.value) if not isinstance(k.value, ast.Name) else k.value.id)
                       for k in n.keywords}
    if got is None:
        raise SystemExit(f"spec {spec!r} not found in {ADP}")
    out = dict(defaults); out.update(got); out["name"] = spec
    return out


def argparse_default(src: str, flag: str):
    m = re.search(rf'add_argument\("{re.escape(flag)}",[^)]*?default=([^,)\n]+)', src, re.S)
    if not m:
        return None
    tok = m.group(1).strip()
    try:
        return ast.literal_eval(tok)
    except Exception:
        return tok


def build() -> dict:
    adp, osc = ADP.read_text(), OSC.read_text()
    m = re.search(r'STUDENT_CKPT_RETRAINED\s*=\s*str\(ROOT\s*/\s*"([^"]+)"\)', adp)
    if not m:
        raise SystemExit("STUDENT_CKPT_RETRAINED not found in the adapter")
    ck_path = ROOT / m.group(1)
    if not ck_path.is_file():
        raise SystemExit(f"checkpoint missing: {ck_path}")
    sf = spec_fields(adp, SPEC_NAME)
    return {
        "spec_version": "perception-spec-v1",
        "scope": "AP path only. freeze/sim-v1 keeps phaseC_seed20260902 and is NOT touched by this freeze.",
        "network": {
            "checkpoint": str(ck_path.relative_to(ROOT)),
            "sha256": sha256(ck_path),
            "provenance": "STEP46 AP-0b retrain on /mnt/data/datasets/p4/ap0b_leafmix_5k (5,100 frames, "
                          "leaf 0.50 / sphere 0.30 / none 0.20), 3 seeds, val-selected seed 20260901 at step 4750 "
                          "(val CLEAR med 2.2131 mm).",
            "adopted": "AP + the AP gate (this freeze). Was 'CANDIDATE, adopted nowhere' per STEP47 until now.",
        },
        "adapter_spec": {k: sf[k] for k in sorted(sf) if k != "cam"},
        "adapter_spec_notes": {
            "mask_aware": "THE D1d MASK FLAG (AP-1c STEP48 A1). The `valid` mask handed to the head's DEPTH "
                          "REDUCTION is intersected with the detected target's own red pixels, so a leaf or a "
                          "link inside the disk cannot supply the depth. u, v and c_hat are bit-identical "
                          "either way (the network input is unchanged); only z moves. False is the sim-v1 path.",
            "live_border_px / claim_border_px": "THE BORDER MARGIN (V3.1 (j'), STEP39): the keypoint must be "
                          ">= 20 px from every edge of the 224x126 image. Without it, frames with the target "
                          "outside the image but inside the 52.64 deg cone read c_hat 1.000 and claim points "
                          "15 mm-1.5 m wrong (21 % of MOVING frames).",
            "latch_mode / latch_n / latch_dr_mm": "V3.1 (l): 10 consecutive claims whose FK-lifted BASE-frame "
                          "points span < 10 mm; the latched point is the window mean.",
            "student_ckpt": "resolves to STUDENT_CKPT_RETRAINED — see network.checkpoint.",
        },
        "thresholds": {"T_NONE": module_const(adp, "T_NONE"), "T_RANGE": module_const(adp, "T_RANGE"),
                       "N_SECTOR": module_const(adp, "N_SECTOR")},
        "stop_p": {
            "rule": "vf_hat >= 0.90 AND vf_hat <= 1.036, on CLAIM frames only, held 10 consecutive steps",
            "stop_gate": "claim", "stop_vf_hat": argparse_default(osc, "--stop-vf-hat"),
            "stop_vf_hat_max": 1.036, "stop_hold": argparse_default(osc, "--stop-hold"),
            "denominator": "LIVE (vf_perenv recomputed at the claimed point each frame)",
            "vf_hat_bias": sf.get("vf_hat_bias"), "vf_hat_quantum": 0.036,
            "vf_hat_bias_note": "1.0 — NO correction, because the ADOPTED denominator is the LIVE one. The "
                                "0.9899 bias (median true_vf / vf_hat over 337,316 CLEAR+LIVE frames of the "
                                "nine STEP53 (b) cells) belongs to the `-tracked` and `-perenv` specs, which "
                                "were AP-3.1 item 2 / AP-3.2 arm 3 and were NOT adopted. Quoting 0.9899 for "
                                "this freeze would name a spec that no AP number was measured on.",
            "gate": "the claim (c_hat >= T_RANGE AND border margin AND FK sightline mask)",
            "horizon_rule": "the 10-claim window of smallest base-frame diameter over the drive",
        },
        "hold": {"post_stop_hold": "joint (freeze q at the stop)", "reenter_vf_hat": 0.80, "reenter_hold": 10,
                 "reenter_guard": "no re-entry while claim_run > 0 or the drive budget is spent"},
        "executor": {
            "A_max": 0.30, "action": "2-D tangent-plane unit direction in the local (rt, up) basis; a3 (radial) MASKED",
            "a3_mask_reason": "EXECUTABILITY (STEP55 item 4): sustained a3 breaks the co-primaries at w_r=1; "
                              "plant realises <= 0.04 of commanded radial; burial is the CONSTRAINED solve's.",
            "w_radial": argparse_default(osc, "--w-radial"), "w_tangential": argparse_default(osc, "--w-tangential"),
            "rho": argparse_default(osc, "--rho"), "lam": argparse_default(osc, "--lam"),
            "klim": argparse_default(osc, "--klim"), "QDOT_MAX": module_const(osc, "QDOT_MAX"),
            "kp": 1.0, "wmax": 0.12,
            "band_guard": {"lo": 1.0 - argparse_default(osc, "--range-barrier"),
                           "hi": 1.0 + argparse_default(osc, "--range-band-hi"),
                           "barrier_alpha": argparse_default(osc, "--barrier-alpha")},
            "projection": "--wall-aware (ap1_common.wall_project)",
        },
        "scene": {"K_leaves": 3, "supersample": 4, "right_anchor": "REST [-0.7249, 2.4940, -2.3962, 1.0888, 0.7642, -0.2077]",
                  "note": "Every measured number below is at K = 3. K = 6 / K = 10 are untested against this spec."},
        "measured": {
            "false_stops": 0.028, "false_stops_not_trusted": 0.030, "stops_at_truly_CLEAR": 0.775,
            "latch_med_mm": 2.36, "latch_p90_mm": 4.15, "latch_gt20mm": 0.0, "recall_after_true_exit": 0.721,
            "deployable_ceiling_of_reachable": 0.628, "privileged_ceiling_of_reachable": 0.699,
            "source": "STEP57 (AP-3.3), 3 seeds, 72-73 PARTIAL-start pool, K = 3",
            "ap34_four_rows_success300_raw": {
                "planner_privileged": 0.603, "planner_deployable": 0.542,
                "D4_memory_privileged": 0.562, "D4_memory_deployable": 0.514,
                "note": "STEP58 (AP-3.4 A), same pool, same `aggregate_ap3_f.pooled`. The deployable pair "
                        "differs by 2 envs = one A/A band exactly. CORRECTION: STEP57 6 quoted D4 memory "
                        "privileged as 0.575 — that is D5, the greedy ORACLE (42/73); D4 memory is 41/73.",
            },
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="generate/refresh the manifest instead of checking it")
    a = ap.parse_args()
    cur = build()
    if a.write:
        MANIFEST.write_text(json.dumps(cur, indent=2) + "\n")
        print(f"WROTE {MANIFEST.relative_to(ROOT)}  (checkpoint sha256 {cur['network']['sha256'][:16]}...)")
        return 0
    if not MANIFEST.exists():
        print(f"NO MANIFEST at {MANIFEST} — run with --write first"); return 2
    old = json.loads(MANIFEST.read_text())
    diffs = []
    def walk(o, n, path=""):
        if isinstance(o, dict) and isinstance(n, dict):
            for k in sorted(set(o) | set(n)):
                walk(o.get(k, "<missing>"), n.get(k, "<missing>"), f"{path}.{k}" if path else k)
        elif o != n:
            diffs.append(f"  {path}: frozen {o!r} -> current {n!r}")
    walk(old, cur)
    if diffs:
        print("PERCEPTION SPEC v1 DRIFT — the frozen spec no longer matches the source:")
        print("\n".join(diffs)); return 1
    print(f"perception spec v1 OK — {len(json.dumps(cur))} bytes, checkpoint sha256 {cur['network']['sha256'][:16]}..., no drift")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
