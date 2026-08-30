"""P0.5 — turn the sweep CSVs into the report tables.

Pure CPU, no Isaac, no new dependencies.

    env -u PYTHONPATH .venv/bin/python p05_results/analyse_p05.py

Reporting rules this script enforces, from the P0.5 brief:

  * DETECTION RATE IS THE FIRST COLUMN OF EVERY TABLE (§7). Mean error over detected
    frames only is survivorship-biased, so no error number is ever printed without the
    detection rate that produced it sitting in the same row.
  * The PRE-REGISTERED predicted floor (§6) sits beside the measured one and any cell
    off by more than 2x is FLAGGED. An unflagged sweep is a precondition for concluding
    anything.
  * The three buckets (§9) are reported separately and never merged: quantisation floor,
    recovery of the injected mount perturbation, systematic geometric bias.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import defaultdict

from isaac_so_arm101.perception.bench import BIAS_SPEC_M

MAIN = "p05_results/p05_resolution_sweep.csv"
PREREG = "p05_results/prereg_predicted_floor.csv"
CONTROLS = [
    ("rot 1.0 deg", "p05_results/p05_control_rot1deg.csv"),
    ("trans 5.0 mm", "p05_results/p05_control_trans5mm.csv"),
]
# The acceptance spec is defined ONCE, in perception/bench.py, and imported here.
# Restating it would make this script a second definition site for the project's own
# requirement -- the exact failure mode the mount constant already has 13 times over.
BUDGET_CM = BIAS_SPEC_M * 100.0        # 2 cm/axis bias, from bench.BIAS_SPEC_M
PATCH = 14
RADIUS_MM = 25.0

INT_COLS = {"width", "height", "rep", "detected", "area_px", "pose_id", "control",
            "n_valid_px", "n_core_px", "eroded", "n_cams_mounted"}
STR_COLS = {"resolution", "distance", "position", "detector", "antialiasing",
            "depth_annotator", "patch_grid", "rgb_shape", "depth_shape"}


def load(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in list(r.items()):
            if v == "" or v is None:
                r[k] = None
            elif k in STR_COLS:
                pass
            elif k in INT_COLS:
                r[k] = int(float(v))
            else:
                r[k] = float(v)
    return rows


rows = load(sys.argv[1] if len(sys.argv) > 1 else MAIN)
if not rows:
    raise SystemExit(f"no sweep CSV at {MAIN}")
prereg = {(r["resolution"], r["distance"]): r for r in load(PREREG)}

RES = sorted({r["resolution"] for r in rows}, key=lambda s: int(s.split("x")[0]))
DIST = ["near", "nominal", "far"]
POS = ["center", "horiz", "vert", "edge"]
DET = "permissive"      # headline detector; the strict one is reported alongside


# ------------------------------------------------------------------ statistics
def q(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] * (c - k) + s[c] * (k - f)


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def ci95(v):
    """Half-width of the 95% CI on the mean. Normal approximation; n is >= 100 per cell
    by construction, so the approximation is the right one."""
    n = len(v)
    if n < 2:
        return float("nan")
    m = mean(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    return 1.96 * sd / math.sqrt(n)


def sel(rs, det=DET, **kw):
    out = [r for r in rs if r["detector"] == det]
    for k, v in kw.items():
        out = [r for r in out if r[k] == v]
    return out


def hits(rs):
    return [r for r in rs if r["detected"] == 1 and r.get("err_mm") is not None]


def detrate(rs):
    return 100.0 * sum(r["detected"] for r in rs) / len(rs) if rs else float("nan")


def bar(t):
    print("\n" + "=" * 118)
    print(t)
    print("=" * 118)


def patchgrid(res):
    w, h = (int(x) for x in res.split("x"))
    return f"{w//PATCH}x{h//PATCH}", (w // PATCH) * (h // PATCH)


# ------------------------------------------------------------------- provenance
bar("P0.5 — RUN PROVENANCE")
r0 = rows[0]
n_poses = len({r["pose_id"] for r in rows})
cells = defaultdict(int)
for r in sel(rows):
    cells[(r["resolution"], r["distance"], r["position"])] += 1
n_min = min(cells.values())
print(f"  depth annotator ......... {r0['depth_annotator']}   (Z, not ray length -- §5.2)")
print(f"  antialiasing ............ {r0['antialiasing']}   (DLSS would resample the very "
      f"variable under study)")
print(f"  distinct target poses ... {n_poses}")
print(f"  cells ................... {len(cells)} (resolution x distance x image-region)")
print(f"  N per cell .............. min {n_min}, max {max(cells.values())}"
      + ("   OK, meets N >= 100" if n_min >= 100 else "   *** BELOW THE N >= 100 REQUIREMENT ***"))
print(f"  sphere-centre correction. applied (+{RADIUS_MM:.0f} mm along the viewing ray); "
      f"err_uncorrected_mm is the §5.1 sanity column")

# ------------------------------------------------------- table 1: the resolution table
bar("TABLE 1 — RESOLUTION SUMMARY. Detection rate first (§7); errors in mm; "
    "predicted vs measured (§6)")
print(f"{'resolution':>10s} {'patches':>8s} {'det%':>6s} {'det% ':>6s} {'d_px':>6s} "
      f"{'mean':>7s} {'+-95%':>6s} {'med':>7s} {'p90':>7s} {'p95':>7s} {'max':>8s} "
      f"{'pred':>7s} {'meas/pred':>10s} {'flag':>5s} {'uncorr':>7s}")
print(f"{'':>10s} {'(14px)':>8s} {'perm':>6s} {'strict':>6s} {'@0.5m':>6s} "
      + " " * 54 + f"{'floor':>7s} {'(median)':>10s}")
print("-" * 118)
t1 = {}
for res in RES:
    rs = sel(rows, resolution=res)
    h = hits(rs)
    e = [r["err_mm"] for r in h]
    unc = [r["err_uncorrected_mm"] for r in h]
    grid, npatch = patchgrid(res)
    dpx = prereg[(res, "nominal")]["d_px_pred"] if (res, "nominal") in prereg else float("nan")
    # Predicted floor for the resolution = the nominal-distance cell, the mid condition.
    pred = prereg[(res, "nominal")]["floor_pred_mm"] if (res, "nominal") in prereg else float("nan")
    t1[res] = dict(det=detrate(rs), e=e, pred=pred, dpx=dpx, npatch=npatch)
    if not e:
        print(f"{res:>10s} {grid:>8s} {detrate(rs):5.1f}% "
              f"{detrate(sel(rows, det='strict', resolution=res)):5.1f}% {dpx:6.2f}"
              + "        -" * 7 + "      -      -")
        continue
    med = q(e, .5)
    ratio = med / pred if pred == pred and pred > 0 else float("nan")
    flag = "FLAG" if (ratio == ratio and (ratio > 2.0 or ratio < 0.5)) else ""
    print(f"{res:>10s} {grid:>8s} {detrate(rs):5.1f}% "
          f"{detrate(sel(rows, det='strict', resolution=res)):5.1f}% {dpx:6.2f} "
          f"{mean(e):7.2f} {ci95(e):6.2f} {med:7.2f} {q(e,.90):7.2f} {q(e,.95):7.2f} "
          f"{max(e):8.2f} {pred:7.2f} {ratio:10.2f} {flag:>5s} {mean(unc):7.2f}")
print("-" * 118)
print("  det% perm = permissive detector (>=1 red pixel with valid depth); det% strict =")
print("  the deployed thresholds from target_pose_from_camera.py (>=8 px, hard colour cut).")
print("  meas/pred is measured MEDIAN over the §6 pre-registered floor at the nominal")
print("  distance. FLAG marks a cell more than 2x off in either direction.")
print(f"  uncorr = mean error WITHOUT the sphere-centre correction; it should sit near")
print(f"  {RADIUS_MM:.0f} mm at every resolution and NOT shrink -- that is the §5.1 check.")

# ---------------------------------------------------- table 1b: per-axis and components
bar("TABLE 1b — ERROR COMPONENTS (mm). Per-axis magnitudes, pixel and depth terms")
print(f"{'resolution':>10s} {'det%':>6s} {'|ex|':>7s} {'|ey|':>7s} {'|ez|':>7s} "
      f"{'pix px':>7s} {'|dz| mm':>8s} {'vdepth':>7s} {'core px':>8s} {'eroded%':>8s}")
print("-" * 118)
for res in RES:
    rs = sel(rows, resolution=res)
    h = hits(rs)
    if not h:
        print(f"{res:>10s} {detrate(rs):5.1f}%" + "        -" * 8)
        continue
    print(f"{res:>10s} {detrate(rs):5.1f}% "
          f"{mean([abs(r['err_x_mm']) for r in h]):7.2f} "
          f"{mean([abs(r['err_y_mm']) for r in h]):7.2f} "
          f"{mean([abs(r['err_z_mm']) for r in h]):7.2f} "
          f"{mean([r['pix_err_px'] for r in h]):7.3f} "
          f"{mean([abs(r['depth_err_mm']) for r in h]):8.2f} "
          f"{mean([r['valid_depth_frac'] for r in h]):7.3f} "
          f"{mean([r['n_core_px'] for r in h]):8.1f} "
          f"{100.0*mean([r['eroded'] for r in h]):7.1f}%")
print("-" * 118)
print("  core px = pixels surviving the erosion, i.e. what the depth median is taken over.")
print("  eroded% = share of samples where erosion left a non-empty mask. Below 100% the")
print("  depth median fell back to the full mask for those samples and carries flying-pixel")
print("  contamination -- read that resolution's depth term with that in mind.")

# ------------------------------------------------------------- table 2: by distance
bar("TABLE 2 — ERROR vs TARGET DISTANCE (mm). Detection rate first in every cell")
hdr = f"{'resolution':>10s}"
for d in DIST:
    hdr += f" | {d+' det%':>10s} {'med':>6s} {'p95':>6s} {'d_px':>6s}"
print(hdr)
print("-" * 118)
for res in RES:
    line = f"{res:>10s}"
    for d in DIST:
        rs = sel(rows, resolution=res, distance=d)
        h = hits(rs)
        dpx = prereg[(res, d)]["d_px_pred"] if (res, d) in prereg else float("nan")
        if h:
            line += (f" | {detrate(rs):9.1f}% {q([r['err_mm'] for r in h],.5):6.2f} "
                     f"{q([r['err_mm'] for r in h],.95):6.2f} {dpx:6.2f}")
        else:
            line += f" | {detrate(rs):9.1f}% {'-':>6s} {'-':>6s} {dpx:6.2f}"
    print(line)
print("-" * 118)
print("  d_px is the PREDICTED apparent target diameter in pixels at that distance. It")
print("  explains the whole sweep: where d_px falls under ~2 the target is at the sampling")
print("  limit and detection, not localisation, is what fails.")

# --------------------------------------------------------- table 3: by image position
bar("TABLE 3 — ERROR vs IMAGE POSITION (mm). Separates quantisation from projection/FOV")
hdr = f"{'resolution':>10s}"
for pn in POS:
    hdr += f" | {pn+' det%':>10s} {'med':>6s} {'p95':>6s}"
print(hdr)
print("-" * 118)
for res in RES:
    line = f"{res:>10s}"
    for pn in POS:
        rs = sel(rows, resolution=res, position=pn)
        h = hits(rs)
        if h:
            line += (f" | {detrate(rs):9.1f}% {q([r['err_mm'] for r in h],.5):6.2f} "
                     f"{q([r['err_mm'] for r in h],.95):6.2f}")
        else:
            line += f" | {detrate(rs):9.1f}% {'-':>6s} {'-':>6s}"
    print(line)
print("-" * 118)
print("  A LARGE centre->edge growth would indicate a projection/FOV term. Note that a")
print("  depth-convention mix-up (ray length fed to a Z slot) produces exactly this")
print("  signature, which is why the convention is asserted in the test suite rather than")
print("  inferred from this table.")
off = {}
for res in RES:
    hc = hits(sel(rows, resolution=res, position="center"))
    he = hits(sel(rows, resolution=res, position="edge"))
    if hc and he:
        off[res] = q([r["err_mm"] for r in he], .5) - q([r["err_mm"] for r in hc], .5)
if off:
    print("  centre -> edge median growth (mm): "
          + "  ".join(f"{k} {v:+.2f}" for k, v in off.items()))

# ------------------------------------------------- BUCKET 1/3 separation (§9)
bar("§9 BUCKET 1 vs BUCKET 3 — quantisation floor separated from systematic bias")
print(f"{'resolution':>10s} {'det%':>6s} | {'BUCKET 3: systematic bias (mm)':^34s} | "
      f"{'BUCKET 1: quantisation floor (mm)':^40s}")
print(f"{'':>10s} {'':>6s} | {'bias_x':>10s} {'bias_y':>10s} {'bias_z':>10s} | "
      f"{'med |e-bias|':>13s} {'p95':>8s} {'+-95% CI':>9s} {'pred':>7s}")
print("-" * 118)
bucket1 = {}
for res in RES:
    rs = sel(rows, resolution=res)
    h = hits(rs)
    if not h:
        continue
    bx = mean([r["err_x_mm"] for r in h])
    by = mean([r["err_y_mm"] for r in h])
    bz = mean([r["err_z_mm"] for r in h])
    deb = [math.dist((r["err_x_mm"], r["err_y_mm"], r["err_z_mm"]), (bx, by, bz)) for r in h]
    bucket1[res] = deb
    print(f"{res:>10s} {detrate(rs):5.1f}% | {bx:10.2f} {by:10.2f} {bz:10.2f} | "
          f"{q(deb,.5):13.2f} {q(deb,.95):8.2f} {ci95(deb):9.2f} {t1[res]['pred']:7.2f}")
print("-" * 118)
print("  BUCKET 3 is the mean SIGNED error per axis: whatever survives the sphere-centre")
print("  correction, the ellipse-centroid approximation, and any residual off-axis term.")
print("  BUCKET 1 removes it, leaving the scatter that resolution actually controls. The")
print("  split exists so bucket 3 does not leak into bucket 1 and make the floor look worse.")

# ------------------------------------------------- paired per-pose deltas (§4.2)
bar("§4.2 PAIRED PER-POSE DELTAS — every resolution against the finest, same pose")
ref = RES[-1]
by_pose = defaultdict(dict)
for r in sel(rows):
    if r["detected"] == 1 and r.get("err_mm") is not None:
        by_pose[r["pose_id"]][r["resolution"]] = r["err_mm"]
print(f"  reference = {ref}")
print(f"{'resolution':>10s} {'n paired':>9s} {'mean delta':>11s} {'+-95% CI':>9s} "
      f"{'median delta':>13s} {'% poses worse':>14s}")
print("-" * 118)
for res in RES:
    d = [v[res] - v[ref] for v in by_pose.values() if res in v and ref in v]
    if not d:
        continue
    worse = 100.0 * sum(1 for x in d if x > 0) / len(d)
    print(f"{res:>10s} {len(d):9d} {mean(d):11.2f} {ci95(d):9.2f} {q(d,.5):13.2f} "
          f"{worse:13.1f}%")
print("-" * 118)
print("  Paired on pose id, so scene, lighting, target pose and camera pose are shared")
print("  byte-for-byte and the delta is sampling density alone. A CI that excludes zero is")
print("  a real resolution effect; one that straddles it is not.")

# ------------------------------------------------ geometric localisation floor (headline)
bar("§10 HEADLINE — GEOMETRIC LOCALISATION FLOOR (cm) and headroom to the 2 cm/axis budget")
print(f"{'resolution':>10s} {'patches':>8s} {'det%':>6s} {'floor med':>10s} {'floor p95':>10s} "
      f"{'worst-axis':>11s} {'headroom':>10s} {'verdict':>28s}")
print(f"{'':>10s} {'':>8s} {'':>6s} {'cm':>10s} {'cm':>10s} {'bias cm':>11s} {'cm':>10s}")
print("-" * 118)
verdicts = {}
for res in RES:
    rs = sel(rows, resolution=res)
    h = hits(rs)
    grid, npatch = patchgrid(res)
    dr = detrate(rs)
    if not h:
        print(f"{res:>10s} {grid:>8s} {dr:5.1f}%" + "         -" * 4
              + f" {'NO DETECTION':>28s}")
        verdicts[res] = "no detection"
        continue
    e = [r["err_mm"] for r in h]
    fmed, fp95 = q(e, .5) / 10.0, q(e, .95) / 10.0
    worst_axis = max(abs(mean([r[f"err_{a}_mm"] for r in h])) for a in "xyz") / 10.0
    head = BUDGET_CM - fp95
    if dr < 99.0:
        v = f"detection-limited ({dr:.0f}%)"
    elif fp95 > BUDGET_CM:
        v = "FALSIFIED: floor > budget"
    elif head > 1.5:
        v = "not excluded, wide headroom"
    else:
        v = "not excluded, thin headroom"
    verdicts[res] = v
    print(f"{res:>10s} {grid:>8s} {dr:5.1f}% {fmed:10.3f} {fp95:10.3f} {worst_axis:11.3f} "
          f"{head:10.3f} {v:>28s}")
print("-" * 118)
print("  Headroom = 2 cm budget minus the p95 3-D floor. The budget is the EXISTING")
print("  project requirement (bias <= 2 cm per axis); no new threshold is invented here.")
print("  READ THE VERDICTS AS ASYMMETRIC (§2.1): a floor already above the budget FALSIFIES")
print("  that resolution. A floor comfortably below it does NOT validate the resolution --")
print("  GT target pose and GT camera pose are exact in sim, so real intrinsics error,")
print("  hand-eye error, ZED depth noise and detection error on real texture are all")
print("  excluded. These numbers are a LOWER BOUND.")

# ---------------------------------------------------------------- §8 nudge control
bar("§8 NEGATIVE CONTROL — recovery of a mount perturbation injected into the RENDER path")
any_ctl = False
for label, path in CONTROLS:
    crows = load(path)
    if not crows:
        print(f"  {label:>14s}: {path} not present")
        continue
    any_ctl = True
    deg = crows[0]["nudge_deg"]
    mm = crows[0]["nudge_mm"]
    print(f"\n  CONTROL: {label}   (--nudge-deg {deg}  --nudge-mm {mm})")
    print(f"  {'resolution':>10s} {'det%':>6s} {'injected mm':>12s} {'recovered mm':>13s} "
          f"{'+-95% CI':>9s} {'ratio':>7s} {'residual mm':>12s} {'norm':>18s}")
    print("  " + "-" * 114)
    ratios, norms = [], []
    for res in RES:
        rs = sel(crows, resolution=res)
        h = hits(rs)
        if not h:
            print(f"  {res:>10s} {detrate(rs):5.1f}%" + "            -" * 6)
            continue
        inj = mean([r["injected_mm"] for r in h])
        rec = [r["recovered_injected_mm"] for r in h]
        resid = mean([r["err_mm"] for r in h])
        ratio = mean(rec) / inj if inj > 0 else float("nan")
        ratios.append(ratio)
        if deg:
            nrm, unit = mean(rec) / 10.0 / deg, "cm/deg"
        else:
            nrm, unit = mean(rec) / 10.0 / mm, "cm/mm"
        norms.append(nrm)
        print(f"  {res:>10s} {detrate(rs):5.1f}% {inj:12.3f} {mean(rec):13.3f} "
              f"{ci95(rec):9.3f} {ratio:7.3f} {resid:12.3f} {nrm:12.4f} {unit:>5s}")
    print("  " + "-" * 114)
    if len(norms) >= 2:
        spread = max(norms) - min(norms)
        rel = spread / (sum(norms) / len(norms)) if norms else float("nan")
        # Least-squares slope of the normalised recovery against log2(width): flat means
        # the two paths are decoupled, which is the definition of done for the control.
        xs = [math.log2(int(r.split("x")[0])) for r in RES[:len(norms)]]
        xm, ym = mean(xs), mean(norms)
        den = sum((x - xm) ** 2 for x in xs)
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, norms)) / den if den else 0.0
        ok = rel < 0.10
        print(f"  FLATNESS CHECK: normalised recovery spread {spread:.4f} {unit} "
              f"({100*rel:.1f}% of mean), slope {slope:+.4f} {unit} per doubling of width")
        msg = ("FLAT: the render and recovery paths are decoupled, control VALID" if ok
               else "NOT FLAT: the paths may be coupled, control INVALID -- "
                    "do not quote the number")
        print(f"  -> {msg}")
        print(f"  Recovered residual (err_mm) is the pipeline error AFTER accounting for the")
        print(f"  injection; it should match the main sweep's floor at the same resolution.")
if not any_ctl:
    print("  no control CSVs found -- run the two --place-mount nudge sweeps")

# ---------------------------------------------------------------- throughput
bar("§10.2 THROUGHPUT — indicative only, plus a patch-count backbone estimate")
print(f"{'resolution':>10s} {'patches':>8s} {'n patch':>8s} {'readback ms':>12s} "
      f"{'shared render':>14s} {'rel. backbone':>14s}")
print(f"{'':>10s} {'(14px)':>8s} {'tokens':>8s} {'per camera':>12s} {'ms (6 cams)':>14s} "
      f"{'cost vs 98x70':>14s}")
print("-" * 118)
base_np = patchgrid(RES[0])[1]
for res in RES:
    rs = hits(sel(rows, resolution=res)) or sel(rows, resolution=res)
    grid, npatch = patchgrid(res)
    rb = mean([r["readback_ms"] for r in rs])
    fr = mean([r["frame_ms_shared"] for r in rs])
    print(f"{res:>10s} {grid:>8s} {npatch:8d} {rb:12.3f} {fr:14.3f} {npatch/base_np:13.1f}x")
print("-" * 118)
print("  CAVEAT (§10.2): these are SINGLE-ENV numbers with six cameras mounted on one")
print("  stage, and sim.render() drives every render product at once -- so the shared")
print("  render column is the cost of all six together, not of one. Neither number")
print("  extrapolates to the intended training env count, where per-env render cost is")
print("  amortised differently and tiling dominates. Treat as INDICATIVE ONLY.")
print("  The backbone cost is NOT in these columns. A ViT's attention is O(n_patches^2)")
print("  and its MLP O(n_patches), so the last column -- patch-token count relative to")
print("  98x70 -- is the honest first-order estimate of the per-image backbone cost.")

# ---------------------------------------------------------------- frames
bar("§11 SAVED FRAMES")
fi = "p05_results/frames/frame_index.csv"
if os.path.exists(fi):
    fr = list(csv.DictReader(open(fi)))
    print(f"  {len(fr)} representative poses, 3 panels each (rgb / depth / mask) in "
          f"p05_results/frames/")
    print(f"  naming: <W>x<H>_<distance>_{{rgb,depth,mask}}.png")
    print(f"  mask overlay: green = detected mask, WHITE cross = ground-truth centre, "
          f"BLACK cross = recovered centroid")
    print()
    print(f"  {'resolution':>10s} {'distance':>9s} {'d_px':>6s} {'mask px':>8s} "
          f"{'core px':>8s} {'pix err':>8s} {'depth err mm':>13s} {'err mm':>8s} "
          f"{'uncorr mm':>10s}")
    for r in fr:
        print(f"  {r['resolution']:>10s} {r['distance']:>9s} {float(r['d_px_pred']):6.2f} "
              f"{int(r['area_px']):8d} {int(r['n_core_px']):8d} "
              f"{float(r['pix_err_px']):8.3f} {float(r['depth_err_mm']):13.3f} "
              f"{float(r['err_mm']):8.3f} {float(r['err_uncorrected_mm']):10.3f}")
else:
    print("  no frame index -- run with --dump-frames")

print()
