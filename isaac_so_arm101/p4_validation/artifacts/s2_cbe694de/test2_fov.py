"""TEST 2 -- the FOV question, in closed form. No renderer: this is arithmetic."""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/data/isaac_so_arm101/src")
from isaac_so_arm101.perception import labels

# ---------------------------------------------------------------- 2.1 PROVENANCE
# The one measurement both in-repo numbers descend from: the ZED wrapper's published
# camera_info, CLAUDE_CODE_TERMINAL_2026-07-09.md section 2.
FX = FY = 183.23
CX, CY = 240.9, 139.4
W_REAL, H_REAL = 480, 270

print("="*88)
print("TEST 2.1  PROVENANCE -- are 37.3 and 36.4 two constants, or two conventions?")
print("="*88)
print(f"  the single source: camera_info fx=fy={FX}, cx={CX}, cy={CY} @ {W_REAL}x{H_REAL}\n")
rows = [
    ("atan(cx/fx)      -- optical axis to the RIGHT edge", math.degrees(math.atan(CX/FX)), "52.7  (v5s_obs:93)"),
    ("atan((W-cx)/fx)  -- optical axis to the LEFT edge",  math.degrees(math.atan((W_REAL-CX)/FX)), ""),
    ("atan((W/2)/fx)   -- HALF of the full horizontal FOV",math.degrees(math.atan((W_REAL/2)/FX)), "52.6  (STRATEGY_V2 P0.6)"),
    ("atan(cy/fy)      -- optical axis to the BOTTOM edge",math.degrees(math.atan(CY/FY)), "37.3  (v5s_obs:94)"),
    ("atan((H-cy)/fy)  -- optical axis to the TOP edge",   math.degrees(math.atan((H_REAL-CY)/FY)), ""),
    ("atan((H/2)/fy)   -- HALF of the full vertical FOV",  math.degrees(math.atan((H_REAL/2)/FY)), "36.4  (STRATEGY_V2 P0.6)"),
]
for lbl, v, match in rows:
    print(f"  {lbl:<52} {v:7.3f} deg   {match}")
print(f"\n  cy = {CY} is {CY - H_REAL/2:+.1f} px off the image centre, so the vertical field is")
print(f"  ASYMMETRIC: {math.degrees(math.atan(CY/FY)):.2f} deg down / "
      f"{math.degrees(math.atan((H_REAL-CY)/FY)):.2f} deg up.")
print("  => NEITHER number drifted. Both are exact, from the SAME K, under two conventions:")
print("     37.3 = the larger asymmetric half (principal point).")
print("     36.4 = half the total vertical FOV (image centre).")

print("\n  WHICH CONVENTION DOES THE SIM USE?  labels.vertical_half_fov_deg is")
print("     atan((0.5*height)/K[1,1])  -- the IMAGE-CENTRE convention (sim cx,cy are exact centres).")
K_sim = labels.default_intrinsics()
v_sim = labels.vertical_half_fov_deg(K_sim)
h_sim = math.degrees(math.atan((0.5*labels.IMAGE_WIDTH)/K_sim[0,0]))
print(f"     sim @154x112: fx=fy={K_sim[0,0]:.4f}  horizontal {h_sim:.2f} deg  vertical {v_sim:.2f} deg")
print(f"\n  LIKE FOR LIKE, the gap the handoff should have quoted is against 36.41, not 37.26:")
print(f"     vertical gap  {v_sim:.2f} - 36.41 = {v_sim-36.41:+.2f} deg   (handoff says +8.79, using 37.3)")
print(f"     horizontal    {h_sim:.2f} - 52.64 = {h_sim-52.64:+.2f} deg")

print("\n  AND THE MEASUREMENT ITSELF IS THE OPEN 5.8% fx DEFECT:")
FX_IMPLIED = 193.8   # physics-implied, same doc: PnP 0.695 vs depth/tape 0.735
for f, tag in ((FX, "published 183.23"), (FX_IMPLIED, "physics-implied 193.8")):
    print(f"     fx={f:6.2f} ({tag:22}) -> vertical half {math.degrees(math.atan((H_REAL/2)/f)):5.2f} deg"
          f"   gap {v_sim-math.degrees(math.atan((H_REAL/2)/f)):+5.2f} deg")

# ------------------------------------------------- 2.3 THE DEPLOYMENT ERROR, IN mm
print("\n" + "="*88)
print("TEST 2.3  THE ERROR IS AT DEPLOYMENT, NOT IN THE DATASET")
print("="*88)
print("""  In-dataset ground-truth error is ZERO BY CONSTRUCTION: make_label projects through
  the sim's own K, so labels and images share one camera. The error appears only when a
  REAL image is resized to 154x112 and read by a network whose pixel->ray map is K_sim.""")

def K_from(fx, fy, cx, cy):
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], float)

def resized(sx, sy):
    return K_from(FX*sx, FY*sy, CX*sx, CY*sy)

cases = {
    "STRETCH 480x270 -> 154x112 (aspect broken, 16:9 -> 11:8)":
        resized(154/480, 112/270),
    "ASPECT-PRESERVING: crop to 11:8 then scale (sy = sx)":
        resized(154/480, 154/480),
}
Z = 0.5
print(f"\n  target range Z = {Z} m; 'offset' is pixels from the principal point in the 154x112 image")
for name, K_r in cases.items():
    print(f"\n  {name}")
    print(f"    real-resized  fx={K_r[0,0]:6.2f}  fy={K_r[1,1]:6.2f}   "
          f"sim  fx=fy={K_sim[0,0]:6.2f}   fy ratio {K_r[1,1]/K_sim[1,1]:.3f}")
    print(f"    {'offset px':>10} {'true ang':>9} {'read as':>9} {'d ang':>7} "
          f"{'HORIZ err mm':>13} {'VERT err mm':>12}")
    for d in (5, 10, 20, 30, 45):
        for axis, (f_r, f_s) in (("h", (K_r[0,0], K_sim[0,0])), ("v", (K_r[1,1], K_sim[1,1]))):
            pass
        a_true_h = math.atan(d/K_r[0,0]); a_read_h = math.atan(d/K_sim[0,0])
        a_true_v = math.atan(d/K_r[1,1]); a_read_v = math.atan(d/K_sim[1,1])
        eh = 1000*Z*(math.tan(a_read_h)-math.tan(a_true_h))
        ev = 1000*Z*(math.tan(a_read_v)-math.tan(a_true_v))
        print(f"    {d:>10} {math.degrees(a_true_v):>8.2f}d {math.degrees(a_read_v):>8.2f}d "
              f"{math.degrees(a_read_v-a_true_v):>6.2f}d {eh:>13.1f} {ev:>12.1f}")

print(f"\n  FOR SCALE: the measured 5 cm total error floor at 0.5 m (TEST 4) is 2.04 mm.")

# ------------------------------------------------------- 2.4 THE O4 CONSEQUENCE
print("\n" + "="*88)
print("TEST 2.4  WHAT DOES THE 0.9 deg O4 AMBIGUITY ACTUALLY COST?")
print("="*88)
print("""  ZED_HALF_FOV_{H,V}_DEG feed ONE consumer: the `in_rect` indicator at
  dual_piper_v5s_obs.py:210-211, which v5s_obs itself documents as 'for logging beside
  the circular cone -- never for reward and never for the gate'. So the cost of leaving
  O4 unreconciled is entirely a shift in a LOGGED fraction. Monte Carlo, 400k directions
  uniform inside the 55 deg cone (the same construction the docstring's 75% came from):""")
rng = np.random.default_rng(4)
n = 400_000
cos_max = math.cos(math.radians(55.0))
c = rng.uniform(cos_max, 1.0, n); s = np.sqrt(1-c*c); phi = rng.uniform(0, 2*math.pi, n)
x, y, z = s*np.cos(phi), s*np.sin(phi), c
for vfov in (37.3, 36.4, 35.72):
    inr = ((np.arctan2(np.abs(x), z) <= math.radians(52.7)) &
           (np.arctan2(np.abs(y), z) <= math.radians(vfov))).mean()
    print(f"    ZED_HALF_FOV_V = {vfov:5.2f} deg  ->  {100*inr:5.2f}% of the cone is in-rectangle")
print("    (the third row is what the physics-implied fx=193.8 would give)")
