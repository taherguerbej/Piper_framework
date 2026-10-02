# F2b addendum — the right-arm creep is contact with the left arm

Per env over the 9 frozen k1_mixed cells (1,152 envs): `drift` = max over steps ≥ 20 and joints of |q_right − q_right(20)|
(reference after the hold transient); class by the env's minimum OSCBF sphere-surface clearance on drive rows.
Isaac articulation: `enabled_self_collisions=True`, `activate_contact_sensors=False` (dual_piper.py:19,25).

| class (min surf on drive rows) | envs | drift p50 | p90 | max | frac > 0.01 rad | frac > 0.015 |
|---|---|---|---|---|---|---|
| penetrating (surf < 0) | 39 | 0.0029 | 0.0373 | 0.0574 | 0.282 | 0.282 |
| active, not penetrating (0 ≤ surf < 0.03) | 52 | 0.0019 | 0.0087 | 0.0515 | 0.096 | 0.038 |
| clear (surf ≥ 0.03) | 1,061 | 0.0016 | 0.0059 | 0.0239 | 0.028 | 0.005 |

- Mann–Whitney drift, penetrating > clear: p = 1.1e-4. Active-not-penetrating > clear: p = 0.17 (indistinguishable from clear —
  consistent with spheres that over-cover the meshes: contact begins somewhere inside the sphere-penetration zone, not at h = 0).
- Of the 18 envs with drift > 0.015 rad, 11 are penetrating, 2 active, 5 clear (envs 8, 91, 127 — the unexplained residual, min
  surf 0.04–0.16 m; a body outside the sphere model or a table contact are the candidates).
- **Onset order, every penetrating env with drift > 0.005 (15 cases): the creep starts 9–225 steps AFTER the first penetration
  step, never before** (e.g. env 58: penetration at step 0, creep at 23; env 83: 9 → 66–82; env 71: 8 → 31–33; env 72: 28 → 219–253).
- Among penetrating envs, deeper penetration means more creep: Spearman(min surf, drift) = −0.76, p = 2e-8.
- The same envs penetrate under every driver (58, 83 at seed 12345; 71, 127 at 12346; 72, 112, 122 at 12347) — the closest approach is
  fixed by the start pose and the leaf ray, not by the driver. Env 58 and 112/122 start penetrating at step 0: the wall-adjacent start
  sampler (STEP65 item B) accepts starts with the left wrist inside the right arm's link2 sphere.

Reading: the right-arm creep that STEP54/STEP73 left "mechanism open, bounded 0.059 rad" is the left wrist (link6, 7.2 cm spheres)
pushing the static right arm's upper arm (link2/3) through PhysX self-collision. It is a genuine geometric violation of the
benchmark under the executor in force, on 2–7 envs per 128-scene cell.
