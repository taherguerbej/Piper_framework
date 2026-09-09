# STEP64 — STAGE-0: the direct-start RECOVER environment, and the K=1 baselines

**2026-09-09, `dev/hw-mainset`.** Built on `d106d586b` (items 1, 2, 12, 13) after the no-op gate
(`4ff66a431`, STEP63). NO RL training. Pre-registration written before any cell ran:
`STAGE0_PREREG_2026-09-09.md`.

---

## 1. The headline

On the direct-start K=1 training band, **a driver that reads visibility beats a blind orbit by a
margin far outside the seed spread, and the privileged oracle buys nothing measurable over the D4
memory heuristic.** The AP-3 close-out's finding survives the move to direct starts.

| driver | envs | succ@150 | succ@300 | t-CLEAR med/p90 | A succ | B false stop | C timeout | D stall | stop@trueCLEAR | exec/cmd | blocked |
|---|---|---|---|---|---|---|---|---|---|---|---|
| circle | 384 | 0.464 | 0.562 | 42 / 239 | 161 | 31 | 192 | 0 | 0.838 | 1.000 | 0.000 |
| memory | 384 | 0.529 | 0.669 | 56 / 221 | 188 | 53 | 143 | 0 | 0.786 | 1.000 | 0.002 |
| oracle | 384 | 0.552 | 0.693 | 62 / 239 | 177 | 48 | 159 | 0 | 0.788 | 1.000 | 0.003 |

Per-seed succ@300, which is the spread that bounds a comparison:
`circle [71, 73, 72]` (2 envs) · `memory [92, 82, 83]` (10) · `oracle [93, 87, 86]` (7).

* **memory − circle = +41 envs pooled** — outside every seed spread. Real.
* **oracle − memory = +9 envs pooled (~3/seed)** — inside the memory spread. Not resolvable here.

## 2. The A/A band is 1 env on 128 — measured from paired batches, NOT from determinism

**Measured properly.** All 11 cells were run a second time, in an independent batch, same config and
seed. Paired difference in succ@300: **ten cells identical, one cell +1, one −1**. Same for succ@150.

```
A/A band, succ@150: max |d| = 1 env on 128  (mean -0.09, n = 11 pairs)
A/A band, succ@300: max |d| = 1 env on 128  (mean +0.00, n = 11 pairs)
pooled over 3 seeds, sqrt-3 scaled:  ~1.7 envs on 384
```

**Two corrections to what I wrote before this measurement.**

*First*, I claimed the pipeline was deterministic because three A/A repeats returned 92, 92, 92. That
was a statement about a summary statistic, and I generalised it to the pipeline. Two back-to-back runs
of one cell, compared array-by-array, differ: `start_vf` identical, `dirs` identical (circle is
open-loop), **`vf` differs from step 26 in env 36, `exit_step` differs for that env, `claim_run`
differs at step 3 in env 18** — while `true_exit_step` and succ@300 happened to be identical. The
renderer varies across processes, the student's claims follow, the stop fires a step or two differently,
and the joint hold then changes that env's trajectory. The cells are NOT bit-reproducible.

*Second, and consequently*, my "retraction" of AP3_CLOSEOUT §5 was wrong and is itself withdrawn.
**AP3_CLOSEOUT §5 is correct**: ap2 cells are not bit-reproducible, and per-env comparison across rows
is not valid. What is new here is only the SIZE of the effect on the pooled statistic — 1 env in 128 —
which is small because a render perturbation has to flip a stop AND that flip has to change whether the
env ever reaches CLEAR.

**Using it.** Against a 1-env A/A band (≈1.7 pooled), and the between-seed spreads of §1
(circle 2, memory 10, oracle 7 envs), the driver comparison reads: **memory − circle = +41 envs is far
outside both. oracle − memory = +9 envs pooled is outside the A/A band but INSIDE the memory seed
spread** — so it is not attributable to the driver on three seeds. The seed spread, not the A/A band, is
the binding uncertainty here.

## 3. Termination buckets (item 8) — STALL cannot be validated on this distribution

D STALL fires **0 times in 1,408 env-episodes**. Not a bug: `exec/cmd` median is 1.000 and `blocked`
≈ 0.002, so no env is ever commanded fast and executed slow. The definition (cmd > 20 mm/s AND exec
< 2 mm/s for 20 consecutive steps) is versioned and implemented, and it is inactive because the
executor is never blocked at these starts. **It is untested, not validated** — the honest answer to
"report whether it behaves sensibly". A distribution with wall-blocked starts would be needed.

B FALSE STOP is 31–53 envs per driver, logged and terminal, never merged into A. The 3-claim detector
fires far more often and terminates nothing, per the operator's clarification.

## 4. Item 14 — one axis is degenerate

success@300 by nearest-CLEAR (all drivers pooled): **0.83** (0–3 cm, n=449) · **0.67** (3–7, n=416) ·
**0.39** (7–14, n=249) · 0.63 (none within 14 cm, n=263).

`exec_frac` is 1.00 at p10, p50 AND p90 — the FK conditioning draws poses that are fully executable, so
**the executable-direction axis carries no information on this distribution** and reachability appears
only as distance-to-CLEAR. A policy plateau here would be attributable to distance, not to wall
geometry.

**The nearest-CLEAR instrument understates reachability**: the 263 envs it labels "no CLEAR within
14 cm" still succeed 0.63 of the time. It probes tangential arcs at fixed range out to 14 cm; 300 steps
buy more than that and the executor also moves radially. Read it as a lower bound, not a difficulty label.

## 5. Start distribution (items 3, 4)

Acceptance **0.801 per draw** after the FK conditioning (0.067 before it — see STEP63 §13), reasons
dominated by `target_out_of_fov`. Start vf p10/p50/p90 = **0.275 / 0.568 / 0.852**, inside
[0.20, 0.90) by construction. Nearest-CLEAR 1 / 3 / 9 cm. Range med 0.33 m. Min inter-arm clearance
over every cell 0.158 m, against the 0.08 m bar — no start is unwinnable for safety geometry.

## 6. The stress band [0.10, 0.20) — kept separate, never pooled

Direct start, seed 12345, one cell per driver:

| driver | succ@150 | succ@300 | t-CLEAR med/p90 | start vf med | nearest-CLEAR med |
|---|---|---|---|---|---|
| circle | 0.234 | 0.430 | 155 / 308 | 0.147 | 7.0 cm |
| memory | 0.352 | 0.570 | 127 / 252 | 0.147 | 7.0 cm |
| oracle | 0.391 | 0.594 | 109 / 248 | 0.147 | 7.0 cm |

**The band change moves the problem more than the driver does** (circle 0.562 → 0.430 at succ@300;
t-CLEAR median 42 → 155 steps). The driver ordering is preserved and the oracle−memory gap stays small
(+3 envs). One seed only — not a claim, a characterisation.

## 7. The two start distributions (item 11), side by side and NOT as a comparison

| field | direct p10/p50/p90 | v5s_handoff p10/p50/p90 |
|---|---|---|
| vf | 0.287 / 0.571 / 0.855 | **0.010 / 0.640 / 1.000** |
| range (m) | 0.203 / 0.327 / 0.444 | 0.284 / 0.371 / 0.455 |
| c_hat | 0.448 / 0.921 / 1.000 | 0.014 / 0.829 / 0.998 |
| inter-arm clearance (m) | 0.319 / 0.417 / 0.510 | **0.440 / 0.443 / 0.447** |
| CLAIM at start | 0.258 | 0.422 |
| LIVE at start | 0.680 | 0.846 |

The handoff distribution spans HIDDEN to CLEAR — the settle does not produce a PARTIAL AP problem, it
produces whatever it produces, which is exactly the uncontrolled sampler item 1 removes. Its clearance
is nearly constant because every episode starts from the one home pose; the direct pool spreads it.
`exec_frac` and nearest-CLEAR are not recorded for handoff cells: their leaves were planted before the
settle moved the camera, so those quantities would not describe the state the driver inherits.

## 8. Right arm at 128 envs (item 2)

`q_right_cmd` bitwise constant in every cell. Measured drift p50 0.0036 / p90 0.008 rad;
**77 of 1,408 envs (5.5 %) over the 0.01 rad bar**, max 0.058. All of it is the creep of STEP63 §9 —
the settle sag is gone. 5.5 % is at the threshold the pre-registration named for the creep needing its
own cell before Stage-1.

## 8b. RL_AP_OBS_SPEC_V0 (item 7) — the contract, and the table that measures the V1 shift

`scripts/rsl_rl/rl_ap_obs_spec_v0.py`. 12 fields, **OBS_DIM = 15**, each with name, dim, units,
normalisation, source, update frequency and its documented MISSING value. There is no NaN in the vector
ever; instead `src_live / src_bridge / src_prior` tells the policy WHERE the bearing came from.

`stage0_obs_contract_test.py` asserts four things and is verified to FAIL on a deliberate breach
(injecting a read of `p_cam_true` flips it to FAIL, and removing it flips it back): the vector is
finite; its width equals the field dims; the field index tiles it exactly; and **no privileged array is
read** — the assembler is parsed with `ast` and every `npz` key it touches is checked against
`PRIVILEGED_DENYLIST`.

**One trap found by writing the test.** The denylist was first matched as a SUBSTRING, which failed the
spec on `vf_hat` because it contains `vf`. They are different quantities and the distinction is the
whole point of the contract: **`vf` is the privileged analytic label and is banned; `vf_hat` =
n_red / n_fp_hat is computed from the rendered image, is the deployable stop's own signal, and IS an
input.** The test now matches exact names and both files say why.

**Per-field median / p10 / p90 by regime** (9 baseline cells, 414,720 rows: CLEAR 168,818,
PARTIAL 192,197, HIDDEN 53,705). This is the table the V0 -> V1 comparison gets measured against when
the main-set student lands.

| field | dim | CLEAR p10/p50/p90 | PARTIAL p10/p50/p90 | HIDDEN p10/p50/p90 |
|---|---|---|---|---|
| bearing_cam | 3 | 0.162 / 0.363 / 0.496 | 0.172 / 0.353 / 0.509 | 0.048 / 0.349 / 0.520 |
| range_norm | 1 | 0.101 / 0.167 / 0.219 | 0.108 / 0.162 / 0.223 | 0.120 / 0.171 / 0.244 |
| c_hat | 1 | 0.922 / 0.997 / 1.000 | 0.325 / 0.853 / 0.999 | 0.000 / 0.007 / 0.140 |
| claim | 1 | 0.000 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 0.000 |
| vf_hat | 1 | 0.908 / 0.989 / 1.064 | 0.000 / 0.658 / 0.968 | 0.000 / 0.000 / 0.046 |
| claim_run_norm | 1 | 0.000 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 0.000 |
| latched | 1 | 0.000 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 | 0.000 / 0.000 / 1.000 |
| exec_over_cmd | 1 | 1.000 / 1.000 / 1.000 | 0.942 / 1.000 / 1.000 | 0.911 / 1.000 / 1.000 |
| last_action | 2 | −0.639 / 0.226 / 0.664 | −0.653 / 0.271 / 0.684 | −0.631 / 0.318 / 0.686 |
| src_live | 1 | 1.000 / 1.000 / 1.000 | 0.000 / 1.000 / 1.000 | 0.000 / 0.000 / 1.000 |
| src_bridge | 1 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 1.000 |
| src_prior | 1 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 1.000 |

`c_hat` separates the regimes cleanly (0.997 CLEAR / 0.853 PARTIAL / 0.007 HIDDEN medians) and
`vf_hat` p90 exceeds 1.0 on CLEAR (1.064), which is why the stop's upper clamp at 1.036 exists.

**Provenance note.** `b_fed` and `r_fed` are computed by the adapter but were not in the saved key
list, and `p_est_root` is the RAW student point, so BRIDGE and PRIOR rows could not be reconstructed
after the fact. The two arrays were added to the save list and all 11 baseline cells were re-run; that
re-run is what produced the A/A measurement of section 2.

## 9. What is built (all flag-gated, defaults unchanged)

`--reset-mode {v5s_handoff,direct}` · `--ray-band {train,stress,legacy}` · `--right-anchor-cmd {6 floats|auto}` ·
right-arm and root logging · `stage0_noop_gate.py` · `stage0_ray_recon_check.py` · `rl_ap_obs_spec_v0.py` ·
`stage0_obs_table.py` · `stage0_two_distributions.py` · `aggregate_stage0_k1.py` ·
`run_stage0_k1_direct.sh` · `run_stage0_aux.sh`.

The no-op gate was re-run after every edit: **84/84 arrays and scalars identical** to
`ap31/radial/bitid_default_seed12345` throughout.

## 10. Open

* **The creep**, 5.5 % of envs over the bar, mechanism not separated (solver coupling vs a
  self-collision outside the clearance metric).
* **STALL is unexercised** — no distribution here blocks the executor.
* **oracle − memory is unresolved at ±10 envs.** Separating +9 envs pooled needs more seeds, not a
  better driver; that is a sample-size question Stage-1 should price before assuming headroom.
