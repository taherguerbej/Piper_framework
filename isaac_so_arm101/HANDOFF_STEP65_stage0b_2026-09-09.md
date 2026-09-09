# STEP65 — STAGE-0b: the driver verdict settled, the terrain restored, the false stops attributed, the creep bounded

**2026-09-09, `dev/hw-mainset`.** Built on `39138edec`. NO RL training, no controller redesign, no stop
tuning, no perception retraining, `freeze/sim-v1` untouched.

---

## 0. DEVIATION, recorded before any Stage-0b result

`STAGE0_PREREG`'s criterion — *"if oracle − memory at success@300 is outside the A/A band, that is the
Stage-1 case"* — **FIRED**: +9 envs pooled against ~1.7. That stands as the pre-registered result.
**STEP64 read that +9 against the memory SEED SPREAD instead and called it unresolved; that was a
post-hoc change of yardstick and is recorded here as a deviation.**

Item A below adds a paired per-scene analysis as a **prospective robustness test** of the fired result
— not a retroactive replacement — and adopts the paired statistic as the yardstick for **future**
driver comparisons. Reason: the A/A band measures render churn at fixed scene and fixed driver; the
seed spread over-corrects, because different seeds draw different scenes and that variance cancels in a
paired comparison.

## A. The paired verdict: the fired criterion is NOT robust

Scenes are exactly matched across drivers at a seed (`start_vf`, `left_q`, `nearest_clear_m` all
array-identical), so per-env pairing is valid.

| pair (success@300) | envs | both | A-only | B-only | neither | discordant | A−B | 95 % CI | exact p |
|---|---|---|---|---|---|---|---|---|---|
| **oracle vs memory, POOLED** | 384 | 243 | 22 | 15 | 104 | 37 | **+7** | **[−5.8, +18.7]** | 0.324 |
| memory vs circle, POOLED *(positive control)* | 384 | 205 | 53 | 11 | 115 | 64 | **+42** | [+27.3, +52.6] | <0.0001 |
| **A/A control, POOLED (3 pairs)** | 384 | 276 | **0** | **0** | 108 | **0** | +0 | [0, 0] | 1.0 |

The A/A control — same driver, same scenes, independent renders — has **zero discordant pairs**, so the
churn floor on per-env success is 0. The method resolves the positive control at p < 10⁻⁴. Against
that, **oracle − memory is directional but its CI includes zero**.

**Pre-registered reading applied — branch 2: the fired criterion is NOT robust to the paired analysis.
No target is claimed on this basis.**

**Seeds that would resolve it.** Discordance 0.0964/env, split 22/15 (p_disc = 0.595). McNemar exact at
α = 0.05: **217 discordant pairs for 80 % power → 2,251 envs → 17.6 seeds of 128**; 23.5 seeds for 90 %.
We ran 3.

**The yardstick is amended prospectively to the paired statistic**, as instructed. Applied immediately
to item B below.

**One structural fact, flagged as a hypothesis and not a claim:** 37 of 384 scenes are discordant while
the net is +7. The drivers disagree per-scene about five times more than they differ in aggregate.
Whether that scene-level structure is learnable is untested by any row here.

## B. The sampler had no walls in it; now it does — and STALL still cannot fire

**The supported fact, restated precisely.** START-state `exec_frac` was degenerate (1.00 at p10, p50 and
p90) and STALL fired 0 times in 1,408 episodes. `exec_over_cmd` is NOT globally constant — the STEP64
observation table shows values below 1.0 later in PARTIAL and HIDDEN trajectories. The sampler simply
contained almost no blocked terrain **at episode start**.

**Measured before changing anything** (offline, no GPU): of 156 in-cone pool poses, **0 had exec_frac
< 0.7** and the minimum was 0.81. The wall projection blocks a direction only when a joint sits within
`--wall-margin` (0.05 rad) of an OSC bound, and a uniform envelope draw rarely does. The terrain was
absent by construction.

**The fix, in the sampler.** A WALL-ADJACENT draw: 2 joints pushed within 0.03 rad of an OSC bound gives
21 % below 0.7 and 62 % in [0.7, 0.9); 3 joints gives 70 % below 0.7. Ground clearance is preserved by
`ground_clear_mask`, asserted at construction to accept every pose the frozen sampler itself returns.
`--start-strata 0.15 0.15 0.70` assigns each env a stratum BY INDEX (exact quotas), draws from the
matching pool, and re-resets until the ACHIEVED exec_frac lands in its stratum.

**Achieved distribution:** exec_frac p10/p50/p90 **0.69 / 1.00 / 1.00** (was 1.00/1.00/1.00), minimum
0.62; quotas exact (19/19/90 at N = 128). Acceptance **0.807 → 0.692** per draw, `wrong_stratum` the
largest new rejection reason.

| driver | envs | succ@150 | succ@300 | t-CLEAR med/p90 | B false stop | STALL | exec_frac p10/p50/p90 |
|---|---|---|---|---|---|---|---|
| circle | 384 | 0.469 | 0.591 | 46 / 218 | 39 (0.102) | **0** | 0.69 / 1.00 / 1.00 |
| memory | 384 | 0.513 | 0.688 | 58 / 242 | 59 (0.154) | **0** | 0.69 / 1.00 / 1.00 |
| oracle | 384 | 0.539 | 0.677 | 56 / 241 | 55 (0.143) | **0** | 0.69 / 1.00 / 1.00 |

**The pre-registration said STALL would become non-zero. It did not, and the reason is not the terrain.**
At A = 0.30 the commanded tangential speed is a CONSTANT **13.99 mm/s** (`V_MAX` 0.04663 × 0.30), and
STALL v0 requires **cmd > 20 mm/s**. Zero of 28,855 driving frames meet the command half of the test:
**the definition cannot fire at this amplitude by construction**, whatever the terrain. Genuine
execution failures do occur — 0.40 % of driving frames execute below 2 mm/s, and 115 frames combine
exec < 2 mm/s with cmd > 10 mm/s. STALL v0 is **mis-specified relative to the executor's command
magnitude**, not merely untested. Fixing the threshold is a diagnostic-definition change and is left to
the operator.

**The ordering "flip" is noise, by the amended yardstick.** The population table reads memory > oracle
on the mixed pool where STEP64 read oracle > memory. Paired, on matched scenes:

| pair | envs | discordant | oracle − memory | 95 % CI | exact p |
|---|---|---|---|---|---|
| mixed pool, POOLED | 384 | 30 | **−4** | [−14.7, +7.5] | 0.585 |
| *(STEP64 pool, for contrast)* | 384 | 37 | +7 | [−5.8, +18.7] | 0.324 |

**The sign flips while both CIs contain zero** — the AP-3 signature for noise. The positive control
survives the sampler change (memory − circle **+37**, CI [+22.5, +47.6], p < 10⁻⁴), so the method still
has power. **This is NOT a finding about which driver handles walls**; it is the same unresolved
oracle−memory gap, now measured twice.

## C. False stops are a boundary effect, not a perception failure

178 bucket-B episodes over 1,408 envs (STEP64 root). Rates: circle 0.081, memory 0.155, oracle 0.125.
The stop is terminal and the joint hold freezes the arm, so no post-stop trajectory exists in these
cells; **this section does not ask whether the env would have reached CLEAR later** — that needs a
stop-disabled replay, out of scope.

| driver | B | reached CLEAR before firing | max vf before (med) | vf at fire (med) | below 0.90 (med) | frames ≥ 0.80 before (med) | vf_hat − true vf (med) | n_red | n_fp_hat | c_hat | start vf (med) | time-to-fire (med) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| circle | 31 | 2/31 | 0.884 | 0.867 | 0.033 | 30 | **+0.072** | 141 | 154 | 0.995 | 0.763 | 155 |
| memory | 99 | 7/99 | 0.873 | 0.871 | 0.029 | 28 | **+0.060** | 182 | 196 | 0.991 | 0.549 | 167 |
| oracle | 48 | 2/48 | 0.878 | 0.878 | 0.022 | 24 | **+0.053** | 172 | 179 | 0.990 | 0.726 | 112 |

Pooled: vf at fire p10/p50/p90 = 0.822 / 0.872 / 0.896; distance below the bar 0.004 / 0.028 / 0.078;
**vf_hat − true vf = +0.022 / +0.058 / +0.128**. **78 % of false stops fire within 0.05 of CLEAR, 95 %
within 0.10.** Only 6.2 % had already reached true CLEAR before firing.

**Attribution.** (i) the ray distribution's lower start vf is **ruled out**: false stops concentrate in
*high* start-vf envs (82 of 178 start in [0.70, 0.90), the largest bin), not low ones. (iii) **the k
straddle dominates**: the stop signal over-reads by a median +0.058 at the firing window, the sign and
magnitude STEP60 measured for its over-read branch (k = 1.128). The mechanism is a boundary effect —
the arm hovers at true vf ≈ 0.87 for ~25 frames while vf_hat sits above 0.90 and the 10-frame hold
completes. **(ii) cannot be separated from (iii)** with these cells: that needs the same sampler run
against the spec distribution, which was not run. Reported only; (p) is frozen.

## D. The creep: bounded, early-onset, and the logs CANNOT separate the mechanism

One cell at N = 64 as instructed (`p3_results/stage0b/creep/n64_seed12345`): 1 env of 64 over the bar,
max drift 0.0118 rad — **too few events to classify**, so the same analysis was run over the 9
mixed-pool cells, which carry identical logging: **1,152 envs, 67 over the 0.01 rad bar (5.8 %)**,
consistent with STEP64's 5.5 %.

* **Drift** median 0.0129, **max 0.0591 rad** — bounded, and under the operator's 0.06 threshold.
* **Onset step: p10 2, median 6, p90 13. All 67 of 67 begin before step 20.** On the
  gravity-compensated hold, what exceeds the bar is the **residual settle transient**, not the
  late-onset creep of STEP63 §9 (which began at steps 274–306 under the *uncompensated* anchor).
* **Not growing**: |q[-1] − q[-30]| median 5 × 10⁻⁶ rad (one env at 0.021).
* **No proximity evidence**: minimum all-link ORIGIN distance 0.067 m across creep envs.
* Left-arm speed in the onset window is 1.97× the quiet-env mean — but at onset step ~6 that is
  confounded with the transient's own timing and is not evidence of driving.

**Verdict, per the pre-registered rule: THE LOGS CANNOT SEPARATE the two mechanisms, and I am not
claiming one.** `inter_all_min` is over BODY ORIGINS, not surfaces, so it is an upper bound on true
clearance; and the asset is built with `activate_contact_sensors=False`, so there is **no contact force
anywhere in these logs**. A large origin distance therefore cannot rule self-collision out — it can only
fail to support it. What IS established: the residual is **bounded at 0.059 rad, does not grow with
episode length, and on the compensated hold is dominated by early transient rather than late creep**.
Recorded as a known residual with its bound. Separating it would need contact sensors enabled on the
asset, which is a change to a frozen config.

## E. Wall clock

Item A and C: offline, no GPU. Item B: 9 cells × ~65 s ≈ 10 min (plus one restart, below). Item D:
1 cell, 65 s. Offline sampler probes ~40 s. Total GPU ≈ 22 min.

**One process note.** The item-B batch was started, then restarted from scratch after two cells: I had
edited the harness mid-batch to add item D's all-link logging, which would have left the first cells on
different code from the rest. A one-axis comparison cannot carry that, so the batch was killed and
re-run on identical code. (The `pkill -f` used to stop it self-matched the tool shell — the trap already
on record; kill by PID.)

## F. What is open

* **oracle − memory is unresolved at ±10–15 envs on two independent samplers**, sign flipped. Resolving
  it needs ~18 seeds, not a better driver.
* **STALL v0 is mis-specified** (bar above the commanded speed). Needs a threshold decision.
* **False-stop cause (ii) vs (iii)** needs a spec-distribution cell under this sampler to separate.
* **The creep mechanism** needs contact sensors to separate; bounded meanwhile.
