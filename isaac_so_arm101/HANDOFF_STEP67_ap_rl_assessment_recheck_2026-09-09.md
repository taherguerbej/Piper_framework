# STEP67 — Re-check of the AP RL assessment: every checkable claim reproduces, and five sharpenings

Date: 2026-09-09. Repository HEAD at review: `d016a3bfd` (unchanged; nothing was committed by this task).

Target of the review: `/mnt/data/oscbf-piper-fork/HANDOFF_AP_RL_assessment_2026-09-09.md`.

This is an independent re-verification of that assessment, not a new pre-registration and not an
experiment. No code was changed, no cell was run, no GPU or Isaac process was launched, no
historical measurement was rewritten. All arithmetic below is CPU-only, from the saved arrays.

## 1. Verdict

**The assessment holds.** Every numeric claim in it that can be checked from saved data reproduces
exactly, and every claim it makes about code is present in the code as described. I found no
incorrect statement. Section 4 — the baseline-versus-RL episode mismatch — is the load-bearing
finding and it is real.

Five places where the assessment is right but understates its own case are in section 3.

## 2. Claim-by-claim reproduction

| # | Claim (assessment §) | Stated | Recomputed | Verdict |
|---|---|---|---|---|
| 1 | Mixed-pool true CLEAR@150 (§3) | circle 180, memory 197, oracle 207 of 384 | 180 / 197 / 207 | EXACT |
| 2 | Mixed-pool true CLEAR@300 (§3) | 227 / 264 / 260 | 227 / 264 / 260 | EXACT |
| 3 | Oracle vs memory 2x2 @300 (§3) | 247 / 13 / 17 / 107, net −4 | identical | EXACT |
| 4 | Exact McNemar p (§3) | 0.5846647 | 0.5846647117 | EXACT |
| 5 | Direct-start CLEAR@300 (§3) | circle 216, memory 258, oracle 265 | 216 / 258 / 265 | EXACT |
| 6 | Memory gains 37 over circle (§3) | 37 | 264 − 227 = 37 | EXACT |
| 7 | True CLEAR first reached AFTER the first stop (§4) | circle 17, memory 24, oracle 27 | 17 / 24 / 27 | EXACT |
| 8 | Non-claim frames with positive finite `vf_hat` (§6) | 13,008 | 13,008 | EXACT |
| 9 | Starts below 0.20 m (§8) | 32 of 384 | 32 of 384 | EXACT |
| 10 | `OBS_DIM` (§6) | 15 | 15 | EXACT |
| 11 | STALL v0 threshold vs nominal (§3) | 20 mm/s vs 13.99 mm/s | 13.99 mm/s, constant | EXACT |
| 12 | Right-arm drift (§3) | max ≈ 0.059 rad | STEP65: 0.0591 rad | EXACT |
| 13 | Achieved exec_frac p10/p50/p90 (§3) | ≈ 0.69 / 1.00 / 1.00 | 0.688 / 1.000 / 1.000 | EXACT |

Code claims, each read at HEAD:

* **Re-entry clears the stop flag while drive budget remains** — `ap1_osc.py:1086`, gated on
  `k < args_cli.ap2_steps` at line 1083. The mixed launcher enables it: `--reenter-vf-hat 0.80
  --reenter-hold 10`. **Confirmed.**
* **True CLEAR keeps being recorded after a stop** — line 1036, `true_new = (~true_exited) & ...`,
  evaluated unconditionally on the `exited` state. **Confirmed.**
* **`exit_step` can be overwritten** — line 1056 assigns on `(~exited) & stop_sig`, and `exited`
  is clearable. **Confirmed, and it happens:** 4 / 16 / 13 envs of 384 (circle / memory / oracle)
  stop more than once; 11 / 22 / 19 experience a re-entry.
* **300 drive + 60 post** — `run_stage0b_mixed.sh`: `--ap2-steps 300 --ap2-horizon 150 --ap2-post 60`.
  **Confirmed.**
* **The aggregator scores the full recorded window** — `aggregate_stage0_k1.py` says so in its own
  comment: "the stop may fire during the POST/hold window too, so keep every row after take-over".
  **Confirmed.** Stops do fire after step 300: 14 / 24 / 13 envs.
* **The paired CI is conditional-on-discordance, scaled by the observed discordance count** —
  `stage0b_paired_drivers.py`, Clopper–Pearson on `a_only` of `n_disc`, then
  `ci = (n_disc*(2*lo−1), n_disc*(2*hi−1))`; returns `(0.0, 0.0)` when `n_disc == 0`. **Confirmed.**
  Running it reproduces the A/A rows as literally `[+0.0, +0.0]` on all three pairs.
* **The A/A pooling is 3 pairs over the same 128 scenes** — `pooled(list(combinations(aa, 2)))`
  prints `envs 384`. Those are not 384 independent scene pairs. **Confirmed.**
* **`vf_hat` documented as 0 on non-claim frames, implemented otherwise** — the spec's field text
  says "0.0 on a non-claim frame"; `assemble_from_cell` only maps NaN to zero
  (`np.nan_to_num(a["vf_hat"], nan=0.0)`), leaving finite non-claim values intact. **Confirmed.**
* **`exec_over_cmd` is command-over-command, not motion** — `ap1_osc.py:1106` logs
  `v_exec = info["v_tan_cmd"]`, the wall-projected task command, against
  `v_cmd = info["v_tan_raw"]`. Neither is measured camera displacement. **Confirmed.**
* **The contract test is an AST scan over subscripts of the names `a` and `z`** —
  `stage0_obs_contract_test.py`, `keys_read_by_assembler`. A privileged array read through any
  other binding is invisible to it. **Confirmed as a regression guard, not a proof.**
* **`p3_isaac_batched.py` has no leaf occluder** — `grep -c leaf` returns **0**. Occluders there are
  spheres only (`_plan_occluder`, `render_sphere_view`, `write_spheres`). Prompt B's 150k command
  passes no occluder-family option. **Confirmed: the main set as commanded would contain no leaves.**
* **The executor carries no inter-arm CBF** — the CBF in `ap1_osc.py` is a per-joint rate clamp plus
  a range barrier. Inter-arm distance appears only as `--start-clearance-m`, whose own help string
  reads "min inter-arm link-origin **distance** at the start". Start-time validity, origin-to-origin,
  not a surface clearance and not a run-time barrier. **Confirmed.**
* **Prompt A forbids GPU and training, then asks for a training run** — header line 2 and closing
  line 237 both say NO GPU / NO training; item **6b** says "Train ONE policy, ONE seed, report
  wall-clock and VRAM". **Confirmed contradiction.** Item **12b** confirms the disc geometry is not
  saved, and `start_state.npz` carries only `leaf_vf_at_plan` — verified against the file's key list.

Note on labels: the assessment writes A6b / A12b / A13. Prompt A numbers its items 1–14 with
sub-items 2b, 6b, 12b, 12c. The mapping is unambiguous; the referenced text is correct in each case.

## 3. Where the assessment understates its own case

**(a) The episode-contract mismatch costs D4 6.3 pp, and it is not neutral across drivers.**
Rescoring the same arrays under a first-stop-terminal contract:

| driver | CLEAR@300 as run | first-stop-terminal | delta |
|---|---:|---:|---:|
| circle | 227 (59.1 %) | 210 (54.7 %) | −17 |
| memory | 264 (68.8 %) | 240 (62.5 %) | −24 |
| oracle | 260 (67.7 %) | 233 (60.7 %) | −27 |

The ranking survives, but the oracle-minus-memory gap moves from −4 to −7 envs, i.e. the contract
choice is worth more than the entire measured oracle advantage. The 68.8 % figure MARGIN was pinned
against is contract-dependent.

**(b) STALL v0 is not merely unreachable at the frozen amplitude — it is unreachable by
construction.** Commanded tangential speed while driving has median = maximum = 13.99 mm/s. The
fraction of driving steps above the 20 mm/s trigger is exactly **0.0000**. There is no amplitude
noise for the threshold to catch. Prompt A item 8 already drops STALL for Stage-1; the record should
say the v0 detector never could have fired, not that it happened not to.

**(c) Prompt A applies two different statistical standards to the two numbers it quotes.** The
"~18 seeds" for superiority reproduces only as an 80 %-power calculation:
`(1.96 + 0.8416)^2 * d / 0.018^2 = 2334 envs = 18.2 seeds` at the observed `d = 37/384`. The pinned
escalation rule in item 2b uses `1.96^2 * d / MARGIN^2` — precision only, no `z_beta`. At its own
stated boundary (`d = 0.25`, `N = 384`) that rule concludes non-inferiority when the estimate lands
above zero, i.e. **50 % power at a true effect of zero, a coin flip**. An 80 %-power version of the
same rule needs 785 envs, **6.1 seeds, double the pinned 3**. The line "d = 0.25 → 3 seeds, exactly
the boundary" is a precision boundary, not a decision boundary. This is separate from the
conditional-interval defect in §5 and survives fixing it.

**(d) The near-range gap is a third of the operating distribution, not a tail.** Below 0.20 m is 32
of 384 starts, as stated. Below **0.30 m is 137 of 384 = 35.7 %**, and the minimum start range is
0.153 m. Prompt B item 3 option (b), keeping the [0.30, 1.00] envelope and recording the gap, would
leave roughly a third of AP starts outside the range band the student is trained on.

**(e) The nearest-CLEAR probe has almost no discriminative power, which is stronger than "not a
certificate".** On the mixed pool, 72 of 384 scenes are marked as having no CLEAR viewpoint within
14 cm. Their success@300 under D4 is **0.625**, against **0.702** for the 312 scenes where the probe
did find one. A 7.7 pp separation. The probe's verdict barely moves the outcome distribution and
should not be used to exclude scenes or to attribute failures.

Minor, not in the assessment: `VF_HAT_CLIP = (0.0, 1.5)` saturates **396 of the 13,008** non-claim
`vf_hat` values (some reach 10.0). Once the non-claim semantics in §6 item 1 are decided, the clip
ceiling wants deciding with it.

## 4. What this re-check did NOT verify

* No simulation, render, training, dataset generation or frozen-perception forward pass was run.
* The right-arm drift bound and the false-stop boundary attribution are quoted from STEP65, not
  independently recomputed from the creep cell.
* Prompt B's pilot and gate items were read, not executed.
* Claims about what a future RL policy would do are not testable here and were not assessed.

## 5. Recommendation

Adopt the assessment's §10 sequence as written. Add to it:

1. Decide the episode contract **before** re-scoring anything, and record both scorings for the
   existing cells (table 3a) rather than replacing the historical numbers.
2. Re-derive Prompt A item 2b with an explicit power target, or state plainly that the rule is a
   precision rule at ~50 % power and that the ~18-seed figure uses a different standard.
3. Resolve Prompt A's items 12b/13 conflict: item 13 pins the self-test to reproduce
   `CI [-5.8, +18.7]` exactly, which the §5 correction is designed to change. One of the two must
   be amended, and the legacy interval kept under its own name.

Retractions of my own earlier statements in this session: none. My first computation of the
executable fraction used `ratio_env` (trajectory mean, 0.748/0.987/1.000) and appeared to disagree
with the assessment; the quantity STEP65 and the assessment both mean is the START-state `exec_frac`
(0.688/1.000/1.000). The assessment was right and my initial reading was wrong.
