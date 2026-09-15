# STEP90 — The fork review checked against code and data: the "0.27 within 45°" readability figure was a 3-D-fit artefact; with the memory driver's own 2-D tangent rule the vf_hat gradient is readable at twice chance. STEP85 §1a's LSQ line and STEP89 §4b's "no heading rule computable from this observation" are RETRACTED; the bottleneck is the actor's 100 ms memory, not the absence of the cue

**2026-09-15, `dev/hw-mainset`, HEAD `62c772abd`. Asked: "what do you think of this opinion" = the fork's
`REVIEW_AP_results_and_next_experiments_2026-09-15.md` (another session, 17:26). STEP89 §11 already carried a 17:40 reply that
withdrew the 0.27 "pending a repaired audit". This step repairs the audit and reports the number. CPU only, on the nine stored
`stage0b/k1_mixed` comparator cells; no GPU run, no launcher state touched, nothing committed.**

## 1. What was verified against the code (review point 3)

| review claim | check | verdict |
|---|---|---|
| `dop[j]` is paired with `vf[j+1]−vf[j]` but belongs with `vf[j]−vf[j−1]` | empirical: `dop[j]` equals `opt_pos_root[j]−opt_pos_root[j−1]` to 0.0 mm on every row (forward pairing differs by 0.015 mm median); the driver itself pairs `last_dop` with `vf[-1]−vf[-2]` (ap1_osc.py:905–906) | **true**, but immaterial (§2, V1) |
| the audit fits a 3-D world gradient; the driver fits in the (rt, up) tangent plane (ap1_osc.py:376–380) | read | **true, and this is the defect that made the number** (§2, V2) |
| the LIVE mask omits the last observation of the window | `live[k-W:k]` vs `vfh[k]` used | true, moves the pooled figure 0.272 → 0.264 |
| lag 4 = 133 ms, the 4-frame stack spans 3 intervals = 100 ms | arithmetic | true; lag 3 reported below |

## 2. The repaired audit (`scripts/rsl_rl/phased_vfhat_gradient_readability_v2.py`, untracked; pooled over 9 cells, W = 30, floor 1.0 /m, stride 5)

| variant | pairing | fit space | within 45° (mean, range over cells) | within 22.5° | median angle error | eig-ratio of the normal matrix |
|---|---|---|---|---|---|---|
| V0 = STEP85 as written | off by one | 3-D world | **0.264** [0.233, 0.303] | 0.095 | 70° | 2.5e-3 |
| V1 | corrected | 3-D world | 0.269 [0.249, 0.290] | 0.100 | 70° | 2.5e-3 |
| **V2 = the memory driver's rule** | corrected | 2-D tangent plane at the current true ray | **0.488** [0.450, 0.524] | **0.312** | **47°** | 2.0e-2 |
| V2s = V2 with vf_hat time-shuffled per env (label-shuffle baseline) | corrected | 2-D | 0.244 [0.209, 0.289] | 0.130 | 91° | 2.0e-2 |

Chance level for "within 45°": 2-D uniform 0.250 (the shuffled baseline lands on it), 3-D uniform 0.146. So even the original 0.27
was ~1.8× chance in its own geometry; STEP85's "random = 90°" framing hid that. In 3-D the radial axis is barely excited (eig-ratio
2.5e-3) and the noisy vf_hat fit dumps a spurious radial component there, which is what inflated the angle error to 70°. The driver never
sees that axis. Sign agreement (unchanged from STEP85, does not use `dop`): lag 3 **0.649**, lag 4 0.677, lag 30 0.812. Per-step
noise/signal 7.4 stands.

Reproduction trap: my first run of the v2 script called `np.diff(vf, 0)` (that is n = 0, not axis = 0) and fitted vf LEVELS; every
variant scored 0.93 and so did the shuffled control, which is how it was caught. The shuffled control is not optional.

## 3. What this retracts and what stands

- **RETRACTED:** STEP85 §1a "30-step LSQ gradient on vf_hat within 45° on 0.27 of rows (median 70°)"; STEP89 §0/§4b "no heading rule
  computable from this observation can do better than undirected driving"; the memory-file hook "obs carries no readable direction".
- **Replacement, stated carefully:** over a 30-step (1 s, ≈ 14 mm of arc) window the deployable vf_hat gradient points within 45° of the
  true one on 0.49 of driving rows against 0.25 chance, and within 22.5° on 0.31 against 0.13. Over the actor's actual window (3 intervals,
  100 ms) the sign of the change is right on 0.65. The direction IS in the deployable observation stream; the `RL_AP_OBS_SPEC_V1` contract
  exposes 100 ms of it. This is a memory-length bottleneck, not a missing cue.
- **Stands:** §4a four rules, one number (0.354–0.373); §4d budget measurements (26–37 % never-clear, 15 % unstopped clear views);
  the "ceiling" wording is withdrawn as STEP89 §11 already did; the pre-registered halt rule (STEP89 §6) and the GPU order.
- **Also accepted from the review:** training-time bucket fractions on training scenes must not be read against the benchmark comparator
  rows (0.341 / 0.388) as a win/loss; STEP89 §0 and §4a do exactly that. The registered validation is the only such comparison.

## 4. My view of the review, in one place

Largely right, and on point 3 more right than STEP89 §11 granted: the repaired number is not "pending", it flips the reading. Its point 1
("no policy can do better" is unsupported) is correct as logic but attacks a claim STEP89 §5.1 states as a reading, not a proof; with §2
above the reading itself is now wrong, which is a stronger objection than the review made. Its point 2 (no measured ceiling) is right and
already conceded. It missed the 3-D chance level (0.146). Its execution order differs from STEP88's tiers in one place I would not follow:
the matched-state action test before the privileged actor. The privileged actor is one 3.5 h session and the single highest-information
test of the observation hypothesis; the action test is cheap and can run beside it on CPU-side fixtures, so do both, actor first.

## 5. What changes in the recommendation (no pre-registration edited here; this is the proposal)

1. **Tier 1 (ii), the memory driver fed vf_hat, moves to the front of the post-seed-1 queue** and its prediction is re-registered NOW,
   before it runs: STEP85 predicted "≈ circle"; §2 predicts it recovers a real fraction of D4's +7.6 pp over circle. 5 min GPU on the
   validation pool, 3 seeds, paired Tango. If it does, the deployable cue is usable by a scripted rule with 1 s of memory, and the actor's
   failure is the 100 ms window; if it does not, the 2-D readability is not enough at the driver's speed and the lever moves to the image.
2. **Tier 3 (Phase D′) first-order lever = memory ≥ 1 s** (strided stack or `ActorCriticRecurrent`); `occ_sector` in the obs is the second
   axis, tested separately, per the review's one-change-at-a-time rule. Not both at once.
3. Tier 2 (privileged actor) unchanged, still the mechanism test.
4. The GPU line is unchanged: `next` → `wd1_wt0_seed1`, health readout, §6.1 readout commit, `validate wd1_wt0`, then STEP89 §6.

## 6. Files

New, untracked: this file; `scripts/rsl_rl/phased_vfhat_gradient_readability_v2.py` (variants V0/V1/V2/V2s + lag 3, prints the table
above; `env -u PYTHONPATH .venv/bin/python -u scripts/rsl_rl/phased_vfhat_gradient_readability_v2.py` from the isaac root, ~4 min CPU).
Amended: `PROJECT_STATE_AP_2026-09-13.md` (pointer), memory `ap-plateau-diagnosis-step85.md`. STEP85 and STEP89 are not edited; this
file is the retraction record. Hand-back line unchanged from STEP89 §13.
