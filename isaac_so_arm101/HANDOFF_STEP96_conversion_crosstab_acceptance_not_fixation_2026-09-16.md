# STEP96 — The clear→stop cross-tab: the camera FINDS and HOLDS the view; the ACCEPTANCE layer refuses it. Fixation failure is ~1–6 episodes of 384 and stays near zero even at an 8× dwell requirement. The acceptance layer holds 6.5–9.9 pp of headroom against a 3.65 pp best-ever driver effect

**2026-09-16, CPU only, read-only, HEAD `d385148de`. Nothing committed. GPU idle (the three true-vf cells were NOT run —
launch blocked by the tool-permission classifier; hand-back line in §7).**

## 0. Self-checks passed before any new number was computed

- The A/B/C classification is **recomputed from the raw arrays** (contract truth mapping `s_0 = start_state.vf`,
  `s_k = ap2.vf[k-1]`, decision `exited[k]`, first chronological True) and **reproduces all seven frozen registered counts
  exactly**: circle 161, random 148, RL 156/161/153, hat_W3 148, hat_W30 162. Mismatch aborts the script.
- The `accept` predicate (`claim ∧ 0.9 ≤ vf_hat ≤ 1.036`) is **not** covered by that check, so it was validated separately:
  it reaches ≥ 10 at **95 % of real stops** (66/68, 67/71, 65/69 on three rows), median run at stop exactly 11. The ~5 %
  residual is most likely the `--reenter-vf-hat 0.80 --reenter-hold 10` hysteresis path. **`ap2.claim_run` is NOT the stop
  counter** (median 1 at stops) — reconstructing the predicate was necessary.

## 1. Where every episode goes (384 per row)

| row | converted | never clear | false stop | too late | **fixation** | **acceptance** | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| circle | 161 | 160 | 24 | 1 | **1** | **37** | 0 |
| random | 148 | 184 | 20 | 1 | **6** | **25** | 0 |
| rl seed0 | 156 | 177 | 17 | 0 | **2** | **32** | 0 |
| rl seed1 | 161 | 157 | 20 | 4 | **4** | **38** | 0 |
| rl seed2 | 153 | 162 | 26 | 2 | **4** | **37** | 0 |
| hat W=3 | 148 | 177 | 21 | 1 | **3** | **33** | 1 |
| hat W=30 | 162 | 167 | 16 | 0 | **5** | **34** | 0 |

Definitions: **fixation** = reached a clear view but never held one for 10 consecutive decisions. **acceptance** = held a clear
view ≥ 10 consecutive decisions, and the claim/vf_hat gate never accepted 10 in a row.

**Acceptance failures outnumber fixation failures 7–19× on every single row.**

## 2. The camera is not losing views by moving away — it is parked on them

Among the acceptance-failure episodes, the clear view is held for a **median of 85–180 consecutive decisions**
(p10 20–33, p90 243–295; hat_W30 holds clear for 179 of 300, i.e. 60 % of the whole budget). Over that entire span the gate's
best run is **median 1.0 and maximum 9 — it never once reaches 10, on any row.**

Robustness: raising the dwell requirement from 10 to **80** moves the fixation count only from 1–6 to 8–13. Even an 8× longer
dwell would still be satisfied by the motion. **Fixation is not the bottleneck and HOLD would not fix anything.**

## 3. Which gate refuses (median fraction of true-clear decisions)

| row | no claim | vf_hat < 0.9 | vf_hat > 1.036 | border < 20 px | no FK |
|---|---:|---:|---:|---:|---:|
| circle | **0.600** | 0.000 | 0.140 | 0.000 | 0.000 |
| random | **0.687** | 0.000 | 0.414 | 0.000 | 0.000 |
| rl seed0 | **0.794** | 0.000 | 0.077 | 0.000 | 0.000 |
| rl seed1 | **0.863** | 0.000 | 0.240 | 0.075 | 0.000 |
| rl seed2 | **0.931** | 0.000 | 0.071 | 0.000 | 0.000 |
| hat W=3 | **0.765** | 0.000 | 0.387 | 0.000 | 0.000 |
| hat W=30 | **0.831** | 0.000 | 0.373 | 0.000 | 0.000 |

- **The student does not claim on 60–93 % of decisions where the target is genuinely clear.** Dominant cause.
- The **1.036 upper gate** is a real secondary cause (7–41 %; > 50 % of clear steps on 11–14 episodes per row).
- **The 0.9 lower gate never refuses — 0.000 on every row.** `T_range` is not the lever, confirming STEP39 on a new pool.
- Border and FK are ~0.000: the STEP39 border defect is fixed and is not implicated here.
- The claim is **intermittent, not absent**: it is never true on only 8–16 of the acceptance episodes and sometimes true on
  17–27. The failure is **claim flicker**, not a hard threshold. This confirms STEP82's "student claims on only 30–40 % of
  clear decisions, the 1.036 upper gate rejects 22–30 %" on a second pool, now decomposed per scene.

## 4. Best-view retention — what `first_stop_v1` is blind to

| row | max vf p50 (all) | max ≥ 0.9 | max ≥ 0.95 | timeouts: n | max vf p50 | max ≥ 0.9 | **terminal vf p50** | lost best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| circle | 0.964 | 224 | 197 | 199 | 0.729 | 39 | **0.439** | 16 |
| rl seed1 | 0.973 | 227 | 209 | 203 | 0.764 | 46 | **0.474** | 21 |
| hat W=30 | 0.948 | 217 | 189 | 206 | 0.711 | 39 | **0.453** | 15 |

(full seven-row table in `report.txt`)

**Timeout episodes end at roughly half the view quality they achieved** — median max 0.70–0.76, median terminal 0.40–0.49.
And the best view arrives **early**: step of max true vf among timeouts has p25 = **0** (for a quarter of them the best view
ever seen was the starting pose) and p50 = 26–77 of 300. They then spend the remaining ~220 decisions ending up worse, having
spent only ~24–32 steps near their best.

## 5. The number that should drive the next decision

Fixing the acceptance layer alone would convert the acceptance population: **+37 / +25 / +32 / +38 / +37 / +33 / +34 episodes
= +6.5 to +9.9 pp** on every row.

For comparison: the best driver effect ever measured on this pool is **+3.65 pp** (Tier 1 long − short), and the **entire
seven-row spread across privileged RL, blind geometry, random and two memory drivers is 148–162 = 3.6 pp.**

**The acceptance layer holds ~2–3× more headroom than the whole driver question does.** A looser upper bound — every episode
that ever reached a clear view — is 13.3–18.0 pp, but that includes the 16–26 false stops per row, so 6.5–9.9 pp is the
defensible figure.

## 6. What this decides

- **HOLD: not needed.** §2 rules it out directly; the motion already holds views 8× longer than required.
- **`occmap` / `occ_sector`: cannot help.** It is a driving cue and driving is not what is losing these episodes. The STEP95
  recommendation to make it conditional is now resolved to NO under the current contract.
- **Tier 2 privileged actor: would be misleading as posed.** It would be measured through an acceptance layer that refuses
  60–93 % of genuinely clear decisions, so a null would not distinguish "the observation is insufficient" from "the gate
  refused what the actor found". Fix acceptance first, or instrument the actor against true vf directly.
- **The SEARCH → BEST reframing is supported by the data**, not just by preference: the best view is typically found early and
  then lost, and the endpoint cannot see it.

## 7. Next

1. **Acceptance layer is the lever.** Two separable sub-levers: **claim flicker** (dominant) and the **1.036 upper gate**
   (secondary). Both are deployable-side. An offline sweep over claim aggregation (e.g. m-of-n instead of 10-consecutive) and
   the upper gate can be run on these stored cells with **no GPU at all** — the per-decision `claim`, `vf_hat`, `border_px`,
   `fk_clear` and true `vf` are all already in `adapter.npz` / `ap2.npz`.
2. **D2 SEARCH → BEST milestone** (store best q → leave → return → settle → re-verify → compare recovered vs stored quality).
   §4 says the target is real: the best view is usually seen in the first quarter of the budget.
3. **The three true-vf cells still owed** (STEP95 §4) — blocked by the tool-permission classifier, not by any gate:
```
setsid nohup bash /mnt/data/oscbf-piper-fork/artifacts/tier1_memory_hat_2026-09-16/run_truevf.sh > /mnt/data/oscbf-piper-fork/artifacts/tier1_memory_hat_2026-09-16/run_truevf.log 2>&1 &
```
   Arg strings verified byte-identical to `run_tier1.sh` except `--vf-source true`; ~3 min; the script refuses if any Isaac
   process is running.
4. **Stall/feasibility cross-tab** (STEP95 §2, still open): stall rate vs heading-vs-wall geometry across all seven rows —
   whether visibility-chosen directions are systematically less executable than blind orbiting.

## 8. Files (all untracked)

This file; `oscbf-piper-fork/artifacts/conversion_crosstab_2026-09-16/{crosstab.py, report.py, robust.py,
validate_accept.py, report.txt, recs.npy}`; `artifacts/tier1_memory_hat_2026-09-16/run_truevf.sh` (written, not run).
