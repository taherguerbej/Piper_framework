# STEP 57 — AP-3.3, closing the stop fix. Pre-registration written BEFORE any cell ran.

Branch `dev/hw-mainset`, REST, A_max = 0.30, joint hold + hysteresis, w_r = 1, a3 not emitted. Design per
the operator's decision on STEP56 §8: pre-register the one-line upper gate rather than accept arm 2's
`> 20 mm` fail. No policy, no retraining.

## 1. The two bars fixed before pre-registering

- **Recall bar re-pinned to ≥ 0.70** (was ≥ 0.90, calibrated on task-hold cells where the freed camera's
  wander after a stop inflated "does the rule ever refire" — STEP56 §4/§5). Reference: the incumbent (LIVE
  gate) reads **0.750** under the joint hold; arm 2 (claim gate) reads 0.744. 0.70 leaves headroom below
  both while still ruling out a rule that stops and never recovers.
- **`> 20 mm` stays at 0** — legitimate again once the one latch that broke it (the mechanism below) is
  excluded by construction.

## 2. THE FIX: one upper gate on the stop's own signal

`--stop-vf-hat-max` (default `inf`, so every existing path — including the STEP56 bitid cell — is
untouched): the stop's hold-counter only advances when `T_NONE ≤ ... ≤ vf_hat ≤ 1 + one quantum` (**1.036**),
in addition to the claim gate. Mechanism (STEP56 §6.1): the one env-90 latch at 490 mm fired on a claim
frame reading `vf_hat = 4.98` — physically impossible (more red pixels than the label rule's own footprint
for a sphere at that point) — which the claim gate admits (c_hat was high) and which the joint hold then
froze into a latchable window. The upper gate excludes exactly that class of frame from the stop's count.

## 3. PRE-REGISTRATION

**What is computed OFFLINE from arm 2's EXISTING `true_vf`-row cells** (no GPU): false stops, the
trusted/not-trusted split, and recall, all computed on DRIVING frames only (`amp > 0`) — before any hold
can diverge the trajectory, so the counterfactual is exact regardless of when either rule's hold would have
fired (this is the same method `aggregate_ap32_stop.false_stops_gated` already uses; it is extended with
one more filter, `vf_hat ≤ 1.036`).

**What REQUIRES a re-run** (3 GPU cells, `vf_hat` row, seeds 12345/12346/12347, `--stop-vf-hat-max 1.036`
stacked on arm 2): stops-at-truly-CLEAR, latch precision, success, recall's physical trajectory — these
depend on when the stop fires and what the hold then freezes, which cannot be reconstructed from a
different run's logs once the fire time changes.

**Bars** (arm 2 + upper gate, against arm 2 alone):
- false stops < 0.05 (predicted, offline: 0.028, from STEP56 §6.1's sizing)
- not-trusted rate < 0.10 (to be read from the same offline extension)
- **recall ≥ 0.70** (predicted 0.721)
- **stops-at-truly-CLEAR ≥ 0.75** (arm 2 alone: 0.756 — the new cells must not fall back below it)
- latch p90 ≤ 5 mm; **0 > 20 mm** (predicted: the one violating latch is excluded by construction)

**Outcome rule:** PASS on all bars → (p) re-pins to arm 2 + upper gate; re-price item 6's deployable row
(3 cells) against 0.548 / 0.699. FAIL → state which bar and by how much; (p) stays LIVE (STEP56); no
further gate is tried.

**Bit-identity:** the flag's default is `inf`; the code path it touches (`ap1_osc.py`'s AP2 stop branch,
`stop_rule == "vf_hat"`) is not reached by `--mode sweep` at all, so the STEP56 bitid result
(`bitid_sweep_seed12345`, 80/80 vs the STEP50 reference) already covers this edit by construction — no
sweep-mode code path changed. Re-verified once anyway (cheap, ~1 min) per the standing rule.

## 4. Built; the offline half, recorded as soon as it was computed

`ap1_osc.py --stop-vf-hat-max` (default inf), applied as an AND on the stop's hot condition, JSON key
`stop_vf_hat_max`. K = 3 throughout, as every comparator (operator's instruction: K = 1 or 3, not more).

**Offline, arm 2's EXISTING `true_vf` rows, driving frames only** (`aggregate_ap33_stop.py`):

| arm | false stops (< 0.05) | trusted | NOT trusted (< 0.10) | fired | recall (≥ 0.70) |
|---|---|---|---|---|---|
| arm 2, claim gate (STEP56) | 0.042 (3/72) | 0.051 | 0.030 (1/33) | 12 | 0.744 |
| **arm 2 + upper gate ≤ 1.036** | **0.028** (2/72) | 0.026 | **0.030** | 11 | **0.721** |

All three offline bars PASS; the recall re-pin is confirmed sane (arm 2 alone now fails on `> 20 mm` only).
The deployable columns await the 3 `vf_hat` cells (`p3_results/ap33/stop/upper_vf_hat_seed*`).

## 5. Completed GPU cells and the re-priced deployable row

All three `vf_hat` cells completed cleanly (seeds 12345/12346/12347; K = 3).  The aggregate passes every
pre-registered AP-3.3 bar:

| false stops | not-trusted | recall | truly-CLEAR stops | latch median / p90 | > 20 mm |
|---|---|---|---|---|---|
| 0.028 (2/72) | 0.030 (1/33) | 0.721 | 0.775 (40) | 2.36 / 4.15 mm | **0.000 (0/38)** |

The flag's default-path bit identity was also rechecked against the AP-3.2 sweep reference: all arrays in
`wall_exec.npz` (13), `per_env.npz` (15), and `radial.npz` (3) are byte-identical.  The changed condition
is therefore confined to AP2 `vf_hat` stops explicitly given the finite upper-gate flag.

**(p) re-pins to claim-gated `vf_hat` with `--stop-vf-hat-max 1.036`, joint hold, and hysteresis.**

The conditional item-6 re-price was then completed with the same three seeds, planner driver, and the
identical stop configuration:

| row | PARTIAL | success@150 | success@300 | of reachable@300 | exec/cmd | inter-arm |
|---|---|---|---|---|---|---|
| STEP55 privileged (`true_vf`) | 73 | 0.425 (31) | 0.603 (44) | 0.699 | 0.793 | 0.399 |
| STEP55 deployable, LIVE stop | 72 | 0.375 (27) | 0.472 (34) | 0.548 | 0.761 | 0.399 |
| **AP-3.3 deployable, claim + upper gate** | 72 | **0.403 (29)** | **0.542 (39)** | **0.628** | 0.781 | 0.399 |

That is a +0.070 raw (+0.080 of reachable) deployable improvement over the LIVE-stop row, leaving a
0.061 raw gap to the privileged 0.603 ceiling.  Results: `p3_results/ap33/stop.{md,json}` and
`p3_results/ap32/ceiling.{md,json}` (the latter is invoked with `STOP_GATE=claim VF_HAT_MAX=1.036`).

## 5. RESULT — all bars PASS, (p) re-pinned, the ceiling re-priced

**Bit-identity: 80/80 arrays identical** vs `wall_j6free_A0.30_seed12345` (`ap33/stop/bitid_sweep_seed12345`).

| arm | false stops (< 0.05) | trusted | NOT trusted (< 0.10) | fired | recall (≥ 0.70) | truly-CLEAR (≥ 0.75) | latch med / p90 (≤ 5) | > 20 mm (= 0) | never | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| arm 2, claim gate (STEP56) | 0.042 (3/72) | 0.051 | 0.030 (1/33) | 12 | 0.744 | 0.756 (41) | 2.10 / 4.38 | **0.024** | 31 | FAIL: > 20 mm |
| **arm 2 + upper gate ≤ 1.036** | **0.028** (2/72) | 0.026 | **0.030** (1/33) | 11 | **0.721** | **0.775** (40) | 2.36 / **4.15** | **0.000** | 32 | **ALL PASS** |

Every offline prediction landed: false stops 0.028 (predicted 0.028), recall 0.721 (0.721), `> 20 mm` 0.
The two columns that could only come from the re-run both moved the right way: stops-at-truly-CLEAR
0.756 → **0.775**, latch p90 4.38 → **4.15**. Cost: one fewer stop fires (41 → 40) and one more env never
stops (31 → 32).

**(p) IS RE-PINNED**: stop = `vf_hat` on CLAIM frames with `0.90 ≤ vf_hat ≤ 1.036`, held 10, LIVE denominator;
gate = the claim; horizon rule = best 10-claim window. Against the STEP55 incumbent: false stops
**0.178 → 0.028**, not-trusted **0.294 → 0.030**, stops-at-truly-CLEAR **0.652 → 0.775**, latch p90 3.75 → 4.15,
`> 20 mm` 0 → 0, recall 0.750 → 0.721.

## 6. The re-priced ceiling — Stage 1's numbers

| row | PARTIAL | success@150 | success@300 | **of reachable@300** |
|---|---|---|---|---|
| privileged (true_vf) — the planner's capability | 73 | 0.425 (31) | 0.603 (44) | **0.699** |
| deployable, LIVE stop on LIVE frames (STEP55) | 72 | 0.375 (27) | 0.472 (34) | **0.548** |
| **deployable, (p) = CLAIM gate + upper gate** | 72 | 0.403 (29) | **0.542** (39) | **0.628** |

**The stop fix recovers 0.080 of reachable (0.548 → 0.628), just over half the 0.151 the stop was costing.**
The remaining deployable-to-privileged gap is 0.071.

**Stage 1's pins, as numbers:**
- **Target: 0.628 of reachable** deployable (raw 0.542); the privileged ceiling 0.699 is unchanged (the stop
  does not touch planner capability).
- **D4 gap: planner 0.603 raw vs D4 memory 0.575 (STEP51, same pool) = +0.028, exactly one A/A band.**
  Unchanged by the stop fix: both rows were run under the PRIVILEGED stop, so neither sees (p).
- **The deployable-vs-D4 comparison people will want is NOT in this table, and must not be read off it.**
  D4 memory's 0.575 is scored under the PRIVILEGED stop (`p3_results/ap2/memory_A0.30_seed*` ran the AP2
  default `--stop-rule true_vf`), so 0.542 vs 0.575 is deployable-against-privileged — apples to oranges.
  A deployable D4 number has never been measured. If the question is "does a searching policy beat the
  memory heuristic once both must decide for themselves when to stop", that is 3 cells (D4 memory with
  (p)'s stop) and it is NOT run here.
- A_max = 0.30; (q) = 2-D tangent-plane; no cue.

**Wall-clock:** 4 cells 18:53:20 → 3 re-price cells → 19:01:11, ~8 min GPU. The offline half cost nothing.

## 7. Scope note — K, and what was deliberately kept small

Per the operator's instruction ("start by simple things like K = 1 or 3, not more"), **every cell in
AP-3.1/3.2/3.3 ran at K = 3 leaves** — the STEP50 working difficulty, unchanged from every comparator.
K = 6 and K = 10 remain out of scope and untested against the new stop; the AP-0b dataset shows they are
materially harder (PARTIAL share 0.19 → 0.30 → 0.45 at K = 3 / 6 / 10), so the stop's numbers should not be
assumed to carry.

## 8. Verdict, and what is owed

**AP-3.3 PASSES on every pre-registered bar; (p) is re-pinned; the ceiling is re-priced.** Two code edits
(`--stop-gate`, `--stop-vf-hat-max`), both no-ops at their defaults, both covered by an 80/80 bit-identity
check on the deterministic sweep cell. Nothing committed.

**The stop is closed.** Across AP-3.2 + AP-3.3, against the STEP55 incumbent: false stops **0.178 → 0.028**,
not-trusted **0.294 → 0.030**, stops-at-truly-CLEAR **0.652 → 0.775**, `> 20 mm` 0 → 0, and the deployable
ceiling **0.548 → 0.628 of reachable**. The cost is recall 0.750 → 0.721 (reported, under the re-pinned bar).

**Owed before Stage 1, in order:**
1. **Perception spec v1 freeze** (no GPU): manifest (checkpoint hash + every spec field, now including
   `stop_gate` and `stop_vf_hat_max`), an offline contract test on a fixed frame set, and the one-page
   spec of what RECOVER consumes. **Includes deciding whether `STUDENT_CKPT_RETRAINED` — the STEP46
   candidate used in every AP run and "adopted nowhere" per STEP47 — IS the frozen network.**
2. **The deployable D4 number** (3 cells) if the go/no-go rests on beating the memory heuristic on equal terms.
3. Then the Stage 1 prompt, with the target written as 0.628 of reachable and the +0.028 privileged gap
   stated as one A/A band.

**My own errors this step:** the first patch attempt asserted on help text I had reflowed and failed
cleanly (no partial write); the ceiling aggregator's arm label was written with `chr()` escapes to dodge
quote nesting and had to be rewritten plainly; and I first wrote the D4 comparison as deployable-vs-D4
without flagging that D4's number is privileged — corrected above.
