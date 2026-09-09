# Errata — AP_EPISODE_CONTRACT_first_stop_v1.md

2026-09-10, opened by STEP69. This file exists **because the contract prose is frozen.**

`AP_EPISODE_CONTRACT_first_stop_v1.freeze.json` pins the SHA-256 of both the `.json` and the
`.md`, and `ap_episode_first_stop_v1.load_contract()` re-checks both on every run. Editing the
`.md` — even by one character — raises `IntegrityError: Frozen contract changed` and the whole
rescoring pipeline refuses to run. Verified by experiment on a scratch copy.

So a defect in the frozen prose is recorded here, never patched in place. Correcting the text
would cost the "hash recorded before the endpoint was scored" property, which is worth more than
a correct line number.

## E1 — a source line citation is off by one

`AP_EPISODE_CONTRACT_first_stop_v1.md`, line 27, reads:

> Line 1107 records `exited[k]` before `env.step` at 1111.

At the reviewed HEAD `d016a3bfdcedfb35cf584066b9699b5b41f14f33`, `scripts/rsl_rl/ap1_osc.py:1110`
is `obs, _, _, _, _ = env.step(a.clamp(-1.0, 1.0))`. Line 1111 is the
`mdp.camera_target_geometry` read that immediately follows it.

**Scope: the numeral only.** The claim the sentence makes is correct and was re-verified
independently: `AP2LOG["exited"].append(exited.cpu())` is on line 1107 and does precede the
environment step, so `exited[k]` is the pre-physics stop state at elapsed step `k`. Every other
citation in that section (1107, 1132, 974–996, 1028–1056) is exact.

**Consequence for results: none.** No scored quantity depends on the numeral. The alignment it
describes was confirmed against the source and, separately, by reproducing every reported count
from the raw arrays with an implementation written from the contract prose rather than from the
delivered code.

Fix at the next legitimate re-freeze, which is the live-wrapper contract revision (`first_stop_v2`
or whatever supersedes this). Do not re-freeze `first_stop_v1` to correct it.
