# STEP72 — literature extraction for the AP thesis: eight papers read, four decisions checked against convention

**2026-09-12, `dev/hw-mainset`, HEAD `ebc642330`.** CPU only. No Isaac, no cells, no training, no code.
Ran in parallel with Phase A; nothing here touches Phase A files. **Nothing committed.**

## 0. What was delivered

| file | content |
|---|---|
| `LITERATURE_AP.md` | per-paper 13-field schema for P1–P8; comparison table with our system as the last row; synthesis A–F; "WHAT WE SHOULD CHANGE"; NOT RETRIEVED list; search-coverage statement |
| `literature_ap.bib` | BibTeX for the eight retrieved papers; citation-only entries (marked NOT RETRIEVED) for P9, P10, the two optional papers, and Vapnik & Vashist 2009 |
| this handoff | |

## 1. Retrieval

The sandbox had network. Eight PDFs fetched (arXiv ×7, PMLR ×1), converted with `pdftotext`, read in
full or by targeted section. P9 and P10 resolved to DOIs through Crossref; no open PDF, so citation
only. The two optional papers resolved to DOIs and not retrieved. Every quotation in
`LITERATURE_AP.md` was read from the PDF text.

Three honesty flags, carried into the document header:
- **P2's venue is unverified.** The brief says "ICLR 2026"; the PDF (v6, May 2026) is headed
  "Preprint" and the abstract page has no comments field. Cited as arXiv.
- **P2 is tactile**, not vision. Its value is the random-baseline convention only.
- **P5 post-dates the assistant's training data** (June 2026); treated as an unreviewed preprint.

## 2. The four decisions, in one table

| decision | what the record says | recommendation |
|---|---|---|
| (a) comparator | 2/8 use a random control (P2: uniform random action per step, perception trained; P4: random local viewpoint per step). 0/8 use a deterministic blind trajectory. P1's Exhaustive is the only persistent undirected row and beats the learned policy on one search score. | Keep the circle as primary (already measured, persistent); **add a pre-registered random-direction driver** as the convention row; pre-register which undirected row gates the claim |
| (b) seeds/stats | training seeds: P7 = 3, P2 = 5, P6 = 4–10, P1 = 10 (sim); others none/unstated. Dispersion as mean/median ± SE or std. **No CI, no test, no pairing in any retrieved paper.** | 3 is the floor of the norm (P7 precedent); prefer 5 if F3 allows. Cite STEP71's Tango/Nam procedure, which is stricter than convention, not "paired McNemar" |
| (c) success criterion | downstream: P1 (Completion), P5, P6, P7, P8. image appearance: P3 (alone), P1 (Search rubric). information metric: P2, P4. | Correct-stop is an image-appearance criterion at a deployable stop; report it P1-style beside the localisation-error proxy (P1's Completion analogue). Do not call it a manipulation outcome |
| (d) feasibility | Executed-vs-commanded, joint-limit blocking, constraint activity: **NOT REPORTED in any of the eight.** P3 names it ("without considering robotic workspace constraints, requiring exaggerated arm movements that are impractical"), P1 names it, P5 excludes infeasible trials from the denominator | "Executor contract that returns executed velocity and exposes executed/commanded" is defensible as a named contribution, phrased "not reported in the papers retrieved" |

Terminology (E): adopt P6's "target observations o⁻ / privileged observations o^p / scaffolded o⁺"
and P1's "asymmetric", "Privileged Training / Unprivileged Deployment", citing Vapnik & Vashist 2009.
Chunking (F): P3 is ACT k = 5 at 10 Hz with a near-uniform exponential temporal ensemble (m = 0.01);
P1 chunks of 5; neither handles chunk truncation under a constraint layer.

## 3. The four P7 claims in our record — all VERIFIED against the PMLR PDF

| claim | verdict | source line |
|---|---|---|
| visibility reward hurt 0.663 → 0.574 | verified | Table 1 rows "yes yes no 0.663 ± 0.038" / "yes yes yes 0.574 ± 0.019"; authors attribute it to HER: "HER does not work well with dense rewards" |
| curriculum necessary | verified | "we were unable to learn a successful manipulation policy in the environments with distractor objects under any architecture, starting from random weights" |
| camera rotation did not help | verified | "We experimented with camera rotation in addition to just panning, but found that it did not help and was not used" |
| memorylessness the limitation | verified | "Limitations of the current framework is that state estimation is memoryless" |

Caveat added to the record: the visibility-reward result is under HER + DDPG and the authors blame HER.
It is a caveat for D2, not evidence against dense shaping under PPO.

## 4. What should change (from `LITERATURE_AP.md` §4), and what should not

Change: (1) add the random-direction driver as a pre-registered convention row; (2) report the
downstream proxy beside correct-stop and label correct-stop as image-appearance; (3) adopt the P6/P1
vocabulary; (4) state the seed count against the norm, prefer 5; (5) cite STEP71's procedure, not
McNemar; (6) keep the executor contract as a named contribution with the bounded phrasing.

Not changed: the D2 dense-visibility question (P7 is HER-specific; P8's per-step penalty p = 0.05 is
unablated precedent for a time cost); frame-stacking order (P8 found N = 4 makes "no noticeable
difference"); the 0.90 threshold and the ten-frame window (nothing retrieved bears on the numbers;
P1's two-consecutive-detection gate is the only analogue).

## 5. Not done / bounded

- P9, P10, Calli 2018, Observe Then Act (LRA 2025): citation only. No schema row.
- No forward/backward citation search. Eight further papers cited inside the retrieved set and not
  read are listed in `LITERATURE_AP.md` §6 (ViA, Chuang 2025, EyeRobot, Dass 2025, Novkovic 2020,
  Pitcher 2024, Zeng/Zaenker/Bennewitz 2022, Yi 2024). Every "not reported in the papers retrieved"
  is bounded by that list.
- P6's Appendix B (extended limitations) was not extracted; only its conclusion sentence is quoted.
- P2's number of evaluation episodes, P5's real-trial count and training seeds, P8's seed count: EMPTY
  in the retrieved text as read.

## 6. Retractions of my own earlier statements

- In the prompt review earlier today I described P2 as "(ICLR 2026)" by repeating the brief. The
  retrieved PDF says "Preprint"; the venue is unverified. Corrected in both deliverables.

## 7. Files

New, uncommitted, at the isaac repo root: `LITERATURE_AP.md`, `literature_ap.bib`,
`HANDOFF_STEP72_literature_extraction_ap_2026-09-12.md`. Scratch (PDFs, texts, per-paper notes) in the
session scratchpad `lit/`, not in the repo.
