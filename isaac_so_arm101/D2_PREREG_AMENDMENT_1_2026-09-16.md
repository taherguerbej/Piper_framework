# D2_PREREG amendment 1 — §7 promotion-pool seeds corrected (2026-09-16, before any use)

§7 stated "62346 IS in the training family". Wrong: `(s − 30000) mod 7` = 5 / 6 / **0** / 1 for 62345 / 62346 / 62347 / 62348, so the
training-family member is **62347** (= 30000 + 7·4621). The promotion pool, if D2 is ever promoted to a claim, is **62345, 62346, 62348**
(residues 5 / 6 / 1). The two repository hits for the digit string "6234x" are a pixel count and a decision count inside JSON outputs, not
seeds. Nothing else in the frozen document changes (sha `2e86529d…f3f8`, commit `967c770da`).
