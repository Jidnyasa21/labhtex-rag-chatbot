# Improvement and evaluation report

## What changed
**Implemented: question decomposition.** When an input explicitly joins two or three questions with “and” before a question word, split them, retrieve three chunks for each, and answer them separately. Return one response with all source references. If any part lacks support, abstain for the whole question. The **baseline** searches the entire input once and checks for its best answer span in the top three; it can miss a second fact or source.

**Proposed, not implemented: hybrid retrieval.** Combine dense FAISS results with keyword ranking (e.g. BM25) to better retain equipment codes and exact terminology. Validate it on new queries with model IDs, paraphrases, and conflicting records; don't assume it improves all questions.

## How the scoring works
The same 10 cases in `cases.json` run in both modes: 4 direct, 3 cross-section, 3 unanswerable. A supported case passes when all required facts appear and the exact expected set of source sections is cited. An unanswerable case passes only on abstention. The corpus, models, evidence guard, prompts and scoring are the same between modes. Each search returns at most three chunks; improved mode can perform more searches. Evidence coverage is the average fraction of gold sections retrieved, over the seven answerable cases. Latency is wall time for local CPU inference, excluding model downloads and initialization.

| Metric | Baseline | Improved |
|---|---:|---:|
| All cases passed | 7/10 | 10/10 |
| Direct | 4/4 | 4/4 |
| Cross-section | 0/3 | 3/3 |
| Correct abstentions | 3/3 | 3/3 |
| Gold evidence coverage | 92.9% | 100.0% |
| Median time, all cases | 3.32 s | 3.43 s |
| Median time, cross-section | 4.62 s | 6.71 s |

| Case | Question | Baseline | Improved |
|---|---|---|---|
| D1 | How long must a swatch be conditioned before shade inspection? | Pass | Pass |
| D2 | Under what light source is the swatch compared with the approved master? | Pass | Pass |
| D3 | How long are inspection records retained? | Pass | Pass |
| D4 | What is the calibration interval for the QC-7 shade cabinet? | Pass | Pass |
| M1 | What is the swatch conditioning time, and what light source is used for shade comparison? | Fail | Pass |
| M2 | Where is the sample ID recorded at intake, and which side gets the carton label? | Fail | Pass |
| M3 | Who is notified if a lot fails shade inspection, and can a lot on hold enter the packing area? | Fail | Pass |
| U1 | What is the invoice payment deadline for fabric suppliers? | Pass · abstained | Pass · abstained |
| U2 | How much does it cost to replace a QC-7 shade cabinet bulb? | Pass · abstained | Pass · abstained |
| U3 | What temperature should the fabric dye bath be set to? | Pass · abstained | Pass · abstained |

## What improved and what did not
- **M1 fixed:** baseline cited Shade verification; improved mode cited Conditioning; Shade verification.
- **M2 fixed:** baseline cited Carton label; improved mode cited Sample receipt; Carton label.
- **M3 fixed:** baseline cited Failed shade check; improved mode cited Failed shade check; Release gate.
- No passing case regressed on this set.

The improvement spends more compute on multi-part questions and can retrieve more distinct chunks. It does not add support for implicit reasoning, conflicting rules, pronoun resolution, or noisy real-world PDFs. The no-answer margin and split policy are heuristics developed on synthetic examples, not calibrated or evaluated on an independent test set. Treat the reported numbers as reproducible demo results only.

The CSV and JSON include answers, citations, retrieved source IDs and per-question inference times. The JSON records the evidence check and whether the response used Qwen's validated quotation or the verified-excerpt fallback.

**Generation audit:** 0 validated Qwen quotations and 17 verbatim fallbacks in this run. The fallback was used whenever Qwen did not reproduce an approved sentence exactly; displayed answers stayed traceable to the cited text. This is intentionally conservative.
