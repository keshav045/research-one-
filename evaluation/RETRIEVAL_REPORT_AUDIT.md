# Retrieval and report quality audit

The biggest loss in five cached original-paper questions occurred **after ranking**. The expected paper ranked first in every run. Before the fixes, the writer also used later papers, repeated similar findings and sometimes omitted the paper's identity. The citation audit could approve all the statements in an answer that missed the point of the question.

## Measured changes

The paired replay used the first five questions in `evaluation/dataset.json`, Quick depth, the same cached search results and PDFs, local embedding, reranking and entailment models, and the deterministic writer. The Transformer replay used arXiv and Semantic Scholar. The other four also used OpenAlex. The standard end-to-end benchmark with all three providers reproduced the final averages.

| Measure | Before | After |
| --- | ---: | ---: |
| Expected paper ranked first | 5/5 | 5/5 |
| Recall@5 | 100% | 100% |
| Labeled papers among six ranked candidates | 16.7% | 16.7% |
| Mean cited-paper precision | 59% | 100% |
| Mean cited-paper recall | 100% | 100% |
| Mean exact phrase coverage in summary and findings | 30% | 55% |

Each question has one labeled paper. Quick returned six candidates. The benchmark's Precision@10 divides by the number actually returned up to ten, so one match yields 1/6. Other candidates can be useful background. The cited-paper scores measure which sources the answer used, averaged per question. Those scores are specific to these five easy lookups.

| Topic | References before → after | Expected phrases matched before → after |
| --- | ---: | ---: |
| Transformer | 4 → 1 | 2/4 → 3/4 |
| RAG | 2 → 1 | 1/3 → 1/3 |
| BERT | 1 → 1 | 0/3 → 3/3 |
| ResNet | 1 → 1 | 1/3 → 1/3 |
| Adam | 5 → 1 | 1/3 → 1/3 |

Exact phrase coverage counts a term anywhere in the summary and findings, including the paper title. It misses wording changes such as “retrieval-augmented” versus “retrieval augmented”. The Transformer answer explained self-attention but omitted multi-head attention. The Adam run only had the abstract and reported that limitation. No independent passage labels were available, so passage precision and recall are unknown.

## Where evidence was lost

1. **Search and metadata.** The scope check blocked some research questions. Exact titles could lose to more frequently cited variants. A conflicting OpenAlex record linked to the BERT PDF and replaced its authors during deduplication. The updated ranking checks title and author conflicts, retains PDF candidates with short abstracts and distinguishes named studies.
2. **Passages and verification.** A full first set of passages could prevent the retry from searching for missing information. Retries now reserve room for those searches. Evidence stays associated with its objective. Numeric checking no longer counts an explanatory expansion of `13B` as a second number.
3. **Writing and publication.** A confident original-paper lookup now prioritizes that source, its identity and its contribution. Only verified claims go to the writer. A draft that retains only caveats can fall back to rechecked source statements. The final audit updates coverage before publication, and metadata alone cannot make a report complete.
4. **Diagnostics.** Skipped downloads no longer count as failures. Citation counting handles author abbreviations. Ranked retrieval, cited papers, support for published claims and verification yield now have separate measurements. The legacy `evidence_coverage` field means verified candidate claims divided by candidate claims. It cannot establish recall.

Two saved Streamlit jobs failed on a missing `length_out_of_bounds` counter. The current filter already initializes it safely. A new test covers the old empty-counter input. Four other saved Streamlit jobs had 6–15 verified source claims but no accepted answer sentences. A simulated bad writer response now tests recovery and retention of the original rejection reason. Historical jobs and bundled reports remain unchanged.

The old [search-only snapshot](benchmark_report.json) reported 100% citation precision and PDF success even though it never ran those stages. Its NDCG@10 of 1.1262 is outside the valid range. Both the binary and graded ranking metrics now give each relevant paper credit only once. Unmeasured stages display as unavailable.

## Validation and limits

- The development suite improved from 11/12 qualifying cases (8.896/10) to 12/12 (9.521/10). The baseline required a compatibility fix to the PDF test double.
- The 24-case suite qualified 24/24 (9.417/10). Both suites use controlled inputs and were used during debugging. A qualifying case can correctly abstain or report limitations. These results do not estimate performance on unseen topics.
- Live public search found the 2017 Transformer paper, indexed 113 passages and returned one cited paper. The pipeline declined the unsupported control question. Paid writer calls were disabled.
- Remaining evaluation work includes labeling supporting passages and testing independent multi-paper questions with multiple relevant sources. Use separate human judgments for whether a report is complete, clear and accurate.

## Recheck locally

Run from the repository root with the project environment activated. Offline benchmarks depend on the available search and PDF caches. A missing cache entry can lower scores. Write results to separate files to preserve prior runs.

```powershell
python -m pytest -q -m "not live"
python -m evaluation.run_suite_85 --suite dev --out .pytest_cache/dev-check.json
python -m evaluation.run_suite_85 --suite heldout --out .pytest_cache/heldout-check.json
python -m evaluation.benchmark --offline --e2e --max 5 --output .pytest_cache/e2e-check.json
```

For a failed question, check the ranked paper IDs and first relevant rank, acquisition status, objective gaps, rejected evidence and the final audit in order. A high supported-statement percentage only describes claims that survived verification.
