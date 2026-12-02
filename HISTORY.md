# ResearchLens History

## December 2, 2026

### `7e8fa1a` · Evidence regression fixes

- Preserved PDF section boundaries and searched each comparison objective for its required evidence. The workflow now retries the existing index before contacting providers again and retains previously verified evidence when its source still matches.
- Distinguished exact quotations from semantically supported claims. The final audit checks every supporting citation link and validates numeric claims against their benchmark, metric, and comparison context.
- Recomputed coverage after the final audit and exposed supported, partial, and missing dimensions in the UI and reports. Comparison rows now separate ablation setups from mechanisms.
- Verification at this revision included 196 passing non-live tests. A controlled replay on the original ReAct, Chain-of-Thought, and Toolformer papers cited all three and found full support for four of nine required evidence dimensions. The replay used local model fallbacks.

### `4653dea` · Report audit consistency and objective retrieval

- Unified the final citation integrity displayed in the report header and conclusion. Draft-stage rejections are recorded separately.
- Extended the final audit to comparison cells, preserved source quotations in the PDF, and flagged evidence gaps in the report.
- Completed the default Streamlit comparison question and preserved the candidate pool across retrieval retries.

### `2c89875` · Pipeline and evaluation regressions

- Added provenance and acquisition diagnostics, per-objective planning, bounded report repair, and evaluation and regression coverage for the research pipeline.

## November 2026

- `0e41a94` added LangSmith tracing across the LangGraph workflow.
- `594b106` moved the research pipeline into LangGraph and introduced a bounded retrieval retry loop.

For the complete commit history, run `git log --oneline`.
