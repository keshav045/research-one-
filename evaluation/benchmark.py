"""
ResearchLens Benchmark Evaluation Runner
========================================
Executes benchmark queries against the retrieval and ranking engine,
evaluating performance against ground-truth labels and computing the
full formal metric suite defined in Section 7 of the Engineering Audit Report
(RL-010, P2):

  Retrieval:
    - Recall@5, Recall@10
    - MRR (Mean Reciprocal Rank)
    - NDCG@10 (Normalized Discounted Cumulative Gain)

  Evidence:
    - Passage precision and recall against expected_passage_ids, when supplied
    - Verification yield (verified claims / candidate claims)

  Citation:
    - Cited-paper precision and recall against labeled relevant papers
    - Supported links / audited links and supported statements / audited statements

  Report quality:
    - Unsupported Claim Rate
    - Source Diversity (distinct cited papers)

  Infrastructure:
    - PDF Success Rate
    - End-to-end Latency

Usage:
    # Run on the default dataset (evaluation/dataset.json), up to 10 questions:
    python -m evaluation.benchmark

    # Run on first 5 questions only:
    python -m evaluation.benchmark --max 5

    # Evaluate the full pipeline using cached sources and local models:
    python -m evaluation.benchmark --offline --e2e --max 5

    # Run on a custom dataset:
    python -m evaluation.benchmark --dataset path/to/dataset.json

    # Filter by question type:
    python -m evaluation.benchmark --type factual_lookup

    # Filter by difficulty:
    python -m evaluation.benchmark --difficulty easy
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from backend.config import offline_evaluation
from backend.models.schemas import Paper, ResearchDepth, ResearchSource
from backend.services.paper_retrieval import retrieve_papers
from backend.services.ranker import rank_papers
from datetime import datetime, timezone
from evaluation.metrics import (
    _gold_labels, _match_gold_key, _score_retrieval,
    compute_facet_coverage,
    compute_percentile_latencies,
    compute_source_diversity,
    extract_investigation_metrics,
    format_metric_value,
)

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.WARNING,  # suppress verbose backend logs during benchmark
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def verify_release_gate(summary: Dict[str, Any]) -> List[str]:
    """Validate summary benchmark report against release gate invariants."""
    failures: List[str] = []
    if not summary.get("manifest"):
        failures.append("Missing RunManifest metadata in benchmark summary.")
    if not summary.get("query_results"):
        failures.append("No benchmark queries were evaluated.")
    for row in summary.get("query_results", []):
        v2 = row.get("v2_metrics") or {}
        if row.get("error"):
            failures.append(f"Query '{row.get('id')}' failed to execute.")
        if row.get("audit_passed", v2.get("audit_passed")) is False:
            failures.append(f"Query '{row.get('id')}' failed final post-generation audit.")
        if row.get("evaluation_mode") == "end_to_end":
            denom = (v2.get("confusion_counts") or {}).get("audited", 0)
            if denom == 0 and v2.get("citation_validity") not in (None, "N/A"):
                failures.append(f"Query '{row.get('id')}' reported non-N/A citation validity on 0 audited claims.")
    return failures


# ─── Benchmark Runner ─────────────────────────────────────────────────────────

async def run_benchmark(
    dataset_path: Optional[str] = None,
    max_items: int = 10,
    question_type_filter: Optional[str] = None,
    difficulty_filter: Optional[str] = None,
    split_filter: Optional[str] = None,
    e2e: bool = False,
    offline: bool = False,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the formal benchmark and return a complete metrics summary + RunManifest dict."""
    from langsmith import tracing_context

    token = offline_evaluation.set(offline)
    try:
        with tracing_context(enabled=False) if offline else nullcontext():
            return await _run_benchmark(
                dataset_path, max_items, question_type_filter, difficulty_filter,
                split_filter, e2e, offline, output_path,
            )
    finally:
        offline_evaluation.reset(token)


async def _run_benchmark(
    dataset_path: Optional[str], max_items: int, question_type_filter: Optional[str],
    difficulty_filter: Optional[str], split_filter: Optional[str], e2e: bool,
    offline: bool, output_path: Optional[Path],
) -> Dict[str, Any]:
    if dataset_path is None:
        dataset_path = str(Path(__file__).resolve().parent / "dataset.json")

    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    dataset: List[Dict[str, Any]] = raw_data.get("items", []) if isinstance(raw_data, dict) else list(raw_data)

    # Apply optional filters
    if question_type_filter:
        dataset = [d for d in dataset if d.get("question_type") == question_type_filter or d.get("category") == question_type_filter]
    if difficulty_filter:
        dataset = [d for d in dataset if d.get("difficulty") == difficulty_filter]
    if split_filter:
        dataset = [d for d in dataset if d.get("split") == split_filter]

    items_to_run = dataset[:max_items]

    mode_label = "END-TO-END PIPELINE" if e2e else "RETRIEVAL & RANKING"
    print("=" * 80)
    print(f"       RESEARCHLENS BENCHMARK EVALUATION [{mode_label}]")
    print("=" * 80)
    print(f"Dataset:       {dataset_path}")
    print(f"Total labeled: {len(dataset)} questions | Running: {len(items_to_run)}")
    if question_type_filter:
        print(f"Type filter:   {question_type_filter}")
    if difficulty_filter:
        print(f"Difficulty:    {difficulty_filter}")
    if offline:
        print("Mode:          OFFLINE (Cached sources and local models)")
    print()

    sources = [ResearchSource.ARXIV, ResearchSource.SEMANTIC_SCHOLAR, ResearchSource.OPENALEX]

    results: List[Dict[str, Any]] = []
    total_time_start = time.perf_counter()

    for idx, item in enumerate(items_to_run, start=1):
        q: str = item["question"]
        q_id: str = item["id"]
        domain: str = item.get("domain", "General")
        q_type: str = item.get("question_type", "unknown")
        difficulty: str = item.get("difficulty", "unknown")

        print(f"[{idx:02d}/{len(items_to_run):02d}] {q_id}  [{q_type}] [{difficulty}]")
        print(f"  Domain:  {domain}")
        print(f"  Query:   \"{q}\"")

        t0 = time.perf_counter()
        error = None

        try:
            if e2e:
                # ── E2E Mode: Run Full Pipeline (PDF Extraction + NLI + Synthesis) ──
                from backend.models.database import SessionLocal, create_tables, ResearchJob, PaperRecord
                from backend.services.research_workflow import run_research_pipeline, job_to_investigation

                create_tables()
                bench_job_id = f"bench-eval-{uuid.uuid4().hex}"
                job = ResearchJob(
                    id=bench_job_id,
                    question=q,
                    depth="Quick",
                    sources=json.dumps(["arXiv", "Semantic Scholar", "OpenAlex"]),
                    status="in_progress",
                )
                with SessionLocal() as db:
                    db.add(job)
                    db.commit()
                    try:
                        await run_research_pipeline(bench_job_id, db)
                        db.refresh(job)
                        inv = job_to_investigation(job)
                        papers_by_id = {
                            record.id.split("::", 1)[-1]: record.to_paper()
                            for record in db.query(PaperRecord).filter_by(job_id=bench_job_id)
                        }
                        ranked_papers = [
                            papers_by_id[paper_id] for paper_id in (inv.debug or {}).get("ranked_paper_ids", [])
                            if paper_id in papers_by_id
                        ]
                    finally:
                        db.rollback()
                        db.query(PaperRecord).filter_by(job_id=bench_job_id).delete()
                        db.query(ResearchJob).filter_by(id=bench_job_id).delete()
                        db.commit()

                latency = time.perf_counter() - t0
                metrics = extract_investigation_metrics(inv, item, latency_seconds=latency, ranked_papers=ranked_papers)
                hit_rank = metrics["hit_rank"]
                candidates_found = inv.papersAnalyzed
                if inv.status in ("failed", "generation_error"):
                    error = inv.failure_reason or inv.status

                print(
                    f"  Status={inv.status}  Claims: {inv.verified_claims}/{inv.candidate_claims} verified  "
                    f"Integrity={inv.citation_integrity}%  Verification yield={inv.evidence_coverage}%  "
                    f"Facets={format_metric_value(metrics['facet_coverage'])}  Latency={latency:.2f}s"
                )
                print()

            else:
                # ── Retrieval Mode: Plan & Retrieve candidates through multi-source retriever ──
                from backend.services.query_planner import plan_queries
                from backend.services.paper_retrieval import enrich_papers_with_s2, enrich_papers_with_openalex
                from backend.services.ranker import filter_and_deduplicate, select_anchor_paper

                plan = await plan_queries(q)
                planned_q_type = plan.get("question_type", "literature_review")
                is_factual = (q_type == "factual_lookup") or (planned_q_type == "factual_lookup")
                eff_q_type = "factual_lookup" if is_factual else "literature_review"
                title_guesses = plan.get("expected_titles", [])

                raw_papers: List[Paper] = await retrieve_papers(
                    question=q,
                    depth=ResearchDepth.STANDARD,
                    sources=sources,
                    custom_queries=plan.get("queries", [q]),
                    title_guesses=title_guesses,
                    question_type=eff_q_type,
                )

                # Deduplicate, Enrich & Select Anchor
                deduped = filter_and_deduplicate(raw_papers)
                enriched = await enrich_papers_with_s2(deduped)
                enriched = await enrich_papers_with_openalex(enriched)

                anchor_paper = None
                if is_factual and enriched:
                    anchor_paper, enriched, _ = await select_anchor_paper(
                        enriched, title_guesses=title_guesses, question=q
                    )

                ranked_papers: List[Paper] = rank_papers(
                    question=q,
                    papers=enriched,
                    question_type=eff_q_type,
                    title_guesses=title_guesses,
                    depth=ResearchDepth.STANDARD,
                    anchor_paper=anchor_paper,
                    objectives=plan.get("objectives"),
                )
                candidates_found = len(ranked_papers)
                latency = time.perf_counter() - t0

                scores, retrieval_details, hit_rank = _score_retrieval(ranked_papers, item)
                abstracts_text = " ".join([f"{p.title} {p.abstract or ''}" for p in ranked_papers[:10]])
                facet_cov = compute_facet_coverage(abstracts_text, item.get("expected_facets", []))

                source_diversity = compute_source_diversity([getattr(p, "canonical_id", None) or p.id for p in ranked_papers[:10]])

                hit_str = f"Rank #{hit_rank}" if hit_rank else "Not in top results"

                # A search-only run cannot measure claims, citations or PDF acquisition.
                metrics = {
                    **scores,
                    "latency_seconds": round(latency, 3),
                    "source_diversity": source_diversity,
                    "facet_coverage": round(facet_cov, 4) if ranked_papers and item.get("expected_facets") else None,
                    "evidence_precision": None, "evidence_recall": None,
                    "citation_precision": None, "citation_recall": None,
                    "unsupported_claim_rate": None, "pdf_success_rate": None,
                    "v2_metrics": {
                        **retrieval_details, "full_text_success_rate": None,
                        "confusion_counts": {}, "final_claim_links": [],
                    },
                }
                print(
                    f"  Recall@5={format_metric_value(scores['recall_at_5'])}  Recall@10={format_metric_value(scores['recall_at_10'])}  "
                    f"MRR={format_metric_value(scores['mrr'], False)}  NDCG@10={format_metric_value(scores['ndcg_at_10'], False)}  "
                    f"Hit={hit_str}  Facets={format_metric_value(metrics['facet_coverage'])}  "
                    f"Candidates={len(ranked_papers)}  Latency={latency:.2f}s"
                )
                print()

        except Exception as exc:
            logger.error("[Benchmark] Query %s failed: %s", q_id, exc, exc_info=True)
            latency = time.perf_counter() - t0
            metrics = dict.fromkeys((
                "recall_at_5", "recall_at_10", "mrr", "ndcg_at_10", "evidence_precision",
                "evidence_recall", "citation_precision", "citation_recall", "unsupported_claim_rate",
                "source_diversity", "pdf_success_rate", "facet_coverage",
            ))
            metrics["latency_seconds"] = latency
            hit_rank = None
            candidates_found = 0
            error = str(exc) or type(exc).__name__
            print(f"  ERROR: {exc}\n")

        v2m = metrics.pop("v2_metrics", {}) if isinstance(metrics, dict) else {}
        results.append({
            "id":               q_id,
            "split":            item.get("split", "unspecified"),
            "category":         item.get("category", q_type),
            "question":         q,
            "domain":           domain,
            "question_type":    q_type,
            "difficulty":       difficulty,
            "evaluation_mode":  "end_to_end" if e2e else "retrieval_ranking",
            "candidates_found": candidates_found,
            "hit_rank":         hit_rank,
            "error":            error,
            "audit_passed":     v2m.get("audit_passed"),
            "v2_metrics":       v2m,
            **metrics,
        })

    total_duration = time.perf_counter() - total_time_start
    n = len(results)

    # ── Aggregate statistics ──────────────────────────────────────────────────
    def _mean(key: str) -> float:
        vals = [r[key] for r in results if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else 0.0

    def _mean_v2(key: str) -> Optional[float]:
        vals = [r["v2_metrics"][key] for r in results if not r["error"] and isinstance(r["v2_metrics"].get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    def _mean_observed(key: str) -> Optional[float]:
        values = [row[key] for row in results if row[key] is not None and not row["error"]]
        return round(sum(values) / len(values), 4) if values else None

    lat_pct = compute_percentile_latencies([r.get("latency_seconds", 0.0) for r in results])
    manifest = {
        "benchmark_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_path": dataset_path,
        "evaluation_mode": "end_to_end" if e2e else "retrieval_ranking",
        "split_filter": split_filter,
        "queries_evaluated": n,
        "offline": offline,
    }

    summary = {
        "dataset_path":            dataset_path,
        "evaluation_mode":         "end_to_end" if e2e else "retrieval_ranking",
        "split_filter":            split_filter,
        "queries_evaluated":       n,
        "queries_failed":          sum(bool(row["error"]) for row in results),
        "question_type_filter":    question_type_filter,
        "difficulty_filter":       difficulty_filter,
        "total_duration_seconds":  round(total_duration, 2),
        # Retrieval
        "mean_recall_at_5":        _mean_observed("recall_at_5"),
        "mean_recall_at_10":       _mean_observed("recall_at_10"),
        "mean_precision_at_10":    _mean_v2("precision_at_10"),
        "mean_mrr":                _mean_observed("mrr"),
        "mean_ndcg_at_10":         _mean_observed("ndcg_at_10"),
        "mean_graded_ndcg_at_10":  _mean_v2("graded_ndcg_at_10"),
        # Grounding & Evidence
        "mean_evidence_precision": _mean_observed("evidence_precision"),
        "mean_evidence_recall":    _mean_observed("evidence_recall"),
        "mean_facet_coverage":     _mean_observed("facet_coverage"),
        "mean_objective_coverage": _mean_v2("objective_coverage"),
        # Citation & Integrity
        "mean_citation_precision": _mean_observed("citation_precision"),
        "mean_citation_recall":    _mean_observed("citation_recall"),
        "mean_cited_paper_precision": _mean_v2("cited_paper_precision"),
        "mean_cited_paper_recall": _mean_v2("cited_paper_recall"),
        "mean_citation_validity":  _mean_v2("citation_validity"),
        "mean_full_text_share":    _mean_v2("full_text_claim_share"),
        "mean_abstract_share":     _mean_v2("abstract_claim_share"),
        # Report quality
        "mean_unsupported_claim_rate": _mean_observed("unsupported_claim_rate"),
        "mean_contradiction_rate": _mean_v2("contradiction_rate_v2"),
        "mean_source_diversity":   round(_mean("source_diversity"), 2),
        # Infrastructure
        "mean_pdf_success_rate":   _mean_observed("pdf_success_rate"),
        "mean_latency_seconds":    round(_mean("latency_seconds"), 2),
        "p50_latency_seconds":     lat_pct["p50"],
        "p95_latency_seconds":     lat_pct["p95"],
        "manifest":                manifest,
        # Per-query results
        "query_results":           results,
    }

    # ── Print summary table ────────────────────────────────────────────────────
    print("=" * 80)
    print("                  BENCHMARK EVALUATION SUMMARY")
    print("=" * 80)
    print(f"  Mode:                      {summary['evaluation_mode'].upper()}")
    print(f"  Queries Evaluated:         {n}")
    print(f"  Total Duration:            {total_duration:.2f}s")
    print()
    print("  RETRIEVAL METRICS")
    print(f"    Mean Recall@5:           {format_metric_value(summary['mean_recall_at_5'])}")
    print(f"    Mean Recall@10:          {format_metric_value(summary['mean_recall_at_10'])}")
    print(f"    Mean Precision@10:       {format_metric_value(summary['mean_precision_at_10'])}")
    print(f"    Mean MRR:                {format_metric_value(summary['mean_mrr'], False)}")
    print(f"    Mean NDCG@10:            {format_metric_value(summary['mean_ndcg_at_10'], False)}")
    print()
    print("  EVIDENCE & GROUNDING METRICS")
    print(f"    Mean Passage Precision:  {format_metric_value(summary['mean_evidence_precision'])}")
    print(f"    Mean Passage Recall:     {format_metric_value(summary['mean_evidence_recall'])}")
    facet_source = "summary and findings" if e2e else "titles and abstracts"
    print(f"    Mean Facet Coverage:     {format_metric_value(summary['mean_facet_coverage'])}  ({facet_source})")
    print()
    print("  CITATION & REPORT QUALITY")
    print(f"    Cited paper precision:   {format_metric_value(summary['mean_cited_paper_precision'])}")
    print(f"    Cited paper recall:      {format_metric_value(summary['mean_cited_paper_recall'])}")
    print(f"    Supported links:         {format_metric_value(summary['mean_citation_precision'])}")
    print(f"    Supported statements:    {format_metric_value(summary['mean_citation_recall'])}")
    print(f"    Unsupported statements:  {format_metric_value(summary['mean_unsupported_claim_rate'])}")
    source_kind = "cited" if e2e else "retrieved in top 10"
    print(f"    Mean Source Diversity:   {summary['mean_source_diversity']:.1f}  (distinct papers {source_kind})")
    print()
    print("  INFRASTRUCTURE")
    print(f"    Mean PDF Success Rate:   {format_metric_value(summary['mean_pdf_success_rate'])}")
    print(f"    Mean Latency:            {summary['mean_latency_seconds']:.2f}s")
    print("=" * 80)

    # ── Write JSON report ─────────────────────────────────────────────────────
    report_filename = "benchmark_e2e_report.json" if e2e else "benchmark_report.json"
    report_path = output_path or Path(__file__).resolve().parent / report_filename
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDetailed metrics written to: {report_path}\n")

    return summary


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ResearchLens benchmark evaluation runner.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Path to the labeled JSON dataset (default: evaluation/dataset.json).",
    )
    parser.add_argument(
        "--max", type=int, default=10, dest="max_items",
        help="Maximum number of questions to evaluate (default: 10).",
    )
    parser.add_argument(
        "--type", default=None, dest="question_type",
        choices=["factual_lookup", "comparative", "literature_review"],
        help="Filter to a specific question type.",
    )
    parser.add_argument(
        "--difficulty", default=None,
        choices=["easy", "medium", "hard"],
        help="Filter to a specific difficulty level.",
    )
    parser.add_argument(
        "--split", default=None,
        choices=["dev", "calibration", "test"],
        help="Filter dataset to a specific topic-grouped split.",
    )
    parser.add_argument(
        "--e2e", action="store_true", default=False,
        help="Run full end-to-end research workflow (PDF extraction, NLI verification, report synthesis).",
    )
    parser.add_argument(
        "--offline", action="store_true", default=False,
        help="Use cached searches, cached PDFs, and local models without network requests.",
    )
    parser.add_argument("--output", type=Path, help="Write results to this JSON file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = asyncio.run(
        run_benchmark(
            dataset_path=args.dataset,
            max_items=args.max_items,
            question_type_filter=args.question_type,
            difficulty_filter=args.difficulty,
            split_filter=args.split,
            e2e=args.e2e,
            offline=args.offline,
            output_path=args.output,
        )
    )
    gate_failures = verify_release_gate(summary)
    for failure in gate_failures:
        print(f"Benchmark failure: {failure}", file=sys.stderr)
    sys.exit(1 if gate_failures else 0)
