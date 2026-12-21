"""
Information Retrieval & Grounding Evaluation Metrics
====================================================
Implements the complete metric suite from Section 7 of the Engineering Audit Report
(RL-010, P2): all metrics are now available for reproducible benchmarking.

Retrieval metrics:
  - Recall@K          Did the system retrieve the papers needed to answer the question?
  - MRR               How early does the first relevant paper appear?
  - NDCG@K            Is ranking quality good across multiple relevant papers?

Evidence metrics:
  - Evidence Precision  How many verified passages match labeled passage IDs?
  - Evidence Recall     How much of the labeled supporting evidence was recovered?

Citation metrics:
  - Citation Precision  How many citations actually support their claims?
  - Citation Recall     What fraction of audited statements are supported?
  - Cited papers        How well do the references match the labeled papers?

Report-quality metrics:
  - Unsupported Claim Rate  How often does the report assert something unsupported?
  - Source Diversity         Does the answer rely on a narrow or broad literature base?

Infrastructure metrics:
  - PDF Success Rate    How often can full text be resolved and parsed?
  - End-to-end Latency  How long does a complete research run take? (measured externally)
"""

from __future__ import annotations

import math
from itertools import zip_longest
from typing import Any, Collection, Dict, Optional, Sequence, Set


# ── Retrieval Metrics ─────────────────────────────────────────────────────────

def compute_recall_at_k(
    retrieved: Sequence[str],
    ground_truth: Set[str],
    k: int = 10,
) -> float:
    """Proportion of relevant items (papers/passages) retrieved in the top-K candidates.

    Args:
        retrieved:    Ordered list of retrieved item identifiers.
        ground_truth: Set of known-relevant item identifiers.
        k:            Cutoff rank.

    Returns:
        Float in [0, 1]; 1.0 if ground_truth is empty (no recall obligation).
    """
    if not ground_truth:
        return 1.0
    top_k = set(retrieved[:k])
    hits = len(top_k.intersection(ground_truth))
    return hits / len(ground_truth)


def compute_mrr(retrieved: Sequence[str], ground_truth: Set[str]) -> float:
    """Mean Reciprocal Rank: reciprocal of the rank of the first relevant candidate.

    Returns:
        Float in (0, 1]; 0.0 if no relevant item is found; 1.0 if empty ground_truth.
    """
    if not ground_truth:
        return 1.0
    for rank, item in enumerate(retrieved, start=1):
        if item in ground_truth:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    retrieved: Sequence[str],
    ground_truth: Set[str],
    k: int = 10,
) -> float:
    """Normalized Discounted Cumulative Gain at rank K.

    Assumes binary relevance (relevant = 1, not relevant = 0).

    Returns:
        Float in [0, 1]; 1.0 if ground_truth is empty.
    """
    if not ground_truth:
        return 1.0

    # Keep the original ranks but award each relevant paper only once.
    dcg = 0.0
    seen: set[str] = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in ground_truth and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(rank + 1)

    # Ideal DCG (IDCG): all relevant items at the top positions
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return (dcg / idcg) if idcg > 0.0 else 0.0


# ── Evidence Metrics ──────────────────────────────────────────────────────────

def compute_evidence_precision(verified_claims: int, candidate_claims: int) -> float:
    """Legacy helper for verification yield (verified claims / candidate claims).

    Passage precision requires independent passage labels.

    Returns:
        Float in [0, 1]; 0.0 if no candidates were produced.
    """
    if candidate_claims <= 0:
        return 0.0
    return min(1.0, verified_claims / candidate_claims)


def compute_evidence_recall(
    recovered_passages: Collection[str],
    labeled_passages: Set[str],
) -> float:
    """Recall of the evidence pipeline against a labeled ground-truth passage set.

    Measures how much of the known-relevant evidence was actually recovered by
    the PDF extraction + vector retrieval pipeline.

    Args:
        recovered_passages: Identifiers (or normalized texts) of passages the
                            pipeline returned as supporting evidence.
        labeled_passages:   Ground-truth set of passage identifiers/texts
                            known to support the research question.

    Returns:
        Float in [0, 1]; 1.0 if labeled_passages is empty.
    """
    if not labeled_passages:
        return 1.0
    hits = len(set(recovered_passages).intersection(labeled_passages))
    return hits / len(labeled_passages)


# ── Citation Metrics ──────────────────────────────────────────────────────────

def compute_citation_precision(valid_citations: int, total_citations: int) -> float:
    """Proportion of inline citations [n] that resolve to valid references in 1..N.

    A citation is valid if its badge number n satisfies 1 ≤ n ≤ len(references)
    and the cited passage actually supports the claim it accompanies.

    Returns:
        Float in [0, 1]; 1.0 if total_citations == 0 (no citation errors possible).
    """
    if total_citations <= 0:
        return 1.0
    return min(1.0, valid_citations / total_citations)


def compute_citation_recall(
    cited_claims: int,
    total_important_claims: int,
) -> float:
    """Proportion of important claims that are adequately supported by at least one citation.

    Low citation recall means the report makes unsupported assertions about
    things that have known evidence in the retrieved literature.

    Args:
        cited_claims:           Number of important claims that carry a valid citation.
        total_important_claims: Total number of claims considered important enough
                                to require citation.

    Returns:
        Float in [0, 1]; 1.0 if total_important_claims == 0.
    """
    if total_important_claims <= 0:
        return 1.0
    return min(1.0, cited_claims / total_important_claims)


# ── Report Quality Metrics ────────────────────────────────────────────────────

def compute_unsupported_claim_rate(
    unsupported_claims: int,
    total_claims: int,
) -> float:
    """Proportion of extracted candidate claims rejected due to insufficient evidence.

    A low rate means the pipeline is producing well-grounded output; a high rate
    may indicate poor retrieval, low-quality PDFs, or overly strict provenance gates.

    Returns:
        Float in [0, 1]; 0.0 if no claims were processed.
    """
    if total_claims <= 0:
        return 0.0
    return min(1.0, unsupported_claims / total_claims)


def compute_source_diversity(paper_ids_used: Collection[str]) -> float:
    """Measure whether the report relies on a broad or narrow literature base.

    Returns the number of distinct papers cited in the final report as a simple
    diversity count. Use alongside a threshold (e.g., ≥ 3 papers = acceptable).

    Args:
        paper_ids_used: Collection of paper IDs that contributed at least one
                        verified citation to the final report.

    Returns:
        Integer count of unique sources cast to float for uniformity.
    """
    return float(len(set(paper_ids_used)))


def compute_facet_coverage(report_text: str, expected_facets: Sequence[str]) -> float:
    """Proportion of expected domain facets/concepts covered in synthesized text.

    Returns:
        Float in [0, 1]; 1.0 if expected_facets is empty.
    """
    if not expected_facets:
        return 1.0
    if not report_text:
        return 0.0
    text_lower = report_text.lower()
    hits = sum(1 for f in expected_facets if f.strip() and f.strip().lower() in text_lower)
    return hits / len(expected_facets)


def compute_citation_faithfulness(verified_citations: int, total_citations: int) -> float:
    """Proportion of inline citations that are verified by NLI entailment.

    Returns:
        Float in [0, 1]; 1.0 if total_citations == 0.
    """
    if total_citations <= 0:
        return 1.0
    return min(1.0, max(0.0, verified_citations / total_citations))


# ── Infrastructure Metrics ────────────────────────────────────────────────────

def compute_pdf_success_rate(
    pdf_success_count: int,
    total_papers_attempted: int,
) -> float:
    """Proportion of papers for which full-text PDF was successfully resolved and parsed.

    A low PDF success rate indicates download failures, magic-byte rejections, or
    parsing errors. The pipeline falls back to abstract-only passages for failures.

    Returns:
        Float in [0, 1]; 1.0 if total_papers_attempted == 0.
    """
    if total_papers_attempted <= 0:
        return 1.0
    return min(1.0, pdf_success_count / total_papers_attempted)


# ── Aggregate Report Helper ───────────────────────────────────────────────────

def summarize_metrics(
    *,
    recall_5: float,
    recall_10: float,
    mrr: float,
    ndcg_10: float,
    evidence_precision: float,
    evidence_recall: float,
    citation_precision: float,
    citation_recall: float,
    unsupported_claim_rate: float,
    source_diversity: float,
    pdf_success_rate: float,
    latency_seconds: float,
    facet_coverage: float = 1.0,
) -> dict:
    """Bundle all metrics into a single serializable result dict.

    Use this to write per-query or aggregate benchmark results to JSON.
    """
    res = {
        "recall_at_5":           round(recall_5, 4),
        "recall_at_10":          round(recall_10, 4),
        "mrr":                   round(mrr, 4),
        "ndcg_at_10":            round(ndcg_10, 4),
        "evidence_precision":    round(evidence_precision, 4),
        "evidence_recall":       round(evidence_recall, 4),
        "citation_precision":    round(citation_precision, 4),
        "citation_recall":       round(citation_recall, 4),
        "unsupported_claim_rate": round(unsupported_claim_rate, 4),
        "source_diversity":      int(source_diversity),
        "pdf_success_rate":      round(pdf_success_rate, 4),
        "latency_seconds":       round(latency_seconds, 3),
        "facet_coverage":        round(facet_coverage, 4),
    }
    return res


def _gold_labels(item: Dict[str, Any]) -> Dict[str, tuple[float, set[str]]]:
    """Return one relevance grade and a set of identifiers per labeled paper."""
    from backend.services.ranker import normalize_paper_title
    labels = {}
    if item.get("gold_papers"):
        for paper in item["gold_papers"]:
            canonical_id = (paper.get("canonical_id") or "").lower().strip()
            title = normalize_paper_title(paper.get("title") or "")
            aliases = {alias for alias in (canonical_id, f"title:{title}" if title else "") if alias}
            if aliases:
                labels[canonical_id or f"title:{title}"] = (float(paper.get("relevance", 2.0)), aliases)
        return labels

    # Legacy dataset lists identifiers in paper order.
    for arxiv_id, doi, title in zip_longest(
        item.get("expected_arxiv", []), item.get("expected_dois", []), item.get("expected_titles", []), fillvalue=""
    ):
        title = normalize_paper_title(title)
        aliases = [f"{prefix}:{value.lower().strip()}" for prefix, value in (
            ("arxiv", arxiv_id), ("doi", doi), ("title", title),
        ) if value]
        if aliases:
            labels[aliases[0]] = (2.0 if arxiv_id or doi else 1.0, set(aliases))
    return labels


def _match_gold_key(paper: Any, labels: Dict[str, tuple[float, set[str]]]) -> str:
    from backend.services.ranker import _extract_arxiv_id, _extract_doi, normalize_paper_title

    paper_id = (paper.canonical_id or paper.id).lower().strip()
    arxiv_id = _extract_arxiv_id(paper) or ""
    doi = _extract_doi(paper) or paper.doi
    identifiers = {paper_id, f"arxiv:{arxiv_id.lower()}", f"doi:{doi.lower().strip()}"}
    for key, (_, aliases) in labels.items():
        if identifiers & aliases:
            return key
    title_alias = f"title:{normalize_paper_title(paper.title)}"
    return next((key for key, (_, aliases) in labels.items() if title_alias in aliases), paper_id)


def _score_retrieval(papers: Sequence[Any], item: Dict[str, Any]) -> tuple[dict, dict, Optional[int]]:
    labels = _gold_labels(item)
    grades = {key: grade for key, (grade, _) in labels.items()}
    targets = {key for key, grade in grades.items() if grade > 0}
    ranked_ids = [_match_gold_key(paper, labels) for paper in papers]
    ndcg = compute_graded_ndcg_at_k(ranked_ids, grades, k=10)
    scores = {
        "recall_at_5": compute_recall_at_k_honest(ranked_ids, targets, k=5),
        "recall_at_10": compute_recall_at_k_honest(ranked_ids, targets, k=10),
        "mrr": round(compute_mrr(ranked_ids, targets), 4) if targets else None,
        "ndcg_at_10": ndcg if targets else None,
    }
    detailed = {
        "precision_at_10": compute_precision_at_k(ranked_ids, targets, k=10),
        "recall_at_10_honest": compute_recall_at_k_honest(ranked_ids, targets, k=10),
        "graded_ndcg_at_10": ndcg,
        "gold_ids": sorted(targets),
        "ranked_paper_ids": ranked_ids[:10],
    }
    hit_rank = next((rank for rank, paper_id in enumerate(ranked_ids, 1) if paper_id in targets), None)
    return scores, detailed, hit_rank


def extract_investigation_metrics(
    inv: Any, ground_truth_item: dict, latency_seconds: float = 0.0, *, ranked_papers: Optional[Sequence[Any]] = None,
) -> dict:
    """Extract full grounding, citation, and retrieval metrics from an end-to-end investigation run."""
    candidate_claims = getattr(inv, "candidate_claims", 0) or 0
    verified_claims = getattr(inv, "verified_claims", 0) or 0
    verification_yield = compute_evidence_precision(verified_claims, candidate_claims) if candidate_claims else None

    report = getattr(inv, "report", None)
    refs = getattr(report, "references", []) if report else []
    ref_ids = [getattr(r, "canonical_id", None) or getattr(r, "id", str(idx)) for idx, r in enumerate(refs)]
    source_diversity = compute_source_diversity(ref_ids)

    full_text = getattr(inv, "full_text_papers", 0) or 0
    analyzed = (
        getattr(inv, "relevant_papers", 0)
        or getattr(inv, "unique_papers", 0)
        or getattr(inv, "papersAnalyzed", 0)
        or 0
    )
    acquisition_records = getattr(inv, "acquisition_records", None) or []
    pdf_attempted = sum(bool(record.attempted_urls) for record in acquisition_records)
    pdf_success = compute_full_text_success_rate(full_text, pdf_attempted or (analyzed if not acquisition_records else 0))

    expected_facets = ground_truth_item.get("expected_facets", [])
    report_text_parts: list[str] = []
    if report and getattr(inv, "status", "") in ("completed", "completed_with_warnings"):
        if getattr(report, "executiveSummary", None):
            report_text_parts.append(report.executiveSummary)
        for f in getattr(report, "findings", []):
            if hasattr(f, "paragraphs"):
                for p in f.paragraphs:
                    if hasattr(p, "text"):
                        report_text_parts.append(p.text)
    full_report_text = " ".join(report_text_parts)
    facet_cov = compute_facet_coverage(full_report_text, expected_facets)

    # A bibliography is not a ranked search result. Missing rankings cannot
    # establish a hit, and multiple aliases identify only one gold paper.
    scores, details, hit_rank = _score_retrieval(ranked_papers or [], ground_truth_item)
    if ranked_papers is None:
        scores = {key: None for key in scores}
        details = {"gold_ids": details["gold_ids"]}
    targets = set(details["gold_ids"])
    labels = _gold_labels(ground_truth_item)
    cited = {_match_gold_key(p, labels) for p in refs}
    hits = len(cited & targets)
    gold_passages = set(ground_truth_item.get("expected_passage_ids") or [])
    recovered = {
        r["passage_id"] for r in (getattr(inv, "debug", None) or {}).get("evidence_records", [])
        if r.get("verdict") == "verified" and r.get("passage_id")
    }
    base = {
        **scores,
        "hit_rank": hit_rank,
        "evidence_precision": round(len(recovered & gold_passages) / len(recovered), 4) if gold_passages and recovered else None,
        "evidence_recall": round(compute_evidence_recall(recovered, gold_passages), 4) if gold_passages else None,
        "source_diversity": source_diversity,
        "latency_seconds": round(latency_seconds, 3),
        "pdf_success_rate": pdf_success,
        "facet_coverage": round(facet_cov, 4) if report_text_parts and expected_facets else None,
    }

    # Honest v2 metrics preserving None/N/A semantics on empty denominators
    audit = getattr(inv, "audit_results", None) or getattr(report, "audit_snapshot", None)
    cov_obj = getattr(inv, "coverage_by_objective", None) or {}
    cov_total = len(cov_obj)
    cov_covered = sum(1 for v in cov_obj.values() if getattr(v, "status", "MISSING") != "MISSING")

    audited_cnt = getattr(audit, "audited_claims_count", 0) if audit else (getattr(report, "integrity_denominator", 0) if report else 0)
    sup_cnt = getattr(audit, "supported_claims_count", 0) if audit else (getattr(report, "integrity_numerator", 0) if report else 0)
    unsup_cnt = getattr(audit, "unsupported_claims_count", 0) if audit else 0
    contra_cnt = getattr(audit, "contradicted_claims_count", 0) if audit else (getattr(inv, "contradicted_claims", 0) or 0)

    ft_share = getattr(inv, "full_text_claim_share", None)
    ab_share = getattr(inv, "abstract_claim_share", None)
    if report:
        ft_share = report.full_text_claim_share if ft_share is None else ft_share
        ab_share = report.abstract_claim_share if ab_share is None else ab_share
    expected_abstain = ground_truth_item.get("expected_abstain")
    actual_abstain = getattr(inv, "status", "") == "insufficient_evidence"

    final_claim_links: list[dict[str, Any]] = []
    if report and getattr(report, "evidence_appendix", None):
        final_claim_links = [
            {
                "claim_id": e.claim_id,
                "paper_id": e.paper_id,
                "citation": e.citation,
                "page_or_source": e.page_or_source,
                "verdict": e.verdict,
                "numerical_check": e.numerical_check,
            }
            for e in report.evidence_appendix
            if audit and e.claim_id in audit.published_evidence_ids
        ]

    links = getattr(audit, "citation_links_count", 0)
    base["citation_precision"] = round(compute_citation_precision(audit.supporting_citation_links_count, links), 4) if links else None
    base["citation_recall"] = round(compute_citation_recall(sup_cnt, audited_cnt), 4) if audited_cnt else None
    base["unsupported_claim_rate"] = round((unsup_cnt + contra_cnt) / audited_cnt, 4) if audit and audited_cnt else None
    base["v2_metrics"] = {
        **details,
        "verification_yield": verification_yield,
        "cited_paper_precision": round(hits / len(cited), 4) if targets and cited else None,
        "cited_paper_recall": round(hits / len(targets), 4) if targets else None,
        "full_text_success_rate": pdf_success,
        "citation_validity": compute_citation_validity(sup_cnt, audited_cnt),
        "objective_coverage": compute_objective_coverage(cov_covered, cov_total),
        "unsupported_rate_v2": compute_unsupported_rate_v2(unsup_cnt, audited_cnt),
        "contradiction_rate_v2": compute_contradiction_rate(contra_cnt, audited_cnt),
        "full_text_claim_share": ft_share,
        "abstract_claim_share": ab_share,
        "citation_integrity_display": getattr(inv, "citation_integrity_display", "N/A"),
        "abstention_accuracy": compute_abstention_accuracy(expected_abstain, actual_abstain) if expected_abstain is not None else None,
        "audit_passed": getattr(audit, "passed", None) if audit else None,
        "confusion_counts": {
            "audited": audited_cnt,
            "supported": sup_cnt,
            "unsupported": unsup_cnt,
            "contradicted": contra_cnt,
        },
        "cited_paper_ids": ref_ids,
        "final_claim_links": final_claim_links,
    }
    return base


# ── Phase 4 v2 Honest Evaluation Metrics (N/A on empty denominator) ──────────


def format_metric_value(val: Optional[float], as_percent: bool = True) -> str:
    """Format an optional metric value cleanly; returns 'N/A' when denominator is empty."""
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%" if as_percent else f"{val:.4f}"


def compute_precision_at_k(
    retrieved: Sequence[str],
    ground_truth: Set[str],
    k: int = 10,
) -> Optional[float]:
    """Fraction of top-k retrieved items present in ground_truth (None if ground_truth or k is empty)."""
    if not ground_truth or k <= 0 or not retrieved:
        return None
    top_k = list(retrieved[:k])
    hits = len(set(top_k) & ground_truth)
    return round(hits / len(top_k), 4)


def compute_recall_at_k_honest(
    retrieved: Sequence[str],
    ground_truth: Set[str],
    k: int = 10,
) -> Optional[float]:
    """Recall@K returning None ('N/A') when ground_truth set is empty."""
    if not ground_truth or k <= 0:
        return None
    top_k = set(retrieved[:k])
    return round(len(top_k & ground_truth) / len(ground_truth), 4)


def compute_graded_ndcg_at_k(
    retrieved: Sequence[str],
    relevance_grades: Dict[str, float],
    k: int = 10,
) -> Optional[float]:
    """Graded NDCG@K using (2^rel - 1) / log2(rank + 1); returns None when relevance_grades is empty."""
    if not relevance_grades or k <= 0:
        return None
    dcg = 0.0
    seen: set[str] = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in seen:
            continue
        seen.add(item)
        rel = float(relevance_grades.get(item, 0.0))
        if rel > 0.0:
            dcg += ((2.0 ** rel) - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted([float(r) for r in relevance_grades.values() if float(r) > 0.0], reverse=True)[:k]
    idcg = sum(((2.0 ** rel) - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    if idcg <= 0.0:
        return None
    return round(dcg / idcg, 4)


def compute_full_text_success_rate(full_text_count: int, attempted_count: int) -> Optional[float]:
    """Fraction of attempted papers achieving full-text parsing; None when attempted_count == 0."""
    if attempted_count <= 0:
        return None
    return round(min(1.0, max(0.0, full_text_count / attempted_count)), 4)


def compute_claim_prf1(tp: int, fp: int, fn: int) -> dict[str, Optional[float]]:
    """Precision, recall, and F1 over extracted claims; returns None when denominator is zero."""
    prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    return {"precision": prec, "recall": rec, "f1": f1}


def compute_citation_validity(valid_count: int, total_markers: int) -> Optional[float]:
    """Share of inline citation markers/sentences valid against evidence; None when total == 0."""
    if total_markers <= 0:
        return None
    return round(min(1.0, max(0.0, valid_count / total_markers)), 4)


def compute_citation_completeness(cited_sentences: int, total_claim_sentences: int) -> Optional[float]:
    """Share of factual sentences carrying a citation marker; None when total_claim_sentences == 0."""
    if total_claim_sentences <= 0:
        return None
    return round(min(1.0, max(0.0, cited_sentences / total_claim_sentences)), 4)


def compute_numerical_accuracy(passed_num: int, total_num_claims: int) -> Optional[float]:
    """Fraction of numeric/benchmark claims passing deterministic numeric check; None if total == 0."""
    if total_num_claims <= 0:
        return None
    return round(min(1.0, max(0.0, passed_num / total_num_claims)), 4)


def compute_objective_coverage(covered_objectives: int, total_objectives: int) -> Optional[float]:
    """Fraction of planned objectives with verified evidence; None if total_objectives == 0."""
    if total_objectives <= 0:
        return None
    return round(min(1.0, max(0.0, covered_objectives / total_objectives)), 4)


def compute_unsupported_rate_v2(unsupported: int, total_audited: int) -> Optional[float]:
    """Separate unsupported rate (None if 0 audited)."""
    if total_audited <= 0:
        return None
    return round(min(1.0, max(0.0, unsupported / total_audited)), 4)


def compute_contradiction_rate(contradicted: int, total_audited: int) -> Optional[float]:
    """Separate contradiction rate (None if 0 audited)."""
    if total_audited <= 0:
        return None
    return round(min(1.0, max(0.0, contradicted / total_audited)), 4)


def compute_provenance_shares(full_text_claims: int, abstract_claims: int) -> dict[str, Optional[float]]:
    """Report full_text vs abstract_only claim share separately (None when 0 claims)."""
    tot = full_text_claims + abstract_claims
    if tot <= 0:
        return {"full_text_claim_share": None, "abstract_claim_share": None}
    return {
        "full_text_claim_share": round(full_text_claims / tot, 4),
        "abstract_claim_share": round(abstract_claims / tot, 4),
    }


def compute_abstention_accuracy(is_unanswerable: bool, abstained: bool) -> Optional[float]:
    """Return 1.0 when expected abstention matches outcome (None if not an unanswerable test)."""
    if not is_unanswerable:
        return None
    return 1.0 if abstained else 0.0


def compute_percentile_latencies(latencies_seconds: Sequence[float]) -> dict[str, Optional[float]]:
    """Compute p50 and p95 latencies cleanly."""
    vals = sorted(float(x) for x in latencies_seconds if x is not None and x >= 0.0)
    if not vals:
        return {"p50": None, "p95": None}
    n = len(vals)
    p50_idx = min(n - 1, int(0.50 * (n - 1)))
    p95_idx = min(n - 1, int(math.ceil(0.95 * (n - 1))))
    return {"p50": round(vals[p50_idx], 3), "p95": round(vals[p95_idx], 3)}
