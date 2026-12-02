"""
ResearchLens LangGraph State Machine
====================================
Orchestrates the academic research pipeline as an explicit, stateful LangGraph
directed graph with a bounded, self-correcting retrieval-retry loop.

Flow:
    START -> preflight --(rejected)--> END
                 |
               (ok)
                 v
             plan_query -> retrieve -> rerank_fetch -> verify_claims
                                  ^                          |
                                  |                 [enough verified?]
                                  |                 /                \
                            rewrite_query <--- (no, < max_retries)  (yes or maxed)
                                                                       |
                                                                       v
                                                                  write_report -> END
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from ..config import settings
from ..models.schemas import (
    AcquisitionRecord,
    AuditResult,
    Citation,
    CitationStatus,
    DiagnosticCounters,
    EvidenceRecord,
    ObjectiveCoverage,
    ObjectiveSpec,
    Paper,
    ResearchDepth,
    ResearchReport,
    ResearchSource,
    RunManifest,
    StageStat,
)
from ..security import validate_research_query
from .evidence import DIMENSION_LABELS, extract_and_verify_evidence, extract_and_verify_evidence_with_records
_default_extract_and_verify_evidence = extract_and_verify_evidence
from .local_llm_service import _call_llm, synthesize_report
from .report_validator import audit_final_report, freeze_audited_report, repair_final_report
from .pdf_extractor import (
    build_diagnostic_counters,
    extract_papers_batch,
    extract_passages_with_telemetry,
)
_default_extract_papers_batch = extract_papers_batch
from .query_planner import plan_queries
from .ranker import (
    filter_and_deduplicate,
    normalize_paper_title,
    rank_papers,
    select_anchor_paper,
    select_anchors_by_objective,
)
from .paper_retrieval import (
    enrich_papers_with_openalex,
    enrich_papers_with_s2,
    get_and_clear_retrieval_errors,
    get_and_clear_s2_call_records,
    get_provider_telemetry,
    get_s2_rate_limited_count,
    get_source_status,
    reset_retrieval_session,
    retrieve_papers,
)
from .text_utils import split_into_sentences
from .vector_store import VectorStore

try:
    from langsmith import traceable
except ImportError:
    def traceable(fn=None, **kwargs):
        if fn is not None:
            return fn
        return lambda f: f

logger = logging.getLogger(__name__)

# ─── Configuration Constants ──────────────────────────────────────────────────
MIN_VERIFIED_FACTUAL: int = 1
MIN_VERIFIED_REVIEW: int = 2
MAX_RETRIES: int = 2


def _normalize_depth(raw: Any) -> ResearchDepth:
    """Safely coerce any raw string or enum value into a valid ResearchDepth."""
    if isinstance(raw, ResearchDepth):
        return raw
    val = str(raw or "Standard").strip().capitalize()
    if val == "Deep":
        return ResearchDepth.DEEP
    if val == "Quick":
        return ResearchDepth.QUICK
    return ResearchDepth.STANDARD


def _normalize_sources(raw: Any) -> List[ResearchSource]:
    """Safely coerce raw sources into valid ResearchSource enum instances."""
    if not raw:
        return [ResearchSource.ARXIV, ResearchSource.SEMANTIC_SCHOLAR, ResearchSource.OPENALEX]
    sources: List[ResearchSource] = []
    for s in raw:
        if isinstance(s, ResearchSource):
            sources.append(s)
        else:
            s_low = str(s).lower()
            if "arxiv" in s_low:
                sources.append(ResearchSource.ARXIV)
            elif "semantic" in s_low or "s2" in s_low:
                sources.append(ResearchSource.SEMANTIC_SCHOLAR)
            elif "openalex" in s_low:
                sources.append(ResearchSource.OPENALEX)
            else:
                try:
                    sources.append(ResearchSource(s))
                except ValueError:
                    sources.append(ResearchSource.ARXIV)
    return sources or [ResearchSource.ARXIV, ResearchSource.SEMANTIC_SCHOLAR, ResearchSource.OPENALEX]


# ─── State Definition ─────────────────────────────────────────────────────────

class ResearchState(TypedDict, total=False):
    """
    State container for the ResearchLens LangGraph pipeline.
    All data is kept serializable (dicts, lists, strings, numbers, booleans, models).
    Heavy objects like database sessions are kept out of state.
    """
    question: str
    depth: str
    sources: List[str]
    allowed: bool
    reject_reason: str
    retries: int
    max_retries: int
    retry_history: List[Dict[str, Any]]
    local_evidence_retry_done: bool
    focus_dimensions: Dict[str, List[str]]

    # v2 Run Identity, Budgets, Repairs & Telemetry
    run_id: str
    retry_count: int
    repair_count: int
    max_repairs: int
    run_budget: Dict[str, Any]
    provider_status: Dict[str, Any]
    diagnostic_counters: Optional[DiagnosticCounters]
    manifest: Optional[RunManifest]

    # Query Planning
    intent: str
    sub_queries: List[str]
    expected_titles: List[str]
    sub_questions: List[str]
    target_concepts: List[str]
    objectives: List[ObjectiveSpec]
    missing_objectives: List[str]
    planner_debug: Dict[str, Any]

    # Retrieval & Reranking
    papers: List[Paper]
    unique_papers_count: int
    ranked_papers: List[Paper]
    anchor_paper: Optional[Paper]
    anchor_debug: Dict[str, Any]
    anchor_by_objective: Dict[str, Optional[Paper]]
    alternate_paper: Optional[Paper]

    # Extraction & Indexing
    passages: List[Dict[str, Any]]
    passages_total: int
    acquisition_records: List[AcquisitionRecord]
    vector_store: Optional[VectorStore]

    # Evidence & Verification
    claims: List[Any]
    evidence_records: List[EvidenceRecord]
    citations: List[Citation]
    verified: List[Citation]
    verified_claims: List[EvidenceRecord]
    rejected: List[str]
    evidence_bearing_papers_count: int
    coverage_by_objective: Dict[str, ObjectiveCoverage]

    # Final Synthesis, Audit & Diagnostics
    final_claims: List[Dict[str, Any]]
    audit_results: List[AuditResult]
    report: Optional[ResearchReport]
    limited_evidence: bool
    status: str
    status_reasons: List[str]
    stage_stats: List[Dict[str, Any]]
    debug_info: Dict[str, Any]
    failure_reason: Optional[str]


# ─── Helper: Query Rewriter ───────────────────────────────────────────────────

@traceable(name="researchlens_rewrite_queries", run_type="llm")
async def rewrite_search_queries(
    question: str,
    previous_queries: List[str],
    rejected_claims: List[str],
    intent: str = "literature_review",
    missing_objectives: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """
    Generate targeted or broadened keyword queries when candidate claims fail verification
    or specific planned objectives remain uncovered.
    """
    logger.info(
        "[LangGraph:Rewrite] Rewriting queries for '%s' (prev=%s, missing_objectives=%d)",
        question[:60], previous_queries, len(missing_objectives or []),
    )

    missing_desc = ""
    if missing_objectives:
        missing_desc = "Missing Uncovered Objectives:\n" + "\n".join(
            f"- {m.get('label', m.get('objective_id', 'objective'))}: {m.get('query', m.get('sub_question', ''))}"
            for m in missing_objectives
        ) + "\n\n"

    prompt = (
        "You are an academic retrieval specialist. Generate targeted follow-up search queries "
        "for uncovered research objectives.\n"
        f"Original Question: \"{question}\"\n"
        f"{missing_desc}"
        f"Previous Queries: {json.dumps(previous_queries)}\n"
        f"Uncorroborated / Missing Evidence: {json.dumps(rejected_claims[:4])}\n\n"
        "Generate 2 to 4 focused academic keyword search phrases (2 to 5 words each). "
        "CRITICAL:\n"
        "1. Focus specifically on uncovered objectives if listed above.\n"
        "2. Do NOT repeat previous queries verbatim.\n"
        "3. Avoid conversational words (what, which, why, paper, author).\n"
        "Return ONLY a JSON array of strings, e.g. [\"keyword query 1\", \"keyword query 2\"]."
    )

    try:
        raw, provider = await _call_llm(prompt, max_tokens=150)
        if raw and raw.strip():
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                cleaned = [str(q).strip() for q in parsed if str(q).strip() and len(str(q).strip()) > 3]
                if cleaned:
                    new_q = [q for q in cleaned if q.lower() not in [p.lower() for p in previous_queries]]
                    if new_q:
                        logger.info("[LangGraph:Rewrite] LLM generated new queries (%s): %s", provider, new_q)
                        return new_q[:4]
    except Exception as exc:
        logger.warning("[LangGraph:Rewrite] LLM rewrite failed (%s), using heuristic rewrite", exc)

    variants: List[str] = []
    if missing_objectives:
        for m in missing_objectives:
            label = str(m.get("label") or "").strip()
            base_q = str(m.get("query") or label).strip()
            if base_q:
                variants.append(f"{base_q} benchmark evaluation")
            if label and label.lower() != base_q.lower():
                variants.append(f"{label} empirical results")
            elif base_q:
                variants.append(f"{base_q} survey comparison")

    if not variants:
        words = [
            w.lower() for w in re.findall(r"[A-Za-z0-9\-]+", question)
            if len(w) > 3 and w.lower() not in {
                "which", "what", "where", "when", "paper", "architecture", "model",
                "introduced", "proposed", "author", "authors", "their", "this"
            }
        ]
        if len(words) >= 2:
            variants.append(" ".join(words[:3]))
        if len(words) >= 4:
            variants.append(" ".join(words[2:5]))
        variants.append(f"{' '.join(words[:2])} review" if words else f"{question} review")

    prev_low = {p.lower() for p in previous_queries}
    fresh = [v for v in dict.fromkeys(variants) if v.lower() not in prev_low]
    return fresh[:4] or [f"{question} survey"]


# ─── Graph Node Definitions ───────────────────────────────────────────────────

@traceable(name="researchlens_preflight", run_type="parser")
def preflight_node(state: ResearchState) -> Dict[str, Any]:
    """
    Node 1: Pre-flight Security & Query Guard.
    Enforces scope, character limits (10-500), and rejects casual chat or code pastes.
    """
    question = state.get("question", "").strip()
    is_valid, validation_err = validate_research_query(question)

    debug_info = dict(state.get("debug_info") or {})
    debug_info["preflight_valid"] = is_valid

    if not is_valid:
        logger.warning("[LangGraph:Preflight] Query rejected: %s", validation_err)
        return {
            "allowed": False,
            "reject_reason": validation_err or "Invalid research query.",
            "status": "failed",
            "failure_reason": validation_err,
            "retries": 0,
            "debug_info": debug_info,
        }

    return {
        "allowed": True,
        "reject_reason": "",
        "retries": 0,
        "retry_count": 0,
        "repair_count": 0,
        "max_repairs": int(getattr(settings, "MAX_REPAIRS", 2)),
        "retry_history": [],
        "local_evidence_retry_done": False,
        "run_budget": {"started": time.time()},
        "debug_info": debug_info,
    }


@traceable(name="researchlens_plan_query", run_type="chain")
async def plan_query_node(state: ResearchState) -> Dict[str, Any]:
    """
    Node 2: Query Planning & Intent Classification.
    Decomposes research question, classifies intent, and predicts sub-questions and titles.
    """
    question = state["question"]
    logger.info("[LangGraph:PlanQuery] Planning queries for '%s'", question[:80])
    t0 = time.time()

    plan = await plan_queries(question)

    intent = plan.get("question_type", "literature_review")
    sub_queries = plan.get("queries", [question])
    expected_titles = plan.get("expected_titles", [])
    sub_questions = plan.get("sub_questions", [question])
    target_concepts = plan.get("target_concepts", [])
    objectives = plan.get("objectives", [])

    debug_info = dict(state.get("debug_info") or {})
    debug_info["plan"] = plan
    debug_info["planner_provider"] = plan.get("planner_provider", "none")
    debug_info["planner_model"] = plan.get("planner_model", "none")
    debug_info["queries_used"] = sub_queries
    debug_info["titles_retrieved"] = expected_titles
    debug_info["objectives"] = objectives

    stage_stats = list(state.get("stage_stats") or [])
    stage_stats.append({
        "name": "query_planning",
        "started_at": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "duration_ms": int((time.time() - t0) * 1000),
        "in_count": 1,
        "out_count": len(sub_queries),
        "error": None,
    })

    return {
        "intent": intent,
        "sub_queries": sub_queries,
        "expected_titles": expected_titles,
        "sub_questions": sub_questions,
        "target_concepts": target_concepts,
        "objectives": objectives,
        "planner_debug": plan,
        "debug_info": debug_info,
        "stage_stats": stage_stats,
    }


@traceable(name="researchlens_retrieve", run_type="retriever")
async def retrieve_node(state: ResearchState) -> Dict[str, Any]:
    """
    Node 3: Multi-Source Literature Retrieval.
    Queries arXiv, Semantic Scholar, and OpenAlex.
    If running inside a retry loop, merges newly discovered papers with existing candidates.
    """
    question = state["question"]
    sub_queries = state.get("sub_queries", [question])
    expected_titles = state.get("expected_titles", [])
    intent = state.get("intent", "literature_review")
    depth = _normalize_depth(state.get("depth"))
    sources = _normalize_sources(state.get("sources"))

    retry_count = state.get("retries", 0)
    logger.info(
        "[LangGraph:Retrieve] Running candidate retrieval (retry=%d, queries=%d)...",
        retry_count,
        len(sub_queries),
    )
    t0 = time.time()

    if retry_count == 0:
        reset_retrieval_session()
    new_raw_papers = await retrieve_papers(
        question,
        depth=depth,
        sources=sources,
        api_key_s2=settings.SEMANTIC_SCHOLAR_API_KEY,
        custom_queries=sub_queries,
        title_guesses=expected_titles if retry_count == 0 else [],
        question_type=intent,
    )

    # Merge with any existing papers from previous attempts
    existing_papers = list(state.get("papers") or [])
    prev_discovered = int((state.get("debug_info") or {}).get("raw_discovered_total", len(existing_papers)))
    raw_discovered_total = prev_discovered + len(new_raw_papers)
    merged_papers = filter_and_deduplicate(existing_papers + new_raw_papers)

    debug_info = dict(state.get("debug_info") or {})
    debug_info["raw_discovered_total"] = raw_discovered_total
    debug_info["papers_discovered"] = raw_discovered_total
    debug_info["source_status"] = get_source_status()
    provider_tel = get_provider_telemetry()
    debug_info["provider_telemetry"] = provider_tel

    r_errors = get_and_clear_retrieval_errors()
    if r_errors:
        debug_info["retrieval_errors"] = list(dict.fromkeys(debug_info.get("retrieval_errors", []) + r_errors))

    stage_stats = list(state.get("stage_stats") or [])
    stage_name = f"candidate_retrieval_retry_{retry_count}" if retry_count > 0 else "candidate_retrieval"
    stage_stats.append({
        "name": stage_name,
        "started_at": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "duration_ms": int((time.time() - t0) * 1000),
        "in_count": len(sub_queries),
        "out_count": len(merged_papers),
        "error": None,
    })

    return {
        "papers": merged_papers,
        "provider_status": provider_tel,
        "debug_info": debug_info,
        "stage_stats": stage_stats,
    }


@traceable(name="researchlens_rerank_fetch", run_type="chain")
async def rerank_fetch_node(state: ResearchState) -> Dict[str, Any]:
    """
    Node 4: Deduplication, MS-MARCO Reranking, PDF Extraction & Vector Indexing.
    Cleans watermarks, segments passages, and builds paper-scoped FAISS embeddings.
    """
    question = state["question"]
    papers = state.get("papers", [])
    intent = state.get("intent", "literature_review")
    expected_titles = state.get("expected_titles", [])
    depth = _normalize_depth(state.get("depth"))

    t0 = time.time()
    logger.info("[LangGraph:RerankFetch] Deduplicating and ranking %d candidate papers...", len(papers))

    # Ranking assigns report-local IDs and extraction attaches passages to its copies.
    deduped = filter_and_deduplicate([paper.model_copy(deep=True) for paper in papers])
    unique_count = len(deduped)

    # Fast citation enrichment
    if get_s2_rate_limited_count() == 0 and any(getattr(p, "citationCount", 0) <= 0 for p in deduped[:30]):
        enriched_candidates = await enrich_papers_with_s2(deduped[:30]) + deduped[30:]
    else:
        enriched_candidates = deduped

    if any(getattr(p, "citationCount", 0) <= 0 for p in enriched_candidates[:25]):
        enriched_candidates = await enrich_papers_with_openalex(enriched_candidates)

    anchor_paper = None
    alternate_paper = None
    anchor_debug: Dict[str, Any] = {
        "anchor_paper_id": None,
        "anchor_rule": "none",
        "anchor_confidence": "none",
        "reason": "not_factual_lookup",
    }

    if intent == "factual_lookup":
        anchor_paper, enriched_candidates, anchor_debug = await select_anchor_paper(
            enriched_candidates,
            expected_titles,
            question=question,
        )
        alt_id = anchor_debug.get("alternate_paper_id")
        alt_title = anchor_debug.get("alternate_paper_title")
        if alt_id or alt_title:
            alternate_paper = next(
                (p for p in enriched_candidates if (alt_id and p.id == alt_id) or (alt_title and normalize_paper_title(p.title) == normalize_paper_title(alt_title))),
                None,
            )

    objectives = state.get("objectives") or []
    ranked_papers = rank_papers(
        question=question,
        papers=enriched_candidates,
        question_type=intent,
        title_guesses=expected_titles,
        depth=depth,
        anchor_paper=anchor_paper,
        objectives=objectives,
    )
    previous_evidence_papers = {e.paper_id for e in state.get("evidence_records") or []}
    if previous_evidence_papers:
        previous = {
            p.canonical_id or p.id: p for p in state.get("ranked_papers") or []
            if (p.canonical_id or p.id) in previous_evidence_papers
        }
        ranked = {p.canonical_id or p.id: p for p in ranked_papers}
        for key in previous:
            previous[key] = ranked.get(key, previous[key])
        ranked_papers = [*previous.values(), *(paper for key, paper in ranked.items() if key not in previous)]
        ranked_papers = [p.model_copy(deep=True) for p in ranked_papers[:settings.DEPTH_COUNTS.get(depth.value, 12)]]
        for index, paper in enumerate(ranked_papers, 1):
            paper.id = f"paper-{index}"

    if anchor_paper:
        matched_p = next(
            (p for p in ranked_papers if normalize_paper_title(p.title) == normalize_paper_title(anchor_paper.title)),
            None,
        )
        anchor_id = matched_p.id if matched_p else anchor_paper.id
        anchor_debug["anchor_paper_id"] = anchor_id
        anchor_paper.is_anchor = True
        if matched_p:
            matched_p.is_anchor = True
            anchor_paper = matched_p

    anchor_by_objective: Dict[str, Optional[Paper]] = {}
    obj_cov_hints: Dict[str, Any] = {}
    if objectives:
        anchor_by_objective, obj_cov_hints = select_anchors_by_objective(
            ranked_papers,
            objectives,
            per_objective_quota=int(getattr(settings, "PAPERS_PER_OBJECTIVE", 4)),
        )
        for obj_anchor in anchor_by_objective.values():
            if obj_anchor is not None:
                obj_anchor.is_anchor = True

    # PDF Full-text extraction with telemetry
    logger.info("[LangGraph:RerankFetch] Extracting PDF passages for top %d papers...", len(ranked_papers))
    if extract_papers_batch is not _default_extract_papers_batch:
        enriched_papers = await extract_papers_batch(ranked_papers, max_workers=settings.MAX_PDF_WORKERS)
        acquisition_records: List[AcquisitionRecord] = [
            AcquisitionRecord(
                paper_id=getattr(p, "canonical_id", None) or p.id,
                doi=p.doi or "",
                version=getattr(p, "version", None) or "",
                provider=p.source or "",
                attempted_urls=[p.pdfUrl] if p.pdfUrl else [],
                status="full_text" if (p.passages and not getattr(p, "is_abstract_only", False)) else ("abstract_only" if p.passages else "failed"),
                document_hash=getattr(p, "document_hash", None) or "",
                evidence_source="full_text" if (p.passages and not getattr(p, "is_abstract_only", False)) else ("abstract_only" if p.passages else "none"),
            )
            for p in enriched_papers
        ]
    else:
        enriched_papers, acquisition_records = await extract_passages_with_telemetry(
            ranked_papers, max_workers=settings.MAX_PDF_WORKERS
        )

    passages_total = sum(len(p.passages or []) for p in enriched_papers)
    full_text_count = sum(1 for p in enriched_papers if (p.passages and not getattr(p, "is_abstract_only", False)))
    abstract_only_count = sum(1 for p in enriched_papers if (p.passages and getattr(p, "is_abstract_only", False)))

    # Build Vector Store
    vector_store = VectorStore()
    try:
        vector_store.build(enriched_papers, question=question)
    except Exception as exc:
        logger.warning("[LangGraph:RerankFetch] Vector store build failed: %s", exc)

    debug_info = dict(state.get("debug_info") or {})
    debug_info["source_status"] = get_source_status()
    debug_info["provider_telemetry"] = get_provider_telemetry()
    diag_counters = build_diagnostic_counters(
        discovered=int(debug_info.get("raw_discovered_total", len(papers))),
        unique_papers=deduped,
        relevant_papers=enriched_papers,
        acquisition_records=acquisition_records,
        provider_status=debug_info["source_status"],
    )
    debug_info["unique_papers"] = unique_count
    debug_info["relevant_papers"] = len(enriched_papers)
    debug_info["full_text_papers"] = full_text_count
    debug_info["abstract_only_papers"] = abstract_only_count
    debug_info["anchor_paper"] = anchor_debug
    debug_info["objective_anchor_hints"] = obj_cov_hints
    debug_info["passages_total"] = passages_total
    debug_info["ranked_paper_ids"] = [paper.id for paper in enriched_papers]
    debug_info["acquisition_records"] = [r.model_dump() for r in acquisition_records]
    debug_info["diagnostic_counters"] = diag_counters.model_dump()
    debug_info["top_papers"] = [p.title for p in ranked_papers[:5]]

    stage_stats = list(state.get("stage_stats") or [])
    stage_stats.append({
        "name": "relevance_rerank_and_pdf_extract",
        "started_at": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "duration_ms": int((time.time() - t0) * 1000),
        "in_count": len(papers),
        "out_count": passages_total,
        "error": None,
    })

    # Flatten passages for state consumers and verification
    passages: List[Dict[str, Any]] = []
    for p in enriched_papers:
        for pass_obj in (p.passages or []):
            if hasattr(pass_obj, "model_dump"):
                passages.append(pass_obj.model_dump())
            elif isinstance(pass_obj, dict):
                passages.append(pass_obj)
            else:
                passages.append(dict(pass_obj))

    return {
        "ranked_papers": enriched_papers,
        "passages": passages,
        "acquisition_records": acquisition_records,
        "diagnostic_counters": diag_counters,
        "anchor_paper": anchor_paper,
        "anchor_by_objective": anchor_by_objective,
        "alternate_paper": alternate_paper,
        "anchor_debug": anchor_debug,
        "passages_total": passages_total,
        "vector_store": vector_store,
        "unique_papers_count": unique_count,
        "debug_info": debug_info,
        "stage_stats": stage_stats,
    }


@traceable(name="researchlens_verify_claims", run_type="llm")
async def verify_claims_node(state: ResearchState) -> Dict[str, Any]:
    """
    Node 5: Hybrid Evidence Extraction, NLI Corroboration & Per-Objective Coverage Gate.
    """
    question = state["question"]
    sub_questions = state.get("sub_questions", [question])
    objectives = state.get("objectives") or []
    ranked_papers = state.get("ranked_papers", [])
    vector_store = state.get("vector_store")
    anchor_paper = state.get("anchor_paper")
    anchor_id = getattr(anchor_paper, "id", None)
    anchor_by_objective = state.get("anchor_by_objective") or {}

    t0 = time.time()
    logger.info("[LangGraph:VerifyClaims] Verifying claims across %d papers (%d objectives)...", len(ranked_papers), len(objectives) or len(sub_questions))

    if extract_and_verify_evidence is not _default_extract_and_verify_evidence:
        claims, citations, rejected_claims, removal_counts = extract_and_verify_evidence(
            question=question,
            sub_questions=sub_questions,
            papers=ranked_papers,
            vector_store=vector_store,
            max_citations=15,
            anchor_paper_id=anchor_id,
        )
        evidence_records: List[EvidenceRecord] = []
        coverage_by_objective: Dict[str, ObjectiveCoverage] = {}
        for idx_o, obj in enumerate(objectives, start=1):
            oid = obj.get("objective_id") if isinstance(obj, dict) else getattr(obj, "objective_id", f"obj-{idx_o}")
            label = obj.get("label") if isinstance(obj, dict) else getattr(obj, "label", f"Objective {idx_o}")
            matched_cites = [
                c for c in citations
                if getattr(c, "objective_id", None) == oid
                or any(tok in (getattr(c, "claim", "") or "").lower() for tok in re.findall(r"[a-z0-9]{3,}", label.lower()))
            ]
            coverage_by_objective[oid] = ObjectiveCoverage(
                objective_id=oid,
                label=label,
                verified_claims_count=len(matched_cites),
                status="COVERED" if matched_cites else "MISSING",
                gap_reason=None if matched_cites else "No verified claims for objective.",
            )
    else:
        claims, citations, rejected_claims, removal_counts, evidence_records, coverage_by_objective = extract_and_verify_evidence_with_records(
            question=question,
            sub_questions=sub_questions,
            papers=ranked_papers,
            vector_store=vector_store,
            max_citations=15,
            anchor_paper_id=anchor_id,
            objectives=objectives,
            anchor_by_objective=anchor_by_objective,
            focus_dimensions=state.get("focus_dimensions"),
            prior_evidence=state.get("evidence_records"),
        )

    verified = [c for c in citations if c.status in (CitationStatus.VERIFIED, CitationStatus.PARTIALLY_SUPPORTED)]
    verified_count = sum(1 for c in citations if c.status == CitationStatus.VERIFIED)
    partial_count = sum(1 for c in citations if c.status == CitationStatus.PARTIALLY_SUPPORTED)

    missing_objectives = [
        oid for oid, cov in coverage_by_objective.items()
        if cov.status == "MISSING"
    ]

    debug_info = dict(state.get("debug_info") or {})
    debug_info["candidate_claims"] = len(claims) + len(rejected_claims)
    debug_info["verified_claims"] = verified_count
    debug_info["partial_claims"] = partial_count
    debug_info["rejected_claims"] = rejected_claims[:60]
    debug_info["evidence_filter_removals"] = removal_counts
    debug_info["coverage_by_objective"] = {k: v.model_dump() for k, v in coverage_by_objective.items()}
    debug_info["evidence_passes"] = [*(debug_info.get("evidence_passes") or []), {
        "retry": state.get("retries", 0),
        "reused_index": state.get("focus_dimensions") is not None,
        "focused_dimensions": state.get("focus_dimensions"),
        "coverage": debug_info["coverage_by_objective"],
    }]
    debug_info["missing_objectives"] = missing_objectives

    evidence_bearing = {c.paperId for c in citations if c.status == CitationStatus.VERIFIED}
    debug_info["evidence_bearing_papers"] = len(evidence_bearing)

    stage_stats = list(state.get("stage_stats") or [])
    attempt = int(state.get("retries", 0))
    stage_name = f"evidence_verification_retry_{attempt}" if attempt else "evidence_verification"
    stage_stats.append({
        "name": f"{stage_name}_existing_index" if state.get("focus_dimensions") is not None else stage_name,
        "started_at": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "duration_ms": int((time.time() - t0) * 1000),
        "in_count": state.get("passages_total", 0),
        "out_count": len(citations),
        "error": None,
    })

    return {
        "claims": claims,
        "citations": citations,
        "verified": verified,
        "evidence_records": evidence_records,
        "verified_claims": [e for e in evidence_records if e.verdict in ("verified", "partially_supported")],
        "coverage_by_objective": coverage_by_objective,
        "missing_objectives": missing_objectives,
        "rejected": rejected_claims,
        "evidence_bearing_papers_count": len(evidence_bearing),
        "debug_info": debug_info,
        "stage_stats": stage_stats,
    }


@traceable(name="researchlens_rewrite_query", run_type="llm")
async def rewrite_query_node(state: ResearchState) -> Dict[str, Any]:
    """
    Node 6: Coverage-Aware Retrieval Rewriter (The Retry Loop).
    Targets specifically missing_objectives when present so uncovered topics are repaired first.
    """
    question = state["question"]
    prev_queries = state.get("sub_queries", [question])
    rejected = state.get("rejected", [])
    intent = state.get("intent", "literature_review")
    current_retries = state.get("retries", state.get("retry_count", 0))
    missing_oids = set(objectives_without_required_evidence(state))
    all_objectives = state.get("objectives") or []
    missing_objs = [
        o if isinstance(o, dict) else o.model_dump()
        for o in all_objectives
        if (o.get("objective_id") if isinstance(o, dict) else getattr(o, "objective_id", None)) in missing_oids
    ]

    t0 = time.time()
    logger.info(
        "[LangGraph:RewriteNode] Verified=%d, missing_objectives=%s. Triggering retry %d/%d...",
        len(state.get("verified", [])),
        sorted(missing_oids),
        current_retries + 1,
        state.get("max_retries", MAX_RETRIES),
    )

    previously_requested = list(dict.fromkeys([
        *prev_queries,
        *(q for retry in state.get("retry_history") or [] for q in retry.get("previous_queries", []) + retry.get("rewritten_queries", [])),
    ]))
    gaps = missing_evidence_dimensions(state)
    if missing_objs and any(gaps.values()):
        targeted_by_objective = []
        for obj in missing_objs:
            targeted = []
            label = obj.get("label", "")
            for dimension in gaps.get(obj["objective_id"], []):
                focus = DIMENSION_LABELS.get(dimension, dimension.replace("_", " "))
                targeted.append(f"{label} {focus}")
                if obj.get("title_guesses"):
                    targeted.append(f"{obj['title_guesses'][0].split(':')[0]} {focus} evaluation")
            targeted_by_objective.append(targeted)
        requested = {" ".join(q.casefold().split()) for q in previously_requested}
        new_sub_queries = []
        for i in range(max(map(len, targeted_by_objective), default=0)):
            for queries in targeted_by_objective:
                if i < len(queries):
                    normalized = " ".join(queries[i].casefold().split())
                    if normalized not in requested:
                        new_sub_queries.append(queries[i])
                        requested.add(normalized)
            if len(new_sub_queries) >= 4:
                break
        new_sub_queries = new_sub_queries[:4]
    else:
        new_sub_queries = await rewrite_search_queries(
            question=question,
            previous_queries=previously_requested,
            rejected_claims=rejected[:60],
            intent=intent,
            missing_objectives=missing_objs or None,
        )

    retry_history = list(state.get("retry_history") or [])
    retry_history.append({
        "retry_index": current_retries + 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "previous_queries": prev_queries,
        "rewritten_queries": new_sub_queries,
        "missing_objectives": sorted(missing_oids),
        "verified_before_retry": len(state.get("verified", [])),
        "rejected_before_retry": len(rejected),
    })

    stage_stats = list(state.get("stage_stats") or [])
    stage_stats.append({
        "name": f"query_rewrite_attempt_{current_retries + 1}",
        "started_at": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "duration_ms": int((time.time() - t0) * 1000),
        "in_count": len(prev_queries),
        "out_count": len(new_sub_queries),
        "error": None,
    })

    debug_info = dict(state.get("debug_info") or {})
    debug_info["retry_history"] = retry_history

    return {
        "sub_queries": new_sub_queries,
        "retries": current_retries + 1,
        "retry_count": current_retries + 1,
        "retry_history": retry_history,
        "debug_info": debug_info,
        "stage_stats": stage_stats,
    }


async def retry_existing_evidence_node(state: ResearchState) -> Dict[str, Any]:
    """Search the existing index for missing dimensions before another provider round."""
    focus = missing_evidence_dimensions(state)
    update = await verify_claims_node({**state, "focus_dimensions": focus})
    return {**update, "local_evidence_retry_done": True}


@traceable(name="researchlens_write_report", run_type="chain")
async def write_report_node(state: ResearchState) -> Dict[str, Any]:
    """
    Node 7: Academic Synthesis & Citation Integrity Audit.
    Locks anchor citation at [1], builds comparison matrix, audits NLI sentence support.
    """
    question = state["question"]
    depth = _normalize_depth(state.get("depth"))
    ranked_papers = state.get("ranked_papers", [])
    claims = state.get("claims", [])
    citations = state.get("citations", [])
    verified = state.get("verified", [])
    anchor_paper = state.get("anchor_paper")
    anchor_debug = state.get("anchor_debug") or {}
    alternate_paper = state.get("alternate_paper")
    intent = state.get("intent", "literature_review")
    debug_info = dict(state.get("debug_info") or {})
    stage_stats_dicts = state.get("stage_stats") or []

    # Map stage stat dicts to StageStat schema objects for synthesis
    stage_stats = [
        StageStat(
            name=s.get("name", "stage"),
            started_at=s.get("started_at", datetime.now(timezone.utc).isoformat()),
            duration_ms=s.get("duration_ms", 0),
            in_count=s.get("in_count", 0),
            out_count=s.get("out_count", 0),
            error=s.get("error"),
        )
        for s in stage_stats_dicts
    ]

    min_required = MIN_VERIFIED_FACTUAL if intent == "factual_lookup" else MIN_VERIFIED_REVIEW
    limited_evidence = len(verified) < min_required

    t0 = time.time()
    logger.info(
        "[LangGraph:WriteReport] Synthesizing report (verified=%d, min_required=%d, limited=%s)...",
        len(verified),
        min_required,
        limited_evidence,
    )

    if not verified and not ranked_papers:
        # Honest fallback when zero literature was corroborated
        fail_reason = f"No corroborating empirical literature could be verified for '{question}'."
        from .research_workflow import _build_insufficient_evidence_report
        fallback_report = _build_insufficient_evidence_report(question, [], [], fail_reason)
        return {
            "report": fallback_report,
            "limited_evidence": True,
            "status": "insufficient_evidence",
            "failure_reason": fail_reason,
            "status_reasons": [fail_reason],
        }

    anchor_conf = anchor_debug.get("anchor_confidence", "none" if anchor_paper is None else "high")
    anchor_rule = anchor_debug.get("anchor_rule", "none")

    debug_info["objectives"] = state.get("objectives") or debug_info.get("objectives") or []
    debug_info["evidence_records"] = state.get("evidence_records") or []
    debug_info["anchor_by_objective"] = state.get("anchor_by_objective") or {}

    report, integrity, removed_sentences = await synthesize_report(
        question=question,
        depth=depth,
        papers=ranked_papers,
        claims=claims,
        citations=citations,
        anchor_paper=anchor_paper,
        anchor_confidence=anchor_conf,
        alternate_paper=alternate_paper,
        anchor_rule=anchor_rule,
        stage_stats=stage_stats,
        retrieval_warnings=debug_info.get("retrieval_errors"),
        debug_info=debug_info,
    )
    debug_info["evidence_records"] = [
        record.model_dump(mode="json") for record in debug_info["evidence_records"]
    ]
    debug_info["anchor_by_objective"] = {
        objective_id: paper.id if paper is not None else None
        for objective_id, paper in debug_info["anchor_by_objective"].items()
    }

    from .research_workflow import determine_investigation_status
    exec_sentences = split_into_sentences(report.executiveSummary)
    ver_details = debug_info.get("verified_sentences", [])
    verified_claims_in_ans = sum(1 for d in ver_details if d.get("type") in ("claim", "qualification") and d.get("status") != "removed")
    eff_integrity = integrity if integrity is not None else 0.0
    claim_sent_count = verified_claims_in_ans if verified_claims_in_ans > 0 else (1 if (eff_integrity > 0 and len(exec_sentences) >= 1) else 0)

    anchor_is_abstract_only = getattr(anchor_paper, "is_abstract_only", False) if anchor_paper else False
    status_str, status_reasons = determine_investigation_status(
        answer_sent_count=claim_sent_count,
        integrity=eff_integrity,
        anchor_conf=anchor_conf,
        is_abstract_only=anchor_is_abstract_only,
        confidence_note=anchor_debug.get("confidence_note"),
        candidate_count=len(ranked_papers),
        passages_total=state.get("passages_total", 0),
    )

    stage_stats_dicts.append({
        "name": "report_synthesis",
        "started_at": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "duration_ms": int((time.time() - t0) * 1000),
        "in_count": len(citations),
        "out_count": 1,
        "error": None,
    })

    return {
        "report": report,
        "limited_evidence": limited_evidence,
        "status": status_str,
        "status_reasons": status_reasons,
        "stage_stats": stage_stats_dicts,
        "debug_info": debug_info,
    }


@traceable(name="researchlens_final_audit", run_type="chain")
async def final_audit_node(state: ResearchState) -> Dict[str, Any]:
    """
    Stage 07 Post-Generation Final Claim Audit Node:
    Verifies every assertion in the synthesized report (executiveSummary, findings,
    conclusion, method_comparison) via NLI, numerical/dataset check, author alignment,
    citation range, and syntax hygiene. Always re-audits after bounded repair.
    """
    report = state.get("report")
    citations = list(state.get("citations") or [])
    evidence_records = list(state.get("evidence_records") or [])
    ranked_papers = list(state.get("ranked_papers") or [])
    debug_info = dict(state.get("debug_info") or {})
    stage_stats_dicts = list(state.get("stage_stats") or [])
    repair_count = int(state.get("repair_count", 0) or 0)
    max_repairs = int(state.get("max_repairs", getattr(settings, "MAX_REPAIRS", 2)) or 0)

    if report is None:
        return {"audit_results": []}

    t0 = time.time()
    # Preserve insufficient_evidence placeholder reports cleanly
    if state.get("status") == "insufficient_evidence" and not getattr(report, "findings", None) and not citations:
        audit_res = AuditResult(passed=True, audited_claims_count=0, integrity_ratio=None, integrity_display="N/A (insufficient evidence)")
        return {
            "audit_results": list(state.get("audit_results") or []) + [audit_res],
            "debug_info": debug_info,
        }

    audit_res, failed_items = audit_final_report(
        report=report,
        citations=citations,
        evidence_records=evidence_records,
        papers=ranked_papers,
    )

    # If bounded repairs are already exhausted and issues remain, force final strip before freezing
    if not audit_res.passed and failed_items and repair_count >= max_repairs:
        report, strip_actions = repair_final_report(
            report=report,
            failed_items=failed_items,
            citations=citations,
            final_strip=True,
        )
        audit_res, failed_items = audit_final_report(
            report=report,
            citations=citations,
            evidence_records=evidence_records,
            papers=ranked_papers,
        )
        audit_res.repaired_actions.extend(strip_actions)
        debug_info["repair_actions"] = list(debug_info.get("repair_actions") or []) + strip_actions

    audit_history = list(state.get("audit_results") or []) + [audit_res]
    debug_info["post_audit_failed_items"] = failed_items
    debug_info["post_audit"] = audit_res.model_dump()
    debug_info["repair_count"] = repair_count

    stage_stats_dicts.append({
        "name": f"post_generation_audit_{len(audit_history)}",
        "started_at": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "duration_ms": int((time.time() - t0) * 1000),
        "in_count": audit_res.audited_claims_count,
        "out_count": audit_res.supported_claims_count,
        "error": None if audit_res.passed else f"{audit_res.rejected_claims_count} claim issue(s)",
    })

    return {
        "report": report,
        "audit_results": audit_history,
        "debug_info": debug_info,
        "stage_stats": stage_stats_dicts,
    }


@traceable(name="researchlens_repair_report", run_type="chain")
async def repair_report_node(state: ResearchState) -> Dict[str, Any]:
    """
    Bounded Stage 07 Repair Node:
    Fixes author/citation mismatches, cleans syntax fragments, or strips/replaces
    unsupported claims, then returns to final_audit (never edits state["retries"]).
    """
    report = state.get("report")
    citations = list(state.get("citations") or [])
    debug_info = dict(state.get("debug_info") or {})
    failed_items = list(debug_info.get("post_audit_failed_items") or [])
    repair_count = int(state.get("repair_count", 0) or 0)
    max_repairs = int(state.get("max_repairs", getattr(settings, "MAX_REPAIRS", 2)) or 0)

    if report is None:
        return {"repair_count": repair_count + 1}

    is_last = (repair_count + 1) >= max_repairs
    repaired_report, actions = repair_final_report(
        report=report,
        failed_items=failed_items,
        citations=citations,
        final_strip=is_last,
    )
    audit_history = list(state.get("audit_results") or [])
    if audit_history:
        audit_history[-1].repaired_actions.extend(actions)

    debug_info["post_audit_failed_items"] = []
    debug_info["repair_actions"] = list(debug_info.get("repair_actions") or []) + actions
    debug_info["repair_count"] = repair_count + 1

    return {
        "report": repaired_report,
        "audit_results": audit_history,
        "repair_count": repair_count + 1,
        "debug_info": debug_info,
    }


@traceable(name="researchlens_publish_telemetry", run_type="chain")
def publish_telemetry_node(state: ResearchState) -> Dict[str, Any]:
    """
    Stage 08 Publish & Telemetry Node:
    Freezes audited report, reconciles final DiagnosticCounters against cited references,
    and constructs the reproducible RunManifest.
    """
    import uuid
    from .pdf_extractor import build_diagnostic_counters

    report = state.get("report")
    ranked_papers = list(state.get("ranked_papers") or [])
    acq_records = list(state.get("acquisition_records") or [])
    ev_records = list(state.get("evidence_records") or [])
    cov_map = state.get("coverage_by_objective") or {}
    debug_info = dict(state.get("debug_info") or {})
    stage_stats = list(state.get("stage_stats") or [])
    audit_history = list(state.get("audit_results") or [])
    latest_audit = audit_history[-1] if audit_history else None
    status = state.get("status", "completed")
    failure_reason = state.get("failure_reason")
    status_reasons = list(state.get("status_reasons") or [])

    if latest_audit is not None:
        debug_info["post_audit"] = latest_audit.model_dump()
        debug_info["citation_integrity"] = latest_audit.integrity_ratio or 0.0
        if not latest_audit.passed:
            status = "generation_error"
            failure_reason = "The report did not pass the final evidence audit."
            report = None
        elif latest_audit.supported_claims_count == 0:
            status = "insufficient_evidence"
            failure_reason = "No supported claims remained after the final evidence audit."
        elif status == "insufficient_evidence":
            status = "completed_with_warnings"
            status_reasons = ["The final audit verified detailed evidence after the draft answer had insufficient support."]

    if report is not None:
        if latest_audit is not None:
            freeze_audited_report(report, latest_audit)
        if report.missing_objectives and status in ("completed", "completed_with_warnings"):
            status = "completed_with_warnings"
            status_reasons.append(f"Insufficient verified evidence for {', '.join(report.missing_objectives)}.")
        if any(d.status != "supported" for cov in report.objective_coverage.values() for d in cov.dimensions.values()) and status == "completed":
            status = "completed_with_warnings"
            status_reasons.append("Some required evidence dimensions remain unresolved.")

    cited_ids = {
        getattr(p, "canonical_id", None) or p.id
        for p in ((getattr(report, "cited_references", None) or getattr(report, "references", None)) if report else [])
    }
    ev_bearing_ids = {
        getattr(p, "canonical_id", None) or p.id
        for p in ranked_papers
        if p.id in {e.paper_id for e in ev_records} or getattr(p, "canonical_id", None) in {e.paper_id for e in ev_records}
    }

    if acq_records:
        diag = build_diagnostic_counters(
            discovered=int(debug_info.get("raw_discovered_total", debug_info.get("papers_discovered", len(ranked_papers)))),
            unique_papers=state.get("papers") or ranked_papers,
            relevant_papers=ranked_papers,
            acquisition_records=acq_records,
            evidence_bearing_ids=ev_bearing_ids or None,
            cited_paper_ids=cited_ids or None,
            provider_status=debug_info.get("source_status") or {},
            by_objective={
                oid: {
                    "papers": cov.papers_count if hasattr(cov, "papers_count") else cov.get("papers_count", 0),
                    "full_text": cov.full_text_papers_count if hasattr(cov, "full_text_papers_count") else cov.get("full_text_papers_count", 0),
                    "verified_claims": cov.verified_claims_count if hasattr(cov, "verified_claims_count") else cov.get("verified_claims_count", 0),
                }
                for oid, cov in cov_map.items()
            },
        )
        debug_info["diagnostic_counters"] = diag.model_dump()
    else:
        diag = state.get("diagnostic_counters")

    prov_tel = debug_info.get("provider_telemetry") or {}
    cache_hits = sum(int(v.get("cache_hits", 0)) for v in prov_tel.values() if isinstance(v, dict))
    cache_misses = sum(int(v.get("cache_misses", 0)) for v in prov_tel.values() if isinstance(v, dict))
    req_counts = {str(k): int(v.get("requests", 0)) for k, v in prov_tel.items() if isinstance(v, dict)}
    durations_ms = {str(s.get("name", "stage")): int(s.get("duration_ms", 0)) for s in stage_stats if isinstance(s, dict)}
    total_ms = sum(durations_ms.values())
    budget_sec = float(getattr(settings, "RUN_BUDGET_SECONDS", 240.0))

    run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:10]}"
    manifest = RunManifest(
        run_id=run_id,
        started_at=stage_stats[0].get("started_at", datetime.now(timezone.utc).isoformat()) if stage_stats else datetime.now(timezone.utc).isoformat(),
        completed_at=datetime.now(timezone.utc).isoformat(),
        llm_provider=str(debug_info.get("writer_provider", "none")),
        llm_model=str(debug_info.get("writer_model", "none")),
        nli_model=str(getattr(settings, "NLI_MODEL", "")),
        embedding_model=str(getattr(settings, "EMBEDDING_MODEL", "")),
        rerank_model=str(getattr(settings, "RERANK_MODEL", "")),
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        request_counts=req_counts,
        stage_durations_ms=durations_ms,
        retry_count=int(state.get("retries", state.get("retry_count", 0)) or 0),
        repair_count=int(state.get("repair_count", 0) or 0),
        budget_seconds=budget_sec,
        budget_exceeded=(total_ms / 1000.0) > budget_sec,
        total_elapsed_ms=total_ms,
    )
    debug_info["manifest"] = manifest.model_dump()

    return {
        "run_id": run_id,
        "report": report,
        "status": status,
        "failure_reason": failure_reason,
        "status_reasons": status_reasons,
        "diagnostic_counters": diag,
        "manifest": manifest,
        "debug_info": debug_info,
    }


def route_after_audit(state: ResearchState) -> Literal["repair_report", "publish_telemetry"]:
    """Route to repair_report only if audit failed and bounded repairs remain; otherwise freeze & publish."""
    audit_history = state.get("audit_results") or []
    latest = audit_history[-1] if audit_history else None
    repair_count = int(state.get("repair_count", 0) or 0)
    max_repairs = int(state.get("max_repairs", getattr(settings, "MAX_REPAIRS", 2)) or 0)

    if latest is not None and not latest.passed and repair_count < max_repairs:
        return "repair_report"
    return "publish_telemetry"


# ─── Routing Functions (Conditional Edges) ────────────────────────────────────

def route_after_preflight(state: ResearchState) -> Literal["plan_query", "__end__"]:
    """Conditional edge after preflight: terminates early if query is rejected."""
    if state.get("allowed", False):
        return "plan_query"
    return END


def missing_evidence_dimensions(state: ResearchState) -> Dict[str, List[str]]:
    gaps = {}
    for oid, coverage in (state.get("coverage_by_objective") or {}).items():
        dimensions = coverage.get("dimensions", {}) if isinstance(coverage, dict) else coverage.dimensions
        missing = [name for name, dimension in dimensions.items()
                   if (dimension.get("status") if isinstance(dimension, dict) else dimension.status) != "supported"]
        if missing:
            gaps[oid] = missing
    return gaps


def objectives_without_required_evidence(state: ResearchState) -> List[str]:
    """Identify any planned research objectives that still lack required verified evidence."""
    missing = list(state.get("missing_objectives") or [])
    coverage = state.get("coverage_by_objective") or {}
    objectives = state.get("objectives") or []
    uncovered = list(dict.fromkeys([*missing, *missing_evidence_dimensions(state)]))
    for obj in objectives:
        oid = obj.get("objective_id") if isinstance(obj, dict) else getattr(obj, "objective_id", None)
        req = obj.get("required_evidence_count", 1) if isinstance(obj, dict) else getattr(obj, "required_evidence_count", 1)
        if not oid or oid in uncovered:
            continue
        cov = coverage.get(oid)
        if cov is None:
            uncovered.append(oid)
        else:
            cnt = cov.get("verified_claims_count", 0) if isinstance(cov, dict) else getattr(cov, "verified_claims_count", 0)
            if cnt < req:
                uncovered.append(oid)
    return uncovered


def route_after_verify(state: ResearchState) -> Literal["write_report", "rewrite_query", "retry_existing_evidence"]:
    """
    Coverage-aware conditional edge after verify_claims:
    Retries if total verified claims are below minimum OR if a multi-objective query has
    uncovered objectives, bounded strictly by max_retries (independent from repair_count).
    """
    intent = state.get("intent", "literature_review")
    min_required = MIN_VERIFIED_FACTUAL if intent == "factual_lookup" else MIN_VERIFIED_REVIEW
    verified_count = len(state.get("verified") or [])
    retries = state.get("retries", state.get("retry_count", 0))
    max_retries = state.get("max_retries", MAX_RETRIES)

    has_enough_global = verified_count >= min_required
    objectives = state.get("objectives") or []
    missing_objs = objectives_without_required_evidence(state) if len(objectives) > 1 else []

    if has_enough_global and not missing_objs:
        return "write_report"
    start = (state.get("run_budget") or {}).get("started")
    if start is not None and time.time() - start >= settings.RUN_BUDGET_SECONDS:
        return "write_report"
    if state.get("vector_store") and missing_evidence_dimensions(state) and not state.get("local_evidence_retry_done"):
        return "retry_existing_evidence"
    telemetry = (state.get("debug_info") or {}).get("provider_telemetry") or {}
    request_count = sum(int(value.get("requests", 0)) for value in telemetry.values() if isinstance(value, dict))
    if retries >= max_retries or request_count >= settings.RUN_MAX_PROVIDER_REQUESTS:
        return "write_report"
    return "rewrite_query"


def route_after_rewrite(state: ResearchState) -> Literal["retrieve", "write_report"]:
    return "retrieve" if state.get("sub_queries") else "write_report"


# ─── Graph Builder ────────────────────────────────────────────────────────────

def build_research_graph() -> Any:
    """Build and compile the LangGraph ResearchLens v2 state machine."""
    workflow = StateGraph(ResearchState)

    # Add all processing nodes (Stages 01-08)
    workflow.add_node("preflight", preflight_node)
    workflow.add_node("plan_query", plan_query_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank_fetch", rerank_fetch_node)
    workflow.add_node("verify_claims", verify_claims_node)
    workflow.add_node("retry_existing_evidence", retry_existing_evidence_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("write_report", write_report_node)
    workflow.add_node("final_audit", final_audit_node)
    workflow.add_node("repair_report", repair_report_node)
    workflow.add_node("publish_telemetry", publish_telemetry_node)

    # Connect edges
    workflow.add_edge(START, "preflight")
    workflow.add_conditional_edges("preflight", route_after_preflight)
    workflow.add_edge("plan_query", "retrieve")
    workflow.add_edge("retrieve", "rerank_fetch")
    workflow.add_edge("rerank_fetch", "verify_claims")
    workflow.add_conditional_edges("verify_claims", route_after_verify)
    workflow.add_conditional_edges("retry_existing_evidence", route_after_verify)
    workflow.add_conditional_edges("rewrite_query", route_after_rewrite)
    workflow.add_edge("write_report", "final_audit")
    workflow.add_conditional_edges("final_audit", route_after_audit)
    workflow.add_edge("repair_report", "final_audit")  # Re-audit after every bounded repair
    workflow.add_edge("publish_telemetry", END)

    return workflow.compile()


# Singleton compiled graph built at module import
research_graph = build_research_graph()
