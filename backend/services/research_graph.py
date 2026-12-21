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

import asyncio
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
    CandidateTrace,
    Citation,
    CitationStatus,
    DiagnosticCounters,
    EvidenceRecord,
    MissingRequirementTrace,
    ObjectiveCoverage,
    ObjectiveSpec,
    Paper,
    RequestedRequirement,
    ResearchDepth,
    ResearchReport,
    ResearchSource,
    RunManifest,
    StageStat,
)
from ..security import validate_research_query
from .evidence import (
    DIMENSION_LABELS,
    classify_verified_absence_vs_unverified,
    detect_and_annotate_conflicts,
    extract_and_verify_evidence,
    extract_and_verify_evidence_with_records,
)
_default_extract_and_verify_evidence = extract_and_verify_evidence
from .query_planner import extract_requested_requirements, is_single_paper_lookup, ranked_metrics
from .ranker import build_retrieval_trace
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


def _append_stage_stat(
    stage_stats: List[Dict[str, Any]],
    name: str,
    *,
    started_wall: float,
    started_mono: float,
    in_count: int = 0,
    out_count: int = 0,
    error: Optional[str] = None,
) -> None:
    ended_wall = time.time()
    ended_mono = time.monotonic()
    attempt_number = 1 + sum(1 for s in stage_stats if isinstance(s, dict) and s.get("name") == name)
    stage_stats.append({
        "name": name,
        "attempt_id": f"{name}#{attempt_number}",
        "attempt_number": attempt_number,
        "started_at": datetime.fromtimestamp(started_wall, tz=timezone.utc).isoformat(),
        "ended_at": datetime.fromtimestamp(ended_wall, tz=timezone.utc).isoformat(),
        "monotonic_start": started_mono,
        "monotonic_end": ended_mono,
        "duration_ms": max(0, int((ended_mono - started_mono) * 1000)),
        "in_count": in_count,
        "out_count": out_count,
        "error": error,
    })


def _parse_iso_ts(raw: Any) -> Optional[float]:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def summarize_stage_timing(
    stage_stats: List[Dict[str, Any]],
    run_budget: Optional[Dict[str, Any]] = None,
    now_mono: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Summarize stage timing without overwriting repeated stage names.
    Keeps every attempt in stage_attempts, sums all stage work into stage_work_ms,
    and computes wall_time_ms counting overlapping stage intervals once.
    """
    seen_counts: Dict[str, int] = {}
    stage_attempts: List[Dict[str, Any]] = []
    stage_durations_ms: Dict[str, int] = {}
    stage_work_ms = 0
    intervals: List[tuple[float, float]] = []

    for s in stage_stats or []:
        if not isinstance(s, dict):
            continue
        name = str(s.get("name", "stage"))
        seen_counts[name] = seen_counts.get(name, 0) + 1
        attempt_num = int(s.get("attempt_number") or seen_counts[name])
        attempt_id = str(s.get("attempt_id") or f"{name}#{attempt_num}")
        dur = max(0, int(s.get("duration_ms", 0) or 0))
        stage_durations_ms[name] = stage_durations_ms.get(name, 0) + dur
        stage_work_ms += dur

        m_start = s.get("monotonic_start")
        m_end = s.get("monotonic_end")
        if m_start is not None and m_end is not None and float(m_end) >= float(m_start):
            intervals.append((float(m_start), float(m_end)))
        else:
            t_start = _parse_iso_ts(s.get("started_at"))
            t_end = _parse_iso_ts(s.get("ended_at"))
            if t_start is not None and t_end is not None and t_end >= t_start:
                intervals.append((t_start, t_end))
            elif t_start is not None and dur > 0:
                intervals.append((t_start, t_start + dur / 1000.0))

        stage_attempts.append({
            "name": name,
            "attempt_id": attempt_id,
            "attempt_number": attempt_num,
            "started_at": s.get("started_at", datetime.now(timezone.utc).isoformat()),
            "ended_at": s.get("ended_at"),
            "monotonic_start": m_start,
            "monotonic_end": m_end,
            "duration_ms": dur,
            "in_count": int(s.get("in_count", 0) or 0),
            "out_count": int(s.get("out_count", 0) or 0),
            "error": s.get("error"),
        })

    merged_span_ms = 0
    if intervals:
        intervals.sort(key=lambda pair: pair[0])
        merged: List[List[float]] = [[intervals[0][0], intervals[0][1]]]
        for start, end in intervals[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        merged_span_ms = int(sum(end - start for start, end in merged) * 1000)

    budget_mono_start = (run_budget or {}).get("monotonic_started")
    budget_elapsed_ms = 0
    if budget_mono_start is not None:
        end_ref = now_mono if now_mono is not None else time.monotonic()
        budget_elapsed_ms = max(0, int((end_ref - float(budget_mono_start)) * 1000))

    if intervals:
        wall_time_ms = max(merged_span_ms, budget_elapsed_ms) if merged_span_ms > 0 else budget_elapsed_ms
    elif budget_mono_start is not None and budget_elapsed_ms > 0 and budget_elapsed_ms >= stage_work_ms:
        wall_time_ms = budget_elapsed_ms
    else:
        wall_time_ms = max(budget_elapsed_ms, stage_work_ms)

    return {
        "stage_attempts": stage_attempts,
        "stage_durations_ms": stage_durations_ms,
        "stage_work_ms": stage_work_ms,
        "wall_time_ms": wall_time_ms,
    }


def _extract_supported_cells(coverage_by_objective: Dict[str, Any]) -> set[tuple[str, str]]:
    cells: set[tuple[str, str]] = set()
    for oid, cov in (coverage_by_objective or {}).items():
        dims = cov.get("dimensions", {}) if isinstance(cov, dict) else getattr(cov, "dimensions", {})
        for dim_name, dim_val in (dims or {}).items():
            st = dim_val.get("status") if isinstance(dim_val, dict) else getattr(dim_val, "status", None)
            if st == "supported":
                cells.add((str(oid), str(dim_name)))
    return cells


def _extract_source_bindings(evidence_records: List[Any]) -> Dict[str, str]:
    bindings: Dict[str, str] = {}
    for ev in (evidence_records or []):
        verdict = ev.get("verdict") if isinstance(ev, dict) else getattr(ev, "verdict", None)
        if verdict not in ("verified", "partially_supported"):
            continue
        cid = str((ev.get("claim_id") if isinstance(ev, dict) else getattr(ev, "claim_id", "")) or "")
        pid = str((ev.get("paper_id") if isinstance(ev, dict) else getattr(ev, "paper_id", "")) or "")
        if cid:
            bindings[cid] = pid
    return bindings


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
        raw, provider = await asyncio.wait_for(_call_llm(prompt, max_tokens=150), timeout=10.0)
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
        "run_budget": {"started": time.time(), "monotonic_started": time.monotonic()},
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
    m0 = time.monotonic()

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
    debug_info["requested_requirements"] = plan.get("requested_requirements") or extract_requested_requirements(question)

    stage_stats = list(state.get("stage_stats") or [])
    _append_stage_stat(
        stage_stats,
        "query_planning",
        started_wall=t0,
        started_mono=m0,
        in_count=1,
        out_count=len(sub_queries),
    )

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
    m0 = time.monotonic()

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
    _append_stage_stat(
        stage_stats,
        stage_name,
        started_wall=t0,
        started_mono=m0,
        in_count=len(sub_queries),
        out_count=len(merged_papers),
    )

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
    m0 = time.monotonic()
    logger.info("[LangGraph:RerankFetch] Deduplicating and ranking %d candidate papers...", len(papers))

    # Ranking assigns report-local IDs and extraction attaches passages to its copies.
    deduped = filter_and_deduplicate([paper.model_copy(deep=True) for paper in papers])
    unique_count = len(deduped)

    # Optional enrichment should not re-contact a timed-out or deselected source.
    sources = _normalize_sources(state.get("sources"))
    statuses = get_source_status()
    use_s2 = (ResearchSource.SEMANTIC_SCHOLAR in sources and settings.SEMANTIC_SCHOLAR_ENABLED
              and get_s2_rate_limited_count() == 0 and statuses.get("Semantic Scholar") not in ("ERROR", "TIMEOUT"))
    use_oa = (ResearchSource.OPENALEX in sources and settings.OPENALEX_ENABLED
              and statuses.get("OpenAlex") not in ("ERROR", "TIMEOUT", "RATE_LIMITED"))
    if use_s2 and any(getattr(p, "citationCount", 0) <= 0 for p in deduped[:30]):
        enriched_candidates = await enrich_papers_with_s2(deduped[:30]) + deduped[30:]
    else:
        enriched_candidates = deduped

    if use_oa and any(getattr(p, "citationCount", 0) <= 0 for p in enriched_candidates[:25]):
        enriched_candidates = await enrich_papers_with_openalex(enriched_candidates)

    anchor_paper = None
    alternate_paper = None
    anchor_debug: Dict[str, Any] = {
        "anchor_paper_id": None,
        "anchor_rule": "none",
        "anchor_confidence": "none",
        "reason": "not_factual_lookup",
    }

    if intent == "factual_lookup" or (len(expected_titles) == 1 and len(state.get("objectives") or []) <= 1):
        anchor_paper, enriched_candidates, anchor_debug = await select_anchor_paper(
            enriched_candidates,
            expected_titles,
            question=question,
            allow_citation_chasing=use_s2,
        )
        alt_id = anchor_debug.get("alternate_paper_id")
        alt_title = anchor_debug.get("alternate_paper_title")
        if alt_id or alt_title:
            alternate_paper = next(
                (p for p in enriched_candidates if (alt_id and p.id == alt_id) or (alt_title and normalize_paper_title(p.title) == normalize_paper_title(alt_title))),
                None,
            )

    objectives = state.get("objectives") or []
    ranked_papers = await asyncio.to_thread(
        rank_papers,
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
        # A retry can recover the original work for a previously missing
        # subject. Do not let older supporting papers displace those results.
        leading = list(ranked)[:max(1, len(objectives))]
        priority = dict.fromkeys([*leading, *previous, *ranked])
        ranked_papers = [ranked.get(key) or previous[key] for key in priority]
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

    # Guard against extracting completely off-topic papers (e.g. 'all:base' topology/cancer papers with 0.01 relevance)
    if ranked_papers:
        def _has_offtopic_tag(p: Paper) -> bool:
            rs = getattr(p, "relevance_reasons", None) or []
            return any(r.startswith("off_topic_domain_mismatch") or "zero_topic_overlap_penalty" in r for r in rs)

        ranked_papers = [
            p for p in ranked_papers
            if not (any(r.startswith("off_topic_domain_mismatch") for r in (getattr(p, "relevance_reasons", None) or [])) and getattr(p, "id", None) != (anchor_paper.id if anchor_paper else None))
        ]
        if ranked_papers and all(_has_offtopic_tag(p) and float(getattr(p, "relevance_score", 0.0) or 0.0) < 0.08 for p in ranked_papers):
            logger.warning("[LangGraph:RerankFetch] Dropping all %d off-topic low-relevance candidate(s).", len(ranked_papers))
            ranked_papers = []
        elif ranked_papers and expected_titles and anchor_paper is None and is_single_paper_lookup(question):
            def _matches_expected_title(p: Paper) -> bool:
                p_norm = normalize_paper_title(p.title)
                for et in expected_titles:
                    et_norm = normalize_paper_title(et)
                    if not et_norm:
                        continue
                    if p_norm == et_norm or (len(et_norm) >= 10 and (et_norm in p_norm or p_norm in et_norm)):
                        return True
                    et_toks = [w for w in et_norm.split() if len(w) > 3]
                    if len(et_toks) >= 2 and sum(1 for w in et_toks if w in p_norm.split()) >= min(2, len(et_toks)):
                        return True
                return False

            max_rel = max(float(getattr(p, "relevance_score", 0.0) or 0.0) for p in ranked_papers)
            if not any(_matches_expected_title(p) for p in ranked_papers) and max_rel < 0.25:
                logger.warning(
                    "[LangGraph:RerankFetch] Single-paper lookup failed to retrieve any candidate matching expected title(s) %s (max_rel=%.3f); withholding off-topic extraction.",
                    expected_titles, max_rel,
                )
                ranked_papers = []

    if not ranked_papers:
        anchor_by_objective = {oid: None for oid in anchor_by_objective}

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
        _single_anchor_fast = bool(
            anchor_paper is not None
            and intent == "factual_lookup"
            and anchor_debug.get("anchor_confidence") == "high"
            and anchor_debug.get("anchor_rule") in ("exact_title_in_question", "exact_title_guess")
            and is_single_paper_lookup(question)
        )
        enriched_papers = []
        acquisition_records = []
        pdf_timeout = settings.QUICK_PDF_SECONDS if depth == ResearchDepth.QUICK else 0
        if _single_anchor_fast:
            anc_enriched, anc_acq = await extract_passages_with_telemetry(
                [anchor_paper], max_workers=1, timeout_per_paper=pdf_timeout,
            )
            anc_p = anc_enriched[0] if anc_enriched else None
            if anc_p and anc_p.passages and not getattr(anc_p, "is_abstract_only", False) and len(anc_p.passages) >= 3:
                enriched_papers = [anc_p]
                acquisition_records = list(anc_acq)
                for bg_p in ranked_papers:
                    if bg_p.id == anc_p.id:
                        continue
                    bg_copy = bg_p.model_copy(deep=True)
                    bg_copy.pdf_status = "SKIPPED"
                    bg_copy.evidence_source = "none"
                    enriched_papers.append(bg_copy)
                    acquisition_records.append(
                        AcquisitionRecord(
                            paper_id=getattr(bg_copy, "canonical_id", None) or bg_copy.id,
                            doi=bg_copy.doi or "",
                            version=getattr(bg_copy, "version", None) or "",
                            provider=bg_copy.source or "",
                            status="skipped",
                            error_code="single_paper_anchor_sufficient",
                            evidence_source="none",
                        )
                    )
        if not enriched_papers and _single_anchor_fast and anc_acq and any(p is anchor_paper for p in ranked_papers):
            # A failed or short anchor has already exhausted its acquisition attempt.
            others = [p for p in ranked_papers if p is not anchor_paper]
            other_papers, other_records = await extract_passages_with_telemetry(
                others, max_workers=settings.MAX_PDF_WORKERS, timeout_per_paper=pdf_timeout,
            )
            enriched_papers = list(other_papers)
            enriched_papers.insert(ranked_papers.index(anchor_paper), anc_p or anchor_paper)
            acquisition_records = list(other_records)
            acquisition_records.insert(ranked_papers.index(anchor_paper), anc_acq[0])
        elif not enriched_papers:
            enriched_papers, acquisition_records = await extract_passages_with_telemetry(
                ranked_papers, max_workers=settings.MAX_PDF_WORKERS, timeout_per_paper=pdf_timeout,
            )

    passages_total = sum(len(p.passages or []) for p in enriched_papers)
    full_text_count = sum(1 for p in enriched_papers if (p.passages and not getattr(p, "is_abstract_only", False)))
    abstract_only_count = sum(1 for p in enriched_papers if (p.passages and getattr(p, "is_abstract_only", False)))

    # Build Vector Store
    vector_store = VectorStore()
    try:
        await asyncio.to_thread(vector_store.build, enriched_papers, question=question)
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
    retrieval_trace = build_retrieval_trace(
        candidates=deduped or papers,
        ranked=enriched_papers,
        acq_records=acquisition_records,
        source_status=debug_info.get("source_status"),
        provider_telemetry=debug_info.get("provider_telemetry"),
    )
    debug_info["retrieval_trace"] = [t.model_dump() for t in retrieval_trace]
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
    _append_stage_stat(
        stage_stats,
        "relevance_rerank_and_pdf_extract",
        started_wall=t0,
        started_mono=m0,
        in_count=len(papers),
        out_count=passages_total,
    )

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
    m0 = time.monotonic()
    prev_cells = _extract_supported_cells(state.get("coverage_by_objective") or {})
    prev_bindings = _extract_source_bindings(state.get("evidence_records") or [])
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
        claims, citations, rejected_claims, removal_counts, evidence_records, coverage_by_objective = await asyncio.to_thread(
            extract_and_verify_evidence_with_records,
            question=question,
            sub_questions=sub_questions,
            papers=ranked_papers,
            vector_store=vector_store,
            max_citations=15,
            anchor_paper_id=anchor_id,
            objectives=objectives,
            anchor_by_objective=anchor_by_objective,
            anchor_confidence=(state.get("anchor_debug") or {}).get("anchor_confidence", "high"),
            focus_dimensions=state.get("focus_dimensions"),
            prior_evidence=state.get("evidence_records"),
        )

    # Only fully verified claims are eligible for synthesis.
    verified = [c for c in citations if c.status == CitationStatus.VERIFIED]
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
    full_stage_name = f"{stage_name}_existing_index" if state.get("focus_dimensions") is not None else stage_name
    _append_stage_stat(
        stage_stats,
        full_stage_name,
        started_wall=t0,
        started_mono=m0,
        in_count=state.get("passages_total", 0),
        out_count=len(citations),
    )

    if attempt > 0 or state.get("focus_dimensions") is not None:
        curr_cells = _extract_supported_cells(coverage_by_objective)
        curr_bindings = _extract_source_bindings(evidence_records)
        newly_supported_cells = sorted(f"{oid}:{dim}" for oid, dim in (curr_cells - prev_cells))
        new_evidence_ids = sorted(set(curr_bindings) - set(prev_bindings))
        changed_sources = sorted(
            f"{eid}:{prev_bindings.get(eid, '')}->{pid}"
            for eid, pid in curr_bindings.items()
            if eid in prev_bindings and prev_bindings[eid] != pid
        )
        prior_attempts = list(debug_info.get("retry_attempts") or [])
        prior_attempts.append({
            "attempt": len(prior_attempts) + 1,
            "retry_number": attempt,
            "strategy": "existing_index_cached_table" if state.get("focus_dimensions") is not None else "rewrite_query",
            "newly_supported_cells": newly_supported_cells,
            "distinct_evidence_ids": new_evidence_ids,
            "changed_sources": changed_sources,
            "elapsed_ms": max(0, int((time.monotonic() - m0) * 1000)),
            "verified_before": len(state.get("verified") or []),
            "verified_after": len(verified),
            "made_progress": bool(newly_supported_cells or new_evidence_ids or changed_sources),
        })
        debug_info["retry_attempts"] = prior_attempts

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
    m0 = time.monotonic()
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
                if obj.get("title_guesses"):
                    targeted.append(obj["title_guesses"][0])
                    targeted.append(f"{obj['title_guesses'][0].split(':')[0]} {focus} evaluation")
                targeted.append(f"{label} {focus}")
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
    _append_stage_stat(
        stage_stats,
        f"query_rewrite_attempt_{current_retries + 1}",
        started_wall=t0,
        started_mono=m0,
        in_count=len(prev_queries),
        out_count=len(new_sub_queries),
    )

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
    """Reuse cached tables and existing indexed passages for missing dimensions before fetching more papers."""
    focus = missing_evidence_dimensions(state)
    next_state = {**state, "focus_dimensions": focus}
    if not next_state.get("vector_store") and next_state.get("ranked_papers"):
        try:
            vs = VectorStore()
            vs.build(next_state["ranked_papers"], question=next_state.get("question", ""))
            next_state["vector_store"] = vs
        except Exception as exc:
            logger.debug("[LangGraph:RetryExisting] VectorStore hydration skipped: %s", exc)
    update = await verify_claims_node(next_state)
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
    stage_stats_dicts = list(state.get("stage_stats") or [])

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
    m0 = time.monotonic()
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
    ev_recs_state = list(state.get("evidence_records") or [])
    debug_info["evidence_records"] = ev_recs_state
    debug_info["anchor_by_objective"] = state.get("anchor_by_objective") or {}
    req_list = debug_info.get("requested_requirements") or (debug_info.get("plan") or {}).get("requested_requirements") or extract_requested_requirements(question)
    debug_info["requested_requirements"] = req_list
    abs_unv_records = classify_verified_absence_vs_unverified(
        question, ranked_papers, state.get("vector_store"), ev_recs_state
    )
    debug_info["absence_and_unverified_records"] = [r.model_dump(mode="json") for r in abs_unv_records]
    prelim_conflicts = detect_and_annotate_conflicts(ev_recs_state)
    debug_info["conflicting_findings"] = prelim_conflicts
    prelim_traces, prelim_stops = _build_missing_requirement_traces_and_stop_reasons(
        question=question,
        requested_reqs=req_list,
        evidence_records=ev_recs_state,
        absence_unverified_records=abs_unv_records,
        retrieval_trace=debug_info.get("retrieval_trace") or [],
        retry_attempts=debug_info.get("retry_attempts") or [],
        source_status=debug_info.get("source_status") or {},
        local_retry_done=bool(state.get("local_evidence_retry_done")),
        retries=int(state.get("retries", state.get("retry_count", 0)) or 0),
        max_retries=int(state.get("max_retries", MAX_RETRIES) or 0),
        budget_exceeded=bool(debug_info.get("budget_exceeded")),
        latest_audit=None,
        repair_count=int(state.get("repair_count", 0) or 0),
        max_repairs=int(state.get("max_repairs", getattr(settings, "MAX_REPAIRS", 2)) or 0),
    )
    debug_info["missing_requirement_traces"] = [t.model_dump(mode="json") for t in prelim_traces]
    debug_info["stop_reasons"] = prelim_stops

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

    _append_stage_stat(
        stage_stats_dicts,
        "report_synthesis",
        started_wall=t0,
        started_mono=m0,
        in_count=len(citations),
        out_count=1,
    )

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
    m0 = time.monotonic()
    # Preserve insufficient_evidence placeholder reports cleanly
    if state.get("status") == "insufficient_evidence" and not getattr(report, "findings", None) and not citations:
        audit_res = AuditResult(passed=True, audited_claims_count=0, integrity_ratio=None, integrity_display="N/A (insufficient evidence)")
        return {
            "audit_results": list(state.get("audit_results") or []) + [audit_res],
            "debug_info": debug_info,
        }

    audit_res, failed_items = await asyncio.to_thread(
        audit_final_report,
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
        audit_res, failed_items = await asyncio.to_thread(
            audit_final_report,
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

    _append_stage_stat(
        stage_stats_dicts,
        f"post_generation_audit_{len(audit_history)}",
        started_wall=t0,
        started_mono=m0,
        in_count=audit_res.audited_claims_count,
        out_count=audit_res.supported_claims_count,
        error=None if audit_res.passed else f"{audit_res.rejected_claims_count} claim issue(s)",
    )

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

    timing = summarize_stage_timing(stage_stats, run_budget=state.get("run_budget"))
    durations_ms = timing["stage_durations_ms"]
    wall_time_ms = timing["wall_time_ms"]
    stage_work_ms = timing["stage_work_ms"]
    stage_attempts = timing["stage_attempts"]
    planner_debug = state.get("planner_debug") or debug_info.get("plan") or {}
    retry_attempts = list(debug_info.get("retry_attempts") or [])
    budget_sec = float(getattr(settings, "RUN_BUDGET_SECONDS", 240.0))
    budget_exceeded_flag = bool((wall_time_ms / 1000.0) > budget_sec or debug_info.get("budget_exceeded"))
    repair_cnt = int(state.get("repair_count", 0) or 0)
    max_repairs_cfg = int(state.get("max_repairs", getattr(settings, "MAX_REPAIRS", 2)) or 0)

    q_text = str(state.get("question") or getattr(report, "original_question", "") or "")
    req_list = debug_info.get("requested_requirements") or planner_debug.get("requested_requirements") or (
        extract_requested_requirements(q_text) if q_text else []
    )
    abs_unv_records = classify_verified_absence_vs_unverified(
        q_text, ranked_papers, state.get("vector_store"), ev_records
    )
    conflicting_findings = detect_and_annotate_conflicts(ev_records)
    raw_retrieval_trace = debug_info.get("retrieval_trace") or []
    trace_objs: list[CandidateTrace] = [
        t if isinstance(t, CandidateTrace) else CandidateTrace(**t)
        for t in raw_retrieval_trace
    ]

    missing_traces, stop_reasons = _build_missing_requirement_traces_and_stop_reasons(
        question=q_text,
        requested_reqs=req_list,
        evidence_records=ev_records,
        absence_unverified_records=abs_unv_records,
        retrieval_trace=trace_objs,
        retry_attempts=retry_attempts,
        source_status=debug_info.get("source_status") or {},
        local_retry_done=bool(state.get("local_evidence_retry_done")),
        retries=int(state.get("retries", state.get("retry_count", 0)) or 0),
        max_retries=int(state.get("max_retries", MAX_RETRIES) or 0),
        budget_exceeded=budget_exceeded_flag,
        latest_audit=latest_audit,
        repair_count=repair_cnt,
        max_repairs=max_repairs_cfg,
        report=report,
    )

    if latest_audit is None and (report is not None or status in ("completed", "completed_with_warnings")):
        status = "generation_error"
        failure_reason = "The research pipeline did not produce a final audit."
        report = None
    elif latest_audit is not None:
        debug_info["post_audit"] = latest_audit.model_dump()
        debug_info["citation_integrity"] = latest_audit.integrity_ratio or 0.0
        if not latest_audit.passed:
            status = "generation_error"
            failure_reason = "The report did not pass the final evidence audit."
            report = None
        elif latest_audit.supported_claims_count <= latest_audit.structured_claims_count:
            status = "insufficient_evidence"
            failure_reason = "No supported claims remained after the final evidence audit."
        elif status == "insufficient_evidence":
            status = "completed_with_warnings"
            status_reasons = ["The final audit verified detailed evidence after the draft answer had insufficient support."]

    # Freeze before deciding publication status. Repairs can remove the only
    # statement supporting an objective, even when all remaining claims pass.
    if report is not None and latest_audit is not None:
        freeze_audited_report(report, latest_audit)
        debug_info["post_audit"] = latest_audit.model_dump()
        debug_info["concept_coverage"] = report.concept_coverage
        if report.missing_objectives and status in ("completed", "completed_with_warnings"):
            status = "completed_with_warnings"
            status_reasons.append(f"Insufficient verified evidence for {', '.join(report.missing_objectives)}.")
        if any(d.status != "supported" for cov in report.objective_coverage.values() for d in cov.dimensions.values()) and status == "completed":
            status = "completed_with_warnings"
            status_reasons.append("Some required evidence dimensions remain unresolved.")

    has_unresolved_gaps = any(t.status in ("verified_absence", "unverified", "missing") for t in missing_traces)
    if latest_audit is not None and not latest_audit.passed:
        publication_status = "failed"
        publication_path = "exhausted_repair"
    elif status in ("failed", "generation_error"):
        publication_status = "failed"
        publication_path = "budget_timeout" if budget_exceeded_flag else "exhausted_repair"
    elif budget_exceeded_flag and not (getattr(report, "findings", None)):
        publication_status = "failed"
        publication_path = "budget_timeout"
    elif status == "insufficient_evidence":
        publication_status = "failed" if not (report and report.findings) else "partial"
        publication_path = "insufficient_evidence"
    elif has_unresolved_gaps or status == "completed_with_warnings" or bool(getattr(report, "missing_objectives", None)) or bool(getattr(report, "insufficient_evidence", None)):
        publication_status = "partial"
        if budget_exceeded_flag:
            publication_path = "budget_timeout"
        elif repair_cnt > 0 and latest_audit and latest_audit.passed:
            publication_path = "recovered_after_repair"
        else:
            publication_path = "partial_gaps"
    else:
        publication_status = "passed"
        publication_path = "recovered_after_repair" if repair_cnt > 0 else "clean_audit"

    if report is not None:
        report.publication_status = publication_status
        report.publication_path = publication_path
        report.stop_reasons = stop_reasons
        report.requested_requirements = [
            r if isinstance(r, RequestedRequirement) else RequestedRequirement(**r)
            for r in req_list
        ]
        report.missing_requirement_traces = missing_traces
        report.conflicting_findings = conflicting_findings

    debug_info["publication_status"] = publication_status
    debug_info["publication_path"] = publication_path
    debug_info["stop_reasons"] = stop_reasons
    debug_info["missing_requirement_traces"] = [t.model_dump() for t in missing_traces]
    debug_info["conflicting_findings"] = conflicting_findings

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

    run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:10]}"
    manifest = RunManifest(
        run_id=run_id,
        started_at=stage_attempts[0].get("started_at", datetime.now(timezone.utc).isoformat()) if stage_attempts else datetime.now(timezone.utc).isoformat(),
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
        wall_time_ms=wall_time_ms,
        stage_work_ms=stage_work_ms,
        stage_attempts=stage_attempts,
        retry_count=int(state.get("retries", state.get("retry_count", 0)) or 0),
        retry_attempts=retry_attempts,
        repair_count=repair_cnt,
        budget_seconds=budget_sec,
        budget_exceeded=budget_exceeded_flag,
        total_elapsed_ms=wall_time_ms,
        fallback_reason=planner_debug.get("fallback_reason") or debug_info.get("fallback_reason"),
        planner_config=planner_debug.get("planner_config") or {},
        schema_validation=planner_debug.get("schema_validation") or {},
        retrieval_trace=trace_objs,
        missing_requirement_traces=missing_traces,
        stop_reasons=stop_reasons,
        publication_status=publication_status,
        publication_path=publication_path,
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
    missing_objs = objectives_without_required_evidence(state) if objectives else []

    if has_enough_global and not missing_objs:
        return "write_report"
    question = state.get("question", "")
    ranked = ranked_metrics(question)
    if (
        has_enough_global and ranked and is_single_paper_lookup(question)
        and re.search(r"\bwhether\b[^?]*\breports?\b[^?]*\blatency\b", question, re.I)
    ):
        table_objectives: dict[tuple[str, str], set[str]] = {}
        for evidence in state.get("evidence_records") or []:
            if (
                evidence.table_id and evidence.source_type == "full_text" and evidence.verdict == "verified"
                and ranked & ranked_metrics(evidence.metric_name or "")
            ):
                table_objectives.setdefault((evidence.paper_id, evidence.table_id), set()).add(evidence.objective_id)
        expected = {obj["objective_id"] if isinstance(obj, dict) else obj.objective_id for obj in objectives}
        if expected and any(expected <= covered for covered in table_objectives.values()):
            # This question is bounded to one study. More papers cannot establish what it reports.
            return "write_report"
    budget = state.get("run_budget") or {}
    mono_start = budget.get("monotonic_started")
    if mono_start is not None and time.monotonic() - float(mono_start) >= settings.RUN_BUDGET_SECONDS:
        return "write_report"
    start = budget.get("started")
    if mono_start is None and start is not None and time.time() - start >= settings.RUN_BUDGET_SECONDS:
        return "write_report"
    if (state.get("vector_store") or state.get("passages")) and missing_evidence_dimensions(state) and not state.get("local_evidence_retry_done"):
        return "retry_existing_evidence"
    retry_attempts = (state.get("debug_info") or {}).get("retry_attempts") or []
    external_attempts = [a for a in retry_attempts if a.get("strategy") == "rewrite_query"]
    if retries > 0 and external_attempts and not external_attempts[-1].get("made_progress"):
        retry_hist = state.get("retry_history") or []
        prev_qs = {
            " ".join(q.casefold().split())
            for r in retry_hist
            for q in (r.get("previous_queries", []) + r.get("rewritten_queries", []))
        }
        gaps = missing_evidence_dimensions(state)
        has_untried_strategy = False
        for obj in objectives:
            oid = obj.get("objective_id") if isinstance(obj, dict) else getattr(obj, "objective_id", None)
            label = obj.get("label") if isinstance(obj, dict) else getattr(obj, "label", "")
            for dim in gaps.get(oid, []):
                focus = DIMENSION_LABELS.get(dim, dim.replace("_", " "))
                if " ".join(f"{label} {focus}".casefold().split()) not in prev_qs:
                    has_untried_strategy = True
                    break
            if has_untried_strategy:
                break
        if not has_untried_strategy:
            return "write_report"
    telemetry = (state.get("debug_info") or {}).get("provider_telemetry") or {}
    request_count = sum(int(value.get("requests", 0)) for value in telemetry.values() if isinstance(value, dict))
    if retries >= max_retries or request_count >= settings.RUN_MAX_PROVIDER_REQUESTS:
        return "write_report"
    return "rewrite_query"


def _build_missing_requirement_traces_and_stop_reasons(
    question: str,
    requested_reqs: list[Any],
    evidence_records: list[EvidenceRecord],
    absence_unverified_records: list[EvidenceRecord],
    retrieval_trace: list[Any],
    retry_attempts: list[dict[str, Any]],
    source_status: dict[str, str],
    local_retry_done: bool,
    retries: int,
    max_retries: int,
    budget_exceeded: bool,
    latest_audit: Optional[AuditResult],
    repair_count: int,
    max_repairs: int,
    report: Optional[ResearchReport] = None,
) -> tuple[list[MissingRequirementTrace], list[str]]:
    """Build end-to-end diagnostic traces explaining missing/unverified requirements and exact stop reasons."""
    traces: list[MissingRequirementTrace] = []
    trace_objs = [t if isinstance(t, CandidateTrace) else CandidateTrace(**t) for t in retrieval_trace]

    retry_outcome = "not_needed"
    if retry_attempts:
        last_att = retry_attempts[-1]
        if last_att.get("strategy") == "existing_index_cached_table" and not local_retry_done:
            retry_outcome = "local_table_retry_attempted"
        elif last_att.get("strategy") == "rewrite_query" and not last_att.get("made_progress"):
            retry_outcome = "no_new_progress_stopped"
        else:
            retry_outcome = f"{last_att.get('strategy', 'retry')}_attempted"
    elif local_retry_done:
        retry_outcome = "local_table_retry_attempted"

    for r_raw in requested_reqs or []:
        req = r_raw if isinstance(r_raw, dict) else r_raw.model_dump()
        req_id = str(req.get("requirement_id") or f"req-{len(traces) + 1}")
        obj_id = str(req.get("objective_id") or "obj-1")
        desc = str(req.get("raw_clause") or req.get("metric") or question)
        kind = str(req.get("kind") or "general")
        meth = (req.get("method") or "").lower()
        ds = (req.get("dataset") or "").lower()
        met = (req.get("metric") or "").lower()

        abs_matches = []
        matched_ev_ids: list[str] = []
        search_pool = list(evidence_records)
        for ev in search_pool:
            if getattr(ev, "missing_evidence_kind", None):
                continue
            ev_blob = " ".join([
                ev.claim_text or "",
                ev.exact_quote or "",
                ev.metric_name or "",
                ev.dataset or "",
                ev.model or "",
                ev.column_header or "",
            ]).lower()
            if kind == "table":
                if ev.table_id or (report and getattr(report, "comparisonTable", None)):
                    matched_ev_ids.append(ev.claim_id)
            elif kind == "runtime":
                if (
                    re.search(r"\b(?:runtime|latency|inference\s+time|\d+(?:\.\d+)?\s*(?:ms|s))\b", ev_blob)
                    and not re.search(r"\b(?:does\s+not\s+report|no\s+per-method\s+runtime)\b", ev_blob)
                    and (not meth or meth in ev_blob)
                    and (not ranked_metrics(question) or re.search(
                        r"\b\d+(?:\.\d+)?\s*(?:ms|s|milliseconds?|seconds?)\b", ev_blob
                    ))
                ):
                    matched_ev_ids.append(ev.claim_id)
            else:
                meth_ok = (not meth) or (meth in ev_blob)
                ds_ok = (not ds) or (ds in ev_blob)
                met_toks = [t for t in re.findall(r"[a-z0-9]+", met) if len(t) >= 2]
                requested_ranked_metrics = ranked_metrics(met)
                met_ok = bool(requested_ranked_metrics & ranked_metrics(ev_blob)) and bool(ev.value) if requested_ranked_metrics else (
                    (not met_toks)
                    or met in ("reported finding", "reported metrics")
                    or any(t in ev_blob for t in met_toks)
                    or bool(ev.value)
                )
                if meth_ok and ds_ok and met_ok:
                    matched_ev_ids.append(ev.claim_id)

        if not matched_ev_ids and report is not None and not evidence_records:
            rep_blob = " ".join([
                report.executiveSummary or "",
                *(p.text for s in (report.findings or []) for p in (s.paragraphs or [])),
            ]).lower()
            meth_ok = (not meth) or (meth in rep_blob)
            ds_ok = (not ds) or (ds in rep_blob)
            if meth_ok and ds_ok and report.cited_references:
                matched_ev_ids.append("report-cited")

        if matched_ev_ids or (kind == "table" and report and getattr(report, "comparisonTable", None)):
            traces.append(MissingRequirementTrace(
                requirement_id=req_id,
                objective_id=obj_id,
                description=desc,
                status="satisfied",
                earliest_failed_stage="none",
                evidence_ids_considered=matched_ev_ids,
                retry_outcome="not_needed",
                terminal_reason="Satisfied by verified evidence.",
                confidence_basis="observed",
                user_facing_gap="",
            ))
            continue

        abs_matches = [
            ar for ar in absence_unverified_records
            if ar.missing_evidence_kind == "verified_absence"
            and (
                kind != "runtime"
                or re.search(r"\b(?:runtime|latency|timing|per-method)\b", ar.claim_text or "", re.I)
            )
            and (
                not met
                or met in ("reported finding", "reported metrics")
                or any(t in (ar.claim_text or "").lower() for t in re.findall(r"[a-z0-9]+", met) if len(t) >= 2)
                or re.search(r"\b(?:does\s+not\s+report|not\s+reported|absent)\b", ar.claim_text or "", re.I)
            )
        ]
        if abs_matches:
            ar = abs_matches[0]
            traces.append(MissingRequirementTrace(
                requirement_id=req_id,
                objective_id=obj_id,
                description=desc,
                status="verified_absence",
                earliest_failed_stage="evidence_extraction",
                evidence_ids_considered=[ar.claim_id],
                retry_outcome=retry_outcome,
                terminal_reason=f"Verified absence in full text: {ar.claim_text[:180]}",
                confidence_basis="observed",
                user_facing_gap=ar.claim_text if ar.table_id else f"The study does not report a value for {desc}.",
            ))
            continue

        unv_matches = [
            ar for ar in absence_unverified_records
            if ar.missing_evidence_kind == "unverified_fetch_or_abstract"
            and (
                not req.get("source_target")
                or any(tok in (ar.claim_text or "").lower() for tok in re.findall(r"[a-z0-9]+", str(req.get("source_target")).lower()) if len(tok) >= 2)
                or len(absence_unverified_records) == 1
            )
        ]
        if unv_matches:
            ar = unv_matches[0]
            traces.append(MissingRequirementTrace(
                requirement_id=req_id,
                objective_id=obj_id,
                description=desc,
                status="unverified",
                earliest_failed_stage="pdf_fetch",
                evidence_ids_considered=[ar.claim_id],
                retry_outcome=retry_outcome,
                terminal_reason=f"Source fetch failed or abstract-only: {ar.claim_text[:180]}",
                confidence_basis="observed",
                user_facing_gap=f"We could not verify a value for {desc} because full text was unavailable.",
            ))
            continue

        acquired_ranked_table = kind == "runtime" and is_single_paper_lookup(question) and any(
            ev.table_id and ev.source_type == "full_text" and ev.verdict == "verified"
            and ranked_metrics(question) & ranked_metrics(ev.metric_name or "")
            for ev in evidence_records
        )
        prov_fail = None if acquired_ranked_table else next(
            (t for t in trace_objs if t.first_lost_stage in ("provider_timeout", "provider_rate_limit", "provider_fetch")), None
        )
        cutoff_fail = None if acquired_ranked_table else next(
            (t for t in trace_objs if t.first_lost_stage == "ranking_cutoff"), None
        )
        if prov_fail is not None:
            traces.append(MissingRequirementTrace(
                requirement_id=req_id,
                objective_id=obj_id,
                description=desc,
                status="missing",
                earliest_failed_stage=prov_fail.first_lost_stage or "provider_timeout",
                evidence_ids_considered=[],
                retry_outcome=retry_outcome,
                terminal_reason=prov_fail.exclusion_reason or f"Provider issue ({prov_fail.provider_issue}).",
                confidence_basis="observed",
                user_facing_gap=f"We could not verify {desc} due to scholarly provider failure ({prov_fail.exclusion_reason}).",
            ))
        elif cutoff_fail is not None:
            traces.append(MissingRequirementTrace(
                requirement_id=req_id,
                objective_id=obj_id,
                description=desc,
                status="missing",
                earliest_failed_stage="ranking_cutoff",
                evidence_ids_considered=[],
                retry_outcome=retry_outcome,
                terminal_reason=cutoff_fail.exclusion_reason or "Candidate dropped at ranking cutoff.",
                confidence_basis="inferred",
                user_facing_gap=f"We could not verify {desc}; relevant candidates may have been dropped by ranking cutoff.",
            ))
        else:
            traces.append(MissingRequirementTrace(
                requirement_id=req_id,
                objective_id=obj_id,
                description=desc,
                status="missing",
                earliest_failed_stage="evidence_verification",
                evidence_ids_considered=[ev.claim_id for ev in evidence_records[:5]],
                retry_outcome=retry_outcome,
                terminal_reason="No retrieved passage provided verified support for this requirement.",
                confidence_basis="observed" if evidence_records else "unknown",
                user_facing_gap=f"We could not verify {desc} in the available retrieved passages.",
            ))

    stop_reasons: list[str] = []
    if budget_exceeded:
        stop_reasons.append("runtime_budget_exceeded")
    for t in trace_objs:
        if t.first_lost_stage in ("provider_timeout", "provider_rate_limit"):
            stop_reasons.append(f"{t.first_lost_stage}:{t.provider}")
    for prov, st in (source_status or {}).items():
        if st in ("TIMEOUT", "RATE_LIMITED", "ERROR"):
            stop_reasons.append(f"source_{st.lower()}:{prov}")
    if local_retry_done:
        stop_reasons.append("local_cached_table_retry_attempted")
    if retry_attempts and any(a.get("strategy") == "rewrite_query" and not a.get("made_progress") for a in retry_attempts):
        stop_reasons.append("retry_stopped_no_new_progress")
    if max_retries > 0 and retries >= max_retries:
        stop_reasons.append("max_retrieval_retries_reached")
    if any(t.status == "verified_absence" for t in traces):
        stop_reasons.append("verified_study_absence_reported")
    if any(t.status == "unverified" for t in traces):
        stop_reasons.append("unverified_source_fetch_or_abstract_only")
    if latest_audit is not None:
        if latest_audit.passed:
            stop_reasons.append("audit_passed_after_repair" if repair_count > 0 else "audit_passed_clean")
        else:
            stop_reasons.append("repair_cap_exhausted_audit_failed" if repair_count >= max_repairs else "final_audit_failed")

    return traces, list(dict.fromkeys(stop_reasons))


def route_after_rewrite(state: ResearchState) -> Literal["retrieve", "write_report"]:
    new_qs = [" ".join(q.casefold().split()) for q in (state.get("sub_queries") or []) if q]
    if not new_qs:
        return "write_report"
    retry_hist = state.get("retry_history") or []
    if len(retry_hist) >= 2:
        prior_sets = {
            tuple(" ".join(q.casefold().split()) for q in (r.get("previous_queries") or []))
            for r in retry_hist[:-1]
        }
        cur_tuple = tuple(new_qs)
        if cur_tuple in prior_sets:
            return "write_report"
    return "retrieve"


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
