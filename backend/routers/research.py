"""FastAPI router for research job management."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from ..config import settings
from ..models.database import ResearchJob, PaperRecord, delete_investigation, get_db
from ..models.schemas import (
    Paper,
    ResearchInvestigation,
    StartResearchRequest,
)
from ..services.research_workflow import job_to_investigation, run_research_pipeline
from ..security import verify_api_key, rate_limit_general, rate_limit_research

router = APIRouter(
    prefix="/api/research",
    tags=["research"],
    dependencies=[Depends(verify_api_key), Depends(rate_limit_general)],
)


# ─── Direct LangGraph Execution Endpoint ──────────────────────────────────────


@router.post("/graph/run", dependencies=[Depends(rate_limit_research)])
async def run_research_via_graph(
    req: StartResearchRequest,
) -> dict[str, Any]:
    """
    Direct invocation of the ResearchLens LangGraph state machine.
    Executes all nodes and conditional loops (retries up to 2 times), returning
    the synthesized academic report, evidence citations, and retry history.
    """
    from ..services.research_graph import research_graph, MAX_RETRIES
    from ..services.paper_retrieval import retrieval_session

    state_input = {
        "question": req.question,
        "depth": req.depth.value,
        "sources": [s.value for s in req.sources],
        "max_retries": getattr(settings, "LANGGRAPH_MAX_RETRIES", MAX_RETRIES),
        "retries": 0,
    }

    with retrieval_session():
        result = await research_graph.ainvoke(state_input)
    if not result.get("allowed", False):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.get("reject_reason", "Invalid research query."),
        )

    rep = result.get("report")
    diag = result.get("diagnostic_counters")
    manifest = result.get("manifest")
    audit_hist = result.get("audit_results") or []
    latest_audit = audit_hist[-1] if audit_hist else None
    cov_map = result.get("coverage_by_objective") or {}
    return {
        "status": result.get("status", "completed"),
        "failure_reason": result.get("failure_reason"),
        "question": req.question,
        "limited_evidence": result.get("limited_evidence", False),
        "retries": result.get("retries", 0),
        "repair_count": result.get("repair_count", 0),
        "retry_history": result.get("retry_history", []),
        "report": rep.model_dump() if rep else None,
        "citations": [c.model_dump() for c in (result.get("citations") or [])],
        "verified_count": len(result.get("verified") or []),
        "rejected_count": len(result.get("rejected") or []),
        "papers_count": len(result.get("ranked_papers") or []),
        "diagnostic_counters": diag.model_dump() if hasattr(diag, "model_dump") else diag,
        "acquisition_records": [r.model_dump() for r in (result.get("acquisition_records") or [])],
        "coverage_by_objective": {
            str(k): v.model_dump() if hasattr(v, "model_dump") else v
            for k, v in cov_map.items()
        },
        "audit_results": latest_audit.model_dump() if hasattr(latest_audit, "model_dump") else latest_audit,
        "manifest": manifest.model_dump() if hasattr(manifest, "model_dump") else manifest,
    }


# ─── Start Research ────────────────────────────────────────────────────────────


@router.post("", response_model=ResearchInvestigation, status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(rate_limit_research)])
async def start_research(
    req: StartResearchRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> ResearchInvestigation:
    """
    Create a new research job and immediately start the pipeline in the background.
    Returns the job record (status=in_progress) straight away.
    """
    # Validate character limit, academic safety, and research scope before starting
    from ..security import validate_research_query
    is_valid, validation_err = validate_research_query(req.question)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=validation_err,
        )

    job_id = f"research-{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc)

    from ..services.research_workflow import _make_pipeline
    pipeline = _make_pipeline()

    job = ResearchJob(
        id=job_id,
        question=req.question,
        depth=req.depth.value,
        sources=json.dumps([s.value for s in req.sources]),
        status="in_progress",
        total_papers=settings.DEPTH_COUNTS.get(req.depth.value, 12),
        created_at=now,
        updated_at=now,
    )
    job.set_pipeline(pipeline)
    db.add(job)
    db.commit()
    db.refresh(job)

    # Schedule the pipeline asynchronously — do NOT await here
    background_tasks.add_task(_run_pipeline_with_new_session, job_id)

    return job_to_investigation(job)


async def _run_pipeline_with_new_session(job_id: str) -> None:
    """Create a fresh DB session for the background task (thread-safety)."""
    from ..models.database import SessionLocal
    db = SessionLocal()
    try:
        await run_research_pipeline(job_id, db)
    finally:
        db.close()


# ─── Get Research Status ───────────────────────────────────────────────────────


@router.get("/{job_id}", response_model=ResearchInvestigation)
async def get_research(
    job_id: str,
    db: Session = Depends(get_db),
) -> ResearchInvestigation:
    job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Research job '{job_id}' not found")
    return job_to_investigation(job)


# ─── List All Research Jobs ────────────────────────────────────────────────────


@router.get("", response_model=list[ResearchInvestigation])
async def list_research(
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[ResearchInvestigation]:
    jobs = (
        db.query(ResearchJob)
        .order_by(ResearchJob.created_at.desc())
        .limit(limit)
        .all()
    )
    return [job_to_investigation(j) for j in jobs]


# ─── Delete Research Job ───────────────────────────────────────────────────────


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_research(
    job_id: str,
    db: Session = Depends(get_db),
) -> Response:
    job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Research job '{job_id}' not found")
    if job.status == "in_progress":
        raise HTTPException(status_code=409, detail="Wait for the investigation to finish before deleting it.")
    delete_investigation(db, job)
    return Response(status_code=204)


# ─── Papers for a Job ─────────────────────────────────────────────────────────


@router.get("/{job_id}/papers", response_model=list[Paper])
async def get_job_papers(
    job_id: str,
    db: Session = Depends(get_db),
) -> list[Paper]:
    job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Research job '{job_id}' not found")

    records = db.query(PaperRecord).filter(PaperRecord.job_id == job_id).all()
    return [record.to_paper() for record in records]


# ─── Evidence for a Job ───────────────────────────────────────────────────────


@router.get("/{job_id}/evidence")
async def get_job_evidence(
    job_id: str,
    db: Session = Depends(get_db),
) -> dict:
    job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Research job '{job_id}' not found")

    report_data = job.get_report()
    citations = []
    if report_data and "findings" in report_data:
        for sec in report_data.get("findings", []):
            for para in sec.get("paragraphs", []):
                for cite in para.get("citations", []):
                    citations.append(cite)

    records = db.query(PaperRecord).filter(PaperRecord.job_id == job_id).all()
    passages = []
    for r in records:
        for p in r.get_passages():
            passages.append({
                "paper_id": r.id.split("::")[-1],
                "paper_title": r.title,
                **p,
            })

    return {
        "job_id": job.id,
        "evidence_items": job.evidence_items,
        "citations": citations,
        "passages": passages,
    }


# ─── Claims for a Job ─────────────────────────────────────────────────────────


@router.get("/{job_id}/claims")
async def get_job_claims(
    job_id: str,
    db: Session = Depends(get_db),
) -> dict:
    job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Research job '{job_id}' not found")

    report_data = job.get_report()
    claims = []
    if report_data and "findings" in report_data:
        for sec in report_data.get("findings", []):
            for para in sec.get("paragraphs", []):
                for cite in para.get("citations", []):
                    claims.append({
                        "badge_number": cite.get("badgeNumber"),
                        "claim": cite.get("claim"),
                        "status": cite.get("status"),
                        "paper_id": cite.get("paperId"),
                        "paper_title": cite.get("paperTitle"),
                        "page": cite.get("page"),
                        "passage": cite.get("passage"),
                    })

    debug_blob = job.get_debug()
    return {
        "job_id": job.id,
        "total_claims": len(claims),
        "verified_claims": job.verified_claims,
        "partially_supported_claims": job.partially_supported_claims,
        "unsupported_claims": job.unsupported_claims,
        "contradicted_claims": job.contradicted_claims,
        "claims": claims,
        "rejected_claims": debug_blob.get("rejected_claims", []),
    }


# ─── Report for a Job ─────────────────────────────────────────────────────────


@router.get("/{job_id}/report")
async def get_job_report(
    job_id: str,
    db: Session = Depends(get_db),
) -> dict:
    job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Research job '{job_id}' not found")

    report_data = job.get_report()
    if not report_data:
        raise HTTPException(status_code=404, detail=f"Report not yet available for job '{job_id}' (status: {job.status})")
    return report_data


# ─── Debug Diagnostics for a Job ──────────────────────────────────────────────


@router.get("/{job_id}/debug")
async def get_job_debug(
    job_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """
    Phase 2 Observability: Returns full diagnostic info for a job including
    queries used, titles retrieved, per-paper passage counts, and stage timing.
    """
    job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail=f"Research job '{job_id}' not found")

    debug_blob = job.get_debug()
    return {
        "job_id": job.id,
        "question": job.question,
        "status": job.status,
        "failure_reason": job.failure_reason,
        # Counts
        "papers_analyzed": job.papers_analyzed,
        "passages_total": job.passages_total,
        "verified_claims": job.verified_claims,
        "partially_supported_claims": job.partially_supported_claims,
        "citation_coverage": job.citation_coverage,
        # Phase 2 fields — from debug_json
        "queries_used": debug_blob.get("queries_used", []),
        "titles_retrieved": debug_blob.get("titles_retrieved", []),
        "top_papers": debug_blob.get("top_papers", []),
        "passages_per_paper": debug_blob.get("passages_per_paper", {}),
        "retrieval_errors": debug_blob.get("retrieval_errors", []),
        # Timing breakdown
        "stage_stats": job.get_stage_stats(),
        # Full raw debug blob for advanced diagnostics
        "debug": debug_blob,
    }


# ─── Direct Compatibility Router (/research) ──────────────────────────────────

direct_router = APIRouter(
    prefix="/research",
    tags=["research-direct"],
    dependencies=[Depends(verify_api_key), Depends(rate_limit_general)],
)
direct_router.add_api_route(
    "", start_research, methods=["POST"], response_model=ResearchInvestigation,
    status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(rate_limit_research)],
)
direct_router.add_api_route("/{job_id}", get_research, methods=["GET"], response_model=ResearchInvestigation)
direct_router.add_api_route("", list_research, methods=["GET"], response_model=list[ResearchInvestigation])
direct_router.add_api_route("/{job_id}", delete_research, methods=["DELETE"], status_code=status.HTTP_204_NO_CONTENT)
direct_router.add_api_route("/{job_id}/papers", get_job_papers, methods=["GET"], response_model=list[Paper])
direct_router.add_api_route("/{job_id}/evidence", get_job_evidence, methods=["GET"])
direct_router.add_api_route("/{job_id}/claims", get_job_claims, methods=["GET"])
direct_router.add_api_route("/{job_id}/report", get_job_report, methods=["GET"])
direct_router.add_api_route("/{job_id}/debug", get_job_debug, methods=["GET"])

