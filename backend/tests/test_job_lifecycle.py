import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.models.database import Base, PaperRecord, ResearchJob, recover_interrupted_jobs
from backend.models.schemas import AuditResult, Paper, ResearchReport
from backend.routers.research import get_research
from backend.services import research_graph, research_workflow


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_startup_recovery_preserves_a_recent_job_from_another_worker(db):
    old = research_workflow.create_research_job(db, "How did the study score?", "Quick", ["arXiv"])
    recent = research_workflow.create_research_job(db, "What did the study find?", "Quick", ["arXiv"], prefix="st")
    old.updated_at = datetime.now(timezone.utc) - timedelta(hours=1)
    db.commit()

    assert recover_interrupted_jobs(db) == 1
    db.commit()
    assert old.status == "failed"
    assert old.get_pipeline()[0]["status"] == "failed"
    assert recent.status == "in_progress"


@pytest.mark.asyncio
async def test_status_read_recovers_a_job_that_expires_after_startup(db):
    job = research_workflow.create_research_job(db, "What did the study find?", "Quick", ["arXiv"])
    job.updated_at = datetime.now(timezone.utc) - timedelta(hours=1)
    db.commit()
    assert (await get_research(job.id, db)).status == "failed"


@pytest.mark.asyncio
async def test_cancelled_worker_persists_a_terminal_status(db, monkeypatch):
    job = research_workflow.create_research_job(db, "What did the study find?", "Quick", ["arXiv"])
    entered = asyncio.Event()

    async def block(*_):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(research_workflow.settings, "USE_LANGGRAPH", True)
    monkeypatch.setattr(research_workflow, "run_langgraph_research_pipeline", block)
    task = asyncio.create_task(research_workflow.run_research_pipeline(job.id, db))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert job.status == "failed"
    assert job.get_pipeline()[0]["status"] == "failed"
    assert "cancelled" in job.failure_reason


@pytest.mark.asyncio
async def test_retrieval_retry_replaces_the_persisted_paper_snapshot(db, monkeypatch):
    job = research_workflow.create_research_job(db, "What did the study find?", "Quick", ["arXiv"])
    first = Paper(id="paper-1", title="Retained study", authors=[], publicationYear=2020,
                  journalConference="", doi="", source="arXiv", abstract="")
    second = first.model_copy(update={"id": "paper-2", "title": "Removed study"})

    async def updates(*args, **kwargs):
        yield {"rerank_fetch": {"ranked_papers": [first, second]}}
        yield {"rerank_fetch": {"ranked_papers": [first]}}
        yield {"publish_telemetry": {"status": "insufficient_evidence"}}

    monkeypatch.setattr(research_graph.research_graph, "astream", updates)
    await research_workflow.run_langgraph_research_pipeline(job.id, db)
    assert [paper.title for paper in db.query(PaperRecord).filter_by(job_id=job.id)] == ["Retained study"]


def test_publication_requires_a_final_audit():
    report = ResearchReport(executiveSummary="An unaudited summary.", methodology="", findings=[], conclusion="")
    blocked = research_graph.publish_telemetry_node({"report": report, "status": "completed"})
    assert blocked["status"] == "generation_error"
    assert blocked["report"] is None
    cleared = research_graph.publish_telemetry_node(
        {"report": report, "status": "completed", "audit_results": [AuditResult(passed=True, supported_claims_count=1)]}
    )
    assert cleared["report"] is not None
