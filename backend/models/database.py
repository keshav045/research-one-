"""
ResearchLens Backend — SQLAlchemy Database Models & Session
Database: SQLite (default) | PostgreSQL (production)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool

from ..config import settings
from .schemas import Paper

logger = logging.getLogger(__name__)


# ─── Engine & Session Factory ─────────────────────────────────────────────────

def _create_database_engine(url: str):
    parsed = make_url(url)
    options = {}
    if parsed.get_backend_name() == "sqlite":
        options["connect_args"] = {"check_same_thread": False}
        if parsed.database in (None, "", ":memory:"):
            options["poolclass"] = StaticPool
    return create_engine(parsed, **options)


engine = _create_database_engine(settings.DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


# ─── ORM Models ───────────────────────────────────────────────────────────────


class ResearchJob(Base):
    """Represents one research investigation."""

    __tablename__ = "research_jobs"

    id = Column(String, primary_key=True)
    question = Column(Text, nullable=False)
    depth = Column(String, nullable=False)           # Quick | Standard | Deep
    sources = Column(Text, nullable=False)            # JSON list of sources
    status = Column(String, nullable=False, default="in_progress")
    anchor_paper_id = Column(String, nullable=True)
    papers_analyzed = Column(Integer, default=0)
    total_papers = Column(Integer, default=0)
    evidence_items = Column(Integer, default=0)
    verified_claims = Column(Integer, default=0)
    partially_supported_claims = Column(Integer, default=0)
    unsupported_claims = Column(Integer, default=0)
    contradicted_claims = Column(Integer, default=0)
    potential_conflicts = Column(Integer, default=0)
    citation_coverage = Column(Float, default=0.0)
    uncited_sentences = Column(Integer, default=0)
    passages_total = Column(Integer, default=0)
    stage_stats_json = Column(Text, default="[]")
    failure_reason = Column(Text, nullable=True)
    debug_json = Column(Text, nullable=True)
    pipeline_json = Column(Text, default="[]")       # JSON pipeline steps
    report_json = Column(Text, nullable=True)        # full JSON report when done
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    def get_sources(self) -> list[str]:
        return json.loads(self.sources)

    def get_pipeline(self) -> list[dict]:
        return json.loads(self.pipeline_json or "[]")

    def set_pipeline(self, steps: list[dict]) -> None:
        self.pipeline_json = json.dumps(steps)

    def get_report(self) -> Optional[dict]:
        return json.loads(self.report_json) if self.report_json else None

    def set_report(self, report: dict) -> None:
        self.report_json = json.dumps(report)

    def get_stage_stats(self) -> list[dict]:
        return json.loads(self.stage_stats_json or "[]")

    def set_stage_stats(self, stats: list[dict]) -> None:
        self.stage_stats_json = json.dumps(stats)

    def get_debug(self) -> dict:
        return json.loads(self.debug_json or "{}")

    def set_debug(self, d: dict) -> None:
        self.debug_json = json.dumps(d)


class PaperRecord(Base):
    """A retrieved academic paper (cached to avoid re-fetching)."""

    __tablename__ = "papers"

    id = Column(String, primary_key=True)           # e.g. arxiv:2306.00978
    job_id = Column(String, nullable=False, index=True)
    title = Column(Text, nullable=False)
    authors_json = Column(Text, nullable=False)     # JSON list
    publication_year = Column(Integer)
    journal_conference = Column(Text)
    doi = Column(Text)
    source = Column(String)                         # arXiv | Semantic Scholar
    abstract = Column(Text)
    pdf_url = Column(Text)
    full_text = Column(Text, nullable=True)         # extracted via PyMuPDF
    passages_json = Column(Text, nullable=True)     # JSON list of PaperPassage
    claims_supported_count = Column(Integer, default=0)
    evidence_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def get_authors(self) -> list[str]:
        if not self.authors_json:
            return []
        try:
            val = json.loads(self.authors_json)
            if isinstance(val, list):
                return [str(x) for x in val]
            return [str(val)]
        except Exception:
            pass
        # Fallback / migration for old str(list) format:
        import ast
        try:
            val = ast.literal_eval(self.authors_json)
            if isinstance(val, (list, tuple)):
                return [str(x) for x in val]
        except Exception:
            pass
        raw = self.authors_json.strip()
        if raw.startswith("[") and raw.endswith("]"):
            raw = raw[1:-1].strip()
        return [item.strip().strip("'\"") for item in raw.split(",") if item.strip()]

    def get_passages(self) -> list[dict]:
        if not self.passages_json:
            return []
        try:
            val = json.loads(self.passages_json)
            if isinstance(val, list):
                return val
        except Exception:
            pass
        # Fallback / migration for old str(list_of_dicts) format:
        import ast
        try:
            val = ast.literal_eval(self.passages_json)
            if isinstance(val, list):
                return val
        except Exception:
            pass
        return []

    def to_paper(self) -> Paper:
        return Paper(
            id=self.id.split("::", 1)[-1],
            title=self.title,
            authors=self.get_authors(),
            publicationYear=self.publication_year or 2024,
            journalConference=self.journal_conference or "",
            doi=self.doi or "",
            source=self.source or "arXiv",
            abstract=self.abstract or "",
            pdfUrl=self.pdf_url,
            claimsSupportedCount=self.claims_supported_count,
            evidenceCount=self.evidence_count,
        )


# ─── Helpers ──────────────────────────────────────────────────────────────────


def create_tables() -> None:
    """Creates database tables with robust writable fallback for cloud hosting."""
    global engine
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as exc:
        logger.warning(
            "Primary %s database table creation failed (%s)",
            engine.url.get_backend_name(),
            type(exc).__name__,
        )
        if engine.url.get_backend_name() == "sqlite":
            import tempfile
            from pathlib import Path
            tmp_db = Path(tempfile.gettempdir()) / "researchlens_st.db"
            fallback_url = f"sqlite:///{tmp_db.resolve().as_posix()}"
            logger.info("Retrying table creation using writable fallback: %s", fallback_url)
            fallback_engine = None
            try:
                fallback_engine = _create_database_engine(fallback_url)
                Base.metadata.create_all(bind=fallback_engine)
                logger.info("Fallback database successfully initialized at %s", fallback_url)
            except Exception as inner_exc:
                logger.warning("File fallback failed, switching to in-memory SQLite: %s", inner_exc)
                if fallback_engine is not None:
                    fallback_engine.dispose()
                fallback_engine = _create_database_engine("sqlite:///:memory:")
                Base.metadata.create_all(bind=fallback_engine)
            engine.dispose()
            engine = fallback_engine
            SessionLocal.configure(bind=engine)
        else:
            raise


def get_db():
    """FastAPI dependency that yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def fail_running_job(db: Session, job_id: str, reason: str, *, updated_before: datetime | None = None) -> bool:
    """Transition a running job and its active steps to a terminal failure."""
    query = db.query(ResearchJob).filter_by(id=job_id, status="in_progress")
    if updated_before is not None:
        query = query.filter(ResearchJob.updated_at < updated_before)
    job = query.populate_existing().first()
    if job is None:
        return False
    pipeline = job.get_pipeline()
    for step in pipeline:
        if step.get("status") == "active":
            step["status"] = "failed"
    return bool(query.update({
        ResearchJob.status: "failed",
        ResearchJob.failure_reason: reason,
        ResearchJob.pipeline_json: json.dumps(pipeline),
        ResearchJob.updated_at: datetime.now(timezone.utc),
    }, synchronize_session="fetch"))


def recover_interrupted_jobs(db: Session, job_id: str | None = None) -> int:
    """Expire jobs whose progress and worker heartbeat have both stopped."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=30)
    expired = db.query(ResearchJob.id).filter(
        ResearchJob.status == "in_progress", ResearchJob.updated_at < cutoff,
    )
    if job_id is not None:
        expired = expired.filter(ResearchJob.id == job_id)
    return sum(
        fail_running_job(db, job_id, "Research worker stopped updating this job. Please retry.", updated_before=cutoff)
        for (job_id,) in expired.all()
    )


def delete_investigation(db: Session, job: ResearchJob) -> None:
    """Delete a finished investigation and its extracted papers together."""
    db.query(PaperRecord).filter_by(job_id=job.id).delete()
    db.delete(job)
    db.commit()
