"""
ResearchLens — Streamlit Community Cloud Edition
=================================================
Self-contained Streamlit application for autonomous academic literature synthesis,
PDF passage extraction, neural NLI claim verification, and citation integrity audits.

Reuses the core async pipeline from backend/services/research_workflow.py without
altering FastAPI or React behavior.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import List

# ── Ensure Project Root is on sys.path ─────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import psutil
import streamlit as st

# ── Defensive Compatibility Patch for torch.accelerator ─────────────────────────
# In torch < 2.6, torch.accelerator does not exist. Transformers 4.49+ calls
# torch.accelerator.current_accelerator() during import, causing an AttributeError.
try:
    import torch
    if not hasattr(torch, "accelerator"):
        class _DummyAccelerator:
            @staticmethod
            def current_accelerator():
                return None
        torch.accelerator = _DummyAccelerator()
except ImportError:
    torch = None  # type: ignore[assignment]

# ── Logging Setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("researchlens.streamlit")

# ── 1. Map st.secrets to os.environ BEFORE importing backend.config ───────────
# This ensures that pydantic-settings picks up Streamlit Cloud secrets on startup.
try:
    if hasattr(st, "secrets"):
        for k, v in st.secrets.items():
            if isinstance(v, (str, int, float, bool)):
                os.environ[k] = str(v)
            elif isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    os.environ[sub_k] = str(sub_v)
except Exception as e:
    logger.debug("st.secrets unavailable or empty: %s", e)

# ── Map LangSmith & LangChain Tracing Secrets ────────────────────────────────
_ls_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
if _ls_key:
    os.environ["LANGSMITH_API_KEY"] = _ls_key
    os.environ["LANGCHAIN_API_KEY"] = _ls_key

_ls_tracing = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2")
if _ls_tracing:
    os.environ["LANGSMITH_TRACING"] = _ls_tracing
    os.environ["LANGCHAIN_TRACING_V2"] = _ls_tracing

_ls_proj = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "researchlens"
os.environ["LANGSMITH_PROJECT"] = _ls_proj
os.environ["LANGCHAIN_PROJECT"] = _ls_proj

# ── 2. Memory & Resource-Conscious Streamlit Cloud Defaults ───────────────────
# Community Cloud provides ~2 CPU cores and ~2.7 GB RAM. We configure:
# - CPU device for PyTorch and NLI
# - Fast startup (lazy model loading on demand)
# - Lightweight DeBERTa-v3-small and BGE-small embeddings
# - Single-threaded PyTorch to prevent CPU thread thrashing and memory bloat
os.environ.setdefault("NLI_DEVICE", "cpu")
os.environ.setdefault("SKIP_MODEL_WARMUP", "true")
os.environ.setdefault("MAX_PDF_WORKERS", "4")
os.environ.setdefault("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
os.environ.setdefault("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
os.environ.setdefault("EMBEDDING_BACKEND", "auto")
os.environ.setdefault("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Pick LLM provider: prioritize OpenAI if configured, otherwise Gemini if real key exists
_openai_key = os.getenv("OPENAI_API_KEY", "")
_gemini_key = os.getenv("GEMINI_API_KEY", "")
if _openai_key and _openai_key.strip() not in ("your_openai_api_key_here", "xxx", ""):
    os.environ.setdefault("LLM_PROVIDER", "openai")
elif _gemini_key and _gemini_key.strip() not in ("your_gemini_api_key_here", "xxx", ""):
    os.environ.setdefault("LLM_PROVIDER", "gemini")
else:
    os.environ.setdefault("LLM_PROVIDER", "openai")

# Writable SQLite DB and Cache path (works locally and in ephemeral cloud container)
import tempfile

def _get_cloud_safe_db_url() -> str:
    custom_url = os.getenv("DATABASE_URL")
    if custom_url:
        return custom_url

    # Check if on Streamlit Cloud or containerized Linux
    is_cloud = bool(
        os.getenv("STREAMLIT_SHARING_MODE")
        or os.getenv("HOSTNAME", "").startswith("streamlit")
        or Path("/mount/src").exists()
    )
    if is_cloud:
        tmp_db = Path(tempfile.gettempdir()) / "researchlens_st.db"
        return f"sqlite:///{tmp_db.resolve().as_posix()}"

    candidate = _PROJECT_ROOT / "researchlens_st.db"
    try:
        test_file = _PROJECT_ROOT / ".perm_check"
        test_file.touch(exist_ok=True)
        test_file.unlink(missing_ok=True)
        return f"sqlite:///{candidate.resolve().as_posix()}"
    except Exception:
        tmp_db = Path(tempfile.gettempdir()) / "researchlens_st.db"
        return f"sqlite:///{tmp_db.resolve().as_posix()}"

os.environ["DATABASE_URL"] = _get_cloud_safe_db_url()

# ── 3. Import Backend Configuration & Database ────────────────────────────────
from backend.config import settings

# Configure PyTorch threads: use os.cpu_count() capped at 2 on Streamlit Cloud, or settings.TORCH_NUM_THREADS
try:
    import torch
    _is_cloud = bool(os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("HOSTNAME", "").startswith("streamlit"))
    _threads = min(os.cpu_count() or 1, 2) if _is_cloud else getattr(settings, "TORCH_NUM_THREADS", 2)
    torch.set_num_threads(max(1, _threads))
except Exception:
    pass
from backend.models.database import PaperRecord, ResearchJob, SessionLocal, create_tables, delete_investigation
from backend.models.schemas import (
    Citation,
    CitationStatus,
    ResearchDepth,
    ResearchInvestigation,
    ResearchSource,
)
from backend.services.research_workflow import (
    _make_pipeline,
    job_to_investigation,
    run_research_pipeline,
)

# Default depth counts and worker limits follow backend.config.settings
settings.MAX_PDF_WORKERS = 4

# ── 4. Concurrency Guard & Model Caching ──────────────────────────────────────
# Guard against concurrent runs: never execute more than one pipeline in memory
_PIPELINE_LOCK = threading.Lock()


@st.cache_resource(show_spinner=False)
def get_cached_embedding_model():
    """Lazy-load the Sentence Transformers embedding model if using local backend."""
    backend_mode = getattr(settings, "EMBEDDING_BACKEND", "auto").lower()
    if backend_mode in ("auto", "openai") and settings.is_openai_configured:
        return None
    from backend.services.embeddings import get_model
    return get_model()


@st.cache_resource(show_spinner=False)
def get_cached_reranker():
    """Lazy-load the Cross-Encoder reranker."""
    from backend.services.ranker import get_reranker
    return get_reranker()


@st.cache_resource(show_spinner=False)
def get_cached_nli_components():
    """Lazy-load the DeBERTa-v3 NLI model on CPU."""
    from backend.services.nli_verifier import get_nli_components
    return get_nli_components()


@st.cache_resource(show_spinner=False)
def init_database() -> bool:
    """Initialize SQLite tables and recover any stale in_progress jobs."""
    create_tables()
    with SessionLocal.begin() as db:
        stale = db.query(ResearchJob).filter(ResearchJob.status == "in_progress").all()
        for job in stale:
            job.status = "failed"
            job.failure_reason = "Application restarted while this job was executing. Please retry."
    return True


# ── 5. Helper Functions ────────────────────────────────────────────────────────

def get_current_memory_mb() -> float:
    """Return process RSS memory usage in MB."""
    try:
        proc = psutil.Process()
        return round(proc.memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return 0.0


def render_verdict_badge(verdict: str) -> str:
    """Return styled HTML badge for NLI verdicts."""
    v = str(verdict).lower()
    if v in ("entails", "verified"):
        return '<span style="background-color:#065F46;color:#D1FAE5;padding:3px 8px;border-radius:12px;font-size:0.75rem;font-weight:600;">ENTAILS</span>'
    elif v in ("neutral", "partially_supported"):
        return '<span style="background-color:#92400E;color:#FEF3C7;padding:3px 8px;border-radius:12px;font-size:0.75rem;font-weight:600;">~ NEUTRAL</span>'
    elif v in ("contradicts", "contradicted"):
        return '<span style="background-color:#991B1B;color:#FEE2E2;padding:3px 8px;border-radius:12px;font-size:0.75rem;font-weight:600;">CONTRADICTS</span>'
    else:
        return '<span style="background-color:#4B5563;color:#F3F4F6;padding:3px 8px;border-radius:12px;font-size:0.75rem;font-weight:600;">? UNSUPPORTED</span>'


def _format_integrity_display(inv: ResearchInvestigation) -> str:
    if inv.report and inv.report.audit_snapshot:
        return inv.report.audit_snapshot.integrity_display
    denom = getattr(inv, "integrity_denominator", 0)
    disp = getattr(inv, "citation_integrity_display", "N/A")
    if denom > 0 or (inv.citation_integrity == 0.0 and disp != "N/A"):
        return disp
    if inv.citation_integrity > 0:
        return f"{inv.citation_integrity}%"
    return disp


def _format_citation_location(c: Citation) -> str:
    src_type = getattr(c, "source_type", "full_text")
    page_num = getattr(c, "page", 0) or 0
    if src_type == "abstract_only" or page_num <= 0:
        return "Abstract (full-text unverified)"
    return f"Page {page_num}"


def load_exported_investigation(raw_payload: Any) -> ResearchInvestigation:
    """
    Backward-compatible loader for saved/older ResearchLens JSON exports.
    Preserves unknown optional fields as None / 'Not extracted' rather than fabricating defaults.
    """
    if isinstance(raw_payload, ResearchInvestigation):
        return raw_payload
    if isinstance(raw_payload, (bytes, bytearray)):
        raw_payload = raw_payload.decode("utf-8")
    if isinstance(raw_payload, str):
        data = json.loads(raw_payload)
    elif isinstance(raw_payload, dict):
        data = dict(raw_payload)
    else:
        raise ValueError("Unsupported investigation export payload type.")

    if isinstance(data.get("investigation"), dict) and "question" not in data:
        data = dict(data["investigation"])

    data.setdefault("id", f"imported-{uuid.uuid4().hex[:8]}")
    data.setdefault("depth", ResearchDepth.STANDARD.value)
    data.setdefault("sources", [ResearchSource.ARXIV.value])
    data.setdefault("status", "completed_with_warnings")
    data.setdefault("createdAt", "")
    data.setdefault("updatedAt", "")
    return ResearchInvestigation.model_validate(data)


def _resolve_publication_meta(inv: ResearchInvestigation) -> tuple[str, str, list[str]]:
    """Resolve publication_status, publication_path, and stop_reasons cleanly; legacy exports yield 'unknown'."""
    rep = inv.report
    man = getattr(inv, "manifest", None)
    dbg = inv.debug if isinstance(getattr(inv, "debug", None), dict) else {}
    pub_status_raw = (
        getattr(rep, "publication_status", None) if rep else None
    ) or (getattr(man, "publication_status", None) if man else None) or dbg.get("publication_status")
    pub_status = str(pub_status_raw).lower() if pub_status_raw else "unknown"
    pub_path = (
        (getattr(rep, "publication_path", None) if rep else None)
        or (getattr(man, "publication_path", None) if man else None)
        or dbg.get("publication_path")
        or "unknown"
    )
    stop_reasons = list(
        (getattr(rep, "stop_reasons", None) if rep else None)
        or (getattr(man, "stop_reasons", None) if man else None)
        or dbg.get("stop_reasons")
        or []
    )
    return pub_status, pub_path, stop_reasons


def build_markdown_report(inv: ResearchInvestigation) -> str:
    """Construct a clean, exportable Markdown document from investigation report."""
    pub_status, pub_path, stop_reasons = _resolve_publication_meta(inv)
    if not inv.report:
        stops = ", ".join(stop_reasons) if stop_reasons else "none recorded"
        return (
            f"# ResearchLens Investigation\n\n"
            f"- **Publication Status**: `{pub_status.upper()}` (`{pub_path}`)\n"
            f"- **Status**: `{inv.status}`\n"
            f"- **Stop Reasons**: `{stops}`\n\n"
            f"**Question:** {inv.question}\n\n"
            f"**Details:** {inv.failure_reason or 'No synthesized report generated.'}"
        )

    rep = inv.report
    ft_share = getattr(inv, "full_text_claim_share", None) or getattr(rep, "full_text_claim_share", None)
    ab_share = getattr(inv, "abstract_claim_share", None) or getattr(rep, "abstract_claim_share", None)
    lines = [
        f"# Research Report: {inv.question}",
        "",
        f"- **Date**: {inv.createdAt[:10] if inv.createdAt else datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
        f"- **Publication Status**: `{pub_status.upper()}` (`{pub_path}`)",
        f"- **Stop Reasons**: `{', '.join(stop_reasons) if stop_reasons else 'none recorded'}`",
        f"- **Status**: `{inv.status.upper()}`",
        f"- **Research Confidence**: `{inv.research_confidence}`",
        f"- **Citation Integrity**: `{_format_integrity_display(inv)}`",
        f"- **Evidence Coverage**: `{inv.evidence_coverage}%`",
        f"- **Papers Analyzed**: {inv.papersAnalyzed}",
    ]
    if ft_share is not None and ab_share is not None:
        lines.append(f"- **Provenance Share**: `{ft_share:.1%} full-text` | `{ab_share:.1%} abstract-only`")
    lines.extend(["", "---", "", "## Executive Summary", "", rep.executiveSummary or "No summary available.", ""])
    if rep.research_coverage:
        lines.extend([rep.research_coverage, ""])
    unresolved_md = [mt for mt in (getattr(rep, "missing_requirement_traces", None) or []) if getattr(mt, "status", "") in ("verified_absence", "unverified", "missing")]
    if unresolved_md:
        lines.extend(["## Missing Requirements & Evidence Gaps", ""])
        for mt in unresolved_md:
            lines.append(f"- **[{mt.status.upper()} | stage={mt.earliest_failed_stage}]** {mt.user_facing_gap or mt.description}")
        lines.append("")
    if getattr(rep, "contradictoryEvidence", "") or getattr(rep, "contradicted_findings", None):
        lines.extend(["## Conflicting Findings", ""])
        if rep.contradictoryEvidence:
            lines.append(rep.contradictoryEvidence)
        for cf in (rep.contradicted_findings or []):
            if cf and cf != rep.contradictoryEvidence:
                lines.append(f"- {cf}")
        lines.append("")
    if any(cov.dimensions for cov in rep.objective_coverage.values()):
        from backend.services.evidence import DIMENSION_LABELS

        lines.extend(["## Required Evidence Coverage", ""])
        for cov in rep.objective_coverage.values():
            entries = [f"{DIMENSION_LABELS.get(dim, dim)} — {value.status}" for dim, value in cov.dimensions.items()]
            if entries:
                lines.append(f"- **{cov.label}** — {', '.join(entries)}")
        lines.append("")

    if rep.comparisonTable:
        lines.extend([
            "## Literature Inventory",
            "",
            "| Paper / Model | Year | Venue | Citations |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for row in rep.comparisonTable:
            p_name = row.title or row.model
            p_year = row.year or "Not extracted"
            p_venue = row.venue or "Not extracted"
            p_cites = row.citationCount or "Not extracted"
            lines.append(
                f"| **{p_name}** | {p_year} | {p_venue} | {p_cites} |"
            )
        lines.append("")

    if getattr(rep, "method_comparison", None):
        lines.extend([
            "## Evidence-Backed Method Comparison",
            "",
            "| Method | Mechanism | Performance | Tools | Failure Modes | Limitations | Benchmark Scope | Provenance | Citations |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for m in rep.method_comparison:
            lim_val = getattr(m, "limitations", "Not established")
            lines.append(
                f"| **{m.method}** | {m.mechanism} | {m.reported_result} | {m.external_tools} | "
                f"{m.failure_modes} | {lim_val} | {m.benchmark} | {m.source_type} | {m.citation_id} |"
            )
        lines.append("")

    if rep.findings:
        lines.append("## Detailed Research Findings")
        lines.append("")
        for sec in rep.findings:
            lines.append(f"### {sec.sectionTitle}")
            for para in sec.paragraphs:
                lines.append(para.text)
                lines.append("")

    if rep.limitations:
        lines.append("## Limitations & Boundary Conditions")
        lines.append("")
        for lim in rep.limitations:
            lines.append(f"- {lim}")
        lines.append("")

    if rep.conclusion:
        lines.append("## Conclusion")
        lines.append("")
        lines.append(rep.conclusion)
        lines.append("")

    cited_refs = getattr(rep, "cited_references", None) or rep.references
    if cited_refs:
        lines.append("## References")
        lines.append("")
        for idx, p in enumerate(cited_refs, 1):
            authors_str = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
            doi_link = f" [DOI](https://doi.org/{p.doi})" if p.doi else ""
            pdf_link = f" [PDF]({p.pdfUrl})" if p.pdfUrl else ""
            lines.append(f"{idx}. **{p.title}** ({p.publicationYear}). {authors_str}. *{p.journalConference or p.source}*.{doi_link}{pdf_link}")
        lines.append("")

    if getattr(rep, "sources_consulted", None):
        lines.append("## Sources Consulted (Background Literature)")
        lines.append("")
        for p in rep.sources_consulted:
            authors_str = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
            lines.append(f"- **{p.title}** ({p.publicationYear}). {authors_str}. *{p.journalConference or p.source}*.")
        lines.append("")

    if getattr(rep, "evidence_appendix", None):
        lines.append("## Evidence Appendix")
        lines.append("")
        lines.append("| ID | Citation | Paper | Location | Verdict | Numerical | Statement |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for entry in rep.evidence_appendix:
            lines.append(
                f"| {entry.claim_id} | {entry.citation} | {entry.paper_title} | {entry.page_or_source} | "
                f"{entry.verdict} | {entry.numerical_check} | {entry.claim} |"
            )
        lines.append("")

    return "\n".join(lines)


def build_html_report(inv: ResearchInvestigation) -> str:
    """Construct a clean, printable HTML document with academic styling for PDF export."""
    question = escape(inv.question)
    if not inv.report:
        return f"<!DOCTYPE html><html><body><h1>{question}</h1><p>Status: {escape(inv.status)}</p></body></html>"

    rep = inv.report

    # Format comparison table if available
    comp_html = ""
    if rep.comparisonTable:
        rows = "".join([
            f"<tr><td><strong>{escape(r.title or r.model)}</strong></td><td>{escape(r.year or 'Not extracted')}</td>"
            f"<td>{escape(r.venue or 'Not extracted')}</td><td>{escape(r.citationCount or 'Not extracted')}</td></tr>"
            for r in rep.comparisonTable
        ])
        comp_html = f"""
        <h2>Methodological Comparison</h2>
        <table border="1" cellpadding="8" cellspacing="0" style="width:100%; border-collapse:collapse; margin-bottom:24px; font-size:0.9rem;">
          <tr style="background:#f1f5f9; text-align:left;">
            <th>Paper / Model</th><th>Year</th><th>Venue</th><th>Citations</th>
          </tr>
          {rows}
        </table>
        """

    # Format findings
    findings_html = ""
    if rep.findings:
        findings_html = "<h2>Detailed Research Findings</h2>"
        for sec in rep.findings:
            findings_html += f"<h3>{escape(sec.sectionTitle)}</h3>"
            for p in sec.paragraphs:
                badges = "".join([
                    f"<span style='background:#065F46;color:#FFF;padding:2px 6px;border-radius:4px;font-size:0.75rem;margin-left:4px;'>"
                    f"{f'[{c.badgeNumber}]' if (getattr(c, 'badgeNumber', 0) or 0) > 0 else '[Unresolved citation]'} {escape(c.paperTitle)}</span>"
                    for c in p.citations
                ])
                findings_html += f"<p>{escape(p.text)} {badges}</p>"

    # Format limitations
    limitations_html = ""
    if rep.limitations:
        lims = "".join(f"<li>{escape(lim)}</li>" for lim in rep.limitations)
        limitations_html = f"<h2>Limitations &amp; Boundary Conditions</h2><ul>{lims}</ul>"

    # Format conclusion
    conclusion_html = ""
    if rep.conclusion:
        conclusion_html = f"<h2>Conclusion</h2><p>{escape(rep.conclusion)}</p>"

    # Format references
    references_html = ""
    if rep.references:
        refs = "".join([
            f"<li><strong>{escape(r.title)}</strong> ({r.publicationYear}). {escape(', '.join(r.authors[:3]))}. "
            f"<em>{escape(r.journalConference or r.source)}</em></li>"
            for r in rep.references
        ])
        references_html = f"<h2>References</h2><ol>{refs}</ol>"

    created = inv.createdAt[:10] if inv.createdAt else datetime.now(timezone.utc).strftime("%Y-%m-%d")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>ResearchLens — {question}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.6;
      max-width: 860px;
      margin: 40px auto;
      padding: 0 24px;
      color: #0f172a;
    }}
    h1 {{ border-bottom: 2px solid #0f172a; padding-bottom: 10px; font-size: 1.8rem; margin-bottom: 12px; }}
    h2 {{ border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; margin-top: 28px; font-size: 1.3rem; color: #1e293b; }}
    h3 {{ margin-top: 18px; font-size: 1.1rem; color: #334155; }}
    p {{ margin: 10px 0; }}
    .meta-box {{
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 12px 18px;
      margin-bottom: 24px;
      font-size: 0.9rem;
      color: #475569;
    }}
    @media print {{
      body {{ max-width: 100%; margin: 0; padding: 12px; }}
    }}
  </style>
</head>
<body>
  <h1>{question}</h1>
  <div class="meta-box">
    <strong>Date:</strong> {escape(created)} &nbsp;|&nbsp;
    <strong>Publication Status:</strong> {escape(_resolve_publication_meta(inv)[0].upper())} ({escape(_resolve_publication_meta(inv)[1])}) &nbsp;|&nbsp;
    <strong>Confidence:</strong> {escape(inv.research_confidence)} &nbsp;|&nbsp;
    <strong>Citation Integrity:</strong> {escape(_format_integrity_display(inv))} &nbsp;|&nbsp;
    <strong>Papers Analyzed:</strong> {inv.papersAnalyzed}
    <br/><strong>Stop Reason(s):</strong> {escape(', '.join(_resolve_publication_meta(inv)[2]) if _resolve_publication_meta(inv)[2] else 'none recorded')}
  </div>
  <h2>Executive Summary</h2>
  <p>{escape(rep.executiveSummary)}</p>
  {comp_html}
  {findings_html}
  {limitations_html}
  {conclusion_html}
  {references_html}
</body>
</html>"""


from backend.services.pdf_report import build_pdf_report  # noqa: E402


# ── 6. Robust Pipeline Execution Thread ───────────────────────────────────────
# Streamlit Execution Strategy:
# - Streamlit script reruns from top-to-bottom on any widget change.
# - Running heavy async AI pipelines directly on Streamlit's main script thread
#   freezes the browser websocket and risks rerun interruptions.
# - Running the pipeline in a background thread protected by _PIPELINE_LOCK allows:
#   1. Clean async execution of run_research_pipeline in a dedicated event loop.
#   2. Main thread polls SQLite state using st.status and a 0.8s sleep,
#      reflecting pipeline steps live to the user.
#   3. If the pipeline encounters an error or triggers the evidence gate,
#      the exact status and failure reason are preserved and shown honestly.
def _run_pipeline_worker(job_id: str) -> None:
    """Worker function executed in background thread."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    db = SessionLocal()
    try:
        logger.info("[Streamlit Worker] Starting job %s", job_id)
        loop.run_until_complete(run_research_pipeline(job_id, db))
        logger.info("[Streamlit Worker] Finished job %s", job_id)
    except Exception as exc:
        logger.exception("[Streamlit Worker] Pipeline failed for job %s: %s", job_id, exc)
        db.rollback()
        job = db.query(ResearchJob).filter(ResearchJob.id == job_id).first()
        if job:
            job.status = "failed"
            job.failure_reason = f"Unhandled error: {exc}"
            db.commit()
    finally:
        db.close()
        loop.close()


# ── 7. Page Setup & Sidebar ───────────────────────────────────────────────────

st.set_page_config(
    page_title="ResearchLens - Autonomous Academic Synthesis",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    init_database()
except Exception:
    logger.exception("Database initialization failed")
    st.error("ResearchLens could not initialize its database.")
    st.stop()

# Custom Styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 8px;
        min-height: 84px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.72rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
        font-weight: 600;
    }
    .metric-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        width: fit-content;
        line-height: 1.3;
    }
    .badge-status-completed {
        background-color: rgba(16, 185, 129, 0.2);
        color: #34D399;
        border: 1px solid #059669;
    }
    .badge-status-completed_with_warnings {
        background-color: rgba(245, 158, 11, 0.2);
        color: #FBBF24;
        border: 1px solid #D97706;
    }
    .badge-status-insufficient_evidence, .badge-status-failed {
        background-color: rgba(239, 68, 68, 0.2);
        color: #F87171;
        border: 1px solid #DC2626;
    }
    .badge-status-in_progress {
        background-color: rgba(59, 130, 246, 0.2);
        color: #60A5FA;
        border: 1px solid #2563EB;
    }
    .badge-conf-high {
        background-color: rgba(16, 185, 129, 0.2);
        color: #34D399;
        border: 1px solid #059669;
    }
    .badge-conf-medium {
        background-color: rgba(245, 158, 11, 0.2);
        color: #FBBF24;
        border: 1px solid #D97706;
    }
    .badge-conf-low {
        background-color: rgba(239, 68, 68, 0.2);
        color: #F87171;
        border: 1px solid #DC2626;
    }
    .badge-conf-none {
        background-color: rgba(107, 114, 128, 0.2);
        color: #9CA3AF;
        border: 1px solid #4B5563;
    }
    .stProgress > div > div > div > div {
        background-color: #2563EB;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Authentication Gate (Production Security) ─────────────────────────────────
# When STREAMLIT_PASSWORD or APP_PASSWORD is set in st.secrets or environment,
# require password verification before exposing investigation interface.
_app_password = os.getenv("STREAMLIT_PASSWORD") or os.getenv("APP_PASSWORD")
try:
    if not _app_password and hasattr(st, "secrets") and "STREAMLIT_PASSWORD" in st.secrets:
        _app_password = str(st.secrets["STREAMLIT_PASSWORD"])
except Exception:
    pass

if _app_password and _app_password.strip():
    import secrets as _secrets
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title("ResearchLens Access Control")
        st.markdown("Please enter the security access token or password to enter the research workspace.")
        pwd_input = st.text_input("Access Password", type="password", key="auth_password_input")
        if st.button("Authenticate", type="primary"):
            if _secrets.compare_digest(pwd_input.strip(), _app_password.strip()):
                st.session_state["authenticated"] = True
                st.success("Authentication successful.")
                st.rerun()
            else:
                st.error("Invalid password. Access denied.")
        st.stop()

# ── Sidebar Controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("ResearchLens")
    st.caption("Autonomous Academic Research Synthesis")
    st.divider()

    st.subheader("Investigation Parameters")
    depth_choice = st.radio(
        "Research Depth",
        options=["Quick", "Standard", "Deep"],
        index=0,
        help=f"Quick analyzes up to {settings.DEPTH_COUNTS.get('Quick', 6)} papers, Standard up to {settings.DEPTH_COUNTS.get('Standard', 12)}, Deep up to {settings.DEPTH_COUNTS.get('Deep', 24)}.",
    )

    sources_selected = st.multiselect(
        "Academic Sources",
        options=["arXiv", "Semantic Scholar", "OpenAlex"],
        default=["arXiv", "Semantic Scholar", "OpenAlex"],
        help="Select academic repositories for concurrent paper retrieval.",
    )

    st.divider()

    # Read-only active system configuration
    st.subheader("Engine Configuration")
    active_provider = settings.LLM_PROVIDER.title()
    active_model = settings.GEMINI_MODEL if settings.LLM_PROVIDER.lower() == "gemini" else settings.OPENAI_MODEL
    llm_ready = settings.is_llm_configured

    st.markdown(f"**LLM Provider:** `{active_provider}` ({active_model})")
    if llm_ready:
        st.markdown("**LLM Status:** `Ready`")
    else:
        st.markdown("**LLM Status:** `Missing API Key`")

    active_emb_backend = getattr(settings, "EMBEDDING_BACKEND", "auto").lower()
    is_openai_emb = active_emb_backend in ("auto", "openai") and settings.is_openai_configured
    emb_display = "text-embedding-3-small (OpenAI)" if is_openai_emb else f"{settings.EMBEDDING_MODEL.split('/')[-1]} (Local CPU)"

    st.markdown(f"**NLI Model:** `{settings.NLI_MODEL.split('/')[-1]}`")
    st.markdown(f"**Embedding:** `{emb_display}`")
    st.markdown(f"**Inference Device:** `{settings.NLI_DEVICE.upper()}`")
    st.markdown("**Orchestration:** `LangGraph State Machine (Self-Correcting Loop)`")

    is_ls_active = bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")) and (
        os.getenv("LANGSMITH_TRACING", "").lower() in ("true", "1")
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() in ("true", "1")
    )
    if is_ls_active:
        ls_p = os.getenv("LANGSMITH_PROJECT", "researchlens")
        st.markdown(
            f"**LangSmith Tracing:** `Enabled` ([Dashboard ↗](https://smith.langchain.com))<br>"
            f"<span style='font-size:0.78rem;color:#94A3B8;'>Project: <code>{ls_p}</code></span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("**LangSmith Tracing:** `Disabled`")

    # Memory Usage Telemetry
    mem_mb = get_current_memory_mb()
    mem_color_hex = "#34D399" if mem_mb < 1800 else ("#FBBF24" if mem_mb < 2400 else "#F87171")
    st.markdown(
        f"**Process RAM:** <span style='color:{mem_color_hex};font-weight:600;'>{mem_mb:.1f} MB / 2700 MB</span>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.info(
        "**Notice:** Storage on Streamlit Community Cloud is ephemeral. Investigation history may be reset when the container hibernates."
    )


# ── 8. Main Application Interface ─────────────────────────────────────────────

# Navigation Tabs
tab_research, tab_history = st.tabs([
    "Research Workspace",
    "Investigation History",
])

with tab_research:
    st.header("Autonomous Academic Literature Synthesis")
    st.markdown(
        "Enter a research inquiry. ResearchLens retrieves open-access peer-reviewed papers, extracts verbatim passages from PDFs, "
        "validates factual assertions with cross-encoder NLI, and generates a cited academic synthesis."
    )

    # Question Input
    default_question = (
        "Compare ReAct (Reasoning + Acting), chain-of-thought prompting, and tool-augmented language models "
        "across reported benchmarks with attention to performance and failure modes."
    )
    question_input = st.text_area(
        "Research Question",
        value=st.session_state.get("prefill_question", default_question),
        height=90,
        max_chars=500,
        placeholder="e.g. Compare ReAct (Reasoning + Acting), Chain-of-Thought prompting, and tool-augmented LLMs",
        help="Be as specific as possible (10 to 500 characters). Mentioning key technical concepts, architectures, or domains yields better candidate retrieval.",
    )

    col_btn, col_clear = st.columns([3, 1])
    with col_btn:
        run_disabled = _PIPELINE_LOCK.locked()
        run_clicked = st.button(
            "Run Research Investigation",
            type="primary",
            use_container_width=True,
            disabled=run_disabled,
        )
    with col_clear:
        if st.button("Clear / Reset", use_container_width=True):
            st.session_state.pop("current_job_id", None)
            st.session_state.pop("loaded_export_investigation", None)
            st.session_state.pop("prefill_question", None)
            st.rerun()

    with st.expander("Open Saved Investigation Export (.json)", expanded=False):
        uploaded_export = st.file_uploader(
            "Load an exported ResearchLens JSON file (including older exports) to inspect and download reports:",
            type=["json"],
            key="open_saved_export_json",
        )
        if uploaded_export is not None:
            try:
                loaded_export = load_exported_investigation(uploaded_export.getvalue())
                st.session_state["loaded_export_investigation"] = loaded_export.model_dump()
                st.session_state.pop("current_job_id", None)
                st.success(f"Loaded investigation export '{loaded_export.id}'.")
            except Exception as exc:
                st.error(f"Could not parse exported investigation JSON: {exc}")

    # ── Pipeline Execution Flow ───────────────────────────────────────────────
    if run_clicked:
        from backend.security import validate_research_query
        is_valid, validation_err = validate_research_query(question_input)
        if not is_valid:
            st.error(f"❌ {validation_err}")
            st.info("💡 **Tip:** ResearchLens is designed to analyze academic papers, scientific methodologies, algorithms, and literature reviews. Please ask a research-oriented question (e.g., *'What is the architecture of Transformer models?'* or *'Compare ReAct, Chain-of-Thought, and Tool-Augmented LLMs'*).")
            st.stop()

        if not settings.is_llm_configured:
            st.error(
                f"No API key configured for {settings.LLM_PROVIDER.title()}. "
                f"Please add GEMINI_API_KEY or OPENAI_API_KEY in `.streamlit/secrets.toml` or environment variables."
            )
            st.stop()

        if not sources_selected:
            st.error("Please select at least one academic source in the sidebar.")
            st.stop()

        if _PIPELINE_LOCK.locked():
            st.warning("Another research investigation is currently executing in memory. Please wait for it to complete.")
            st.stop()

        # Create new ResearchJob row in SQLite
        new_job_id = f"st-{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc)
        pipeline_defs = _make_pipeline()

        db_init = SessionLocal()
        try:
            job_obj = ResearchJob(
                id=new_job_id,
                question=question_input.strip(),
                depth=depth_choice,
                sources=json.dumps(sources_selected),
                status="in_progress",
                total_papers=settings.DEPTH_COUNTS.get(depth_choice, 6),
                created_at=now,
                updated_at=now,
            )
            job_obj.set_pipeline(pipeline_defs)
            db_init.add(job_obj)
            db_init.commit()
        finally:
            db_init.close()

        # Warm up cached models lazily before thread dispatch
        with st.spinner("Preparing ML components (embeddings, reranker, NLI)..."):
            active_emb_backend = getattr(settings, "EMBEDDING_BACKEND", "auto").lower()
            if not (active_emb_backend in ("auto", "openai") and settings.is_openai_configured):
                get_cached_embedding_model()
            get_cached_reranker()
            get_cached_nli_components()

        # Launch worker thread with concurrency lock
        def _guarded_worker():
            with _PIPELINE_LOCK:
                _run_pipeline_worker(new_job_id)

        worker_thread = threading.Thread(target=_guarded_worker, daemon=True)
        worker_thread.start()

        # Poll status with st.status
        with st.status("Conducting Autonomous Research Investigation...", expanded=True) as status_box:
            step_container = st.empty()
            progress_bar = st.progress(0.0)

            total_steps = len(pipeline_defs)
            start_poll_time = time.time()

            while True:
                time.sleep(0.25)

                db_poll = SessionLocal()
                try:
                    current_job = db_poll.query(ResearchJob).filter(ResearchJob.id == new_job_id).first()
                    if not current_job:
                        break

                    current_pipeline = current_job.get_pipeline()
                    current_status = current_job.status
                    current_stats = current_job.get_stage_stats()
                finally:
                    db_poll.close()

                # Calculate progress and format step UI
                completed_count = sum(1 for s in current_pipeline if s.get("status") == "completed")
                active_step = next((s for s in current_pipeline if s.get("status") == "active"), None)

                progress_val = min(1.0, (completed_count + (0.5 if active_step else 0.0)) / total_steps)
                progress_bar.progress(progress_val)

                # Format step progress view
                lines = []
                for s in current_pipeline:
                    s_id = s.get("id")
                    s_name = s.get("name")
                    s_status = s.get("status")
                    s_desc = s.get("description", "")

                    if s_status == "completed":
                        lines.append(f"[Completed] **{s_name}**")
                    elif s_status == "active":
                        lines.append(f"[In Progress] **{s_name}**: *{s_desc}*")
                    elif s_status == "failed":
                        lines.append(f"[Failed] **{s_name}**")
                    else:
                        lines.append(f"[Pending] **{s_name}**")

                step_container.markdown("\n\n".join(lines))

                # Check completion conditions
                if current_status in ("completed", "completed_with_warnings"):
                    dur = int(time.time() - start_poll_time)
                    status_box.update(
                        label=f"Research Investigation Completed in {dur}s!",
                        state="complete",
                        expanded=False,
                    )
                    st.session_state["current_job_id"] = new_job_id
                    break
                elif current_status == "insufficient_evidence":
                    status_box.update(
                        label="Investigation Completed: Insufficient Corroborating Evidence",
                        state="error",
                        expanded=True,
                    )
                    st.session_state["current_job_id"] = new_job_id
                    break
                elif current_status in ("failed", "generation_error"):
                    fail_msg = current_job.failure_reason or current_job.error_message or "Unknown failure"
                    status_box.update(
                        label=f"Pipeline Execution Failed: {fail_msg}",
                        state="error",
                        expanded=True,
                    )
                    st.session_state["current_job_id"] = new_job_id
                    break

                # Safety check if thread finished or died with any non-handled status
                if not worker_thread.is_alive():
                    status_box.update(
                        label=f"Investigation Finished ({current_status})",
                        state="complete" if current_status in ("completed", "completed_with_warnings") else "error",
                        expanded=True,
                    )
                    st.session_state["current_job_id"] = new_job_id
                    break

        st.rerun()

    # ── Display Active Investigation Results ──────────────────────────────────
    active_job_id = st.session_state.get("current_job_id")
    loaded_export_data = st.session_state.get("loaded_export_investigation")
    if active_job_id or loaded_export_data:
        investigation = None
        if loaded_export_data and not active_job_id:
            try:
                investigation = load_exported_investigation(loaded_export_data)
            except Exception:
                investigation = None
        else:
            db_view = SessionLocal()
            job_record = None
            try:
                job_record = db_view.query(ResearchJob).filter(ResearchJob.id == active_job_id).first()
                if job_record:
                    investigation = job_to_investigation(job_record)
                else:
                    investigation = None
            finally:
                db_view.close()

        if not investigation:
            st.error(f"Investigation record '{active_job_id or 'uploaded export'}' could not be loaded.")
        else:
            st.divider()

            # Investigation Header Banner
            def _status_badge_info(status: str) -> tuple[str, str]:
                s = (status or "").lower()
                mapping = {
                    "completed": ("COMPLETED", "badge-status-completed"),
                    "completed_with_warnings": ("VERIFIED (WARNS)", "badge-status-completed_with_warnings"),
                    "insufficient_evidence": ("INSUFFICIENT", "badge-status-insufficient_evidence"),
                    "generation_error": ("GEN ERROR", "badge-status-failed"),
                    "failed": ("FAILED", "badge-status-failed"),
                    "in_progress": ("IN PROGRESS", "badge-status-in_progress"),
                }
                return mapping.get(s, (status.upper().replace("_", " "), "badge-status-in_progress"))

            def _conf_badge_info(conf: str) -> tuple[str, str]:
                c = (conf or "NONE").upper()
                mapping = {
                    "HIGH": ("HIGH", "badge-conf-high"),
                    "MEDIUM": ("MEDIUM", "badge-conf-medium"),
                    "LOW": ("LOW", "badge-conf-low"),
                    "NONE": ("NONE", "badge-conf-none"),
                }
                return mapping.get(c, (c, "badge-conf-none"))

            status_text, status_cls = _status_badge_info(investigation.status)
            conf_text, conf_cls = _conf_badge_info(investigation.research_confidence)
            pub_status_ui, pub_path_ui, stop_reasons_ui = _resolve_publication_meta(investigation)

            st.markdown(f"### Investigation: *{investigation.question}*")
            st.caption(
                f"**Publication Status:** `{pub_status_ui.upper()}` (`{pub_path_ui}`) · "
                f"**Stop Reason(s):** `{', '.join(stop_reasons_ui) if stop_reasons_ui else 'none recorded'}`"
            )

            # Metrics Row
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Status</div><div><span class="metric-badge {status_cls}">{status_text}</span></div></div>',
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Confidence</div><div><span class="metric-badge {conf_cls}">{conf_text}</span></div></div>',
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Citation Integrity</div><div class="metric-value">{escape(_format_integrity_display(investigation))}</div></div>',
                    unsafe_allow_html=True,
                )
            with m4:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Verified Claims</div><div class="metric-value">{investigation.verifiedClaims} <span style="font-size:0.95rem;color:#94A3B8;font-weight:400;margin-left:4px;">/ {investigation.evidenceItems}</span></div></div>',
                    unsafe_allow_html=True,
                )
            with m5:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Papers / Passages</div><div class="metric-value">{investigation.papersAnalyzed} <span style="font-size:0.95rem;color:#94A3B8;font-weight:400;margin-left:4px;">/ {investigation.passages_total}</span></div></div>',
                    unsafe_allow_html=True,
                )

            # Secondary Coverage & Depth Indicators (Phase C)
            sub_metrics = []
            ev_papers_val = getattr(investigation, "evidence_bearing_papers", None)
            rel_val = getattr(investigation, "relevant_papers", None)
            depth_val = getattr(investigation, "research_depth", None)
            cov_val = getattr(investigation, "evidence_coverage", None)
            conc_cov = getattr(investigation, "concept_coverage", {}) or {}

            if ev_papers_val is not None:
                sub_metrics.append(f"**Evidence-Bearing Papers:** {ev_papers_val}")
            if rel_val is not None:
                sub_metrics.append(f"**Relevant Papers Screened:** {rel_val}")
            if conc_cov:
                found_conc = sum(1 for v in conc_cov.values() if v == "VERIFIED")
                sub_metrics.append(f"**Concept Coverage:** {found_conc}/{len(conc_cov)}")
            if depth_val is not None:
                sub_metrics.append(f"**Research Depth:** {depth_val}%")
            if cov_val is not None:
                sub_metrics.append(f"**Evidence Coverage:** {cov_val}% (of candidate assertions)")
            if sub_metrics:
                st.caption(" · ".join(sub_metrics))

            # Warning / Failure notice if applicable
            if investigation.failure_reason:
                st.warning(f"**Investigation Finding / Reason:** {investigation.failure_reason}")

            # Network / Provider warning notices
            retrieval_errs = investigation.debug.get("retrieval_errors") if investigation.debug else []
            llm_warns = investigation.debug.get("llm_warnings") if investigation.debug else []
            rep_warns = getattr(investigation.report, "retrieval_warnings", []) if investigation.report else []
            combined_warns = list(dict.fromkeys([*(llm_warns or []), *(rep_warns or [])]))
            if combined_warns:
                st.warning(f"**Provider / Synthesis Warning:** {'; '.join(combined_warns)}")
            if retrieval_errs:
                st.info(f"**Scholarly API Note:** {'; '.join(retrieval_errs)}")

            # ── Detailed Result Tabs ──────────────────────────────────────────
            res_tab_report, res_tab_audit, res_tab_papers, res_tab_diag = st.tabs([
                "Synthesized Report",
                "Citation & Claim Audit",
                "Ingested Papers & Passages",
                "Pipeline Diagnostics",
            ])

            # Tab 1: Synthesized Report
            with res_tab_report:
                if investigation.report:
                    rep = investigation.report

                    # Download Action Bar (Top) with caching per job id and updatedAt
                    export_cache_key = f"export_{investigation.id}_{investigation.updatedAt or ''}"
                    if export_cache_key in st.session_state:
                        cached_exp = st.session_state[export_cache_key]
                        pdf_report = cached_exp["pdf"]
                        md_report = cached_exp["md"]
                        html_report = cached_exp["html"]
                        json_investigation = cached_exp["json"]
                    else:
                        pdf_report = build_pdf_report(investigation)
                        md_report = build_markdown_report(investigation)
                        html_report = build_html_report(investigation)
                        json_investigation = json.dumps(investigation.model_dump(), indent=2)
                        st.session_state[export_cache_key] = {
                            "pdf": pdf_report,
                            "md": md_report,
                            "html": html_report,
                            "json": json_investigation,
                        }

                    top_d1, top_d2, top_d3, top_d4 = st.columns(4)
                    with top_d1:
                        st.download_button(
                            label="Download PDF (.pdf)",
                            data=pdf_report,
                            file_name=f"research_report_{investigation.id}.pdf",
                            mime="application/pdf",
                            key="dl_top_pdf",
                            use_container_width=True,
                        )
                    with top_d2:
                        st.download_button(
                            label="Download Markdown (.md)",
                            data=md_report,
                            file_name=f"research_report_{investigation.id}.md",
                            mime="text/markdown",
                            key="dl_top_md",
                            use_container_width=True,
                        )
                    with top_d3:
                        st.download_button(
                            label="Download HTML (.html)",
                            data=html_report,
                            file_name=f"research_report_{investigation.id}.html",
                            mime="text/html",
                            key="dl_top_html",
                            use_container_width=True,
                        )
                    with top_d4:
                        st.download_button(
                            label="Download JSON (.json)",
                            data=json_investigation,
                            file_name=f"investigation_{investigation.id}.json",
                            mime="application/json",
                            key="dl_top_json",
                            use_container_width=True,
                        )

                    st.divider()

                    # Executive Summary
                    st.subheader("Executive Summary")
                    st.markdown(rep.executiveSummary)
                    if rep.research_coverage:
                        st.caption(rep.research_coverage)
                    if any(cov.dimensions for cov in rep.objective_coverage.values()):
                        from backend.services.evidence import DIMENSION_LABELS

                        st.subheader("Required Evidence Coverage")
                        st.dataframe([
                            {"Objective": cov.label, "Dimension": DIMENSION_LABELS.get(dim, dim), "Status": value.status}
                            for cov in rep.objective_coverage.values() for dim, value in cov.dimensions.items()
                        ], use_container_width=True)

                    # Literature Inventory & Evidence-Backed Method Comparison
                    if rep.comparisonTable:
                        st.subheader("Literature Inventory")
                        table_data = []
                        for row in rep.comparisonTable:
                            table_data.append({
                                "Paper / Model": row.title or row.model,
                                "Year": row.year or "Not extracted",
                                "Venue": row.venue or "Not extracted",
                                "Citations": row.citationCount or "—",
                            })
                        st.dataframe(table_data, use_container_width=True)

                    if getattr(rep, "method_comparison", None):
                        st.subheader("Evidence-Backed Method Comparison")
                        mc_rows = [
                            {
                                "Method / Objective": m.method,
                                "Mechanism": m.mechanism,
                                "Reported Performance": m.reported_result,
                                "External Tools": m.external_tools,
                                "Failure Modes": m.failure_modes,
                                "Benchmark Scope": m.benchmark,
                                "Limitations": getattr(m, "limitations", "Not established"),
                                "Source Type": m.source_type,
                                "Citations": m.citation_id,
                            }
                            for m in rep.method_comparison
                        ]
                        st.dataframe(mc_rows, use_container_width=True)

                    # Findings Sections
                    if rep.findings:
                        st.subheader("Detailed Findings")
                        for sec in rep.findings:
                            with st.expander(sec.sectionTitle, expanded=True):
                                for p_idx, para in enumerate(sec.paragraphs):
                                    st.markdown(para.text)
                                    if para.citations:
                                        cite_badges = []
                                        for c in para.citations:
                                            badge_color = "#065F46" if c.status == CitationStatus.VERIFIED else "#92400E"
                                            b_lbl = f"[{c.badgeNumber}]" if (getattr(c, "badgeNumber", 0) or 0) > 0 else "[Unresolved citation]"
                                            cite_badges.append(
                                                f"<span style='background-color:{badge_color};color:#FFF;padding:2px 6px;border-radius:4px;font-size:0.75rem;'>"
                                                f"{b_lbl} {escape(c.paperTitle)} ({escape(_format_citation_location(c))})</span>"
                                            )
                                        st.markdown(" ".join(cite_badges), unsafe_allow_html=True)

                    # Limitations & Conclusion
                    if rep.limitations:
                        st.subheader("Limitations")
                        for lim in rep.limitations:
                            st.markdown(f"- {lim}")

                    if rep.conclusion:
                        st.subheader("Conclusion")
                        st.markdown(rep.conclusion)

                    # References vs Sources Consulted
                    cited_refs = getattr(rep, "cited_references", None) or rep.references
                    if cited_refs:
                        st.subheader("References (Cited)")
                        for idx, ref in enumerate(cited_refs, 1):
                            authors_fmt = ", ".join(ref.authors[:3]) + (" et al." if len(ref.authors) > 3 else "")
                            ext_link = ref.pdfUrl or (f"https://doi.org/{ref.doi}" if ref.doi else "")
                            link_md = f" [[Link]({ext_link})]" if ext_link else ""
                            st.markdown(
                                f"{idx}. **{ref.title}** ({ref.publicationYear}). {authors_fmt}. *{ref.journalConference or ref.source}*.{link_md}"
                            )

                    if getattr(rep, "sources_consulted", None):
                        with st.expander(f"Sources Consulted ({len(rep.sources_consulted)} uncited background papers)", expanded=False):
                            for ref in rep.sources_consulted:
                                authors_fmt = ", ".join(ref.authors[:3]) + (" et al." if len(ref.authors) > 3 else "")
                                st.markdown(f"- **{ref.title}** ({ref.publicationYear}). {authors_fmt}. *{ref.journalConference or ref.source}*.")

                    if getattr(rep, "evidence_appendix", None):
                        with st.expander(f"Evidence Appendix ({len(rep.evidence_appendix)} traceable claims)", expanded=False):
                            st.dataframe([e.model_dump() for e in rep.evidence_appendix], use_container_width=True)

                    # Downloads
                    st.divider()
                    st.subheader("Export & Download Report")
                    down_col1, down_col2, down_col3, down_col4 = st.columns(4)
                    with down_col1:
                        st.download_button(
                            label="Download PDF (.pdf)",
                            data=pdf_report,
                            file_name=f"research_report_{investigation.id}.pdf",
                            mime="application/pdf",
                            key="dl_bot_pdf",
                            use_container_width=True,
                        )
                    with down_col2:
                        st.download_button(
                            label="Download Markdown (.md)",
                            data=md_report,
                            file_name=f"research_report_{investigation.id}.md",
                            mime="text/markdown",
                            key="dl_bot_md",
                            use_container_width=True,
                        )
                    with down_col3:
                        st.download_button(
                            label="Download HTML (.html)",
                            data=html_report,
                            file_name=f"research_report_{investigation.id}.html",
                            mime="text/html",
                            key="dl_bot_html",
                            use_container_width=True,
                        )
                    with down_col4:
                        st.download_button(
                            label="Download JSON (.json)",
                            data=json_investigation,
                            file_name=f"investigation_{investigation.id}.json",
                            mime="application/json",
                            key="dl_bot_json",
                            use_container_width=True,
                        )
                else:
                    st.info("No synthesized report was generated for this investigation.")

            # Tab 2: Citation & Claim Audit
            with res_tab_audit:
                st.subheader("Neural NLI Claim Verification Audit")
                st.markdown(
                    "Every factual claim is evaluated against source paper passages using **DeBERTa-v3** cross-encoder NLI. "
                    "Claims that fail empirical corroboration are strictly marked as unsupported or filtered."
                )

                # Collect citations across report
                all_citations: List[Citation] = []
                if investigation.report and investigation.report.findings:
                    for sec in investigation.report.findings:
                        for p in sec.paragraphs:
                            all_citations.extend(p.citations)

                if all_citations:
                    for cite in all_citations:
                        badge_html = render_verdict_badge(cite.status.value)
                        b_lbl = f"[{cite.badgeNumber}]" if (getattr(cite, "badgeNumber", 0) or 0) > 0 else "[Unresolved citation]"
                        with st.expander(f"Citation {b_lbl}: {cite.claim[:90]}...", expanded=False):
                            st.markdown(f"**Assertion:** {cite.claim}")
                            st.markdown(f"**Verdict:** {badge_html}", unsafe_allow_html=True)
                            st.markdown(f"**Source Paper:** *{cite.paperTitle}* ({cite.year}) — {_format_citation_location(cite)}")
                            st.markdown("**Verbatim Source Passage:**")
                            st.info(f'"{cite.passage}"')

                            if cite.atomicClaims:
                                st.markdown("**Decomposed Atomic Assertions:**")
                                for a in cite.atomicClaims:
                                    a_badge = render_verdict_badge(a.verdict.value)
                                    st.markdown(
                                        f"- {a_badge} **Assertion:** {escape(a.atomicClaim)} *(Confidence: {a.confidence:.2f})*\n"
                                        f"  - *Matched Premise:* \"{escape(a.matchedSentence)}\"",
                                        unsafe_allow_html=True,
                                    )
                else:
                    st.info("No inline citations were found in the report.")

            # Tab 3: Ingested Papers & Passages
            with res_tab_papers:
                st.subheader("Retrieved Scholarly Literature")
                db_p = SessionLocal()
                try:
                    paper_recs = db_p.query(PaperRecord).filter(PaperRecord.job_id == active_job_id).all()
                    if paper_recs:
                        for idx, prec in enumerate(paper_recs, 1):
                            authors = prec.get_authors()
                            passages = prec.get_passages()
                            authors_disp = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")

                            with st.expander(f"{idx}. {prec.title} ({prec.publication_year or 2024})"):
                                st.markdown(f"**Authors:** {authors_disp}")
                                st.markdown(f"**Source Repository:** `{prec.source or 'arXiv'}`")
                                if prec.doi:
                                    st.markdown(f"**DOI:** [{prec.doi}](https://doi.org/{prec.doi})")
                                if prec.pdf_url:
                                    st.markdown(f"**PDF:** [Direct Link]({prec.pdf_url})")
                                if prec.abstract:
                                    st.markdown(f"**Abstract:** {prec.abstract}")

                                st.markdown(f"**Extracted Passages ({len(passages)}):**")
                                for p_idx, pass_item in enumerate(passages[:5], 1):
                                    st.text(f"Passage {p_idx} (Page {pass_item.get('page', 1)}): {pass_item.get('text', '')[:250]}...")
                                if len(passages) > 5:
                                    st.caption(f"... and {len(passages) - 5} additional windowed passages.")
                    else:
                        st.info("No individual paper records were persisted for this job.")
                finally:
                    db_p.close()

            # Tab 4: Diagnostics
            with res_tab_diag:
                st.subheader("Pipeline Stage Diagnostics & Execution Trace")

                if investigation.debug:
                    dbg = investigation.debug
                    st.markdown("**Retrieval & Evidence Funnel:**")
                    f_col1, f_col2, f_col3, f_col4, f_col5, f_col6, f_col7 = st.columns(7)
                    with f_col1:
                        st.metric("1. Discovered", dbg.get("papers_discovered", "-"))
                    with f_col2:
                        st.metric("2. Unique", dbg.get("unique_papers", "-"))
                    with f_col3:
                        st.metric("3. Relevant", dbg.get("relevant_papers", "-"))
                    with f_col4:
                        st.metric("4. Full-Text", dbg.get("full_text_papers", "-"))
                    with f_col5:
                        passages_val = getattr(investigation, "passages_total", None) or getattr(investigation, "passagesTotal", None) or dbg.get("passages_total", "-")
                        st.metric("5. Passages", passages_val)
                    with f_col6:
                        st.metric("6. Ev-Bearing", dbg.get("evidence_bearing_papers", "-"))
                    with f_col7:
                        st.metric("7. Verified", dbg.get("verified_claims", "-"))
                    st.divider()

                if investigation.stage_stats:
                    stat_rows = []
                    for st_item in investigation.stage_stats:
                        stat_rows.append({
                            "Stage": st_item.name,
                            "Duration (ms)": st_item.duration_ms,
                            "Duration (s)": round(st_item.duration_ms / 1000.0, 2),
                            "In Count": st_item.in_count,
                            "Out Count": st_item.out_count,
                            "Error": st_item.error or "None",
                        })
                    st.dataframe(stat_rows, use_container_width=True)

                if investigation.debug:
                    st.markdown("**Query Plan & Strategy:**")
                    st.json(investigation.debug.get("plan", {}))


# ── 9. Investigation History Tab ─────────────────────────────────────────────
with tab_history:
    st.header("Investigation History")
    st.caption("Review previous research investigations stored in the local SQLite database.")

    db_h = SessionLocal()
    try:
        all_jobs = db_h.query(ResearchJob).order_by(ResearchJob.created_at.desc()).limit(30).all()
        if not all_jobs:
            st.info("No past research investigations found in the database.")
        else:
            job_rows = []
            for j in all_jobs:
                job_rows.append({
                    "Job ID": j.id,
                    "Question": j.question,
                    "Depth": j.depth,
                    "Status": j.status,
                    "Verified Claims": j.verified_claims,
                    "Citation Coverage": f"{j.citation_coverage}%",
                    "Created At": j.created_at.strftime("%Y-%m-%d %H:%M:%S") if j.created_at else "",
                })

            st.dataframe(job_rows, use_container_width=True)

            # Reopen job selector
            job_ids = [j.id for j in all_jobs]
            job_map = {j.id: j.question for j in all_jobs}
            selected_job_to_load = st.selectbox(
                "Select an investigation to open in Workspace:",
                options=job_ids,
                format_func=lambda x: f"{x} — {job_map[x][:70]}...",
            )

            col_load, col_del = st.columns([2, 1])
            with col_load:
                if st.button("Load Selected Investigation", type="primary", use_container_width=True):
                    st.session_state["current_job_id"] = selected_job_to_load
                    st.session_state.pop("loaded_export_investigation", None)
                    st.rerun()

            with col_del:
                if st.button("Delete Selected Job", use_container_width=True):
                    job_to_del = db_h.query(ResearchJob).filter(ResearchJob.id == selected_job_to_load).first()
                    if job_to_del and job_to_del.status == "in_progress":
                        st.warning("Wait for the investigation to finish before deleting it.")
                    elif job_to_del:
                        delete_investigation(db_h, job_to_del)
                        if st.session_state.get("current_job_id") == selected_job_to_load:
                            st.session_state.pop("current_job_id", None)
                        st.success(f"Deleted job {selected_job_to_load}")
                        st.rerun()
    finally:
        db_h.close()
