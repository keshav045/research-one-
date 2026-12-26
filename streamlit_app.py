"""
ResearchLens — Streamlit Community Cloud Edition
=================================================
Self-contained Streamlit application for autonomous academic literature synthesis,
PDF passage extraction, neural NLI claim verification, and citation integrity audits.

Reuses the core async pipeline from backend/services/research_workflow.py without
requiring a separate FastAPI process.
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
from typing import Any

# ── Ensure Project Root is on sys.path ─────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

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

# Read secrets only in the running app. Export helpers are also imported by tests
# and other tools, which must keep their own database and tracing configuration.
logging.getLogger("httpx").setLevel(logging.WARNING)


def _configure_streamlit() -> None:
    from dotenv import load_dotenv

    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key, str(value))
    except FileNotFoundError:
        pass

    load_dotenv(_PROJECT_ROOT / "backend" / ".env")
    load_dotenv(_PROJECT_ROOT / ".env")
    if _enabled("RESEARCHLENS_DEMO"):
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ.setdefault("EMBEDDING_BACKEND", "local")
        logging.getLogger("backend").setLevel(logging.WARNING)

    if _is_cloud:
        import tempfile
        tmp_db = Path(tempfile.gettempdir()) / "researchlens_st.db"
        os.environ.setdefault("DATABASE_URL", f"sqlite:///{tmp_db.resolve().as_posix()}")
        os.environ.setdefault("NLI_DEVICE", "cpu")
        os.environ.setdefault("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
        os.environ.setdefault("MAX_PDF_WORKERS", "4")
        os.environ.setdefault("TORCH_NUM_THREADS", "2")


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("true", "yes", "1")


_is_cloud = bool(os.getenv("STREAMLIT_SHARING_MODE") or
                 os.getenv("HOSTNAME", "").startswith("streamlit") or Path("/mount/src").exists())
if __name__ == "__main__":
    st.set_page_config(page_title="ResearchLens", layout="wide", initial_sidebar_state="expanded")
    _configure_streamlit()


from backend.config import settings

# Configure PyTorch threads: use os.cpu_count() capped at 2 on Streamlit Cloud, or settings.TORCH_NUM_THREADS
try:
    import torch
    _threads = min(os.cpu_count() or 1, 2) if _is_cloud else getattr(settings, "TORCH_NUM_THREADS", 2)
    torch.set_num_threads(max(1, _threads))
except Exception:
    pass
from backend.models.database import PaperRecord, ResearchJob, SessionLocal, create_tables, delete_investigation, fail_running_job, recover_interrupted_jobs
from backend.models.schemas import (
    Citation,
    ResearchDepth,
    ResearchInvestigation,
    ResearchSource,
)
from backend.services.research_workflow import (
    create_research_job,
    job_to_investigation,
    run_research_pipeline,
)


# ── 4. Concurrency Guard & Model Caching ──────────────────────────────────────
@st.cache_resource(show_spinner=False)
def pipeline_lock():
    """Share one worker lock across Streamlit sessions and reruns."""
    return threading.Lock()


_PIPELINE_LOCK = pipeline_lock()


@st.cache_resource(show_spinner=False)
def init_database() -> bool:
    """Initialize the database and recover jobs with expired heartbeats."""
    create_tables()
    with SessionLocal.begin() as db:
        recover_interrupted_jobs(db)
    return True


# ── 5. Helper Functions ────────────────────────────────────────────────────────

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
        f"- **Candidate claims verified**: `{inv.evidence_coverage}%`",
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
            lines.append(f"{idx}. **{p.title}** ({p.publicationYear or 'year unavailable'}). {authors_str}. *{p.journalConference or p.source}*.{doi_link}{pdf_link}")
        lines.append("")

    if getattr(rep, "sources_consulted", None):
        lines.append("## Sources Consulted (Background Literature)")
        lines.append("")
        for p in rep.sources_consulted:
            authors_str = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
            lines.append(f"- **{p.title}** ({p.publicationYear or 'year unavailable'}). {authors_str}. *{p.journalConference or p.source}*.")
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
    cited = rep.cited_references or rep.references
    if cited:
        refs = "".join([
            f"<li><strong>{escape(r.title)}</strong> ({r.publicationYear or 'year unavailable'}). {escape(', '.join(r.authors[:3]))}. "
            f"<em>{escape(r.journalConference or r.source)}</em></li>"
            for r in cited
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


# A dedicated worker survives UI reruns. It never accesses Streamlit session state.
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
        if fail_running_job(db, job_id, "The research worker stopped before publishing a result."):
            db.commit()
    finally:
        db.close()
        loop.close()


_EXAMPLE = "Which paper introduced deep residual learning (ResNet) and skip connections, and how did it address the degradation problem in very deep neural networks?"
_STATUS = {
    "completed": "Complete",
    "completed_with_warnings": "Complete with limitations",
    "insufficient_evidence": "Insufficient evidence",
    "generation_error": "Report withheld",
    "failed": "Research stopped",
    "in_progress": "In progress",
}


def _authenticate() -> None:
    import secrets

    password = os.getenv("STREAMLIT_PASSWORD") or os.getenv("APP_PASSWORD")
    if not password or not password.strip() or st.session_state.get("authenticated"):
        return
    st.title("ResearchLens")
    with st.form("login", clear_on_submit=True):
        entered = st.text_input("Workspace password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            if secrets.compare_digest(entered.strip().encode(), password.strip().encode()):
                st.session_state.authenticated = True
                st.rerun()
            st.error("Incorrect password.")
    st.stop()


def _select_result(job_id=None, imported=None, *, sample=False) -> None:
    st.session_state.current_job_id = job_id
    st.session_state.imported = imported
    st.session_state.is_sample = sample
    st.session_state.pop("result_view", None)
    st.session_state.pop("export_data", None)


def _reset_question() -> None:
    _select_result()
    st.session_state.question = ""
    st.session_state.upload_version = st.session_state.get("upload_version", 0) + 1


def _history() -> None:
    shared = _enabled("RESEARCHLENS_SHARED_HISTORY") and not _enabled("RESEARCHLENS_DEMO")
    st.subheader("Saved research" if shared else "This session")
    ids = st.session_state.get("session_jobs", [])
    if shared or ids:
        with SessionLocal() as db:
            query = db.query(ResearchJob.id, ResearchJob.question, ResearchJob.status, ResearchJob.created_at)
            if not shared:
                query = query.filter(ResearchJob.id.in_(ids))
            rows = query.order_by(ResearchJob.created_at.desc()).limit(30).all()
        if rows:
            choices = {row.id: row for row in rows}
            selected = st.selectbox(
                "Previous questions", list(choices),
                format_func=lambda k: f"{choices[k].created_at:%d %b %H:%M} · {choices[k].question[:75]}",
            )
            row = choices[selected]
            st.caption(_STATUS.get(row.status, "Unknown status"))
            if st.button("Open report", use_container_width=True):
                st.session_state.question = row.question
                _select_result(job_id=selected)
                st.rerun()
            if row.status != "in_progress":
                with st.expander("Remove from history"):
                    if st.button("Delete this report permanently", key=f"delete-{selected}"):
                        with SessionLocal() as db:
                            job = db.get(ResearchJob, selected)
                            if job and job.status != "in_progress":
                                delete_investigation(db, job)
                        if selected == st.session_state.get("current_job_id"):
                            _reset_question()
                        st.session_state.session_jobs = [i for i in ids if i != selected]
                        st.rerun()
    else:
        st.caption("Your reports will appear here. Save a JSON copy to reopen a report in a new session.")

    sample = _PROJECT_ROOT / "demo" / "transformer.json"
    if sample.is_file() and st.button("Open sample report", use_container_width=True):
        example = load_exported_investigation(sample.read_bytes())
        st.session_state.question = example.question
        _select_result(imported=example, sample=True)
        st.rerun()

    with st.expander("Import a report"):
        version = st.session_state.get("upload_version", 0)
        upload = st.file_uploader("ResearchLens JSON file", type=["json"], key=f"upload-{version}")
        if upload is not None and st.button("Open file"):
            try:
                imported = load_exported_investigation(upload.getvalue())
            except (ValueError, TypeError, AttributeError):
                st.error("This file could not be opened. Choose a ResearchLens JSON export.")
            else:
                st.session_state.question = imported.question
                _select_result(imported=imported)
                st.session_state.upload_version = version + 1
                st.rerun()


def _start_job(question: str, depth: str, sources: list[str]) -> None:
    from backend.security import validate_research_query

    valid, error = validate_research_query(question)
    if not valid:
        st.error(error)
        st.stop()
    if not sources:
        st.error("Select at least one academic source.")
        st.stop()
    if not _PIPELINE_LOCK.acquire(blocking=False):
        st.warning("Another report is being prepared. Please try again shortly.")
        return

    job_id = None
    try:
        with SessionLocal() as db:
            job_id = create_research_job(db, question, depth, sources, prefix="st").id

        def worker():
            try:
                _run_pipeline_worker(job_id)
            finally:
                _PIPELINE_LOCK.release()

        threading.Thread(target=worker, daemon=True).start()
    except Exception:
        _PIPELINE_LOCK.release()
        logger.exception("Could not start research worker")
        if job_id:
            with SessionLocal.begin() as db:
                fail_running_job(db, job_id, "The research worker could not start.")
        st.error("Research could not start. Please retry.")
        return
    st.session_state.session_jobs = [job_id, *st.session_state.get("session_jobs", [])][:30]
    _select_result(job_id=job_id)
    st.rerun()


def _read_result(job_id: str) -> ResearchInvestigation | None:
    # Read only progress fields until the report is ready. Resume after any rerun.
    progress = st.empty()
    last_check = 0.0
    was_running = False
    while True:
        with SessionLocal() as db:
            if time.monotonic() - last_check >= 30:
                if recover_interrupted_jobs(db, job_id):
                    db.commit()
                last_check = time.monotonic()
            row = db.query(ResearchJob.status, ResearchJob.pipeline_json, ResearchJob.created_at).filter_by(id=job_id).first()
            if row is None:
                return None
            if row.status != "in_progress":
                if was_running:
                    st.rerun()
                job = db.get(ResearchJob, job_id)
                return job_to_investigation(job) if job else None

        was_running = True
        steps = json.loads(row.pipeline_json or "[]")
        active = next((s for s in steps if s["status"] == "active"), {})
        labels = {
            "step-1": "Planning the search",
            "step-2": "Searching academic sources",
            "step-3": "Ranking papers and reading full text",
            "step-4": "Reading papers",
            "step-5": "Indexing passages",
            "step-6": "Checking claims and preparing the report",
            "step-7": "Reviewing the final citations",
        }
        done = sum(s["status"] == "completed" for s in steps)
        label = labels.get(active.get("id"), "Preparing the report")
        started = row.created_at
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        elapsed = max(0, int((datetime.now(timezone.utc) - started).total_seconds()))
        progress.progress(min(0.98, (done + 0.5) / max(1, len(steps))), text=f"{label} · {elapsed}s")
        time.sleep(0.5)


def _render_report(inv: ResearchInvestigation) -> None:
    rep = inv.report
    st.subheader("Summary")
    st.markdown(rep.executiveSummary)
    if rep.research_coverage:
        st.caption(rep.research_coverage)

    gaps = [t.user_facing_gap or t.description for t in rep.missing_requirement_traces if t.status != "satisfied"]
    if gaps:
        st.subheader("Evidence gaps")
        for gap in dict.fromkeys(gaps):
            st.markdown(f"- {gap}")

    if len(rep.method_comparison) > 1:
        st.subheader("Method comparison")
        st.dataframe([{
            "Method": m.method, "Mechanism": m.mechanism, "Reported result": m.reported_result,
            "Tools": m.external_tools, "Failure modes": m.failure_modes, "Benchmark": m.benchmark,
            "Limitations": m.limitations, "Source": m.source_type, "Citations": m.citation_id,
        } for m in rep.method_comparison], hide_index=True)

    if rep.findings:
        st.subheader("Findings")
        for section in rep.findings:
            with st.expander(section.sectionTitle, expanded=True):
                for para in section.paragraphs:
                    st.markdown(para.text)
                    sources = dict.fromkeys(
                        f"[{c.badgeNumber if c.badgeNumber > 0 else '?'}] {c.paperTitle} · {_format_citation_location(c)}"
                        for c in para.citations
                    )
                    for source in sources:
                        st.caption(source)

    shown = set(rep.retrieval_warnings + inv.retrieval_warnings)
    limits = [line for line in rep.limitations if line not in shown and not line.startswith("Retrieval & Evidence Funnel:")]
    if limits:
        st.subheader("Limitations")
        for line in dict.fromkeys(limits):
            st.markdown(f"- {line}")
    if rep.conclusion:
        st.subheader("Conclusion")
        st.markdown(rep.conclusion)
    references = rep.cited_references or rep.references
    if references:
        st.subheader("Cited references" if rep.cited_references else "References")
        for idx, ref in enumerate(references, 1):
            authors = ", ".join(ref.authors[:3]) + (" et al." if len(ref.authors) > 3 else "")
            link = ref.pdfUrl or (f"https://doi.org/{ref.doi}" if ref.doi else "")
            st.markdown(f"{idx}. **{ref.title}** ({ref.publicationYear or 'Year unavailable'}). {authors}")
            if link.startswith(("https://", "http://")):
                st.link_button("Read paper", link)


def _render_evidence(inv: ResearchInvestigation) -> None:
    from backend.services.evidence import DIMENSION_LABELS

    rep = inv.report
    if any(c.dimensions for c in rep.objective_coverage.values()):
        st.subheader("Evidence coverage")
        st.dataframe([
            {"Objective": cov.label, "Dimension": DIMENSION_LABELS.get(key, key), "Status": value.status}
            for cov in rep.objective_coverage.values() for key, value in cov.dimensions.items()
        ], hide_index=True)

    st.subheader("Citation checks")
    citations = {c.id: c for sec in rep.findings for para in sec.paragraphs for c in para.citations}
    for cite in citations.values():
        badge = cite.badgeNumber if cite.badgeNumber > 0 else "?"
        with st.expander(f"[{badge}] {cite.claim[:100]}"):
            st.markdown(render_verdict_badge(cite.status.value), unsafe_allow_html=True)
            st.write(cite.claim)
            st.caption(f"{cite.paperTitle} · {_format_citation_location(cite)}")
            st.info(cite.passage)
            for atom in cite.atomicClaims or []:
                st.write(atom.atomicClaim)
                st.caption(f"{atom.verdict.value.title()} · {atom.confidence:.0%} · {atom.matchedSentence}")
    if rep.evidence_appendix:
        st.subheader("Source passages")
        st.dataframe([{
            "Citation": e.citation, "Claim": e.claim, "Paper": e.paper_title,
            "Location": e.page_or_source, "Quotation": e.quote,
        } for e in rep.evidence_appendix], hide_index=True)
    elif not citations:
        st.info("This report contains no inline citations.")


def _render_papers(inv: ResearchInvestigation, job_id: str | None) -> None:
    st.subheader("Research papers")
    rep = inv.report
    if len(rep.method_comparison) == 1:
        details = rep.method_comparison[0]
        with st.expander(f"Method details · {details.method}"):
            for field in ("mechanism", "reported_result", "benchmark", "external_tools", "failure_modes", "limitations"):
                st.write(f"**{field.replace('_', ' ').capitalize()}**")
                st.write(getattr(details, field))
    if rep.comparisonTable:
        st.dataframe([{
            "Paper": row.title or row.model, "Year": row.year or "Unknown",
            "Venue": row.venue or "Unknown", "Citations": row.citationCount or "—",
        } for row in rep.comparisonTable], hide_index=True)
    if rep.sources_consulted:
        with st.expander(f"Background reading ({len(rep.sources_consulted)} uncited papers)"):
            for ref in rep.sources_consulted:
                st.markdown(f"- {ref.title} ({ref.publicationYear or 'Year unavailable'})")
    if not job_id:
        st.caption("This imported report only includes the material saved in the export.")
        return
    with SessionLocal() as db:
        records = db.query(PaperRecord).filter_by(job_id=job_id).all()
        for paper in records:
            with st.expander(paper.title):
                st.caption(" · ".join(filter(None, [paper.source, str(paper.publication_year or ""), ", ".join(paper.get_authors()[:3])])))
                if paper.pdf_url and paper.pdf_url.startswith(("https://", "http://")):
                    st.link_button("Open PDF", paper.pdf_url)
                if paper.abstract:
                    st.write(paper.abstract)
                passages = paper.get_passages()
                st.caption(f"{len(passages)} extracted passages")
                for passage in passages[:5]:
                    label = f"Page {passage['page']}" if passage.get("page") else "Abstract"
                    st.write(f"{label} · {passage.get('text', '')[:400]}")


def _export_json(inv: ResearchInvestigation) -> str:
    # Keep the audited report and its sources. Exclude internal logs and duplicate
    # copies of the full text from the portable file.
    paper_fields = {"passages", "passages_json", "fullText", "provider_urls"}
    return inv.model_dump_json(indent=2, exclude={
        "debug": True, "manifest": True, "stage_stats": True, "pipeline": True,
        "acquisition_records": True, "failure_reason": True,
        "report": {key: {"__all__": paper_fields}
                   for key in ("references", "cited_references", "sources_consulted")},
    })


def _render_export(inv: ResearchInvestigation) -> None:
    st.subheader("Download report")
    formats = {
        "PDF": (lambda report: build_pdf_report(report, diagnostics=False), "pdf", "application/pdf"),
        "Markdown": (build_markdown_report, "md", "text/markdown"),
        "HTML": (build_html_report, "html", "text/html"),
        "JSON": (_export_json, "json", "application/json"),
    }
    choice = st.radio("File format", list(formats), horizontal=True)
    build, extension, mime = formats[choice]
    # Keep only the current selection. _select_result clears it even for two
    # imported files that have identical investigation IDs and timestamps.
    key = (inv.id, inv.updatedAt, choice)
    try:
        cached = st.session_state.get("export_data")
        if not cached or cached[0] != key:
            cached = (key, build(inv))
            if not cached[1]:
                raise ValueError("Export validation failed")
            st.session_state.export_data = cached
    except Exception:
        logger.exception("Report export failed")
        st.error(f"The {choice} file could not be prepared. Choose another format.")
        return
    st.download_button(f"Download {choice}", cached[1], file_name=f"ResearchLens.{extension}", mime=mime)
    st.caption("Use JSON to reopen this report in another session.")


def _render_result(inv: ResearchInvestigation, job_id: str | None) -> None:
    st.divider()
    st.subheader(inv.question)
    if st.session_state.get("is_sample"):
        st.info("Saved example from a live search. This view uses the original report and citation checks.")
    elif not job_id:
        st.caption("Imported report · No new search or verification was performed.")
    if inv.status in ("failed", "generation_error"):
        if inv.status == "generation_error":
            st.error("The report did not pass the final citation checks. Try a more specific question.")
        else:
            st.error("The research run stopped before completion. Please retry.")
        return
    if inv.status == "insufficient_evidence":
        st.warning("There was too little supporting evidence for a reliable answer. Try a specific paper title or a deeper search.")
    elif inv.status == "completed_with_warnings" or (inv.report and inv.report.publication_status == "partial"):
        st.warning("Some findings have limited support. Review the evidence gaps and limitations below.")
    if not inv.report:
        st.info("There is no report in this record.")
        return

    rep = inv.report
    warnings = list(dict.fromkeys(rep.retrieval_warnings + inv.retrieval_warnings))
    if any(w.startswith("Semantic Scholar rate limit reached for") for w in warnings):
        warnings = [w for w in warnings if w != "Semantic Scholar rate limit reached"]
    if warnings:
        st.warning("\n\n".join(warnings))
    audit = rep.audit_snapshot
    supported = audit.supported_claims_count if audit else inv.verifiedClaims
    stats = [
        ("Supported claims" if audit else "Verified claims", supported),
        ("Cited papers", len(rep.cited_references) if rep.cited_references else "—"),
        ("Full texts", inv.full_text_papers),
        ("Confidence", inv.research_confidence.title()),
    ]
    for col, (label, value) in zip(st.columns(len(stats)), stats):
        col.metric(label, value)
    st.caption(f"Citation integrity · {_format_integrity_display(inv)}")

    sections = ["Report", "Evidence", "Papers", "Export"]
    if _enabled("RESEARCHLENS_DIAGNOSTICS") and not _enabled("RESEARCHLENS_DEMO"):
        sections.append("Diagnostics")
    view = st.radio("Report section", sections, horizontal=True, label_visibility="collapsed", key="result_view")
    if view == "Report":
        _render_report(inv)
    elif view == "Evidence":
        _render_evidence(inv)
    elif view == "Papers":
        _render_papers(inv, job_id)
    elif view == "Export":
        _render_export(inv)
    else:
        st.subheader("Stage timings")
        st.dataframe([{"Stage": s.name, "Seconds": round(s.duration_ms / 1000, 2),
                       "Inputs": s.in_count, "Outputs": s.out_count} for s in inv.stage_stats],
                     hide_index=True)
        st.json(inv.source_status)
        st.json((inv.debug or {}).get("plan", {}))


def main() -> None:
    _authenticate()
    try:
        init_database()
    except Exception:
        logger.exception("Database initialization failed")
        st.error("The research workspace is temporarily unavailable.")
        return

    st.markdown("""<style>
      .block-container {max-width: 1100px; padding-top: 3.5rem;}
      [data-testid="stMetric"] {border: 1px solid #334155; padding: .65rem 1rem; border-radius: .6rem;}
      [data-testid="stMetricValue"] {font-size: 1.45rem;}
      [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .8rem;}
    </style>""", unsafe_allow_html=True)

    with st.sidebar:
        st.subheader("Search settings")
        depth = st.radio("Research depth", ["Quick", "Standard", "Deep"], horizontal=True)
        st.caption(f"Review up to {settings.DEPTH_COUNTS[depth]} papers.")
        options = [name for name, enabled in [
            ("arXiv", settings.ARXIV_ENABLED), ("Semantic Scholar", settings.SEMANTIC_SCHOLAR_ENABLED),
            ("OpenAlex", settings.OPENALEX_ENABLED),
        ] if enabled]
        sources = st.multiselect("Academic sources", options, default=options)
        st.divider()
        _history()

    st.title("ResearchLens")
    st.write("Ask a research question, read the findings and check each citation against its source.")
    st.session_state.setdefault("question", _EXAMPLE)
    question = st.text_area("Research question", key="question", height=100, max_chars=500,
                            placeholder="Name a paper, method or comparison to investigate.")
    if not settings.is_llm_configured:
        st.caption("No writing model is configured. ResearchLens will compile findings from verified passages.")
    run, clear = st.columns([3, 1])
    if run.button("Generate report", type="primary", use_container_width=True):
        _start_job(question.strip(), depth, sources)
    clear.button("Clear", on_click=_reset_question, use_container_width=True)

    job_id = st.session_state.get("current_job_id")
    if job_id:
        try:
            inv = _read_result(job_id)
        except Exception:
            logger.exception("Could not load the selected research job")
            st.error("This report could not be opened. Try reopening it from history.")
            return
        if inv is None:
            st.warning("This report is no longer available.")
            return
    else:
        inv = st.session_state.get("imported")
    if inv is not None:
        _render_result(inv, job_id)


if __name__ == "__main__":
    main()
