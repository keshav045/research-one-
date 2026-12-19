"""PDF export for ResearchLens reports (PyMuPDF).

Kept separate from streamlit_app.py so it can be unit-tested without Streamlit/torch.
Rule: every wrapped line is drawn exactly ONCE.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from textwrap import wrap

from ..models.schemas import ResearchInvestigation

logger = logging.getLogger(__name__)

# ── PDF text helpers (single-draw wrapping, WinAnsi-safe text) ────────────────
_PDF_CHAR_MAP = {
    "\u2022": "-", "\u00b7": "-", "\u2014": "-", "\u2013": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2026": "...", "\u00a0": " ", "\u2192": "->", "\u2265": ">=", "\u2264": "<=",
}


def _pdf_safe(text: object) -> str:
    """Return text the built-in Helvetica font can draw (no '?' glyphs)."""
    import unicodedata

    out = str(text if text is not None else "")
    for src, dst in _PDF_CHAR_MAP.items():
        out = out.replace(src, dst)
    out = unicodedata.normalize("NFKD", out)
    return out.encode("latin-1", "ignore").decode("latin-1")


def _pdf_wrap(text: str, max_w: float, fontsize: float, fontname: str = "helv") -> list[str]:
    """Greedy word-wrap measured with real font metrics. Returns finished lines."""
    import pymupdf as fitz

    def width(s: str) -> float:
        return fitz.get_text_length(s, fontname=fontname, fontsize=fontsize)

    lines: list[str] = []
    for raw in str(text).split("\n"):
        current = ""
        for word in raw.split():
            while width(word) > max_w:  # very long token (URL/DOI): hard split
                cut = len(word)
                while cut > 1 and width(word[:cut]) > max_w:
                    cut -= 1
                if current:
                    lines.append(current)
                    current = ""
                lines.append(word[:cut])
                word = word[cut:]
            candidate = f"{current} {word}".strip()
            if current and width(candidate) > max_w:
                lines.append(current)  # flush ONCE per finished line
                current = word
            else:
                current = candidate
        lines.append(current)
    return lines


def _pdf_ellipsize(text: str, max_w: float, fontsize: float, fontname: str = "helv") -> str:
    import fitz

    if fitz.get_text_length(text, fontname=fontname, fontsize=fontsize) <= max_w:
        return text
    while text and fitz.get_text_length(text + "...", fontname=fontname, fontsize=fontsize) > max_w:
        text = text[:-1]
    return text.rstrip() + "..."


def build_pdf_report(inv: ResearchInvestigation, validate: bool = True, *, diagnostics: bool = True) -> bytes:
    """Construct an academic-quality, publication-ready PDF document using PyMuPDF."""
    try:
        import pymupdf as fitz
    except ImportError:
        return _build_pdf_report_fallback(inv, validate=validate)

    if validate and inv.report:
        from .report_validator import validate_report
        val_errors = validate_report(inv.report)
        if val_errors:
            logger.error("[PDF] Report validation failed; refusing to generate PDF: %s", val_errors)
            return b""

    doc = fitz.open()
    page_w, page_h = 595.3, 841.9  # A4 size
    margin = 50.0
    content_w = page_w - 2 * margin
    content_bottom = page_h - margin

    def add_blank_page():
        return doc.new_page(width=page_w, height=page_h)

    current_page = add_blank_page()
    y_cursor = margin

    def check_space(needed_h: float):
        nonlocal current_page, y_cursor
        if y_cursor + needed_h > content_bottom - 24:
            current_page = add_blank_page()
            y_cursor = margin

    # Header Card on Page 1 — wrap complete question without clipping (E12)
    q_lines = _pdf_wrap(_pdf_safe(f"Research Question: {inv.question}"), content_w - 32.0, 9.0) or [_pdf_safe(inv.question)]
    snapshot = inv.report.audit_snapshot if inv.report else None
    integrity_disp = snapshot.integrity_display if snapshot else (
        inv.citation_integrity_display
        if (getattr(inv, "integrity_denominator", 0) > 0 or (inv.citation_integrity == 0.0 and getattr(inv, "citation_integrity_display", "N/A") != "N/A"))
        else (f"{inv.citation_integrity}%" if inv.citation_integrity > 0 else getattr(inv, "citation_integrity_display", "N/A"))
    )
    ft_share = snapshot.full_text_claim_share if snapshot else inv.full_text_claim_share
    ab_share = snapshot.abstract_claim_share if snapshot else inv.abstract_claim_share
    prov_suffix = f"   |   Full-Text Share: {ft_share:.0%} / Abstract: {ab_share:.0%}" if (ft_share is not None and ab_share is not None) else ""

    created_str = inv.createdAt[:10] if inv.createdAt else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rep_obj = inv.report
    pub_status_raw = (
        getattr(rep_obj, "publication_status", None)
        or (getattr(inv.manifest, "publication_status", None) if getattr(inv, "manifest", None) else None)
        or ((inv.debug or {}).get("publication_status") if isinstance(inv.debug, dict) else None)
    )
    pub_status = str(pub_status_raw).upper() if pub_status_raw else "UNKNOWN"
    pub_path = (
        getattr(rep_obj, "publication_path", None)
        or (getattr(inv.manifest, "publication_path", None) if getattr(inv, "manifest", None) else None)
        or ((inv.debug or {}).get("publication_path") if isinstance(inv.debug, dict) else None)
        or "unknown"
    )
    stop_reasons = list(
        getattr(rep_obj, "stop_reasons", None)
        or (getattr(inv.manifest, "stop_reasons", None) if getattr(inv, "manifest", None) else None)
        or ((inv.debug or {}).get("stop_reasons") if isinstance(inv.debug, dict) else None)
        or []
    )
    status_label = f"{pub_status} ({pub_path})" if diagnostics else pub_status
    meta_line = (
        f"Date: {created_str}   |   Publication Status: {status_label}   |   "
        f"Confidence: {inv.research_confidence}   |   Citation Integrity: {integrity_disp}   |   Papers: {inv.papersAnalyzed}{prov_suffix}"
    )
    meta_lines = _pdf_wrap(_pdf_safe(meta_line), content_w - 32.0, 8.0) or [_pdf_safe(meta_line)]
    banner_h = max(78.0, 36.0 + len(q_lines) * 12.0 + len(meta_lines) * 11.0 + 12.0)

    current_page.draw_rect(
        fitz.Rect(margin, y_cursor, margin + content_w, y_cursor + banner_h),
        color=None,
        fill=(0.06, 0.10, 0.18),
    )
    current_page.insert_text(
        (margin + 16, y_cursor + 22),
        "ResearchLens - Autonomous Academic Synthesis",
        fontsize=13,
        fontname="helv",
        color=(1.0, 1.0, 1.0),
    )
    text_y = y_cursor + 40.0
    for q_line in q_lines:
        current_page.insert_text(
            (margin + 16, text_y),
            q_line,
            fontsize=9.0,
            fontname="helv",
            color=(0.85, 0.90, 0.98),
        )
        text_y += 12.0
    text_y += 4.0
    for m_line in meta_lines:
        current_page.insert_text(
            (margin + 16, text_y),
            m_line,
            fontsize=8.0,
            fontname="helv",
            color=(0.60, 0.72, 0.88),
        )
        text_y += 11.0
    y_cursor += banner_h + 18.0

    if not inv.report:
        stops_txt = ", ".join(stop_reasons) if stop_reasons else "none recorded"
        fail_txt = getattr(inv, "failure_reason", None) or "No synthesized report generated."
        dbg_audit = (inv.debug or {}).get("post_audit") if isinstance(getattr(inv, "debug", None), dict) else None
        audit_issues = dbg_audit.get("issues", []) if isinstance(dbg_audit, dict) else []
        issues_txt = ("\nAudit Issues:\n- " + "\n- ".join(audit_issues)) if audit_issues else ""
        rect = fitz.Rect(margin, y_cursor, margin + content_w, content_bottom - 36)
        current_page.insert_textbox(
            rect,
            _pdf_safe(
                f"Publication Status: {pub_status} ({pub_path})\n"
                f"Investigation Status: {inv.status}\n"
                f"Stop Reason(s): {stops_txt}\n\n"
                f"Details: {fail_txt}{issues_txt}"
            ),
            fontsize=10,
        )
        p0 = doc[0]
        footer_text = f"ResearchLens Autonomous Academic Assistant   |   Publication Status: {pub_status}   |   Page 1 of {len(doc)}"
        p0.draw_line(fitz.Point(margin, page_h - 32), fitz.Point(page_w - margin, page_h - 32), color=(0.88, 0.90, 0.94), width=0.5)
        p0.insert_text((margin, page_h - 20), footer_text, fontsize=7.5, fontname="helv", color=(0.55, 0.60, 0.68))
        return doc.tobytes()

    rep = inv.report

    def render_heading(title: str, level: int = 1):
        nonlocal y_cursor
        font_size = 12.5 if level == 1 else 10.5
        lines = _pdf_wrap(_pdf_safe(title), content_w, font_size)
        leading = font_size + 3
        check_space(leading * len(lines) + 24)
        for line in lines:
            current_page.insert_text(
                (margin, y_cursor + font_size), line, fontsize=font_size, fontname="helv",
                color=(0.06, 0.10, 0.18) if level == 1 else (0.18, 0.24, 0.36),
            )
            y_cursor += leading
        if level == 1:
            current_page.draw_line(
                fitz.Point(margin, y_cursor + 3),
                fitz.Point(margin + content_w, y_cursor + 3),
                color=(0.82, 0.86, 0.92),
                width=0.8,
            )
            y_cursor += 12.5
        else:
            y_cursor += 6.5

    def render_paragraph(text: str, *, preserve_source_quote: bool = False):
        """Draw each wrapped line exactly ONCE (never inside a per-word loop)."""
        nonlocal current_page, y_cursor
        # Never print a [N] that has no entry in the reference list.
        if not preserve_source_quote:
            n_refs = len(rep.cited_references or rep.references)
            parts = re.split(r"(“[^”]*”)", text)
            for index in range(0, len(parts), 2):
                parts[index] = re.sub(r"\[(\d+)\]", lambda m: m[0] if 1 <= int(m[1]) <= n_refs else "", parts[index])
                parts[index] = re.sub(r"[ \t]+([.,;:])", r"\1", parts[index])
            text = "".join(parts)
        text = _pdf_safe(text)
        if not text.strip():
            return
        size, leading = 9.0, 12.5
        for line in _pdf_wrap(text, content_w, size):
            if y_cursor + leading > content_bottom - 24:
                current_page = add_blank_page()
                y_cursor = margin
            current_page.insert_text(
                (margin, y_cursor + size), line,
                fontsize=size, fontname="helv", color=(0.12, 0.16, 0.24),
            )
            y_cursor += leading
        y_cursor += 6.0

    # 1. Executive Summary
    if rep.executiveSummary:
        render_heading("Executive Summary")
        render_paragraph(rep.executiveSummary)
    if rep.research_coverage:
        render_paragraph(rep.research_coverage)
    if snapshot:
        render_paragraph(
            f"Final audit accepted {snapshot.semantic_claims_count} supported statements, {snapshot.direct_quotes_count} literal quotations, "
            f"and {snapshot.structured_claims_count} cited data entries."
        )

    if diagnostics:
        render_heading("Publication Diagnostics & Stop Reasons")
        render_paragraph(
            f"Publication Status: {pub_status} | Publication Path: {pub_path} | "
            f"Stop Reason(s): {', '.join(stop_reasons) if stop_reasons else 'none recorded'}."
        )
    if pub_status == "FAILED" and getattr(inv, "failure_reason", None):
        render_paragraph(f"Audit / Publication Failure: {inv.failure_reason}")

    missing_traces = list(getattr(rep, "missing_requirement_traces", None) or [])
    unresolved_traces = [mt for mt in missing_traces if getattr(mt, "status", "") in ("verified_absence", "unverified", "missing")]
    if unresolved_traces:
        render_heading("Missing Requirements & Evidence Gaps")
        for mt in unresolved_traces:
            if not diagnostics:
                render_paragraph(f"- {mt.user_facing_gap or mt.description}")
                continue
            render_paragraph(
                f"- [{mt.status.upper()} | stage={mt.earliest_failed_stage}] {mt.user_facing_gap or mt.description} "
                f"(basis={mt.confidence_basis}, retry={mt.retry_outcome})"
            )

    if getattr(rep, "contradictoryEvidence", "") or getattr(rep, "contradicted_findings", None):
        render_heading("Conflicting Findings")
        if rep.contradictoryEvidence:
            render_paragraph(rep.contradictoryEvidence)
        for cf in (rep.contradicted_findings or []):
            if cf and cf != rep.contradictoryEvidence:
                render_paragraph(f"- {cf}")

    if any(cov.dimensions for cov in rep.objective_coverage.values()):
        from .evidence import DIMENSION_LABELS

        render_heading("Required Evidence Coverage")
        for cov in rep.objective_coverage.values():
            if cov.dimensions:
                entries = [f"{DIMENSION_LABELS.get(name, name)} — {value.status}" for name, value in cov.dimensions.items()]
                render_paragraph(f"{cov.label}: " + ", ".join(entries))

    if rep.methodology and diagnostics:
        render_heading("Methodology")
        for line in rep.methodology.splitlines():
            if line.strip() and not line.startswith("### "):
                render_paragraph(line.replace("**", "").replace("`", ""))

    # 2. Literature Inventory Table (wrapped cells, zero truncation)
    if rep.comparisonTable:
        render_heading("Literature Inventory & Bibliographic Comparison")
        col_widths = [215.0, 42.0, 165.0, 73.3]
        header_h = 18.0
        headers = ["Paper", "Year", "Venue", "Citations"]
        def render_table_header():
            nonlocal y_cursor
            x = margin
            for cell_w, label in zip(col_widths, headers):
                current_page.draw_rect(fitz.Rect(x, y_cursor, x + cell_w, y_cursor + header_h), color=(0.8, 0.85, 0.9), fill=(0.94, 0.96, 0.98))
                current_page.insert_text((x + 4, y_cursor + 12), label, fontsize=7.5, fontname="helv", color=(0.15, 0.2, 0.3))
                x += cell_w
            y_cursor += header_h

        for r_idx, row in enumerate(rep.comparisonTable):
            vals = [
                row.title or row.model,
                row.year or "Not reported",
                row.venue or "Not reported",
                row.citationCount or "Not reported",
            ]
            wrapped_cols = [
                _pdf_wrap(_pdf_safe(val_text), col_widths[idx] - 8.0, 7.5) or [_pdf_safe(val_text)]
                for idx, val_text in enumerate(vals)
            ]
            row_h = max(18.0, 6.0 + max(len(lines) for lines in wrapped_cols) * 10.0)
            previous_page = current_page.number
            check_space(row_h + header_h + 4)
            if r_idx == 0 or current_page.number != previous_page:
                render_table_header()
            x = margin
            bg_col = (1.0, 1.0, 1.0) if r_idx % 2 == 0 else (0.98, 0.98, 0.99)
            for idx, lines in enumerate(wrapped_cols):
                cell_w = col_widths[idx]
                current_page.draw_rect(fitz.Rect(x, y_cursor, x + cell_w, y_cursor + row_h), color=(0.85, 0.88, 0.92), fill=bg_col)
                line_y = y_cursor + 11.0
                for ln in lines:
                    current_page.insert_text((x + 4, line_y), ln, fontsize=7.5, fontname="helv", color=(0.2, 0.25, 0.35))
                    line_y += 10.0
                x += cell_w
            y_cursor += row_h
        y_cursor += 12.0

    # 2b. Evidence-Backed Method Comparison (only when verified evidence rows exist)
    if getattr(rep, "method_comparison", None):
        render_heading("Method Comparison" if len(rep.method_comparison) > 1 else "Method and Results")
        for mrow in rep.method_comparison:
            render_heading(mrow.method, level=2)
            anchor_id = rep.anchor_by_objective.get(mrow.objective_id)
            if anchor_id:
                anchor = next((p for p in [*rep.references, *rep.sources_consulted] if (p.canonical_id or p.id) == anchor_id), None)
                if anchor:
                    render_paragraph(f"Selected source — {anchor.title}")
            parts = (
                ("Mechanism", mrow.mechanism), ("Reported performance", mrow.reported_result),
                ("External tools", mrow.external_tools), ("Failure modes", mrow.failure_modes),
                ("Limitations", getattr(mrow, "limitations", "Not established")),
                ("Benchmarks in evidence", mrow.benchmark), ("Experimental conditions", mrow.experimental_conditions),
            )
            shown = False
            for label, value in parts:
                if value and not value.lower().startswith(("not established", "no verified")):
                    render_paragraph(f"{label} — {value.rstrip('.')}.")
                    shown = True
            if not shown:
                render_paragraph(mrow.reported_result)

    # 3. Detailed Research Findings
    if rep.findings:
        render_heading("Detailed Research Findings")
        for sec in rep.findings:
            render_heading(sec.sectionTitle, level=2)
            for p in sec.paragraphs:
                render_paragraph(p.text)

    # 4. Limitations
    limits = [line for line in rep.limitations if diagnostics or not line.startswith("Retrieval & Evidence Funnel:")]
    if limits:
        render_heading("Limitations & Boundary Conditions")
        for lim in limits:
            render_paragraph(f"- {lim}")

    # 5. Conclusion
    if rep.conclusion:
        render_heading("Conclusion")
        render_paragraph(rep.conclusion)

    # 6. Cited References
    cited_refs = getattr(rep, "cited_references", None) or rep.references
    if cited_refs:
        render_heading("References")
        for idx, ref in enumerate(cited_refs, 1):
            authors_fmt = ", ".join(ref.authors[:3]) + (" et al" if len(ref.authors) > 3 else "")
            ref_line = f"[{idx}] {ref.title} ({ref.publicationYear or 'year unavailable'}). {authors_fmt}. {ref.journalConference or ref.source}."
            if ref.pdfUrl and ref.pdfUrl.startswith("https://arxiv.org/pdf/") and ref.doi.lower().startswith("10.48550/arxiv."):
                ref_line += f" {ref.pdfUrl}"
            elif ref.doi:
                ref_line += f" DOI: {ref.doi}"
            render_paragraph(ref_line)

    # 7. Additional Sources Consulted (not directly cited)
    consulted_refs = getattr(rep, "sources_consulted", None) or []
    if consulted_refs:
        render_heading("Sources Consulted (Background Literature)")
        for ref in consulted_refs:
            authors_fmt = ", ".join(ref.authors[:3]) + (" et al" if len(ref.authors) > 3 else "")
            render_paragraph(f"- {ref.title} ({ref.publicationYear or 'year unavailable'}). {authors_fmt}. {ref.journalConference or ref.source}.")

    # 8. Evidence Appendix (Claim -> Page / Abstract Provenance Mapping)
    if getattr(rep, "evidence_appendix", None):
        render_heading("Evidence Appendix & Provenance Trace")
        for entry in rep.evidence_appendix:
            if not diagnostics:
                check_space(45)
                render_paragraph(
                    f'{entry.citation} {entry.paper_title} | {entry.page_or_source} | {entry.verdict}\n"{entry.quote}"',
                    preserve_source_quote=True,
                )
                continue
            nli_label = entry.nli_label or entry.verdict
            basis = f"; {entry.verification_basis}" if entry.verification_basis else ""
            quote = f'Exact quote: "{entry.quote}"'
            statement = f"{entry.claim} | {quote}" if entry.claim != entry.quote else quote
            render_paragraph(
                f"{entry.citation} [{entry.claim_id}] ({entry.paper_title} | {entry.page_or_source} | NLI={nli_label}{basis}, "
                f"numerical check={entry.numerical_check}): {statement}",
                preserve_source_quote=True,
            )

    # Running Footer on all pages
    total_pages = len(doc)
    for p_no in range(total_pages):
        p = doc[p_no]
        footer_text = f"ResearchLens Autonomous Academic Assistant   |   Page {p_no + 1} of {total_pages}"
        p.draw_line(fitz.Point(margin, page_h - 32), fitz.Point(page_w - margin, page_h - 32), color=(0.88, 0.90, 0.94), width=0.5)
        p.insert_text((margin, page_h - 20), footer_text, fontsize=7.5, fontname="helv", color=(0.55, 0.60, 0.68))

    return doc.tobytes()


def _build_pdf_report_fallback(inv: ResearchInvestigation, validate: bool = True) -> bytes:
    """Fallback PDF generator when PyMuPDF (fitz) is unavailable, emitting single-draw PDF content streams."""
    if validate and inv.report:
        from .report_validator import validate_report
        val_errors = validate_report(inv.report)
        if val_errors:
            logger.error("[PDF] Report validation failed; refusing to generate PDF: %s", val_errors)
            return b""

    lines_to_draw: list[tuple[float, str]] = [
        (13.0, "ResearchLens - Autonomous Academic Synthesis"),
    ]
    for q_line in wrap(_pdf_safe(f"Research Question: {inv.question}"), width=95):
        lines_to_draw.append((9.0, q_line))
    if inv.report:
        rep = inv.report
        if rep.executiveSummary:
            lines_to_draw.append((12.0, "Executive Summary"))
            for part in _pdf_safe(rep.executiveSummary).split(". "):
                if part.strip():
                    lines_to_draw.append((9.0, part.strip()))
        if rep.findings:
            lines_to_draw.append((12.0, "Detailed Research Findings"))
            for sec in rep.findings:
                lines_to_draw.append((10.5, _pdf_safe(sec.sectionTitle)))
                for para in sec.paragraphs:
                    lines_to_draw.append((9.0, _pdf_safe(para.text[:110])))
        if rep.conclusion:
            lines_to_draw.append((12.0, "Conclusion"))
            lines_to_draw.append((9.0, _pdf_safe(rep.conclusion[:110])))

    stream_cmds = ["BT"]
    y = 780.0
    for fsize, text_line in lines_to_draw:
        hex_str = _pdf_safe(text_line).encode("latin-1", "ignore").hex()
        stream_cmds.append(f"1 0 0 1 50 {y:.1f} Tm /F0 {fsize:.1f} Tf [<{hex_str}>]TJ")
        y -= (fsize + 6.0)
        if y < 60.0:
            break
    stream_cmds.append("ET")
    stream_bytes = "\n".join(stream_cmds).encode("latin-1")

    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.3 841.9] /Contents 4 0 R /Resources << /Font << /F0 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1") + stream_bytes + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)
