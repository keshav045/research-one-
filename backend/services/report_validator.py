"""Report Validation Gate
======================
Validates synthesized research reports before saving or PDF export.
Catches content regressions, hallucinations, repeated text, out-of-range
citations, raw error strings, and anchor contradictions.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ..models.schemas import AuditResult, Citation, CitationStatus, EvidenceRecord, Paper, ResearchReport
from .evidence import classify_source_text_type, verify_method_and_task_attribution
from .nli_verifier import (
    check_numerical_assertion,
    contextual_report_premise,
    match_derived_report_answer,
    matches_report_quote,
    matches_verified_report_claim,
    report_evidence_premise,
    select_report_evidence,
    verify_claim_against_premise,
)
from .text_utils import BROKEN_ABBREVIATION, literal_report_quote, split_into_sentences, without_literal_quote
from .query_planner import ranked_metrics

RAW_ERROR_PATTERNS = [
    re.compile(r"\bHTTP\s+[45]\d{2}\b"),  # Only flag actual HTTP 4xx/5xx error codes, not protocol mentions
    re.compile(r"\b(?:status|code|error)\s*[:=]?\s*429\b", re.IGNORECASE),
    re.compile(r'all:"'),
    re.compile(r"\bTraceback\b", re.IGNORECASE),
    re.compile(r"\b(?:does|did)\s+not\s+report\b[^.!?]*\b(?:full[- ]text\s+(?:was\s+)?unavailable|could not verify)\b", re.IGNORECASE),
]

MALFORMED_SYNTAX_PATTERNS = [
    re.compile(r"\(\s*(?:e\.g|i\.e)\.?\s*\[\d+\]", re.IGNORECASE),
    re.compile(r"\(\s*(?:e\.g|i\.e)\.?\s*\.?$", re.IGNORECASE),
    re.compile(r"(?:ignore\s+all\s+previous\s+instructions|<\|im_start\|>|<\|system\|>)", re.IGNORECASE),
]

_METHOD_FIELDS = (
    "mechanism", "benchmark", "dataset", "model", "baseline", "reported_result",
    "external_tools", "failure_modes", "experimental_conditions", "limitations",
)
_EMPTY_METHOD_VALUES = {
    "not established", "not established in retrieved evidence", "no verified empirical evidence retrieved",
    "no supporting claims verified for this objective.",
}


def _method_claims(value: str) -> list[str]:
    if value.strip().casefold() in _EMPTY_METHOD_VALUES:
        return []
    return [sentence for part in re.split(r"(?<=\]);\s+", value) for sentence in split_into_sentences(part)]


def validate_report(report: ResearchReport) -> list[str]:
    """
    Validates a ResearchReport against quality and integrity invariants.
    Returns a list of validation failure descriptions (empty if valid).
    """
    problems: list[str] = []
    if not report:
        return ["Report object is None or empty."]

    # 1. Section text extraction
    section_texts: dict[str, list[str]] = {}
    if report.executiveSummary:
        section_texts["Executive Summary"] = [report.executiveSummary]
    
    findings_texts = []
    if report.findings:
        for idx, sec in enumerate(report.findings):
            sec_title = sec.sectionTitle.strip() if sec.sectionTitle else f"Section {idx+1}"
            if not sec.paragraphs:
                problems.append(f"Empty section heading with no content: '{sec_title}'")
            for p in sec.paragraphs:
                p_text = (p.text or "").strip()
                if not p_text:
                    problems.append(f"Empty paragraph in section '{sec_title}'")
                else:
                    findings_texts.append(p_text)
                    # Check claims without a citation in findings
                    if not p.citations and not re.search(r"\[\d+\]", p_text):
                        problems.append(f"Claim paragraph in '{sec_title}' has no citations: '{p_text[:60]}...'")
    section_texts["Findings"] = findings_texts

    if report.limitations:
        section_texts["Limitations"] = [str(l) for l in report.limitations]
    if report.conclusion:
        section_texts["Conclusion"] = [report.conclusion]

    # 2. Check for repeated paragraphs across sections (allow concise 1-finding executive summary)
    finding_para_count = len(section_texts.get("findings", []))
    para_seen: dict[str, str] = {}
    for sec_name, paras in section_texts.items():
        for p in paras:
            p_clean = " ".join(p.split()).lower()
            if len(p_clean) > 30:
                prev_sec = para_seen.get(p_clean)
                if prev_sec is not None:
                    if not (finding_para_count <= 1 and prev_sec == "Executive Summary"):
                        problems.append(f"Repeated paragraph detected: '{p[:70]}...'")
                para_seen[p_clean] = sec_name

    # 3. Check for the same sentence longer than 40 chars in more than one section
    sentence_to_sections: dict[str, list[str]] = {}
    for sec_name, paras in section_texts.items():
        for p in paras:
            sentences = split_into_sentences(p)
            for s in sentences:
                s_norm = " ".join(re.sub(r"\[\d+\]", "", s).split()).strip().lower()
                if len(s_norm) > 40:
                    if s_norm not in sentence_to_sections:
                        sentence_to_sections[s_norm] = []
                    if sec_name not in sentence_to_sections[s_norm]:
                        sentence_to_sections[s_norm].append(sec_name)

    for s_norm, sections in sentence_to_sections.items():
        if len(sections) > 1:
            problems.append(
                f"Sentence longer than 40 characters appears in multiple sections ({', '.join(sections)}): '{s_norm[:70]}...'"
            )

    # 4. Check for citation markers outside 1..len(references)
    ref_count = len(report.references) if report.references else 0
    all_text = " ".join(
        [report.executiveSummary or ""]
        + findings_texts
        + [str(l) for l in report.limitations or []]
        + [report.conclusion or ""]
    )
    citation_markers = [
        int(m) for paragraphs in section_texts.values() for paragraph in paragraphs
        for sentence in split_into_sentences(paragraph)
        for m in re.findall(r"\[(\d+)\]", without_literal_quote(sentence))
    ]
    for n in citation_markers:
        if n < 1 or n > ref_count:
            problems.append(f"Citation marker [{n}] is outside valid reference range 1..{ref_count}")

    # 5. Check for raw error strings
    for pattern in RAW_ERROR_PATTERNS:
        matches = pattern.findall(all_text)
        if matches:
            problems.append(f"Raw error string detected in report text matching pattern '{pattern.pattern}'")

    # 6. Check for anchor contradiction
    conc_lower = (report.conclusion or "").lower()
    method_lower = (report.methodology or "").lower()
    exec_lower = (report.executiveSummary or "").lower()
    has_anchor_missing = any("not identified" in t for t in [conc_lower, method_lower, exec_lower])
    has_high_confidence = any("confidence: high" in t or "confidence is high" in t for t in [conc_lower, method_lower])
    if has_anchor_missing and has_high_confidence:
        problems.append("Anchor contradiction: anchor is not identified but confidence is stated as high.")

    # 7. Check for malformed sentence artifacts / injection strings
    for pat in MALFORMED_SYNTAX_PATTERNS:
        if pat.search(all_text):
            problems.append(f"Malformed syntax or prompt artifact detected matching '{pat.pattern}'")

    return problems


_NONFACTUAL_PREFIXES = (
    "decision synthesis for",
    "foundational anchor paper",
    "anchor confidence:",
    "well-supported objectives:",
    "evidence spans all",
    "provenance breakdown:",
    "claims marked abstract-only",
    "citation integrity:",
    "findings verified with",
    "all findings verified",
    "research coverage is",
    "evidence was insufficient for ",
    "insufficient verified evidence remained after final audit",
    "no corroborating empirical literature",
    "warnings:",
    "the source paper is uncertain",
    "source paper uncertain",
    "no definitive foundational",
    "investigated ",
)


def _is_nonfactual_framing(sent: str) -> bool:
    low = sent.strip().lower()
    if re.search(r"\[\d+\]", sent):
        return False
    if any(low.startswith(p) for p in _NONFACTUAL_PREFIXES):
        return True
    if not re.search(r"\[\d+\]", sent) and any(
        k in low for k in (
            "anchor confidence",
            "citation integrity",
            "full-text unverified",
            "insufficient verified evidence",
            "does not report a value",
            "does not report ",
            "could not verify",
            "full text was unavailable",
            "evidence remains insufficient",
            "evidence gaps prevented",
            "no retrieved passage provided",
        )
    ):
        return True
    return False


def _has_syntax_defect(sent: str) -> Optional[str]:
    for pat in MALFORMED_SYNTAX_PATTERNS:
        if pat.search(sent):
            return f"malformed syntax/artifact matching '{pat.pattern}'"
    if BROKEN_ABBREVIATION.search(sent) or sent.count("(") != sent.count(")") or sent.count("[") != sent.count("]"):
        return "unbalanced brackets in sentence"
    return None


def _split_conclusion_sentences(text: str) -> list[str]:
    """Split conclusion text into sentences without splitting inside a quoted Decision Synthesis question."""
    raw = (text or "").strip()
    if not raw:
        return []
    m_ds = re.match(r'^(Decision Synthesis for "[^"]+":?)\s*(.*)$', raw, re.I)
    if m_ds:
        head = m_ds.group(1).strip()
        tail = m_ds.group(2).strip()
        return ([head] if head else []) + (split_into_sentences(tail) if tail else [])
    return split_into_sentences(raw)


def _check_author_alignment(
    sent: str,
    badges: list[int],
    references: list[Paper],
    matched_claims: Optional[list[Citation]] = None,
) -> Optional[str]:
    authors_cited = re.findall(r"\b([A-Z][a-zA-Z\-]+)\s+et\s+al\.?", sent)
    if not authors_cited or not badges or not references:
        return None
    for auth in authors_cited:
        matched_any = False
        for b in badges:
            if 1 <= b <= len(references):
                ref_p = references[b - 1]
                all_auths = " ".join(getattr(ref_p, "authors", []) or []).lower()
                if re.search(rf"\b{re.escape(auth.casefold())}\b", all_auths):
                    matched_any = True
                    break
        if not matched_any and matched_claims:
            # Allow embedded bibliography/comparison citations verbatim inside the cited paper's verified source passage
            if any(
                re.search(rf"\b{re.escape(auth)}\s+et\s+al\.?", f"{getattr(c, 'claim', '')} {getattr(c, 'passage', '')}", re.I)
                for c in matched_claims
            ):
                matched_any = True
        if not matched_any:
            return f"author '{auth} et al.' does not match authors of cited reference(s) {badges}"
    return None


def _is_verified_source_claim(hypothesis: str, cit: Citation, field: Optional[str], *, literal: bool = False) -> bool:
    def normalize(text: str) -> str:
        return " ".join(text.casefold().split()).rstrip(".!? ")

    target = normalize(hypothesis)
    if not target or cit.status != CitationStatus.VERIFIED:
        return False
    if literal:
        return matches_report_quote(hypothesis, cit)
    if field in ("benchmark", "dataset", "model", "baseline"):
        return bool(re.search(rf"(?<!\w){re.escape(target)}(?!\w)", normalize(cit.highlightSentence or cit.claim)))
    return matches_verified_report_claim(hypothesis, cit)


def source_credit(paper: Paper, badge: int) -> str:
    """Render a bibliographic line from the actual reference, separate from claims."""
    year = f" ({paper.publicationYear})" if paper.publicationYear else ""
    return f'The paper is “{paper.title}”{year} [{badge}].'


def audit_final_report(
    report: ResearchReport,
    citations: list[Citation],
    evidence_records: Optional[list[EvidenceRecord]] = None,
    papers: Optional[list[Paper]] = None,
) -> tuple[AuditResult, list[dict[str, Any]]]:
    """
    Stage 07 Post-Generation Final Audit:
    Audits EVERY claim sentence across final executiveSummary, findings, conclusion,
    and factual method_comparison entries against cited passages via NLI, numerical/unit/dataset
    consistency, citation range mapping, author alignment, and syntax hygiene.
    """
    references = list(report.references or [])
    ev_by_id = {getattr(e, "claim_id", ""): e for e in (evidence_records or [])}
    paper_id_to_cites: dict[str, list[Citation]] = {}
    for c in citations:
        if c.status in (CitationStatus.VERIFIED, CitationStatus.PARTIALLY_SUPPORTED):
            paper_id_to_cites.setdefault(c.paperId, []).append(c)

    segments: list[tuple[str, str, dict[str, Any]]] = []
    if report.executiveSummary:
        for s in split_into_sentences(report.executiveSummary):
            segments.append(("executiveSummary", s, {}))
    for sec in (report.findings or []):
        for para in (sec.paragraphs or []):
            for s in split_into_sentences(para.text):
                segments.append((f"findings:{sec.sectionTitle}", s, {}))
    if report.conclusion:
        for s in _split_conclusion_sentences(report.conclusion):
            segments.append(("conclusion", s, {}))
    for index, row in enumerate(report.method_comparison):
        for field in _METHOD_FIELDS:
            for sentence in _method_claims(getattr(row, field)):
                segments.append((f"method_comparison:{row.method}:{field}", sentence, {"row_index": index, "field": field, "method": row.method}))

    known_obj_labels = [
        getattr(cov, "label", "") for cov in (report.objective_coverage or {}).values() if getattr(cov, "label", "")
    ] or [row.method for row in (report.method_comparison or []) if getattr(row, "method", "")]

    audited = 0
    supported = 0
    unsupported = 0
    contradicted = 0
    direct_quotes = 0
    semantic_claims = 0
    structured_claims = 0
    citation_links = 0
    resolvable_links = 0
    supporting_links = 0
    published_evidence_ids: set[str] = set()
    nonfactual_count = 0
    unresolved_attribution_count = 0
    missing_citation_ids: list[str] = []
    stale_citation_ids: list[str] = []
    numerical_mismatches: list[str] = []
    text_hygiene_issues: list[str] = []
    issues: list[str] = []
    failed_items: list[dict[str, Any]] = []
    supported_source_types: list[str] = []

    for section_name, sent, location in segments:
        clean_sent = sent.strip()
        if not clean_sent:
            continue

        item = {"section": section_name, "sentence": clean_sent, **location}
        defects = []
        for raw_pat in RAW_ERROR_PATTERNS:
            if raw_pat.search(clean_sent):
                defects.append(("raw_error", "Raw error string"))
                break
        syn_err = _has_syntax_defect(clean_sent)
        if syn_err:
            defects.append(("syntax", syn_err))
        src_text_type = classify_source_text_type(clean_sent)
        if src_text_type in ("keywords", "instruction"):
            defects.append(("text_hygiene", f"Non-finding source text ({src_text_type})"))
        if defects:
            audited += 1
            unsupported += 1
            for kind, reason in defects:
                text_hygiene_issues.append(f"[{section_name}] {reason}: {clean_sent[:60]}")
                failed_items.append({**item, "reason": reason, "kind": kind})
            continue

        if not location and _is_nonfactual_framing(clean_sent):
            nonfactual_count += 1
            continue
        if section_name == "executiveSummary" and any(
            clean_sent == source_credit(ref, idx) and paper_id_to_cites.get(ref.id)
            for idx, ref in enumerate(references, 1)
        ):
            # Check the exact title, year and badge against the bibliography.
            # Bibliographic metadata alone cannot establish an answer.
            nonfactual_count += 1
            continue

        audited += 1
        literal = literal_report_quote(clean_sent)
        badges = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", without_literal_quote(clean_sent))))
        citation_links += len(badges)
        hypothesis = literal or re.sub(r"\[\d+(?:,\s*\d+)*\]", "", clean_sent).strip()
        hypothesis = re.sub(r"\(abstract-supported;\s*full-text unverified\)", "", hypothesis, flags=re.IGNORECASE).strip()

        if not badges:
            unsupported += 1
            issues.append(f"[{section_name}] Missing inline citation [n]: '{clean_sent[:70]}'")
            missing_citation_ids.append(f"{section_name}:{audited}")
            failed_items.append({**item, "reason": "missing_citation", "kind": "unsupported", "badges": []})
            continue

        field = location.get("field")
        matches: list[Citation] = []
        failures: list[tuple[str, str]] = []
        for badge in badges:
            if not 1 <= badge <= len(references):
                stale_citation_ids.append(f"[{badge}]")
                failures.append(("unsupported", f"Citation [{badge}] is outside the reference list."))
                continue
            resolvable_links += 1
            candidates = paper_id_to_cites.get(references[badge - 1].id, [])
            if not candidates:
                failures.append(("unsupported", f"Citation [{badge}] has no verified evidence."))
                continue
            direct_candidates = [
                c for c in candidates if _is_verified_source_claim(hypothesis, c, field, literal=literal is not None)
            ]
            if not literal and (author_error := _check_author_alignment(clean_sent, [badge], references, matched_claims=direct_candidates)):
                failures.append(("author_mismatch", author_error))
                continue
            derived = match_derived_report_answer(hypothesis, candidates) if not literal else None
            direct = bool(direct_candidates or derived)
            selected = derived or select_report_evidence(hypothesis, direct_candidates or candidates)
            if direct_candidates and not derived:
                selected = selected[:1]
            if literal and not direct:
                failures.append(("unsupported", f"The literal quotation does not match the evidence for [{badge}]."))
                continue
            premise, source_tags = report_evidence_premise(hypothesis, selected)
            if literal:
                premise = literal
            num_status, num_reasons = check_numerical_assertion(hypothesis, premise)
            if num_status == "failed":
                reason = f"Numerical/dataset mismatch for [{badge}]: {'; '.join(num_reasons)}"
                numerical_mismatches.append(f"[{section_name}] {reason}")
                failures.append(("numerical_mismatch", reason))
                continue
            target_method = location.get("method")
            if not target_method and section_name.startswith("findings:"):
                sec_lbl = section_name.split(":", 1)[1]
                if sec_lbl in known_obj_labels:
                    target_method = sec_lbl
            attr_res = verify_method_and_task_attribution(
                claim_text=hypothesis,
                passage_text=" ".join(c.passage for c in selected) or premise,
                objective_label=target_method or "",
                all_objective_labels=known_obj_labels,
                question=getattr(report, "original_question", "") or "",
            )
            ma = attr_res.get("method_attribution", {})
            bc = attr_res.get("benchmark_condition", {})
            if not ma.get("passed", True):
                unresolved_attribution_count += 1
                failures.append(("misattribution", ma.get("reason") or f"Critical method attribution mismatch for {target_method or section_name}"))
                continue
            if (field == "reported_result" or ranked_metrics(report.original_question) or re.search(r"\d+(?:\.\d+)?\s*%", hypothesis)) and not bc.get("passed", True):
                unresolved_attribution_count += 1
                failures.append(("misattribution", bc.get("reason") or f"Benchmark/task condition mismatch for {target_method or section_name}"))
                continue
            if not direct:
                verification = verify_claim_against_premise(hypothesis, contextual_report_premise(premise, hypothesis, source_tags))
                if verification["verdict"] != "verified":
                    kind = "contradicted" if verification["verdict"] == "contradicted" else "unsupported"
                    failures.append((kind, f"Citation [{badge}]: {verification['reasoning']}"))
                    continue
            matches.extend(selected)
            supporting_links += 1

        if failures:
            kind, reason = next((failure for failure in failures if failure[0] != "unsupported"), failures[0])
            if kind == "unsupported":
                unsupported += 1
            else:
                contradicted += 1
            issues.extend(f"[{section_name}] {message}" for _, message in failures)
            failed_items.append({**item, "reason": reason, "kind": kind, "badges": badges})
            continue

        supported += 1
        if literal:
            direct_quotes += 1
        elif field in ("benchmark", "dataset", "model", "baseline"):
            structured_claims += 1
        else:
            semantic_claims += 1
        for cite in matches:
            evidence_id = cite.evidence_id or cite.id
            if field not in ("benchmark", "dataset", "model", "baseline"):
                published_evidence_ids.add(evidence_id)
            ev_obj = ev_by_id.get(evidence_id)
            supported_source_types.append(getattr(ev_obj, "source_type", None) or cite.source_type)

    # Also integrate structural validate_report findings (excluding missing-ref warnings on empty minimal test stubs handled cleanly)
    val_errs = validate_report(report)
    for ve in val_errs:
        if "outside valid reference range" in ve or "Raw error string" in ve or "Anchor contradiction" in ve or "Malformed syntax" in ve:
            if ve not in issues:
                issues.append(ve)

    integrity_ratio = (round(supported / audited, 3) if audited > 0 else None)
    integrity_display = (f"{supported}/{audited} ({supported / audited:.1%})" if audited > 0 else "N/A (0/0 audited claims)")
    ft_cnt = sum(1 for t in supported_source_types if t == "full_text")
    ab_cnt = sum(1 for t in supported_source_types if t == "abstract_only")
    tot_sup = ft_cnt + ab_cnt
    ft_share = round(ft_cnt / tot_sup, 3) if tot_sup > 0 else None
    ab_share = round(ab_cnt / tot_sup, 3) if tot_sup > 0 else None

    passed = (
        unsupported == 0
        and contradicted == 0
        and not missing_citation_ids
        and not stale_citation_ids
        and not numerical_mismatches
        and not text_hygiene_issues
        and not issues
    )

    valid_cite_ids = {c.id for c in citations if c.status in (CitationStatus.VERIFIED, CitationStatus.PARTIALLY_SUPPORTED)}
    unresolved_comparison_cites = sum(
        1
        for row in (report.comparisonTable or [])
        if (getattr(row, "citationId", "") or "").strip()
        and (getattr(row, "citationId", "") or "").strip() not in valid_cite_ids
    )
    unresolved_attribution_count += unresolved_comparison_cites
    if report.objective_coverage:
        cov_objs = list(report.objective_coverage.values())
        complete_objs = sum(
            1
            for c in cov_objs
            if getattr(c, "status", "") in ("COVERED", "COMPLETE")
            and (all(d.status == "supported" for d in c.dimensions.values()) if c.dimensions else True)
        )
        total_objs = len(cov_objs)
        completeness_str = f"Complete ({complete_objs}/{total_objs} objectives)" if complete_objs == total_objs and total_objs else f"Partial ({complete_objs}/{total_objs} objectives complete)"
    elif report.missing_objectives:
        completeness_str = f"Partial (missing: {', '.join(report.missing_objectives)})"
    else:
        completeness_str = "Complete" if supported > 0 else "Insufficient evidence"

    result = AuditResult(
        passed=passed,
        audited_claims_count=audited,
        supported_claims_count=supported,
        unsupported_claims_count=unsupported,
        contradicted_claims_count=contradicted,
        rejected_claims_count=unsupported + contradicted,
        direct_quotes_count=direct_quotes,
        semantic_claims_count=semantic_claims,
        structured_claims_count=structured_claims,
        citation_links_count=citation_links,
        resolvable_citation_links_count=resolvable_links,
        supporting_citation_links_count=supporting_links,
        published_evidence_ids=sorted(published_evidence_ids),
        nonfactual_framing_count=nonfactual_count,
        missing_citation_ids=missing_citation_ids,
        stale_citation_ids=list(dict.fromkeys(stale_citation_ids)),
        numerical_mismatches=numerical_mismatches,
        text_hygiene_issues=text_hygiene_issues,
        integrity_ratio=integrity_ratio,
        integrity_display=integrity_display,
        citation_support_display=integrity_display,
        answer_completeness_display=completeness_str,
        unresolved_attribution_count=unresolved_attribution_count,
        full_text_claim_share=ft_share,
        abstract_claim_share=ab_share,
        issues=issues,
    )
    return result, failed_items


def repair_final_report(
    report: ResearchReport,
    failed_items: list[dict[str, Any]],
    citations: list[Citation],
    *,
    final_strip: bool = False,
) -> tuple[ResearchReport, list[str]]:
    """
    Bounded Stage 07 repair handler:
    - Fixes author-badge mismatches when an alternative cited reference matches the author name.
    - Strips syntax fragments such as '(e.g'.
    - Strips or replaces unsupported/contradicted claims (using verified claims when possible,
      or removing them cleanly when exhausted / final_strip=True so zero unverified claims remain).
    """
    if not failed_items:
        return report, []

    actions: list[str] = []
    references = list(report.references or [])
    failed_norms = {
        (item["section"], item.get("row_index"), item["sentence"].casefold()): item
        for item in failed_items if "sentence" in item
    }

    def _repair_sentences(sentences: list[str], section: str, row_index: Optional[int] = None) -> list[str]:
        kept: list[str] = []
        for s in sentences:
            fail = failed_norms.get((section, row_index, s.casefold()))
            if not fail:
                kept.append(s)
                continue
            kind = fail.get("kind", "unsupported")
            if kind == "syntax":
                cleaned = BROKEN_ABBREVIATION.sub("", s)
                cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned).strip()
                if cleaned and not _has_syntax_defect(cleaned):
                    kept.append(cleaned)
                    actions.append(f"Cleaned syntax artifact in sentence: '{cleaned[:50]}'")
                    continue
            elif kind == "author_mismatch" and not final_strip and references:
                m_auth = re.search(r"\b([A-Z][a-zA-Z\-]+)\s+et\s+al\.?", s)
                if m_auth:
                    auth = m_auth.group(1).lower()
                    new_badge = next(
                        (idx + 1 for idx, p in enumerate(references) if auth in " ".join(getattr(p, "authors", []) or []).lower()),
                        None,
                    )
                    if new_badge:
                        repaired_s = re.sub(r"\[\d+\]", f"[{new_badge}]", s)
                        kept.append(repaired_s)
                        actions.append(f"Realigned citation badge to [{new_badge}] for author '{m_auth.group(1)}'")
                        continue
            actions.append(f"Removed unsupported/contradicted claim ({kind}): '{s[:60]}'")
        return kept

    citations_by_badge: dict[int, list[Citation]] = {}
    badges_by_paper = {paper.id: idx for idx, paper in enumerate(references, 1)}
    for cite in citations:
        badge = badges_by_paper.get(cite.paperId)
        if badge and cite.status == CitationStatus.VERIFIED:
            citations_by_badge.setdefault(badge, []).append(cite)

    affected_rows = {item["row_index"] for item in failed_items if "row_index" in item}
    for index in affected_rows:
        row = report.method_comparison[index]
        fields = [item["field"] for item in failed_items if item.get("row_index") == index]
        for field in dict.fromkeys(fields):
            kept = _repair_sentences(_method_claims(getattr(row, field)), f"method_comparison:{row.method}:{field}", index)
            setattr(row, field, "; ".join(kept) or "Not established")
        badges = list(dict.fromkeys(
            int(n) for field in _METHOD_FIELDS for sent in _method_claims(getattr(row, field))
            for n in re.findall(r"\[(\d+)\]", without_literal_quote(sent))
        ))
        row.citation_id = ", ".join(f"[{badge}]" for badge in badges)
        remaining_cites = [c for badge in badges for c in citations_by_badge.get(badge, [])]
        remaining_ids = {c.evidence_id for c in remaining_cites if c.evidence_id}
        row.evidence_ids = [eid for eid in row.evidence_ids if eid in remaining_ids]
        relevant_cites = [c for c in remaining_cites if c.evidence_id in row.evidence_ids] or remaining_cites
        source_types = {c.source_type for c in relevant_cites}
        row.source_type = next(iter(source_types)) if len(source_types) == 1 else ("mixed" if source_types else "none")
        row.attribution = "Author-reported" if badges else ""

    if report.executiveSummary:
        kept = _repair_sentences(split_into_sentences(report.executiveSummary), "executiveSummary")
        if kept:
            report.executiveSummary = " ".join(kept)
        else:
            # Never re-inject failed citations or invalid badges; reconstruct only from verified clean citations
            invalid_badges = {
                b
                for item in failed_items
                if any(k in str(item.get("reason") or "").lower() for k in ("no verified evidence", "outside the reference list"))
                for b in (item.get("badges") or [])
            }
            failed_texts = {" ".join(str(item.get("sentence") or "").split()).lower() for item in failed_items}
            clean_cites = [
                c for c in (citations or [])
                if (badges_by_paper.get(c.paperId) or getattr(c, "badgeNumber", None)) not in invalid_badges
                and " ".join((c.claim or "").split()).lower() not in failed_texts
                and not any(re.sub(r"\[\d+\]", "", " ".join((c.claim or "").split()).lower()).rstrip(". ") in ft for ft in failed_texts if ft)
            ]
            fallback_exec: list[str] = []
            seen_fb_s = set()
            for c in clean_cites[:6]:
                badge = badges_by_paper.get(c.paperId) or getattr(c, "badgeNumber", None)
                c_clean = (c.claim or "").strip().rstrip(". ")
                if (
                    badge
                    and 1 <= badge <= len(references)
                    and c_clean
                    and c_clean.lower() not in seen_fb_s
                    and getattr(c, "support_type", "semantic") != "quote"
                ):
                    # Verify the clean claim actually passes audit against its citation
                    if (
                        _is_verified_source_claim(c_clean, c, None, literal=False)
                        and not _check_author_alignment(f"{c_clean} [{badge}].", [badge], references, matched_claims=[c])
                        and check_numerical_assertion(c_clean, getattr(c, "passage", "") or c_clean)[0] != "failed"
                    ):
                        seen_fb_s.add(c_clean.lower())
                        fallback_exec.append(f"{c_clean} [{badge}].")
            if getattr(report, "missing_requirement_traces", None):
                gaps = [mt.user_facing_gap for mt in report.missing_requirement_traces if getattr(mt, "status", "") in ("verified_absence", "unverified", "missing") and getattr(mt, "user_facing_gap", "")]
                if gaps:
                    fallback_exec.append(gaps[0].rstrip(". ") + ".")
            report.executiveSummary = " ".join(fallback_exec[:3]) or "Insufficient verified evidence was available for the summary."

    repaired_findings = []
    for sec in (report.findings or []):
        new_paras = []
        for para in (sec.paragraphs or []):
            fixed_text = " ".join(_repair_sentences(split_into_sentences(para.text), f"findings:{sec.sectionTitle}"))
            if fixed_text:
                # Filter citations to those still referenced in fixed_text
                remaining_badges = {int(n) for s in split_into_sentences(fixed_text)
                                    for n in re.findall(r"\[(\d+)\]", without_literal_quote(s))}
                new_cites = [c for c in (para.citations or []) if badges_by_paper.get(c.paperId) in remaining_badges]
                present = {badges_by_paper[c.paperId] for c in new_cites}
                for badge in sorted(remaining_badges - present):
                    new_cites.extend(citations_by_badge.get(badge, []))
                para.text = fixed_text
                para.citations = new_cites
                new_paras.append(para)
            else:
                report.insufficient_evidence.append(f"{sec.sectionTitle}: Claims removed after failing final grounding audit.")
        if new_paras:
            sec.paragraphs = new_paras
            repaired_findings.append(sec)
    report.findings = repaired_findings

    if report.conclusion:
        report.conclusion = " ".join(_repair_sentences(_split_conclusion_sentences(report.conclusion), "conclusion"))

    return report, actions


def freeze_audited_report(report: ResearchReport, audit: AuditResult) -> None:
    """Use the same final metrics for persisted data, exports, and the conclusion."""
    report.audit_frozen = True
    report.audit_snapshot = audit.model_copy(deep=True)
    report.integrity_numerator = audit.supported_claims_count
    report.integrity_denominator = audit.audited_claims_count
    report.integrity_display = audit.integrity_display
    report.integrity_definition = "Supported factual statements / audited factual statements in the published report."
    report.full_text_claim_share = audit.full_text_claim_share
    report.abstract_claim_share = audit.abstract_claim_share
    if report.technique_comparison:
        report.technique_comparison = [
            {"technique": row.method, "category": "Empirical Finding", "impact": row.reported_result,
             "evidence_status": "QUOTE" if literal_report_quote(row.reported_result) else "VERIFIED"}
            for row in report.method_comparison if _method_claims(row.reported_result)
        ]

    if report.objective_coverage:
        published = set(audit.published_evidence_ids)
        totals = {"objectives": 0, "complete": 0, "dimensions": 0, "supported": 0}
        report.missing_objectives = []
        for coverage in report.objective_coverage.values():
            ids = published.intersection(coverage.evidence_ids)
            coverage.published_claims_count = len(ids)
            if not ids:
                coverage.status = "MISSING"
                report.missing_objectives.append(coverage.label)
                report.concept_coverage[coverage.label] = "INSUFFICIENT"
            for dimension in coverage.dimensions.values():
                dimension.supporting_evidence_ids = [item for item in dimension.supporting_evidence_ids if item in ids]
                dimension.partial_evidence_ids = [item for item in dimension.partial_evidence_ids if item in ids]
                dimension.status = "supported" if dimension.supporting_evidence_ids else "partial" if dimension.partial_evidence_ids else "missing"
            if coverage.dimensions:
                count = sum(d.status == "supported" for d in coverage.dimensions.values())
                totals["dimensions"] += len(coverage.dimensions)
                totals["supported"] += count
                totals["objectives"] += 1
                totals["complete"] += count == len(coverage.dimensions)
                if ids:
                    if count != len(coverage.dimensions):
                        coverage.status = "PARTIAL"
                    report.concept_coverage[coverage.label] = "VERIFIED" if count == len(coverage.dimensions) else "PARTIAL"
        if totals["dimensions"]:
            report.research_coverage = (
                f"Verified evidence fully covers {totals['complete']} of {totals['objectives']} required objectives "
                f"and supports {totals['supported']} of {totals['dimensions']} required dimensions."
            )
            completeness_frozen = (
                f"Complete ({totals['complete']}/{totals['objectives']} objectives, {totals['supported']}/{totals['dimensions']} dimensions)"
                if totals["complete"] == totals["objectives"]
                else f"Partial ({totals['complete']}/{totals['objectives']} objectives, {totals['supported']}/{totals['dimensions']} dimensions)"
            )
            audit.answer_completeness_display = completeness_frozen
            report.audit_snapshot.answer_completeness_display = completeness_frozen

    if report.audit_frozen and not audit.passed and not report.publication_status:
        report.publication_status = "failed"
    kept = [s for s in _split_conclusion_sentences(report.conclusion) if not (
        s.casefold().startswith(("citation integrity:", "provenance breakdown:"))
        or (s.casefold().startswith("evidence was insufficient for ") and s.endswith(" after the final audit."))
    )]
    kept.append(f"Citation integrity: {audit.integrity_display}.")
    if report.missing_objectives and report.objective_coverage:
        kept.append(f"Evidence was insufficient for {', '.join(report.missing_objectives)} after the final audit.")
    if audit.full_text_claim_share is not None and audit.abstract_claim_share is not None:
        kept.append(f"Provenance breakdown: {audit.full_text_claim_share:.1%} full-text support and {audit.abstract_claim_share:.1%} abstract-only support.")
    report.conclusion = " ".join(kept)
