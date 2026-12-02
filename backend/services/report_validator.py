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
from .nli_verifier import check_numerical_assertion, verify_claim_against_premise
from .text_utils import split_into_sentences

RAW_ERROR_PATTERNS = [
    re.compile(r"\bHTTP\s+[45]\d{2}\b"),  # Only flag actual HTTP 4xx/5xx error codes, not protocol mentions
    re.compile(r"\b(?:status|code|error)\s*[:=]?\s*429\b", re.IGNORECASE),
    re.compile(r'all:"'),
    re.compile(r"\bTraceback\b", re.IGNORECASE),
]

MALFORMED_SYNTAX_PATTERNS = [
    re.compile(r"\(\s*(?:e\.g|i\.e)\.?\s*\[\d+\]", re.IGNORECASE),
    re.compile(r"\(\s*(?:e\.g|i\.e)\.?\s*\.?$", re.IGNORECASE),
    re.compile(r"(?:ignore\s+all\s+previous\s+instructions|<\|im_start\|>|<\|system\|>)", re.IGNORECASE),
]

_NEGATION = re.compile(r"\b(?:no|not|never|neither|nor|without|cannot)\b|n['’]t\b", re.IGNORECASE)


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

    # 2. Check for repeated paragraphs across sections
    para_seen = set()
    for sec_name, paras in section_texts.items():
        for p in paras:
            p_clean = " ".join(p.split()).lower()
            if len(p_clean) > 30:
                if p_clean in para_seen:
                    problems.append(f"Repeated paragraph detected: '{p[:70]}...'")
                para_seen.add(p_clean)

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
    citation_markers = [int(m) for m in re.findall(r"\[(\d+)\]", all_text)]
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
    "no corroborating empirical literature",
    "warnings:",
    "the source paper is uncertain",
    "source paper uncertain",
    "no definitive foundational",
    "investigated ",
)


def _is_nonfactual_framing(sent: str) -> bool:
    low = sent.strip().lower()
    if any(low.startswith(p) for p in _NONFACTUAL_PREFIXES):
        return True
    if not re.search(r"\[\d+\]", sent) and any(
        k in low for k in (
            "anchor confidence",
            "citation integrity",
            "full-text unverified",
            "insufficient verified evidence",
        )
    ):
        return True
    return False


def _has_syntax_defect(sent: str) -> Optional[str]:
    for pat in MALFORMED_SYNTAX_PATTERNS:
        if pat.search(sent):
            return f"malformed syntax/artifact matching '{pat.pattern}'"
    if sent.count("(") > sent.count(")") or sent.count("[") != sent.count("]"):
        return "unbalanced brackets in sentence"
    return None


def _check_author_alignment(sent: str, badges: list[int], references: list[Paper]) -> Optional[str]:
    authors_cited = re.findall(r"\b([A-Z][a-zA-Z\-]+)\s+et\s+al\.?", sent)
    if not authors_cited or not badges or not references:
        return None
    for auth in authors_cited:
        matched_any = False
        for b in badges:
            if 1 <= b <= len(references):
                ref_p = references[b - 1]
                all_auths = " ".join(getattr(ref_p, "authors", []) or []).lower()
                if auth.lower() in all_auths:
                    matched_any = True
                    break
        if not matched_any:
            return f"author '{auth} et al.' does not match authors of cited reference(s) {badges}"
    return None


def _sentence_overlaps_citation(hypothesis: str, cit: Citation) -> bool:
    """Check high token containment against citation claim/passage when verbatim normalized."""
    h_norm = re.sub(r"[^a-z0-9\s]", "", hypothesis.lower()).strip()
    c_norm = re.sub(r"[^a-z0-9\s]", "", f"{cit.claim} {cit.passage}".lower()).strip()
    if not h_norm:
        return False
    if h_norm in c_norm:
        return True
    # Strip attributed lead-in ("The authors", "<Name> et al.") and compare core predicate tokens
    core = re.sub(r"^(?:the authors'?|[A-Z][a-zA-Z\-]+\s+et\s+al\.?(?:\s*\(\d{4}\))?)\s+", "", hypothesis).strip()
    core_norm = re.sub(r"[^a-z0-9\s]", "", core.lower()).strip()
    if len(core_norm) >= 20 and core_norm in c_norm:
        return True
    if bool(_NEGATION.search(hypothesis)) != bool(_NEGATION.search(cit.claim)):
        return False
    h_toks = {t for t in h_norm.split() if len(t) > 3}
    c_toks = {t for t in c_norm.split() if len(t) > 3}
    return bool(h_toks) and (len(h_toks & c_toks) / len(h_toks)) >= 0.72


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

    segments: list[tuple[str, str]] = []
    if report.executiveSummary:
        for s in split_into_sentences(report.executiveSummary):
            segments.append(("executiveSummary", s))
    for sec in (report.findings or []):
        for para in (sec.paragraphs or []):
            for s in split_into_sentences(para.text):
                segments.append((f"findings:{sec.sectionTitle}", s))
    if report.conclusion:
        for s in split_into_sentences(report.conclusion):
            segments.append(("conclusion", s))

    audited = 0
    supported = 0
    unsupported = 0
    contradicted = 0
    direct_quotes = 0
    nonfactual_count = 0
    missing_citation_ids: list[str] = []
    stale_citation_ids: list[str] = []
    numerical_mismatches: list[str] = []
    text_hygiene_issues: list[str] = []
    issues: list[str] = []
    failed_items: list[dict[str, Any]] = []
    supported_source_types: list[str] = []

    for section_name, sent in segments:
        clean_sent = sent.strip()
        if not clean_sent:
            continue

        # Raw errors / syntax defects even on framing sentences
        for raw_pat in RAW_ERROR_PATTERNS:
            if raw_pat.search(clean_sent):
                text_hygiene_issues.append(f"[{section_name}] Raw error string: {clean_sent[:60]}")
                failed_items.append({"section": section_name, "sentence": clean_sent, "reason": "raw_error", "kind": "raw_error"})
                break
        syn_err = _has_syntax_defect(clean_sent)
        if syn_err:
            text_hygiene_issues.append(f"[{section_name}] {syn_err}: {clean_sent[:60]}")
            failed_items.append({"section": section_name, "sentence": clean_sent, "reason": syn_err, "kind": "syntax"})

        if _is_nonfactual_framing(clean_sent):
            nonfactual_count += 1
            continue

        # Direct quote tracking
        if clean_sent.startswith('"') and clean_sent.endswith('"'):
            direct_quotes += 1

        audited += 1
        badges = [int(n) for n in re.findall(r"\[(\d+)\]", clean_sent)]
        hypothesis = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", clean_sent).strip()
        hypothesis = re.sub(r"\(abstract-supported;\s*full-text unverified\)", "", hypothesis, flags=re.IGNORECASE).strip()

        if not badges:
            unsupported += 1
            msg = f"[{section_name}] Missing inline citation [n]: '{clean_sent[:70]}'"
            issues.append(msg)
            missing_citation_ids.append(f"{section_name}:{audited}")
            failed_items.append({"section": section_name, "sentence": clean_sent, "reason": "missing_citation", "kind": "unsupported", "badges": []})
            continue

        # Resolve referenced citations
        matched_cites: list[Citation] = []
        unresolved = False
        for b in badges:
            if not 1 <= b <= len(references):
                unresolved = True
                stale_citation_ids.append(f"[{b}]")
            else:
                resolved = paper_id_to_cites.get(references[b - 1].id, [])
                if resolved:
                    matched_cites.extend(resolved)
                else:
                    unresolved = True

        if unresolved:
            unsupported += 1
            msg = f"[{section_name}] Citation badge(s) {badges} could not be resolved to verified evidence"
            issues.append(msg)
            failed_items.append({"section": section_name, "sentence": clean_sent, "reason": "unresolved_citation", "kind": "unsupported", "badges": badges})
            continue

        auth_err = _check_author_alignment(clean_sent, badges, references)
        if auth_err:
            contradicted += 1
            issues.append(f"[{section_name}] {auth_err}")
            failed_items.append({"section": section_name, "sentence": clean_sent, "reason": auth_err, "kind": "author_mismatch", "badges": badges})
            continue

        # Check numerical consistency + NLI against best-matching cited passage
        best_cit = max(
            matched_cites,
            key=lambda c: len(set(re.findall(r"\w+", hypothesis.lower())) & set(re.findall(r"\w+", f"{c.claim} {c.passage}".lower()))),
        )
        premise = f"{best_cit.claim}. {best_cit.passage}"
        num_status, num_reasons = check_numerical_assertion(hypothesis, premise)
        if num_status == "failed":
            contradicted += 1
            msg = f"[{section_name}] Numerical/dataset mismatch: {'; '.join(num_reasons)}"
            numerical_mismatches.append(msg)
            issues.append(msg)
            failed_items.append({"section": section_name, "sentence": clean_sent, "reason": "; ".join(num_reasons), "kind": "numerical_mismatch", "badges": badges})
            continue

        if best_cit.status == CitationStatus.VERIFIED and _sentence_overlaps_citation(hypothesis, best_cit):
            supported += 1
            ev_obj = ev_by_id.get(getattr(best_cit, "evidence_id", None) or "")
            s_type = getattr(ev_obj, "source_type", None) or getattr(best_cit, "source_type", "full_text")
            supported_source_types.append(s_type)
            continue

        # Fall back to NLI verifier on non-verbatim paraphrases
        v_res = verify_claim_against_premise(hypothesis, premise)
        if v_res["verdict"] == "verified":
            supported += 1
            s_type = getattr(best_cit, "source_type", "full_text")
            supported_source_types.append(s_type)
        elif v_res["verdict"] == "contradicted":
            contradicted += 1
            issues.append(f"[{section_name}] Contradicted by cited source [{badges[0]}]: '{clean_sent[:70]}'")
            failed_items.append({"section": section_name, "sentence": clean_sent, "reason": v_res["reasoning"], "kind": "contradicted", "badges": badges})
        else:
            unsupported += 1
            issues.append(f"[{section_name}] Unsupported paraphrase ({v_res['nli_label']} {v_res['entailment_score']:.2f}): '{clean_sent[:70]}'")
            failed_items.append({"section": section_name, "sentence": clean_sent, "reason": v_res["reasoning"], "kind": "unsupported", "badges": badges})

    # Audit method_comparison cells when populated
    for index, row in enumerate(report.method_comparison or []):
        if row.reported_result and "not established" not in row.reported_result.lower() and "no verified" not in row.reported_result.lower():
            if not row.evidence_ids and not row.citation_id:
                audited += 1
                unsupported += 1
                issues.append(f"[method_comparison:{row.method}] Quantitative/performance result lacks citation_id/evidence_ids")
                failed_items.append({"row_index": index, "kind": "method_comparison"})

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
    ft_share = round(ft_cnt / tot_sup, 3) if tot_sup > 0 else report.full_text_claim_share
    ab_share = round(ab_cnt / tot_sup, 3) if tot_sup > 0 else report.abstract_claim_share

    passed = (
        unsupported == 0
        and contradicted == 0
        and not missing_citation_ids
        and not stale_citation_ids
        and not numerical_mismatches
        and not text_hygiene_issues
        and not issues
    )

    result = AuditResult(
        passed=passed,
        audited_claims_count=audited,
        supported_claims_count=supported,
        unsupported_claims_count=unsupported,
        contradicted_claims_count=contradicted,
        rejected_claims_count=unsupported + contradicted,
        direct_quotes_count=direct_quotes,
        nonfactual_framing_count=nonfactual_count,
        missing_citation_ids=missing_citation_ids,
        stale_citation_ids=list(dict.fromkeys(stale_citation_ids)),
        numerical_mismatches=numerical_mismatches,
        text_hygiene_issues=text_hygiene_issues,
        integrity_ratio=integrity_ratio,
        integrity_display=integrity_display,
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
    failed_norms = {item["sentence"].strip().lower(): item for item in failed_items if "sentence" in item}
    for item in failed_items:
        if item.get("kind") == "method_comparison":
            row = report.method_comparison[item["row_index"]]
            row.reported_result = "Not established"
            actions.append(f"Removed unsupported reported result for '{row.method}'")

    def _repair_text(text: str, *, keep_fallback: Optional[str] = None) -> str:
        if not text:
            return text
        kept: list[str] = []
        for s in split_into_sentences(text):
            s_key = s.strip().lower()
            fail = failed_norms.get(s_key)
            if not fail:
                kept.append(s)
                continue
            kind = fail.get("kind", "unsupported")
            if kind == "syntax":
                cleaned = re.sub(r"\(\s*(?:e\.g|i\.e)\.?\s*(?=\[\d+\]|\.|$)", "", s, flags=re.IGNORECASE)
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
        out = " ".join(kept).strip()
        if not out and keep_fallback:
            return keep_fallback
        return out

    if report.executiveSummary:
        report.executiveSummary = _repair_text(
            report.executiveSummary,
            keep_fallback=f"Insufficient verified evidence remained after final audit for '{report.original_question}'.",
        )

    repaired_findings = []
    for sec in (report.findings or []):
        new_paras = []
        for para in (sec.paragraphs or []):
            fixed_text = _repair_text(para.text)
            if fixed_text:
                # Filter citations to those still referenced in fixed_text
                remaining_badges = {int(n) for n in re.findall(r"\[(\d+)\]", fixed_text)}
                new_cites = [c for c in (para.citations or []) if c.badgeNumber in remaining_badges]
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
        report.conclusion = _repair_text(report.conclusion)

    # Recompute report's own integrity summary after repair
    post_audit, _ = audit_final_report(report, citations)
    report.integrity_numerator = post_audit.supported_claims_count
    report.integrity_denominator = post_audit.audited_claims_count
    report.integrity_display = post_audit.integrity_display
    report.full_text_claim_share = post_audit.full_text_claim_share
    report.abstract_claim_share = post_audit.abstract_claim_share

    return report, actions
