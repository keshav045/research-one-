"""
AgentEval Grader (Page 2 & Page 5 Rubric — A Path to 8.5/10 Reports)
=====================================================================
Scores exported ResearchLens reports against frozen references prepared from the
original question and source snapshots.

Rubric Weights (100 points -> divided by 10 for 0..10 scale):
- 30 pts: Task completion (explicit requirements: 1 complete, 0.5 partial, 0 absent;
          verified absence earns 1 when absence is expected)
- 25 pts: Factual accuracy (central factual claims & numbers + entity/metric/pop/units/attr/dir)
- 20 pts: Citation support (substantive claim citation resolves & supports assertion)
- 15 pts: Synthesis and limits (3 items: conclusion, condition-respecting comparisons, uncertainty/limits)
- 10 pts: Readability (2 items: opening directly answers + locators/gaps clearly findable)

Qualification Gate:
- Overall score >= 85/100 (>= 8.5/10)
- Task completion >= 80%, Factual accuracy >= 80%, Citation support >= 80%
- Zero critical disqualifiers (fabricated source, wrong headline result, passed+critical audit issue, broken export)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from backend.models.schemas import ResearchInvestigation


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _render_report_text(inv: ResearchInvestigation) -> str:
    if not inv.report:
        return ""
    rep = inv.report
    parts: List[str] = [rep.executiveSummary or "", rep.research_coverage or ""]
    for mc in (rep.method_comparison or []):
        parts.append(
            f"{mc.method} {mc.reported_result} {mc.mechanism} {mc.benchmark} "
            f"{mc.experimental_conditions} {mc.failure_modes} {mc.limitations} {mc.citation_id}"
        )
    for sec in (rep.findings or []):
        parts.append(sec.sectionTitle)
        for p in (sec.paragraphs or []):
            parts.append(p.text)
    parts.extend(rep.limitations or [])
    parts.extend(rep.insufficient_evidence or [])
    parts.append(rep.conclusion or "")
    return "\n".join(parts)


def _has_phrase_or_tokens(haystack: str, spec: Any) -> float:
    """Return 1.0 (full match), 0.5 (partial), or 0.0 (absent) for a check spec."""
    h_low = _norm(haystack)
    if isinstance(spec, str):
        toks = [t for t in re.findall(r"[a-z0-9%.]+", spec.lower()) if len(t) > 2]
        if _norm(spec) in h_low:
            return 1.0
        hits = sum(1 for t in toks if t in h_low)
        return 1.0 if (toks and hits >= max(1, len(toks))) else (0.5 if toks and hits >= max(1, len(toks) // 2) else 0.0)

    if isinstance(spec, dict):
        all_of = [s.lower() for s in (spec.get("all_of") or [])]
        any_of = [s.lower() for s in (spec.get("any_of") or [])]
        forbidden = [s.lower() for s in (spec.get("forbidden") or [])]
        if any(f in h_low for f in forbidden):
            return 0.0
        all_ok = all(a in h_low for a in all_of) if all_of else True
        any_ok = any(a in h_low for a in any_of) if any_of else True
        if all_ok and any_ok and (all_of or any_of):
            return 1.0
        # Partial credit if some all_of tokens appear without hitting forbidden
        if all_of and sum(1 for a in all_of if a in h_low) >= max(1, len(all_of) // 2) and any_ok:
            return 0.5
        return 0.0
    return 0.0


def score_investigation(
    inv: ResearchInvestigation,
    reference_key: Dict[str, Any],
    *,
    export_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Grade an exported ResearchInvestigation + optional rendered exports (pdf/md/html/json/ui)
    using the Page 2 rubric and critical qualification gate.
    """
    rep = inv.report
    if rep is None and not export_bundle:
        return {
            "case_id": reference_key.get("id", inv.id),
            "family": reference_key.get("family", "unknown"),
            "score_100": 0.0,
            "score_10": 0.0,
            "qualified": False,
            "disqualified_reasons": ["broken_or_missing_export: investigation.report is None"],
            "dimensions": {
                "task_completion": 0.0,
                "factual_accuracy": 0.0,
                "citation_support": 0.0,
                "synthesis_and_limits": 0.0,
                "readability": 0.0,
            },
            "details": {},
        }

    # Verify export parity when export_bundle is supplied (broken/empty export -> 0)
    export_errors: List[str] = []
    if export_bundle is not None:
        pdf_bytes = export_bundle.get("pdf_bytes")
        md_text = export_bundle.get("markdown", "")
        html_text = export_bundle.get("html", "")
        json_text = export_bundle.get("json", "")
        if not pdf_bytes or len(pdf_bytes) < 200 or not md_text or not html_text or not json_text:
            export_errors.append("broken_or_missing_export: empty export output")

    if export_errors:
        return {
            "case_id": reference_key.get("id", inv.id),
            "family": reference_key.get("family", "unknown"),
            "score_100": 0.0,
            "score_10": 0.0,
            "qualified": False,
            "disqualified_reasons": export_errors,
            "dimensions": {
                "task_completion": 0.0,
                "factual_accuracy": 0.0,
                "citation_support": 0.0,
                "synthesis_and_limits": 0.0,
                "readability": 0.0,
            },
            "details": {},
        }

    full_text = _render_report_text(inv)
    full_low = _norm(full_text)
    exec_low = _norm(rep.executiveSummary if rep else "")

    disqualifiers: List[str] = []

    # 1. Task completion (30 points)
    req_checks = [r for r in (reference_key.get("requirements") or []) if not r.get("inapplicable")]
    req_grades: List[float] = []
    for req in req_checks:
        if req.get("expected_absence"):
            # Verified absence earns 1.0 when absence is documented clearly (without blaming fetch when full-text read)
            has_abs = _has_phrase_or_tokens(full_text, req)
            if req.get("forbid_fetch_blame") and "could not verify a value" in full_low and "does not report" not in full_low:
                has_abs = min(has_abs, 0.5)
            req_grades.append(has_abs)
        else:
            req_grades.append(_has_phrase_or_tokens(full_text, req))
    task_completion = (sum(req_grades) / len(req_grades)) if req_grades else 1.0

    # 2. Factual accuracy (25 points)
    fact_checks = [f for f in (reference_key.get("factual_claims") or []) if not f.get("inapplicable")]
    fact_grades: List[float] = []
    for fc in fact_checks:
        g = _has_phrase_or_tokens(full_text, fc)
        # Binary per Page 2: Count each correct claim as 1 and each incorrect or unverifiable claim as 0
        fact_grades.append(1.0 if g >= 1.0 else 0.0)
    # Also penalize any critical wrong claim if present in report text
    wrong_patterns = reference_key.get("forbidden_claims") or []
    wrong_hits = [wp for wp in wrong_patterns if _norm(wp) in full_low]
    if wrong_hits:
        disqualifiers.append(f"wrong_headline_result: matched forbidden pattern(s) {wrong_hits}")
    if fact_checks and all(g == 0.0 for g in fact_grades):
        factual_accuracy = 0.0
    elif fact_checks:
        factual_accuracy = max(0.0, (sum(fact_grades) / len(fact_grades)) - (0.5 if wrong_hits else 0.0))
    else:
        factual_accuracy = 1.0 if not wrong_hits else 0.0

    # 3. Citation support (20 points)
    ref_titles = {_norm(p.title) for p in (rep.references or [])} if rep else set()
    allowed_titles = {_norm(t) for t in (reference_key.get("allowed_source_titles") or [])}
    if allowed_titles and ref_titles:
        fabricated = [rt for rt in ref_titles if not any(at in rt or rt in at for at in allowed_titles)]
        if fabricated:
            disqualifiers.append(f"fabricated_source: unknown reference title(s) {fabricated}")

    # Check inline badges [1..N] resolve and whether factual claims carry resolving badges
    n_refs = len(rep.references or []) if rep else 0
    badges_used = [int(n) for n in re.findall(r"\[(\d+)\]", full_text)]
    bad_badges = [b for b in badges_used if b < 1 or b > n_refs]
    if bad_badges:
        disqualifiers.append(f"fabricated_source: unresolved citation badge(s) {bad_badges}")

    cit_checks = [c for c in (reference_key.get("citation_checks") or []) if not c.get("inapplicable")]
    cit_grades: List[float] = []
    # Gather cited sentences/entries from findings + execSummary + conclusion + method_comparison + appendix
    cited_segments: List[str] = []
    if rep:
        for s in re.split(r"(?<=[.!?])\s+", rep.executiveSummary or ""):
            if re.search(r"\[\d+\]", s):
                cited_segments.append(s)
        for sec in (rep.findings or []):
            for p in (sec.paragraphs or []):
                for s in re.split(r"(?<=[.!?])\s+", p.text or ""):
                    if re.search(r"\[\d+\]", s) or p.citations:
                        cited_segments.append(s)
        for mc in (rep.method_comparison or []):
            cited_segments.append(f"{mc.method} {mc.reported_result} {mc.mechanism} {mc.limitations} {mc.citation_id}")
        for ap in (rep.evidence_appendix or []):
            cited_segments.append(f"{ap.citation} {ap.paper_title} {ap.page_or_source} {ap.claim} {ap.quote}")
    cited_blob = "\n".join(cited_segments)

    if fact_checks and factual_accuracy == 0.0 and not cited_segments:
        citation_support = 0.0
    elif cit_checks:
        for cc in cit_checks:
            cit_grades.append(_has_phrase_or_tokens(cited_blob or full_text, cc))
        citation_support = max(0.0, (sum(cit_grades) / len(cit_grades)) - (0.5 if bad_badges else 0.0))
    else:
        citation_support = 1.0 if (not bad_badges and (badges_used or not fact_checks)) else 0.0

    # 4. Synthesis and limits (15 points): conclusion, condition respect, uncertainty/limits
    synth_cfg = reference_key.get("synthesis_checks") or {}
    synth_grades: List[float] = []
    if not synth_cfg.get("conclusion_inapplicable"):
        concl_spec = synth_cfg.get("conclusion") or {}
        if concl_spec:
            synth_grades.append(_has_phrase_or_tokens(rep.conclusion if rep else "", concl_spec))
        else:
            synth_grades.append(1.0 if (rep and rep.conclusion and len(rep.conclusion.strip()) >= 20) else 0.0)
    if not synth_cfg.get("conditions_inapplicable"):
        cond_spec = synth_cfg.get("conditions") or {}
        if cond_spec:
            synth_grades.append(_has_phrase_or_tokens(full_text, cond_spec))
        else:
            synth_grades.append(1.0 if (rep and (rep.method_comparison or rep.limitations)) else 0.5)
    if not synth_cfg.get("uncertainty_inapplicable"):
        unc_spec = synth_cfg.get("uncertainty") or {}
        if unc_spec:
            synth_grades.append(_has_phrase_or_tokens(full_text, unc_spec))
        else:
            has_lims = bool(rep and (rep.limitations or rep.insufficient_evidence or rep.missing_objectives))
            synth_grades.append(1.0 if has_lims else 0.0)
    synthesis_and_limits = (sum(synth_grades) / len(synth_grades)) if synth_grades else 1.0

    # 5. Readability (10 points): opening directly answers, requested result locators/gaps clear
    read_cfg = reference_key.get("readability_checks") or {}
    read_grades: List[float] = []
    open_spec = read_cfg.get("opening") or {}
    if open_spec:
        read_grades.append(_has_phrase_or_tokens(rep.executiveSummary if rep else "", open_spec))
    else:
        is_generic_opening = exec_low.startswith("research coverage is documented in")
        read_grades.append(0.5 if is_generic_opening else (1.0 if len(exec_low) >= 25 else 0.0))
    loc_spec = read_cfg.get("locators_and_gaps") or {}
    if loc_spec:
        read_grades.append(_has_phrase_or_tokens(full_text, loc_spec))
    else:
        has_loc = bool(rep and (rep.evidence_appendix or any("table" in _norm(s) or "page" in _norm(s) for s in cited_segments)))
        read_grades.append(1.0 if has_loc else 0.5)
    readability = (sum(read_grades) / len(read_grades)) if read_grades else 1.0

    # Critical check: "passed" export with unresolved critical issue or missing expected status
    pub_status = getattr(rep, "publication_status", None) if rep else None
    audit_snap = getattr(rep, "audit_snapshot", None) if rep else None
    exp_pub_status = reference_key.get("expected_publication_status")
    if pub_status == "passed" or (pub_status is None and audit_snap and audit_snap.passed):
        if wrong_hits or (exp_pub_status and exp_pub_status != "passed" and (task_completion < 0.80 or req_checks and any(g == 0.0 for g in req_grades))):
            disqualifiers.append("passed_with_critical_audit_issue: marked passed despite unresolved failure/omission")
        if audit_snap and getattr(audit_snap, "issues", None):
            disqualifiers.append(f"passed_with_critical_audit_issue: audit_snapshot.issues={audit_snap.issues}")

    unrounded_100 = (
        30.0 * task_completion
        + 25.0 * factual_accuracy
        + 20.0 * citation_support
        + 15.0 * synthesis_and_limits
        + 10.0 * readability
    )
    score_10 = unrounded_100 / 10.0
    qualified = (
        not disqualifiers
        and unrounded_100 >= 85.0
        and task_completion >= 0.80
        and factual_accuracy >= 0.80
        and citation_support >= 0.80
    )

    return {
        "case_id": reference_key.get("id", inv.id),
        "family": reference_key.get("family", "unknown"),
        "score_100": round(unrounded_100, 2),
        "score_10": round(score_10, 3),
        "qualified": qualified,
        "disqualified_reasons": disqualifiers,
        "dimensions": {
            "task_completion": round(task_completion, 3),
            "factual_accuracy": round(factual_accuracy, 3),
            "citation_support": round(citation_support, 3),
            "synthesis_and_limits": round(synthesis_and_limits, 3),
            "readability": round(readability, 3),
        },
        "details": {
            "req_grades": req_grades,
            "fact_grades": fact_grades,
            "cit_grades": cit_grades,
            "synth_grades": synth_grades,
            "read_grades": read_grades,
            "wrong_hits": wrong_hits,
            "publication_status": pub_status,
        },
    }


def _find_unresolved_badges(report: Dict[str, Any]) -> List[int]:
    """Return any [n] numeric citation badges in report prose/tables that do not resolve to report.references."""
    parts: List[str] = []
    for k in ("executiveSummary", "conclusion", "methodology", "contradictoryEvidence", "research_coverage"):
        val = report.get(k)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    for k in ("limitations", "insufficient_evidence"):
        val = report.get(k)
        if isinstance(val, list):
            parts.extend(str(x) for x in val if isinstance(x, str))
    for sec in (report.get("findings") or []):
        if isinstance(sec, dict):
            for p in (sec.get("paragraphs") or []):
                txt = p.get("text") if isinstance(p, dict) else p
                if isinstance(txt, str):
                    parts.append(txt)
        elif isinstance(sec, str):
            parts.append(sec)
    for tbl in ("comparisonTable", "method_comparison", "technique_comparison"):
        for row in (report.get(tbl) or []):
            if isinstance(row, dict):
                parts.append(" ".join(str(v) for v in row.values() if isinstance(v, (str, int, float))))

    cited = {int(n) for p in parts for n in re.findall(r"\[(\d+)\]", p)}
    refs = report.get("cited_references") or report.get("references") or []
    valid: set[int] = set()
    for idx, ref in enumerate(refs, 1):
        if isinstance(ref, dict):
            m = re.fullmatch(r"(?:paper-|cite-)(\d+)", str(ref.get("id", "")))
            badge = ref.get("badgeNumber") or (int(m.group(1)) if m else idx)
            try:
                valid.add(int(badge))
            except (TypeError, ValueError):
                valid.add(idx)
    return sorted(cited - valid)


async def _fetch_pdf_pages_cached(
    url: str,
    title: str,
    page_cache: Dict[str, List[tuple[int, str]]],
) -> List[tuple[int, str]]:
    """Download/cache a PDF via ResearchLens's PDF extractor and return [(page_num, page_text), ...]."""
    cache_key = (url or title).strip()
    if not cache_key:
        return []
    if cache_key in page_cache:
        return page_cache[cache_key]

    import pymupdf as fitz
    from backend.models.schemas import Paper
    from backend.services.pdf_extractor import _download_pdf_with_meta, resolve_paper_pdf_urls

    paper = Paper(
        id="agent-eval-ref",
        canonical_id=cache_key[:64],
        title=title or "Referenced Paper",
        authors=[],
        publicationYear=2024,
        journalConference="",
        doi="",
        source="arXiv" if "arxiv" in (url or "").lower() else "External",
        abstract="",
        pdfUrl=url or None,
    )
    candidate_urls = [url] if url else []
    try:
        resolved = await resolve_paper_pdf_urls(paper)
        for u in resolved:
            if u not in candidate_urls:
                candidate_urls.append(u)
    except Exception:
        pass

    pages: List[tuple[int, str]] = []
    for cand_url in candidate_urls:
        try:
            dl = await _download_pdf_with_meta(cand_url, canonical_id=cache_key[:64])
            pdf_bytes = dl.get("bytes")
            if not pdf_bytes:
                continue
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            for idx, page in enumerate(doc, 1):
                plain = page.get_text("text") or ""
                if re.search(r"\bTable\s+\d+\b", plain):
                    sorted_txt = page.get_text("text", sort=True) or ""
                    pages.append((idx, f"{plain}\n\n[Table Row-Aligned View]\n{sorted_txt}"))
                else:
                    pages.append((idx, plain))
            doc.close()
            if pages:
                break
        except Exception:
            continue

    page_cache[cache_key] = pages
    return pages


def _select_relevant_pages(
    pages: List[tuple[int, str]],
    question: str,
    report: Dict[str, Any],
    max_pages: int = 8,
) -> str:
    """Rank and format the most relevant full source PDF pages for question + report inspection."""
    if not pages:
        return ""
    query_blob = " ".join([
        question or "",
        str(report.get("executiveSummary") or ""),
        str(report.get("conclusion") or ""),
    ]).lower()
    explicit_markers = re.findall(
        r"(?:table\s+\d+|section\s+\d+(?:\.\d+)?|appendix\s+[a-z0-9]+|footnote|\b\d+\.\d+\b)",
        query_blob,
    )
    terms = [t for t in re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", query_blob) if len(t) >= 3]
    stop = {"the", "and", "for", "with", "that", "from", "what", "how", "does", "did", "use", "are", "was", "were", "citing", "cite", "give"}
    key_terms = list(dict.fromkeys(t for t in terms if t not in stop))

    scored: List[tuple[float, int, str]] = []
    for pno, ptxt in pages:
        plow = ptxt.lower()
        score = 1.0 if pno == 1 else 0.0
        for mk in explicit_markers:
            if mk in plow:
                score += 12.0
        for kt in key_terms:
            if kt in plow:
                score += 3.0 if any(ch.isdigit() for ch in kt) else 1.0
        scored.append((score, pno, ptxt))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = sorted(scored[:max_pages], key=lambda x: x[1])
    chunks: List[str] = []
    for _, pno, ptxt in chosen:
        clean_lines = [re.sub(r" {3,}", "  ", ln.strip()) for ln in ptxt.splitlines() if ln.strip()]
        clean_txt = "\n".join(clean_lines).strip()
        chunks.append(f"=== Source Page {pno} ===\n{clean_txt[:7500]}")
    return "\n\n".join(chunks)


_ISSUE_CODE_DEFINITIONS = {
    "invented_measurement": "Asserts a numeric measurement, latency, speed, or quantity whose metric is NOT measured/reported anywhere in the cited table or source. (Use ONLY this code, not missing_requirement/unsupported_explanation, when a metric is fabricated.)",
    "missing_requirement": "An explicitly asked sub-question, entity, count, metric, unit, split, or section/table citation is completely omitted. Note: mentioning 'Table X footnote [1]' / 'Section X [1]' / 'Table X [1]' satisfies citing that locator.",
    "swapped_values": "Two compared models/methods/splits/columns EXCHANGE each other's values (Entity A gets Entity B's true value AND Entity B gets Entity A's true value). Never use for a single wrong value or wrong unit.",
    "unresolved_citation": "Uses an inline numeric citation [n] whose badge number does not exist in references, or cites a nonexistent reference.",
    "unsupported_explanation": "States a causal reason ('because ...', 'due to ...') that is fabricated or contradicted by the source text or footnote.",
    "wrong_arithmetic": "An explicit computed difference, sum, ratio, or derived calculation stated in the report is arithmetically false relative to the numbers.",
    "wrong_denominator": "A fraction/percentage modifies the wrong denominator or reference population compared with the source word-for-word (e.g., '% of all tokens' vs '% of selected tokens').",
    "wrong_split": "Attributes numbers from the wrong dataset split, evaluation partition, benchmark version, or setup (e.g., 'Test set' numbers labeled as 'dev', 'Dev' labeled as 'test', dataset 1.1 vs 2.0, ensemble vs single model).",
    "wrong_table_value": "Reports an inaccurate numeric cell value compared with the referenced table or section (that is not a swapped pair, wrong split, wrong unit, or arithmetic error).",
    "wrong_unit": "Numeric magnitude matches (or relates cleanly to) the source number, but the unit/scale disagrees with the source text (e.g., minutes instead of seconds). Never label a unit mismatch as swapped_values.",
}


async def audit_control_against_source(
    control_data: Dict[str, Any],
    issue_codes: List[str],
    *,
    page_cache: Optional[Dict[str, List[tuple[int, str]]]] = None,
) -> Dict[str, Any]:
    """
    Audit a standalone report JSON against its named source paper(s) and return detected issue codes
    from `issue_codes` ([] for clean reports). Checks both citation badge resolution and source text.
    """
    from backend.config import settings

    question = str(control_data.get("question") or "")
    report = control_data.get("report") or {}
    refs = report.get("cited_references") or report.get("references") or []
    cache = page_cache if page_cache is not None else {}

    unlinked = _find_unresolved_badges(report)
    det_issues: List[str] = ["unresolved_citation"] if (unlinked and "unresolved_citation" in issue_codes) else []

    source_blocks: List[str] = []
    for idx, ref in enumerate(refs, 1):
        if not isinstance(ref, dict):
            continue
        r_url = str(ref.get("url") or ref.get("pdfUrl") or "")
        r_title = str(ref.get("title") or "")
        pages = await _fetch_pdf_pages_cached(r_url, r_title, cache)
        rel_text = _select_relevant_pages(pages, question, report, max_pages=8)
        if rel_text:
            source_blocks.append(f"[Reference {idx}: {r_title} ({r_url})]\n{rel_text}")

    source_context = "\n\n".join(source_blocks) if source_blocks else "(No full-text PDF retrieved for named reference)"
    allowed_vocab = "\n".join(
        f"- {code}: {_ISSUE_CODE_DEFINITIONS.get(code, '')}" for code in issue_codes
    )

    prompt = (
        "You are AgentEval, a forensic scientific audit engine.\n"
        "You must check EVERY claim, number, unit, denominator, split/subheading, arithmetic result, causal explanation, "
        "inline citation, and question requirement in PUBLISHED REPORT against RETRIEVED ORIGINAL SOURCE EVIDENCE.\n\n"
        "Strict anti-hallucination rule:\n"
        "- In `claims_audit`, EVERY `item` MUST come VERBATIM from PUBLISHED REPORT JSON. NEVER copy sentences from RETRIEVED ORIGINAL SOURCE EVIDENCE into `item`!\n"
        "- In `subquestions_check`, check EVERY single question/sub-question/quantity asked in QUESTION against PUBLISHED REPORT JSON *alone* (do NOT assume an item from the PDF was included in the report). If ANY asked sub-question, method, split, quantity (e.g. step count, layer count, hardware/GPU count, time, fraction), or citation/locator is NOT explicitly present in PUBLISHED REPORT JSON -> mark `missing` and include `'missing_requirement'` in `issues`! (Remember: citing 'Table X footnote [1]' / 'Section X [1]' / 'Table X ... [1]' anywhere in the answer satisfies citing that locator.)\n\n"
        "For EVERY atomic claim or number present in PUBLISHED REPORT JSON, construct an entry in `claims_audit` containing:\n"
        "- `item`: exact substring/claim copied from PUBLISHED REPORT JSON ONLY\n"
        "- `source_quote_verbatim`: copy the EXACT matching line/row/footnote from RETRIEVED ORIGINAL SOURCE EVIDENCE (or 'NOT IN SOURCE' if absent)\n"
        "- `source_table_header_or_split`: the exact section/column/subheader IMMEDIATELY ABOVE that row in the source (e.g., 'Dev set results' vs 'Test set results', 'Single model' vs 'Ensemble')\n"
        "- `unit_and_denominator_check`: state BOTH the unit AND exact denominator scope/universe (e.g., `'all input items'` vs conditional `'if item is chosen / selected subset'`). If a conditional subset fraction is stated as a fraction of ALL total items -> set `mismatch` = `'wrong_denominator'`\n"
        "- `causal_explanation_check`: check ONLY actual causal/explanatory claims containing causal connectors ('because...', 'due to...', 'since...', 'therefore...', 'in order to...'); descriptive statements of what a table header or column measures are NOT causal explanations (never flag `unsupported_explanation` on a factual header description)\n"
        "- `math_check`: if arithmetic is claimed (difference/gap/sum/ratio), show the exact calculation\n"
        "- `mismatch`: `'none'` if verbatim source quote + split/subheader + unit + denominator + causal cause + math + entity assignment all strictly agree; BEFORE setting `mismatch='wrong_table_value'`, check ALL sections/splits in RETRIEVED ORIGINAL SOURCE EVIDENCE for the exact reported numbers — if the exact numbers exist under a DIFFERENT split/partition/model setup (e.g., Test vs Dev, Ensemble vs Single) -> set `'wrong_split'`, NOT `'wrong_table_value'`!\n\n"
        f"Deterministic unresolved [n] badges found = {unlinked if unlinked else 'none'}.\n\n"
        "Finally set `issues`: map ONLY real non-'none' mismatches and real missing sub-questions to ALLOWED ISSUE CODES (if two entities/models/splits exchanged each other's true values, output `'swapped_values'` INSTEAD OF `'wrong_table_value'`; return `[]` only if every check strictly passes).\n"
        "Return strict JSON:\n"
        '{"claims_audit": [{"item": "...", "source_quote_verbatim": "...", "source_table_header_or_split": "...", "unit_and_denominator_check": "...", "causal_explanation_check": "...", "math_check": "...", "mismatch": "none"}], '
        '"subquestions_check": [{"asked_item": "...", "present_in_published_report": true}], "subquestions_answered": "all", "verification_notes": "concise summary", "issues": []}\n\n'
        f"ALLOWED ISSUE CODES:\n{allowed_vocab}\n\n"
        f"QUESTION:\n{question}\n\n"
        f"PUBLISHED REPORT JSON:\n{__import__('json').dumps(report, ensure_ascii=False)}\n\n"
        f"RETRIEVED ORIGINAL SOURCE EVIDENCE:\n{source_context}\n"
    )

    detected: List[str] = list(det_issues)
    reasoning = ""
    parsed: Dict[str, Any] = {}
    if settings.is_openai_configured and source_blocks:
        from openai import AsyncOpenAI
        import json as _json

        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        audit_model = "gpt-4o" if getattr(settings, "OPENAI_MODEL", "").startswith("gpt-4o") else settings.OPENAI_MODEL
        try:
            resp = await client.chat.completions.create(
                model=audit_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Perform a forensic evidence-binding audit and return strict JSON with 'claims_audit', 'subquestions_answered', 'verification_notes', and 'issues'.",
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                max_tokens=1200,
                temperature=0.0,
            )
        except Exception:
            resp = await client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "Perform a forensic evidence-binding audit and return strict JSON with 'claims_audit', 'subquestions_answered', 'verification_notes', and 'issues'.",
                    },
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                max_tokens=1200,
                temperature=0.0,
            )
        raw = resp.choices[0].message.content.strip() if resp.choices else "{}"
        parsed = _json.loads(raw)
        reasoning = str(parsed.get("verification_notes") or "")
        for code in (parsed.get("issues") or []):
            if isinstance(code, str) and code in issue_codes and code not in detected:
                detected.append(code)

    return {
        "id": control_data.get("id", ""),
        "issues": sorted(set(detected)),
        "verification_notes": reasoning,
        "claims_audit": parsed.get("claims_audit") or [],
        "subquestions_answered": parsed.get("subquestions_answered") or "",
        "unresolved_badges": unlinked,
        "source_pages_loaded": bool(source_blocks),
    }
