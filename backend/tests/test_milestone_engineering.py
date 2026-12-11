"""Engineering acceptance tests for Milestones 2, 3, and 4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pymupdf as fitz
import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.models.schemas import (
    Citation,
    CitationStatus,
    EvidenceRecord,
    ObjectiveCoverage,
    Paper,
    PaperPassage,
    ReportParagraph,
    ReportSection,
    ResearchDepth,
    ResearchInvestigation,
    ResearchReport,
    ResearchSource,
    RunManifest,
)
from backend.security import validate_research_query
from backend.services.evidence import (
    _parse_structured_table_passage,
    classify_verified_absence_vs_unverified,
    detect_and_annotate_conflicts,
    verify_method_and_task_attribution,
)
from backend.services.local_llm_service import synthesize_report
from backend.services.pdf_report import build_pdf_report
from backend.services.query_planner import (
    extract_requested_requirements,
    fallback_query_planner,
    validate_query_plan_schema,
)
from backend.services.ranker import build_retrieval_trace
from backend.services.report_validator import audit_final_report, freeze_audited_report, validate_report
from backend.services.research_graph import (
    final_audit_node,
    publish_telemetry_node,
    route_after_rewrite,
    route_after_verify,
)
from backend.services.vector_store import VectorStore
from streamlit_app import build_html_report, build_markdown_report, load_exported_investigation


def test_preflight_allows_clinical_and_domain_trials():
    allowed, reason = validate_research_query(
        "For adult outpatients, does therapy Z increase remission rates? Inspect conflicting studies."
    )
    assert allowed is True, f"Rejected unexpectedly: {reason}"


def test_question_planning_flags_dropped_runtime_requirement():
    question = "In Study X, what are the accuracy metrics for Method A and Method B, and what is the runtime of each? Include a table."
    reqs = extract_requested_requirements(question)
    assert any(r["kind"] == "runtime" for r in reqs)
    assert any(r["kind"] == "table" for r in reqs)

    # Candidate plan that silently drops "runtime"
    dropped_plan = {
        "question_type": "factual_lookup",
        "objectives": [
            {
                "objective_id": "obj-1",
                "label": "Method A",
                "query": "Study X Method A accuracy",
                "sub_question": "What accuracy did Method A achieve in Study X?",
                "comparison_dimensions": ["evidence_of_performance", "structured_table"],
            },
            {
                "objective_id": "obj-2",
                "label": "Method B",
                "query": "Study X Method B accuracy",
                "sub_question": "What accuracy did Method B achieve in Study X?",
                "comparison_dimensions": ["evidence_of_performance", "structured_table"],
            },
        ],
        "dimensions": ["evidence_of_performance", "structured_table"],
        "sub_questions": [
            "What accuracy did Method A achieve?",
            "What accuracy did Method B achieve?",
        ],
        "queries": ["Study X Method A accuracy", "Study X Method B accuracy"],
    }
    validated = validate_query_plan_schema(dropped_plan, question)
    assert validated["schema_validation"]["valid"] is False
    assert any("runtime" in m.lower() for m in validated["schema_validation"]["missing_requirements"])

    fb = fallback_query_planner(question)
    assert fb["schema_validation"]["missing_requirements"] == []
    assert fb["schema_validation"]["valid"] is True


def test_retrieval_trace_distinguishes_ranking_cutoff_from_provider_timeout():
    p1 = Paper(
        id="c1",
        title="Kept Top Paper",
        authors=["A. Author"],
        publicationYear=2025,
        journalConference="ACL",
        doi="10.1/kept",
        source="arXiv",
        abstract="Kept text",
        relevance_score=0.92,
        relevance_reasons=["trace_meta:rank_before=2|score_before=0.81|rank_after=1"],
    )
    p2 = Paper(
        id="c2",
        title="Dropped Lower Paper",
        authors=["B. Author"],
        publicationYear=2025,
        journalConference="ACL",
        doi="10.1/dropped",
        source="OpenAlex",
        abstract="Dropped text",
        relevance_score=0.25,
        relevance_reasons=["trace_meta:rank_before=1|score_before=0.70|rank_after=2"],
    )
    traces = build_retrieval_trace(
        candidates=[p2, p1],
        ranked=[p1],
        source_status={"arXiv": "OK", "OpenAlex": "OK", "Semantic Scholar": "TIMEOUT"},
        provider_telemetry={
            "arXiv": {"timeouts": 0, "rate_limited": 0},
            "OpenAlex": {"timeouts": 0, "rate_limited": 0},
            "Semantic Scholar": {"timeouts": 1, "rate_limited": 0},
        },
    )
    dropped = next(t for t in traces if t.source_id == "c2")
    timeout = next(t for t in traces if t.source_id == "provider:Semantic Scholar")
    assert dropped.kept_in_top_k is False
    assert dropped.first_lost_stage == "ranking_cutoff"
    assert timeout.first_lost_stage == "provider_timeout"
    assert "timeout" in (timeout.exclusion_reason or "").lower()


def test_late_appendix_and_multipage_shared_metric_tables_preserved():
    # Late Appendix Table A7 beyond MAX_PASSAGES_PER_PAPER=25
    filler_passages = [
        PaperPassage(
            id=f"p-body-{i}",
            page=i,
            section="Experiments",
            text=f"Background ablation discussion sentence number {i} on standard benchmark settings.",
            paper_id="paper-late",
        )
        for i in range(1, 29)
    ]
    appendix_p = PaperPassage(
        id="p-app-a7",
        page=29,
        section="Appendix",
        text="Appendix Table A7: EdgeNet-Tiny Efficiency Summary\nModel | Energy (kWh) | Accuracy (%)\nEdgeNet-Tiny | 0.42 | 91.3%",
        paper_id="paper-late",
    )
    paper = Paper(
        id="paper-late",
        title="EdgeNet-Tiny Long Technical Report",
        authors=["C. Researcher"],
        publicationYear=2025,
        journalConference="NeurIPS",
        doi="10.1/late",
        source="arXiv",
        abstract="EdgeNet-Tiny report",
        passages=[*filler_passages, appendix_p],
    )
    vs = VectorStore()
    vs.build([paper], question="In Paper T2, what energy consumption (kWh) and accuracy did EdgeNet-Tiny achieve?")
    kept_ids = {r.passage.id for r in vs.records}
    assert "p-app-a7" in kept_ids

    # Shared metric header disambiguation + footnotes + version + continuation inheritance
    page1_txt = (
        "Table 4: Cross-dataset extraction benchmarks (arXiv:2501.0001v2)\n"
        "Method | BioNLP-BC5 | ChemProt\n"
        "Method | F1 (%) | F1 (%)\n"
        "DenseFT | 75.1 | 68.4\n"
        "*Measured on fixed test splits."
    )
    p1_tbl = _parse_structured_table_passage("paper-tbl", 10, page1_txt, "ps-10")
    assert p1_tbl["source_version"] == "arXiv:2501.0001v2"
    assert any("fixed test splits" in fn for fn in p1_tbl["footnotes"])
    assert "BioNLP-BC5 :: F1 (%)" in p1_tbl["headers"]
    assert "ChemProt :: F1 (%)" in p1_tbl["headers"]

    cont_txt = "Table 4 (continued)\nSparseLoRA | 78.4 | 71.2"
    p2_tbl = _parse_structured_table_passage(
        "paper-tbl",
        11,
        cont_txt,
        "ps-11",
        inherited_caption=p1_tbl["caption"],
        inherited_headers=p1_tbl["headers"],
        inherited_footnotes=p1_tbl["footnotes"],
    )
    assert len(p2_tbl["rows"]) == 1
    row = p2_tbl["rows"][0]
    assert row["method"] == "SparseLoRA"
    assert row["cells"][0]["dataset"] == "BioNLP-BC5" and row["cells"][0]["value"] == "78.4"
    assert row["cells"][1]["dataset"] == "ChemProt" and row["cells"][1]["value"] == "71.2"


def test_wrong_population_rejection_conflicting_cohorts_and_verified_absence():
    question = "For adult outpatients, does therapy Z increase remission rates? Compare published studies."
    pediatric_check = verify_method_and_task_attribution(
        claim_text="In a pediatric ICU cohort, therapy Z achieved an 88% acute response rate.",
        passage_text="Pediatric ICU cohort acute response was 88%.",
        objective_label="Therapy Z",
        all_objective_labels=["Therapy Z"],
        question=question,
    )
    assert pediatric_check["benchmark_condition"]["passed"] is False

    adult_alpha = EvidenceRecord(
        claim_id="ev-alpha",
        claim_text="AlphaTrial reports therapy Z improved adult outpatient remission rates to 62% vs 41% placebo.",
        paper_id="p-alpha",
        passage_id="ps-alpha",
        population="adult outpatient",
        verdict="verified",
    )
    adult_beta = EvidenceRecord(
        claim_id="ev-beta",
        claim_text="BetaTrial reports therapy Z showed no significant benefit in adult outpatients (44% vs 43%, p=0.68).",
        paper_id="p-beta",
        passage_id="ps-beta",
        population="adult outpatients",
        verdict="verified",
    )
    conflicts = detect_and_annotate_conflicts([adult_alpha, adult_beta])
    assert len(conflicts) == 1
    assert adult_alpha.reconciliation_status == "conflicting"
    assert adult_beta.reconciliation_status == "conflicting"
    assert adult_alpha.conflict_group_id == adult_beta.conflict_group_id == "conflict-1"

    p_ft = Paper(
        id="p-v1",
        title="Paper V1 Full Study",
        authors=["D. Lee"],
        publicationYear=2025,
        journalConference="EMNLP",
        doi="10.1/v1",
        source="arXiv",
        abstract="Study X methods evaluated.",
        pdf_status="EXTRACTED",
        evidence_source="full_text",
        is_abstract_only=False,
        passages=[
            PaperPassage(
                id="ps-v1",
                page=4,
                section="Results",
                text="Method A scored 81% on test split. Study X does not report per-method runtime.",
                paper_id="p-v1",
            )
        ],
    )
    p_fail = Paper(
        id="p-v2",
        title="Paper V2 Unfetched",
        authors=["E. Kim"],
        publicationYear=2025,
        journalConference="EMNLP",
        doi="10.1/v2",
        source="Semantic Scholar",
        abstract="Abstract only",
        pdf_status="FAILED",
        evidence_source="none",
        is_abstract_only=True,
        passages=[],
    )
    vs = VectorStore()
    vs.build([p_ft], question="runtime")
    abs_unv = classify_verified_absence_vs_unverified("Does Study X report runtime?", [p_ft, p_fail], vs, [adult_alpha])
    kinds = {r.missing_evidence_kind for r in abs_unv}
    assert "verified_absence" in kinds
    assert "unverified_fetch_or_abstract" in kinds


def test_retry_loop_tries_local_then_single_rewrite_then_stops_without_duplicates():
    # Step 1: local passages exist + missing dimension + local retry not done -> retry_existing_evidence
    state1 = {
        "question": "Compare Method A and Method B runtime and tables.",
        "intent": "literature_review",
        "verified": [],
        "retries": 0,
        "max_retries": 2,
        "local_evidence_retry_done": False,
        "passages": [{"id": "ps1", "text": "dummy"}],
        "objectives": [
            {"objective_id": "obj-1", "label": "Method A", "required_evidence_count": 1},
            {"objective_id": "obj-2", "label": "Method B", "required_evidence_count": 1},
        ],
        "coverage_by_objective": {
            "obj-1": ObjectiveCoverage(objective_id="obj-1", label="Method A", verified_claims_count=1, dimensions={"runtime": {"status": "missing"}}),
            "obj-2": ObjectiveCoverage(objective_id="obj-2", label="Method B", verified_claims_count=0, dimensions={"runtime": {"status": "missing"}}),
        },
        "debug_info": {},
    }
    assert route_after_verify(state1) == "retry_existing_evidence"

    # Step 2: after local retry done -> rewrite_query
    state2 = {**state1, "local_evidence_retry_done": True}
    assert route_after_verify(state2) == "rewrite_query"

    # Step 3: identical rewrite repeated -> route_after_rewrite stops cleanly to write_report
    state_dup_rewrite = {
        "sub_queries": ["Method A runtime", "Method B runtime"],
        "retry_history": [
            {"attempt": 1, "previous_queries": ["Method A runtime", "Method B runtime"]},
            {"attempt": 2, "previous_queries": ["Method A runtime", "Method B runtime"]},
        ],
    }
    assert route_after_rewrite(state_dup_rewrite) == "write_report"


@pytest.mark.asyncio
async def test_study_x_synthesis_and_export_parity_and_legacy_unknown(monkeypatch):
    # Ensure deterministic writer path without live network dependency
    from backend.config import settings
    monkeypatch.setattr(settings, "OPENAI_API_KEY", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "none")

    question = "In Study X, what are the reported metrics for Method A and Method B, and what is the runtime of each?"
    paper = Paper(
        id="paper-1",
        title="Study X Comparative Evaluation",
        authors=["Alice Smith", "Bob Jones"],
        publicationYear=2025,
        journalConference="ACL",
        doi="10.5555/studyx",
        source="arXiv",
        abstract="Method A scored 81% on test split; Method B scored 77% on test split. No per-method runtime is reported.",
        pdf_status="EXTRACTED",
        evidence_source="full_text",
        is_abstract_only=False,
    )
    c1 = Citation(
        id="cite-1",
        badgeNumber=1,
        claim="Method A scored 81% on test split.",
        status=CitationStatus.VERIFIED,
        paperId="paper-1",
        paperTitle=paper.title,
        authors="Alice Smith, Bob Jones",
        year=2025,
        page=3,
        passage="In Study X, Method A scored 81% on test split. Method B scored 77% on test split. Study X does not report per-method runtime.",
        highlightSentence="Method A scored 81% on test split.",
        evidence_id="ev-1",
        source_type="full_text",
        support_type="quote",
    )
    c2 = Citation(
        id="cite-2",
        badgeNumber=2,
        claim="Method B scored 77% on test split.",
        status=CitationStatus.VERIFIED,
        paperId="paper-1",
        paperTitle=paper.title,
        authors="Alice Smith, Bob Jones",
        year=2025,
        page=3,
        passage="In Study X, Method A scored 81% on test split. Method B scored 77% on test split. Study X does not report per-method runtime.",
        highlightSentence="Method B scored 77% on test split.",
        evidence_id="ev-2",
        source_type="full_text",
        support_type="quote",
    )
    dbg = {
        "missing_requirement_traces": [
            {
                "requirement_id": "req-runtime",
                "objective_id": "obj-1",
                "description": "per-method runtime",
                "status": "verified_absence",
                "earliest_failed_stage": "evidence_extraction",
                "evidence_ids_considered": ["abs-1"],
                "retry_outcome": "not_needed",
                "terminal_reason": "Study X explicitly reports no per-method runtime.",
                "confidence_basis": "observed",
                "user_facing_gap": "Study X does not report a value for per-method runtime.",
            }
        ],
        "stop_reasons": ["verified_study_absence_reported"],
    }
    rep, _, _ = await synthesize_report(
        question=question,
        depth=ResearchDepth.QUICK,
        papers=[paper],
        claims=[],
        citations=[c1, c2],
        anchor_paper=paper,
        anchor_confidence="high",
        debug_info=dbg,
    )
    assert "81%" in rep.executiveSummary and "77%" in rep.executiveSummary
    assert "does not report" in rep.executiveSummary.lower()
    assert validate_report(rep) == []

    # Finalize via publish_telemetry_node to freeze snapshot & verify clean partial export parity
    audit_res_ok, _ = audit_final_report(rep, [c1, c2])
    pub_out = publish_telemetry_node({
        "question": question,
        "ranked_papers": [paper],
        "citations": [c1, c2],
        "evidence_records": [],
        "report": rep,
        "status": "completed",
        "audit_results": [audit_res_ok],
        "repair_count": 0,
        "max_repairs": 2,
        "debug_info": {**dbg, "plan": {"requested_requirements": extract_requested_requirements(question)}},
        "stage_stats": [],
    })
    frozen_rep = pub_out["report"]
    assert frozen_rep.publication_status in ("passed", "partial")

    inv = ResearchInvestigation(
        id="inv-studyx",
        question=question,
        depth=ResearchDepth.QUICK,
        sources=[ResearchSource.ARXIV],
        status=pub_out["status"],
        papersAnalyzed=1,
        totalPapers=1,
        evidenceItems=2,
        verifiedClaims=2,
        citationCoverage=100.0,
        createdAt="2026-12-09T12:00:00Z",
        updatedAt="2026-12-09T12:00:00Z",
        report=frozen_rep,
        manifest=pub_out["manifest"],
        debug=pub_out["debug_info"],
    )
    pdf_bytes = build_pdf_report(inv)
    assert len(pdf_bytes) > 500
    pdf_txt = "\n".join(pg.get_text("text") for pg in fitz.open(stream=pdf_bytes, filetype="pdf"))
    md_txt = build_markdown_report(inv)
    html_txt = build_html_report(inv)
    json_txt = json.dumps(inv.model_dump())

    for artifact_txt in (pdf_txt, md_txt, html_txt, json_txt):
        assert frozen_rep.publication_status.upper() in artifact_txt.upper()
        assert frozen_rep.publication_path in artifact_txt
        assert "81%" in artifact_txt and "77%" in artifact_txt

    # Exhausted repair -> must publish diagnostic report (FAILED / exhausted_repair) instead of blank None
    bad_cit = Citation(
        id="c-bad",
        badgeNumber=1,
        claim="Method A achieved 99% accuracy everywhere.",
        status=CitationStatus.VERIFIED,
        paperId="paper-1",
        paperTitle=paper.title,
        authors="Alice Smith",
        year=2025,
        page=3,
        passage="Method A scored 81% on test split.",
        highlightSentence="Method A scored 81% on test split.",
    )
    bad_rep = ResearchReport(
        original_question=question,
        executiveSummary="Method A scored 99% everywhere [1].",
        methodology="Benchmark",
        findings=[ReportSection(sectionTitle="Results", paragraphs=[ReportParagraph(text="Method A scored 99% [1].", citations=[bad_cit])])],
        references=[paper],
        cited_references=[paper],
        conclusion="Failed check.",
    )
    bad_audit, _ = audit_final_report(bad_rep, [bad_cit])
    bad_audit.passed = False
    bad_audit.issues = ["Fabricated metric 99% rejected by numerical verifier."]
    ex_out = publish_telemetry_node({
        "question": question,
        "ranked_papers": [paper],
        "citations": [bad_cit],
        "evidence_records": [],
        "report": bad_rep,
        "status": "completed",
        "audit_results": [bad_audit],
        "repair_count": 2,
        "max_repairs": 2,
        "debug_info": {},
        "stage_stats": [],
    })
    assert ex_out["report"] is None
    assert ex_out["status"] == "generation_error"
    assert ex_out["manifest"].publication_status == "failed"
    assert ex_out["manifest"].publication_path == "exhausted_repair"
    ex_inv = ResearchInvestigation(
        id="inv-ex",
        question=question,
        depth=ResearchDepth.QUICK,
        sources=[ResearchSource.ARXIV],
        status=ex_out["status"],
        failure_reason=ex_out["failure_reason"],
        createdAt="2026-12-09T12:00:00Z",
        updatedAt="2026-12-09T12:00:00Z",
        report=ex_out["report"],
        manifest=ex_out["manifest"],
        debug=ex_out["debug_info"],
    )
    ex_pdf = build_pdf_report(ex_inv)
    ex_pdf_txt = "\n".join(pg.get_text("text") for pg in fitz.open(stream=ex_pdf, filetype="pdf"))
    assert "FAILED" in ex_pdf_txt and "exhausted_repair" in ex_pdf_txt

    # Legacy export without publication_status must display UNKNOWN, not guessed PASSED
    legacy_payload = {
        "question": "Legacy question?",
        "report": {
            "executiveSummary": "Legacy finding summary.",
            "methodology": "Legacy",
            "findings": [],
            "conclusion": "Legacy conclusion.",
            "references": [],
        },
    }
    legacy_inv = load_exported_investigation(legacy_payload)
    legacy_md = build_markdown_report(legacy_inv)
    legacy_pdf_txt = "\n".join(pg.get_text("text") for pg in fitz.open(stream=build_pdf_report(legacy_inv), filetype="pdf"))
    assert "UNKNOWN" in legacy_md and "PASSED" not in legacy_md
    assert "UNKNOWN" in legacy_pdf_txt and "PASSED" not in legacy_pdf_txt
