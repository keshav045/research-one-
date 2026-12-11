"""
Paired Deterministic Regression Controls (Repair Plan Suite 01 - 08)
======================================================================
Verifies each engineering repair fix in isolation with paired pass/fail controls:
01. Fallback planner
02. Candidate selection
03. Factual attribution
04. Tables and language
05. Report integrity
06. Confidence and scope
07. Retry and timing
08. Backward compatibility
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from backend.models.schemas import (
    Citation,
    CitationStatus,
    DimensionCoverage,
    ObjectiveCoverage,
    Paper,
    ReportParagraph,
    ReportSection,
    ResearchDepth,
    ResearchReport,
)
from backend.services.evidence import (
    _parse_structured_table_passage,
    _reconstruct_split_table_passages,
    translate_evidence_to_english,
    verify_method_and_task_attribution,
)
from backend.services.local_llm_service import build_comparison_table, synthesize_report
from backend.services.nli_verifier import (
    check_numerical_assertion,
    clear_nli_cache,
    verify_claim_against_premise,
)
from backend.services.pdf_extractor import PaperPassage, _extract_table_blocks_and_prose
from backend.services.pdf_report import build_pdf_report
from backend.services.query_planner import fallback_query_planner, validate_query_plan_schema
from backend.services.ranker import (
    filter_and_deduplicate,
    rank_papers,
    select_anchors_by_objective,
)
from backend.services.report_validator import (
    audit_final_report,
    freeze_audited_report,
    repair_final_report,
)
from backend.services.research_graph import (
    publish_telemetry_node,
    route_after_verify,
    summarize_stage_timing,
    verify_claims_node,
)
from backend.services.vector_store import PassageRecord
from streamlit_app import build_html_report, build_markdown_report, load_exported_investigation


def _make_paper(
    pid: str,
    title: str,
    *,
    year: int = 2024,
    citations: int = 50,
    doi: str = "",
    abstract: str = "",
    authors: list[str] | None = None,
    venue: str = "arXiv",
) -> Paper:
    return Paper(
        id=pid,
        title=title,
        authors=authors or ["Author One"],
        publicationYear=year,
        journalConference=venue,
        doi=doi,
        source="arXiv",
        abstract=abstract or f"Study examining {title}.",
        citationCount=citations,
    )


# ─── Test 01 · Fallback Planner ──────────────────────────────────────────────

def test_01_fallback_planner_subjects_dimensions_and_broken_control():
    q1 = (
        "Compare dense retrieval using a FAISS index, BM25, and hybrid retrieval across "
        "reported benchmarks with attention to limitations."
    )
    q2 = (
        "Compare RAG, Self-RAG, and CRAG across factual QA benchmarks with attention to "
        "performance and failure modes. Treat citations as required evidence."
    )
    q3 = (
        "Compare ReAct (Reasoning + Acting), chain-of-thought prompting, and tool-augmented "
        "language models across reported benchmarks with attention to external tools."
    )

    p1 = fallback_query_planner(q1)
    p2 = fallback_query_planner(q2)
    p3 = fallback_query_planner(q3)

    # Pass side: three actual subjects each, limitations dimension separated, instruction excluded
    assert len(p1["subjects"]) == 3
    assert any("faiss" in s.lower() for s in p1["subjects"])
    assert any("bm25" in s.lower() for s in p1["subjects"])
    assert any("hybrid" in s.lower() for s in p1["subjects"])
    assert "limitations" in p1["dimensions"]

    assert p2["subjects"] == ["RAG", "Self-RAG", "CRAG"]
    assert p2["schema_validation"]["valid"] is True
    assert any("treat citations as required evidence" in inst.lower() for inst in p2["instructions"])
    assert all("treat citations" not in o["label"].lower() for o in p2["objectives"])
    assert all("limitations" not in o["label"].lower() for o in p1["objectives"])
    # Self-RAG / CRAG title guesses must not leak into plain RAG objective
    rag_obj = next(o for o in p2["objectives"] if o["label"] == "RAG")
    assert all("self-rag" not in g.lower() and "crag" not in g.lower() for g in rag_obj["title_guesses"])

    assert len(p3["subjects"]) == 3
    assert "react" in p3["subjects"][0].lower()

    # Paired broken control: injecting instruction as an objective or dropping a subject fails validation
    broken_plan = dict(p2)
    broken_plan["objectives"] = list(p2["objectives"]) + [
        {"objective_id": "obj-bad", "label": "Treat citations as required evidence", "required_dimensions": ["evidence_of_performance"], "title_guesses": []}
    ]
    bad_out = validate_query_plan_schema(broken_plan, q2)
    assert bad_out["schema_validation"]["valid"] is False
    assert bad_out["schema_validation"]["rejected_subjects"]


# ─── Test 02 · Candidate Selection & Deduplication ───────────────────────────

def test_02_candidate_selection_and_offtopic_exclusion():
    # Duplicate merge preserves publisher DOI alongside arXiv DOI + arxiv alias
    dup_arxiv = _make_paper(
        "s2-1",
        "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        year=2023,
        citations=600,
        doi="10.48550/arXiv.2310.11511",
        abstract="We introduce Self-RAG with reflection tokens on PopQA and TriviaQA.",
    )
    dup_pub = _make_paper(
        "oa-1",
        "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        year=2024,
        citations=900,
        doi="10.1234/iclr.2024.1",
        abstract="Published at ICLR 2024.",
    )
    crag_paper = _make_paper(
        "ax-crag",
        "Corrective Retrieval Augmented Generation",
        year=2024,
        citations=450,
        doi="10.48550/arXiv.2401.15884",
        abstract="CRAG introduces a lightweight retrieval evaluator for corrective retrieval.",
    )
    rag_paper = _make_paper(
        "oa-rag",
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        year=2020,
        citations=5000,
        doi="10.5555/rag.2020",
        authors=["Patrick Lewis"],
        abstract="Original RAG combines parametric memory with dense retrieval on Natural Questions and Jeopardy.",
    )
    shared_survey = _make_paper(
        "oa-comp",
        "Benchmarking RAG, Self-RAG, and CRAG Across Open-Domain QA",
        year=2025,
        citations=80,
        abstract="Comparative evaluation of RAG, Self-RAG, and CRAG on PopQA, TriviaQA, and Natural Questions.",
    )
    deseq_paper = _make_paper(
        "oa-bio",
        "Differential gene expression analysis in RNA-seq using DESeq2 and PRISMA review",
        year=2022,
        citations=99999,
        abstract="DESeq2 estimates dispersion in RNA-seq differential gene expression.",
    )
    distractors = [
        _make_paper(
            f"dist-{i}",
            f"Unrelated Graph Diffusion Note {i}",
            year=2024,
            citations=200 + i,
            abstract="Message passing neural network optimization details.",
        )
        for i in range(348)
    ]

    pool = filter_and_deduplicate([dup_arxiv, dup_pub, crag_paper, rag_paper, shared_survey, deseq_paper, *distractors])
    merged_self_rag = next(p for p in pool if "self-rag" in p.title.lower())
    assert merged_self_rag.doi == "10.1234/iclr.2024.1"
    assert "10.48550/arxiv.2310.11511" in [d.lower() for d in merged_self_rag.doi_aliases]
    assert "2310.11511" in merged_self_rag.arxiv_aliases

    plan = fallback_query_planner("Compare RAG, Self-RAG, and CRAG across factual QA benchmarks.")
    ranked = rank_papers(
        question="Compare RAG, Self-RAG, and CRAG across factual QA benchmarks.",
        papers=pool,
        question_type="literature_review",
        depth=ResearchDepth.QUICK,
        objectives=plan["objectives"],
    )
    ranked_titles = {p.title.lower() for p in ranked}
    assert any("retrieval-augmented generation for knowledge-intensive nlp tasks" in t for t in ranked_titles)
    assert any("self-rag" in t for t in ranked_titles)
    assert any("corrective retrieval augmented generation" in t for t in ranked_titles)
    assert not any("deseq2" in t for t in ranked_titles)

    anchors, _ = select_anchors_by_objective(ranked, plan["objectives"])
    assert "retrieval-augmented generation" in anchors["obj-1"].title.lower()
    assert "self-rag" in anchors["obj-2"].title.lower()
    assert "corrective retrieval" in anchors["obj-3"].title.lower()

    # Relevant comparative paper serves multiple objectives without getting suppressed
    comp_ranked = next(p for p in ranked if "benchmarking rag, self-rag, and crag" in p.title.lower())
    assert comp_ranked is not None


# ─── Test 03 · Factual Attribution & Subset Conditions ───────────────────────

def test_03_factual_attribution_and_subset_controls():
    question = "Compare RAG, Self-RAG, and CRAG across factual-QA benchmarks."
    objectives = ["RAG", "Self-RAG", "CRAG"]

    # Pass side: explicitly labeled original RAG baseline with subset condition preserved
    good = verify_method_and_task_attribution(
        claim_text="RAG achieves 11.8% accuracy on Natural Questions when the answer is absent from retrieved documents.",
        passage_text="In Lewis et al., RAG scores 11.8% on Natural Questions on the subset where answers are absent from retrieved documents.",
        objective_label="RAG",
        all_objective_labels=objectives,
        question=question,
    )
    assert good["method_attribution"]["passed"] is True
    assert good["benchmark_condition"]["passed"] is True

    # Paired broken controls
    bad_instruct = verify_method_and_task_attribution(
        claim_text="Self-RAG improves TriviaQA with InstructRAG denoising (81.2%).",
        passage_text="InstructRAG denoises retrieved contexts and achieves 81.2% on TriviaQA.",
        objective_label="Self-RAG",
        all_objective_labels=objectives,
        question=question,
    )
    assert bad_instruct["method_attribution"]["passed"] is False

    bad_crag_118 = verify_method_and_task_attribution(
        claim_text="CRAG drops to 11.8% on Natural Questions.",
        passage_text="Vanilla RAG achieves 11.8% accuracy when answers are absent from retrieved documents on Natural Questions.",
        objective_label="CRAG",
        all_objective_labels=objectives,
        question=question,
    )
    assert bad_crag_118["method_attribution"]["passed"] is False

    bad_jeopardy = verify_method_and_task_attribution(
        claim_text="RAG improves Jeopardy question generation to 57.5% Q-BLEU.",
        passage_text="RAG generates Jeopardy questions at 57.5% Q-BLEU.",
        objective_label="RAG",
        all_objective_labels=objectives,
        question=question,
    )
    assert bad_jeopardy["benchmark_condition"]["passed"] is False


# ─── Test 04 · Tables and Language ───────────────────────────────────────────

def test_04_tables_and_turkish_translation():
    raw_page = (
        "Tablo 1: Türkçe ve İngilizce sorgularda Retrieval yöntemlerinin Recall@10 sonuçları\n"
        "Yöntem | Türkçe (%) | İngilizce (%)\n"
        "BM25 | 75,2 | 80,1\n"
        "FAISS Dense | 68,4 | 73,6\n"
        "Hibrit | 89,3 | 93,7\n"
        "Özet paragraf metni burada yer alır."
    )
    _, blocks = _extract_table_blocks_and_prose(raw_page)
    assert any(sec.lower().startswith("table") and "89,3" in blk for sec, blk in blocks)

    p73 = PassageRecord(
        paper_id="paper-tr",
        paper_title="Turkish IR Evaluation",
        passage=PaperPassage(
            id="p73",
            page=10,
            section="Table 1",
            text="Tablo 1: Türkçe ve İngilizce sorgularda Retrieval yöntemlerinin Recall@10 sonuçları",
        ),
    )
    p74 = PassageRecord(
        paper_id="paper-tr",
        paper_title="Turkish IR Evaluation",
        passage=PaperPassage(
            id="p74",
            page=10,
            section="Table 1",
            text="Yöntem | Türkçe (%) | İngilizce (%)\nBM25 | 75,2 | 80,1\nFAISS Dense | 68,4 | 73,6\nHibrit | 89,3 | 93,7",
        ),
    )
    merged = _reconstruct_split_table_passages([(p73, 0.9), (p74, 0.85)])
    assert len(merged) == 1
    rec, _ = merged[0]
    parsed = _parse_structured_table_passage(rec.paper_id, rec.passage.page, rec.passage.text, rec.passage.id)
    assert parsed["resolved"] is True
    assert parsed["page"] == 10
    assert parsed["decimal_convention"] == "comma"
    assert len(parsed["rows"]) == 3
    all_cells = [c["value"] for r in parsed["rows"] for c in r["cells"]]
    assert all_cells == ["75.2", "80.1", "68.4", "73.6", "89.3", "93.7"]
    assert parsed["rows"][2]["method"] == "Hybrid"

    # Turkish limitation translation preserves numbers accurately
    tr_lim = "BM25 yalnızca kelime eşleşmesine dayanır ve anlamsal benzerliği yakalayamaz (75,2%)."
    en_lim, lang, num_ok = translate_evidence_to_english(tr_lim)
    assert lang == "tr"
    assert num_ok is True
    assert "75.2%" in en_lim
    assert "semantic similarity" in en_lim

    # Paired broken control: numeric rows removed -> insufficient evidence / unresolved table
    cap_only = _parse_structured_table_passage("paper-tr", 10, p73.passage.text, "p73")
    assert cap_only["resolved"] is False
    assert cap_only["rows"] == []
    bad_num_status, _ = check_numerical_assertion("BM25 achieved 99.9% on PopQA.", en_lim)
    assert bad_num_status == "failed"


# ─── Test 05 · Report Integrity, Architecture Type, Hygiene & Audit ──────────

@pytest.mark.asyncio
async def test_05_report_integrity_architecture_and_hygiene_repair():
    p1 = _make_paper(
        "paper-1",
        "Self-RAG: Adaptive Retrieval Reflection",
        year=2023,
        authors=["Akari Asai", "Zeqiu Wu"],
        abstract="Self-RAG improves PopQA accuracy to 54.9%.",
    )
    p2 = _make_paper(
        "paper-2",
        "CRAG: Corrective Retrieval Augmented Generation",
        year=2024,
        authors=["Shi-Qi Yan"],
        abstract="CRAG reaches 59.8% on PopQA using web search fallback.",
    )
    c1 = Citation(
        id="c-1",
        badgeNumber=1,
        claim="Self-RAG improved PopQA accuracy to 54.9% using reflection tokens.",
        status=CitationStatus.VERIFIED,
        paperId="paper-1",
        paperTitle=p1.title,
        authors="Asai et al.",
        year=2023,
        page=1,
        passage="Self-RAG improves PopQA accuracy to 54.9% using adaptive reflection tokens.",
        highlightSentence="Self-RAG improves PopQA accuracy to 54.9%.",
        objective_id="obj-1",
    )
    comp_rows = build_comparison_table([p1, p2], [c1])
    # Architecture must stay None with explicit reason (never populated with authors), and unmatched p2 has no cite-1 fallback
    assert comp_rows[0].architectureType is None
    assert comp_rows[0].architectureTypeReason
    assert "Asai" in comp_rows[0].authors
    assert comp_rows[1].citationId == ""

    # Paired broken control: draft report contaminated with DESeq2, keyword list, instruction copy, and Self-RAG/CRAG misattribution
    c_crag_bad = Citation(
        id="c-bad-crag",
        badgeNumber=2,
        claim="CRAG drops to 11.8% on Natural Questions.",
        status=CitationStatus.VERIFIED,
        paperId="paper-2",
        paperTitle=p2.title,
        authors="Yan et al.",
        year=2024,
        page=3,
        passage="Vanilla RAG scores 11.8% on Natural Questions when oracle answers are absent.",
        highlightSentence="Vanilla RAG scores 11.8%.",
        objective_id="obj-2",
    )
    c_deseq = Citation(
        id="c-deseq",
        badgeNumber=2,
        claim="DESeq2 achieved higher sensitivity on RNA-seq differential expression.",
        status=CitationStatus.VERIFIED,
        paperId="paper-2",
        paperTitle=p2.title,
        authors="Yan et al.",
        year=2024,
        page=2,
        passage="DESeq2 models dispersion in RNA-seq differential gene expression.",
        highlightSentence="DESeq2 models dispersion.",
    )

    bad_report = ResearchReport(
        original_question="Compare Self-RAG and CRAG across factual QA.",
        executiveSummary="Keywords: RAG, Self-RAG, CRAG. Treat citations as required evidence across all claims [1].",
        methodology="Systematic evaluation.",
        findings=[
            ReportSection(
                sectionTitle="Self-RAG",
                paragraphs=[
                    ReportParagraph(
                        text="Self-RAG improved PopQA accuracy to 54.9% using reflection tokens [1]. DESeq2 achieved higher sensitivity on RNA-seq differential expression [2].",
                        citations=[c1, c_deseq],
                    )
                ],
            ),
            ReportSection(
                sectionTitle="CRAG",
                paragraphs=[
                    ReportParagraph(
                        text="CRAG drops to 11.8% on Natural Questions [2].",
                        citations=[c_crag_bad],
                    )
                ],
            ),
        ],
        comparisonTable=comp_rows,
        references=[p1, p2],
        conclusion="Synthesis complete.",
    )
    audit_res, failed_items = audit_final_report(bad_report, [c1, c_crag_bad, c_deseq], papers=[p1, p2])
    assert audit_res.passed is False
    assert audit_res.text_hygiene_issues
    assert any(f.get("kind") == "misattribution" for f in failed_items)

    repaired, _ = repair_final_report(bad_report, failed_items, [c1, c_crag_bad, c_deseq], final_strip=True)
    re_audit, _ = audit_final_report(repaired, [c1, c_crag_bad, c_deseq], papers=[p1, p2])
    joined_findings = " ".join(p.text for s in repaired.findings for p in s.paragraphs)
    assert "DESeq2" not in joined_findings
    assert "Keywords:" not in repaired.executiveSummary
    assert "Treat citations as required" not in repaired.executiveSummary
    assert re_audit.passed is True


# ─── Test 06 · Confidence 0.999 Neutral, Scope & Independent Coverage ────────

def test_06_confidence_neutral_display_and_independent_scope(monkeypatch):
    clear_nli_cache()
    import torch
    from types import SimpleNamespace
    import backend.services.nli_verifier as nli_mod

    class FakeBatch(dict):
        def to(self, dev):
            return self

    class FakeModel:
        config = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})
        def __call__(self, **kwargs):
            # Logits yielding probs ~ [0.0005, 0.999, 0.0005] -> neutral = 0.999
            return SimpleNamespace(logits=torch.tensor([[-4.5, 3.1, -4.5]]))

    class FakeTok:
        def __call__(self, *args, **kwargs):
            return FakeBatch({"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])})

    monkeypatch.setattr(nli_mod, "get_nli_components", lambda: (FakeTok(), FakeModel(), "cpu"))
    res = verify_claim_against_premise(
        "CRAG uses dense graphs for token pruning.",
        "CRAG evaluates retrieved documents with a lightweight evaluator.",
    )
    assert res["verdict"] == "unsupported"
    assert res["nli_label"] == "neutral"
    assert res["selected_class"] == "neutral"
    assert res["entailment_score"] < 0.05
    assert res["neutral_prob"] > 0.99
    assert "neutral" in res["reasoning"].lower()
    assert "0.999" not in str(round(res["entailment_score"], 3))

    # Reusing a valid citation across two valid findings with partial objective coverage keeps audit valid
    p1 = _make_paper("paper-1", "Comparative RAG Benchmark", authors=["Jane Doe"])
    c_shared = Citation(
        id="c-shared",
        badgeNumber=1,
        claim="Self-RAG improves PopQA to 54.9% using reflection tokens.",
        status=CitationStatus.VERIFIED,
        paperId="paper-1",
        paperTitle=p1.title,
        authors="Doe",
        year=2024,
        page=1,
        passage="Self-RAG improves PopQA to 54.9% using reflection tokens.",
        highlightSentence="Self-RAG improves PopQA to 54.9%.",
        evidence_id="ev-1",
        objective_id="obj-1",
    )
    c_shared_2 = Citation(
        id="c-shared-2",
        badgeNumber=1,
        claim="CRAG improves accuracy on PopQA compared to vanilla baselines.",
        status=CitationStatus.VERIFIED,
        paperId="paper-1",
        paperTitle=p1.title,
        authors="Doe",
        year=2024,
        page=2,
        passage="CRAG improves accuracy on PopQA compared to vanilla baselines.",
        highlightSentence="CRAG improves accuracy on PopQA.",
        evidence_id="ev-2",
        objective_id="obj-2",
    )
    report = ResearchReport(
        original_question="Compare Self-RAG and CRAG.",
        executiveSummary="Self-RAG improves PopQA to 54.9% using reflection tokens [1].",
        methodology="Systematic.",
        findings=[
            ReportSection(
                sectionTitle="Self-RAG",
                paragraphs=[
                    ReportParagraph(
                        text="Self-RAG improves PopQA to 54.9% using reflection tokens [1].",
                        citations=[c_shared],
                    )
                ],
            ),
            ReportSection(
                sectionTitle="CRAG",
                paragraphs=[
                    ReportParagraph(
                        text="CRAG improves accuracy on PopQA compared to vanilla baselines [1].",
                        citations=[c_shared_2],
                    )
                ],
            ),
        ],
        references=[p1],
        missing_objectives=["CRAG"],
        objective_coverage={
            "obj-1": ObjectiveCoverage(
                objective_id="obj-1",
                label="Self-RAG",
                status="COVERED",
                evidence_ids=["ev-1"],
                dimensions={"evidence_of_performance": DimensionCoverage(status="supported", supporting_evidence_ids=["ev-1"])},
            ),
            "obj-2": ObjectiveCoverage(
                objective_id="obj-2",
                label="CRAG",
                status="MISSING",
                evidence_ids=[],
                dimensions={"evidence_of_performance": DimensionCoverage(status="missing")},
            ),
        },
        conclusion="Citation integrity: N/A.",
    )
    audit_ok, failed_ok = audit_final_report(report, [c_shared, c_shared_2], papers=[p1])
    assert failed_ok == []
    assert audit_ok.passed is True
    assert "100.0%" in audit_ok.citation_support_display
    assert "Partial" in audit_ok.answer_completeness_display
    freeze_audited_report(report, audit_ok)
    assert report.audit_snapshot.passed is True

    # Paired broken control: invalid numerical contradiction fails citation check even with full coverage
    bad_cov_report = report.model_copy(deep=True)
    bad_cov_report.findings[0].paragraphs[0].text = "Self-RAG drops PopQA accuracy to 12.0% using reflection tokens [1]."
    bad_cov_report.missing_objectives = []
    audit_bad, failed_bad = audit_final_report(bad_cov_report, [c_shared, c_shared_2], papers=[p1])
    assert audit_bad.passed is False
    assert failed_bad


# ─── Test 07 · Retry Cell Progress, Stopping & Non-Overwriting Timing ────────

@pytest.mark.asyncio
async def test_07_retry_cell_progress_stopping_and_stage_timing(monkeypatch):
    # Flat 15 claims total, yet fills a missing cell ('obj-2:limitations') -> counts as progress!
    from backend.services import research_graph as rg

    existing_15 = [
        Citation(
            id=f"c-{i}",
            badgeNumber=1,
            claim=f"Claim {i}",
            status=CitationStatus.VERIFIED,
            paperId="p-1",
            paperTitle="Paper 1",
            authors="Doe",
            year=2024,
            page=1,
            passage=f"Passage {i}",
            highlightSentence=f"Claim {i}",
            objective_id="obj-1",
            evidence_id=f"ev-{i}",
        )
        for i in range(15)
    ]
    new_cov = {
        "obj-1": ObjectiveCoverage(
            objective_id="obj-1",
            label="RAG",
            status="COVERED",
            verified_claims_count=10,
            dimensions={"evidence_of_performance": DimensionCoverage(status="supported", supporting_evidence_ids=["ev-0"])},
        ),
        "obj-2": ObjectiveCoverage(
            objective_id="obj-2",
            label="BM25",
            status="COVERED",
            verified_claims_count=5,
            dimensions={"limitations": DimensionCoverage(status="supported", supporting_evidence_ids=["ev-15"])},
        ),
    }

    monkeypatch.setattr(
        rg,
        "extract_and_verify_evidence_with_records",
        lambda **kw: ([], existing_15, [], {}, [], new_cov),
    )
    state_in = {
        "question": "Compare RAG and BM25.",
        "sub_questions": ["Compare RAG and BM25."],
        "objectives": [{"objective_id": "obj-1", "label": "RAG"}, {"objective_id": "obj-2", "label": "BM25"}],
        "ranked_papers": [_make_paper("p-1", "Paper 1")],
        "retries": 1,
        "verified": existing_15,
        "coverage_by_objective": {
            "obj-1": new_cov["obj-1"],
            "obj-2": ObjectiveCoverage(
                objective_id="obj-2",
                label="BM25",
                status="MISSING",
                verified_claims_count=5,
                dimensions={"limitations": DimensionCoverage(status="missing")},
            ),
        },
        "debug_info": {},
        "stage_stats": [],
    }
    res_verify = await verify_claims_node(state_in)
    attempts = res_verify["debug_info"]["retry_attempts"]
    assert len(attempts) == 1
    assert attempts[0]["newly_supported_cells"] == ["obj-2:limitations"]
    assert attempts[0]["made_progress"] is True

    # Paired repeat yielding zero progress with no untried strategy stops retrying
    state_stop = {
        "question": "Compare RAG and BM25.",
        "intent": "literature_review",
        "objectives": [{"objective_id": "obj-1", "label": "RAG"}, {"objective_id": "obj-2", "label": "BM25"}],
        "verified": existing_15[:2],
        "coverage_by_objective": state_in["coverage_by_objective"],
        "missing_objectives": ["obj-2"],
        "retries": 1,
        "max_retries": 3,
        "local_evidence_retry_done": True,
        "retry_history": [{"previous_queries": ["RAG evidence of performance", "BM25 limitations"], "rewritten_queries": []}],
        "debug_info": {"retry_attempts": [{"strategy": "rewrite_query", "made_progress": False}]},
    }
    assert route_after_verify(state_stop) == "write_report"

    # Timing: 3 repeated attempts retain 3 durations; overlapping stage intervals count once in wall_time_ms
    timing = summarize_stage_timing([
        {"name": "retrieve", "duration_ms": 120, "monotonic_start": 100.000, "monotonic_end": 100.120},
        {"name": "retrieve", "duration_ms": 150, "monotonic_start": 100.060, "monotonic_end": 100.210},
        {"name": "retrieve", "duration_ms": 80, "monotonic_start": 100.210, "monotonic_end": 100.290},
    ])
    assert len(timing["stage_attempts"]) == 3
    assert timing["stage_work_ms"] == 350
    assert timing["stage_durations_ms"]["retrieve"] == 350
    assert timing["wall_time_ms"] == 290  # [100.000, 100.290] counts [100.060, 100.120] overlap once

    pub = publish_telemetry_node({
        "run_id": "run-timing",
        "stage_stats": [
            {"name": "evidence_verification", "duration_ms": 50},
            {"name": "evidence_verification", "duration_ms": 75},
            {"name": "evidence_verification", "duration_ms": 100},
        ],
        "planner_debug": {"fallback_reason": "no_api_key", "planner_config": {"mode": "fallback"}, "schema_validation": {"valid": True}},
        "debug_info": {},
    })
    assert len(pub["manifest"].stage_attempts) == 3
    assert pub["manifest"].stage_work_ms == 225
    assert pub["manifest"].fallback_reason == "no_api_key"


# ─── Test 08 · Backward Compatibility & Provider Unavailable ───────────────────

@pytest.mark.asyncio
async def test_08_backward_compat_exports_and_provider_unavailable():
    # Legacy JSON export lacking newer optional keys (architectureType, method_comparison, manifest, etc.)
    legacy_export = {
        "id": "legacy-inv-1",
        "question": "Compare BM25 and dense retrieval.",
        "depth": "Quick",
        "sources": ["arXiv"],
        "status": "completed",
        "report": {
            "executiveSummary": "BM25 is lexical while FAISS is dense [1].",
            "methodology": "Legacy survey.",
            "findings": [],
            "comparisonTable": [
                {
                    "model": "Legacy Paper",
                    "dataset": "MS MARCO",
                    "f1Score": "Not extracted",
                    "mapScore": "Not extracted",
                    "fpsThroughput": "Not extracted",
                    "parametersM": "Not extracted",
                    "gflops": "Not extracted",
                    "citationId": "cite-1",
                }
            ],
            "limitations": [],
            "conclusion": "Legacy conclusion.",
            "references": [],
        },
    }
    inv = load_exported_investigation(json.dumps(legacy_export))
    assert inv.id == "legacy-inv-1"
    assert inv.report.comparisonTable[0].architectureType is None
    assert "BM25" in build_markdown_report(inv)
    assert "Legacy Paper" in build_html_report(inv)
    assert isinstance(build_pdf_report(inv), (bytes, bytearray))

    with pytest.raises(Exception):
        load_exported_investigation("{invalid json")

    # Provider unavailable -> supported partial findings preserved + visible warning
    p1 = _make_paper("p-1", "Self-RAG Paper", authors=["Akari Asai"])
    p2 = _make_paper("p-2", "CRAG Paper", authors=["Shi-Qi Yan"])
    c1 = Citation(
        id="c-1",
        badgeNumber=1,
        claim="Self-RAG reaches 54.9% on PopQA.",
        status=CitationStatus.VERIFIED,
        paperId="p-1",
        paperTitle=p1.title,
        authors="Asai et al.",
        year=2023,
        page=1,
        passage="Self-RAG reaches 54.9% on PopQA.",
        highlightSentence="Self-RAG reaches 54.9% on PopQA.",
        objective_id="obj-1",
    )
    c2 = Citation(
        id="c-2",
        badgeNumber=2,
        claim="CRAG improves accuracy on PopQA to 59.8%.",
        status=CitationStatus.VERIFIED,
        paperId="p-2",
        paperTitle=p2.title,
        authors="Yan et al.",
        year=2024,
        page=1,
        passage="CRAG improves accuracy on PopQA to 59.8%.",
        highlightSentence="CRAG improves accuracy on PopQA to 59.8%.",
        objective_id="obj-2",
    )
    dbg = {"objectives": [{"objective_id": "obj-1", "label": "Self-RAG"}, {"objective_id": "obj-2", "label": "CRAG"}]}
    with patch("backend.services.local_llm_service._call_llm", AsyncMock(side_effect=RuntimeError("Provider unavailable"))):
        rep, _, _ = await synthesize_report(
            question="Compare Self-RAG and CRAG.",
            depth=ResearchDepth.QUICK,
            papers=[p1, p2],
            claims=[],
            citations=[c1, c2],
            anchor_paper=p1,
            debug_info=dbg,
        )
    assert len(rep.findings) >= 1 or len(rep.method_comparison) >= 1
    assert any("unavailable" in w.lower() or "fallback" in w.lower() for w in dbg.get("llm_warnings", []))
    assert any("unavailable" in w.lower() or "fallback" in w.lower() for w in rep.retrieval_warnings)
    assert any("unavailable" in lim.lower() or "fallback" in lim.lower() for lim in rep.limitations)
