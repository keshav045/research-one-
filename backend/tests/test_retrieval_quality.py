"""Regression checks for the handoff from ranked papers to a published answer."""

from types import SimpleNamespace

import pytest

from backend.config import settings
from backend.models.schemas import (
    AcquisitionRecord, AuditResult, Citation, CitationStatus, Paper, PaperPassage, ResearchDepth, ResearchReport,
)
from backend.services import evidence, local_llm_service as writer
from backend.services.nli_verifier import verify_answer_sentences
from backend.services.pdf_extractor import build_diagnostic_counters
from backend.services.query_planner import fallback_query_planner, is_single_paper_lookup
from backend.services.ranker import build_retrieval_trace, filter_and_deduplicate, select_anchor_paper
from backend.services.report_validator import audit_final_report
from backend.services.research_graph import publish_telemetry_node, route_after_verify
from backend.services.research_workflow import _count_uncited_sentences
from backend.services.vector_store import PassageRecord
from evaluation.metrics import extract_investigation_metrics


def paper(pid, title, **kwargs):
    return Paper(
        id=pid, title=title, authors=["A. Author"], publicationYear=2020, doi="",
        abstract="This study describes the proposed architecture and its evaluation.",
        journalConference="", source="arXiv", **kwargs,
    )


def citation(p, claim):
    return Citation(
        id="c1", paperId=p.id, paperTitle=p.title, authors=p.authors[0], year=p.publicationYear,
        status=CitationStatus.VERIFIED, page=1, claim=claim, passage=claim, highlightSentence=claim,
        badgeNumber=1, objective_id="obj-1", evidence_id="ev1", support_type="semantic",
    )


@pytest.mark.parametrize("reverse", [True, False])
def test_foreign_pdf_link_cannot_replace_authors_or_identifiers(reverse):
    original = paper("arxiv-2101.01234v2", "Efficient Learning with Sparse Vectors")
    other = paper("openalex-01", "A Review of Learning in Urban Schools")
    other.authors = ["B. Another", "C. Someone"]
    other.pdfUrl = "https://arxiv.org/pdf/2101.01234"
    other.doi = "10.5555/other"
    items = [original, other]
    result = filter_and_deduplicate(items[::-1] if reverse else items)
    assert len(result) == 1 and result[0].authors == ["A. Author"]
    assert result[0].doi == "" and not result[0].doi_aliases


def test_empty_abstract_with_pdf_is_still_a_candidate():
    p = paper("arxiv-2101.01234", "A New Approach to Optimization")
    p.abstract = ""
    assert filter_and_deduplicate([p]) == [p]


def test_acquisition_trace_uses_canonical_ids_and_distinguishes_skipped_pdfs():
    papers = [paper("paper-1", "Original Work", canonical_id="arxiv-2101.01234"),
              paper("paper-2", "Another Work", canonical_id="arxiv-2201.12345")]
    records = [
        AcquisitionRecord(paper_id=papers[0].canonical_id, status="full_text", evidence_source="full_text"),
        AcquisitionRecord(paper_id=papers[1].canonical_id, status="skipped"),
    ]
    traces = build_retrieval_trace(papers, papers, records)
    assert [t.fetch_status for t in traces] == ["full_text", "skipped"]
    counts = build_diagnostic_counters(
        discovered=2, unique_papers=papers, relevant_papers=papers, acquisition_records=records,
    )
    assert counts.full_text_indexed == 1 and counts.failed == 0


def test_author_abbreviation_does_not_create_uncited_sentence():
    report = ResearchReport(
        executiveSummary="Alexander Example et al. propose an alternative design [1].",
        methodology="", findings=[], conclusion="",
    )
    assert _count_uncited_sentences(report) == 0
    report.executiveSummary += " A separate assertion still needs a citation."
    assert _count_uncited_sentences(report) == 1


def test_length_filter_accepts_legacy_counter_without_length_key():
    counts = {}
    assert not evidence._filter_and_extract_sentences("The authors measured " + "accuracy " * 50 + "on this task.", counts)
    assert counts["length_out_of_bounds"] == 1


async def test_unsupported_writer_draft_cannot_hide_verified_result_behind_caveat(monkeypatch):
    p = paper("p", "Study S1 on Sparse Decoding")
    c = citation(p, "Sparse decoding achieved an accuracy of 68% on the held-out test set.")
    debug = {}

    async def unsupported_draft(*args, **kwargs):
        return (
            "Sparse decoding achieved an accuracy of 99% on the held-out test set [1]. "
            "Research coverage is currently limited to one study.", "openai",
        )

    monkeypatch.setattr(writer, "_call_llm", unsupported_draft)
    report, _, removed = await writer.synthesize_report(
        "What accuracy did Study S1 report for sparse decoding?", ResearchDepth.QUICK,
        [p], [], [c], anchor_paper=p, debug_info=debug,
    )
    assert "68%" in report.executiveSummary and "99%" not in report.executiveSummary
    assert any("99%" in d["sentence"] for d in removed)
    assert debug["answer_fallback"] == "verified_source_statements"
    assert any("rechecked source statements" in line for line in report.limitations)


async def test_original_work_exact_match_without_citation_count(monkeypatch):
    question = "Which paper introduced the Transformer architecture, and what was its key idea?"
    original = paper("p1", "Attention Is All You Need")
    variant = paper("p2", "Attention Is All You Need for Images", citationCount=10000)
    anchor, _, debug = await select_anchor_paper(
        [variant, original], [original.title], question, allow_citation_chasing=False,
    )
    assert anchor is original and debug["anchor_rule"] == "exact_title_guess"
    assert not is_single_paper_lookup("Who proposed attention and how does it compare to recurrent models?")
    claim = "We propose the Transformer, an architecture based entirely on attention mechanisms."
    c = citation(original, claim)

    async def no_writer(*args, **kwargs):
        return "", "none"

    monkeypatch.setattr(writer, "_call_llm", no_writer)
    report, _, _ = await writer.synthesize_report(
        question, ResearchDepth.QUICK, [original, variant], [], [c], anchor_paper=original,
        debug_info={"objectives": [{"objective_id": "obj-1", "label": "Transformer"}]},
    )
    assert original.title in report.executiveSummary and "attention mechanisms" in report.executiveSummary
    assert [p.id for p in report.cited_references] == ["p1"]
    audit, failures = audit_final_report(report, [c])
    assert audit.passed and not failures and audit.published_evidence_ids == ["ev1"]
    assert audit.supported_claims_count == 1


def test_single_objective_retry_searches_missing_dimension_even_with_full_top_k(monkeypatch):
    monkeypatch.setattr(evidence, "get_reranker", lambda: None)
    monkeypatch.setattr(settings, "PASSAGES_PER_OBJECTIVE", 1)
    p = paper("paper-1", "Sparse Decoding")
    regular = PassageRecord(p.id, p.title, PaperPassage(
        id="general", page=1, text="Sparse decoding uses an index to find the next token efficiently.",
    ))
    timing = PassageRecord(p.id, p.title, PaperPassage(
        id="time", page=5, text="Sparse decoding has an inference latency of 12 ms per generated token.",
    ))
    obj = {"objective_id": "obj-1", "label": "Sparse decoding", "comparison_dimensions": ["runtime"]}
    state = {
        "intent": "factual_lookup", "verified": [object()], "objectives": [obj], "passages": [regular],
        "coverage_by_objective": {"obj-1": {"verified_claims_count": 1, "dimensions": {"runtime": {"status": "missing"}}}},
    }
    assert route_after_verify(state) == "retry_existing_evidence"

    def search(query, **kwargs):
        return [(timing if "milliseconds" in query else regular, 0.95)]

    store = SimpleNamespace(records=[regular, timing], search_hybrid=search)
    _, cites, _, _, _, coverage = evidence.extract_and_verify_evidence_with_records(
        "How does sparse decoding work?", [], [p], store, objectives=[obj],
        anchor_by_objective={"obj-1": p}, focus_dimensions={"obj-1": ["runtime"]},
    )
    assert [c.page for c in cites] == [5]
    assert coverage["obj-1"].dimensions["runtime"].status == "supported"


def test_named_sources_share_question_context_and_keep_separate_evidence():
    plan = fallback_query_planner("Do Study C1 and Study C2 agree on math accuracy on GSM8K?")
    assert plan["subjects"] == ["Study C1", "Study C2"]
    for obj in plan["objectives"]:
        assert obj["source_targets"] == [obj["label"]]
        assert "GSM8K" in obj["sub_question"]
        assert obj["comparison_dimensions"] == ["evidence_of_performance"]


@pytest.mark.parametrize("scale", ["0.5B", "120M"])
def test_size_abbreviations_are_not_counted_twice(scale):
    p = paper("p", "Model Scaling")
    claim = f"On {scale} parameter models, GSM8K accuracy increased from 44% to 68%."
    c = citation(p, claim)
    answer = claim[:-1] + " [1]."
    verified, _, _, removed = verify_answer_sentences(answer, [c])
    assert verified == answer and not removed
    _, _, _, removed = verify_answer_sentences(answer.replace("68%", "80%"), [c])
    assert removed and removed[0]["numerical_check"] == "failed"


def test_metadata_only_audit_cannot_publish_a_complete_answer():
    report = ResearchReport(executiveSummary="", methodology="", findings=[], conclusion="")
    state = publish_telemetry_node({
        "report": report, "status": "completed",
        "audit_results": [AuditResult(passed=True, audited_claims_count=2,
                                       supported_claims_count=2, structured_claims_count=2)],
    })
    assert state["status"] == "insufficient_evidence"
    assert report.publication_status != "passed"


def test_ranking_citations_and_passage_labels_are_scored_independently():
    papers = [paper(str(n), f"Example paper {n}") for n in range(1, 8)]
    report = ResearchReport(executiveSummary="", methodology="", findings=[], conclusion="", references=[papers[5]])
    inv = SimpleNamespace(report=report, audit_results=AuditResult(
        audited_claims_count=3, supported_claims_count=2, citation_links_count=4, supporting_citation_links_count=3,
    ))
    labels = {"expected_titles": [papers[5].title, "Another missing work"]}
    m = extract_investigation_metrics(inv, labels, ranked_papers=papers)
    assert m["recall_at_5"] == 0 and m["recall_at_10"] == 0.5
    assert m["mrr"] == 0.1667 and 0 < m["ndcg_at_10"] < 1
    assert m["v2_metrics"]["cited_paper_precision"] == 1 and m["v2_metrics"]["cited_paper_recall"] == 0.5
    assert m["citation_precision"] == 0.75 and m["citation_recall"] == 0.6667
    assert m["evidence_precision"] is None and m["evidence_recall"] is None
    assert extract_investigation_metrics(inv, labels)["mrr"] is None
    assert extract_investigation_metrics(inv, {}, ranked_papers=papers)["recall_at_5"] is None
    inv.debug = {"evidence_records": [{"verdict": "verified", "passage_id": "p1"}]}
    m = extract_investigation_metrics(inv, {"expected_passage_ids": ["p1", "p2"]})
    assert m["evidence_precision"] == 1 and m["evidence_recall"] == 0.5
