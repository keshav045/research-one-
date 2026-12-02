import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.models.database import ResearchJob
from backend.models.schemas import AuditResult, Citation, CitationStatus, EvidenceRecord, MethodComparisonRow, Paper, ResearchDepth, ResearchReport
from backend.security import rate_limiter, validate_research_query
from backend.services import research_graph
from backend.services.paper_retrieval import S2RateLimiter, get_source_status, retrieval_session, set_source_status
from backend.services.report_validator import audit_final_report, repair_final_report
from evaluation.benchmark import _gold_labels, _match_gold_key, verify_release_gate


def test_compatibility_route_shares_research_rate_limit(monkeypatch):
    from backend.main import app

    monkeypatch.setattr(settings, "API_KEY", None)
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_RESEARCH_PER_MINUTE", 1)
    rate_limiter.reset()
    try:
        client = TestClient(app)
        body = {"question": "Please tell me a bedtime story about a dragon"}
        assert client.post("/api/research", json=body).status_code == 400
        assert client.post("/research", json=body).status_code == 429
    finally:
        rate_limiter.reset()


@pytest.mark.asyncio
async def test_retrieval_sessions_are_isolated_and_cancelled_waiters_release_lock():
    first_ready = asyncio.Event()
    second_ready = asyncio.Event()

    async def first():
        with retrieval_session():
            set_source_status("arXiv", "SUCCESS")
            first_ready.set()
            await second_ready.wait()
            assert get_source_status()["arXiv"] == "SUCCESS"

    async def second():
        await first_ready.wait()
        with retrieval_session():
            assert get_source_status()["arXiv"] == "PENDING"
            set_source_status("arXiv", "ERROR")
            second_ready.set()

    await asyncio.gather(first(), second())

    limiter = S2RateLimiter()
    limiter.penalize(60)
    waiter = asyncio.create_task(limiter.__aenter__())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not limiter._lock.locked()


@pytest.mark.asyncio
async def test_graph_persists_structured_diagnostics_and_withholds_failed_report(monkeypatch):
    paper = Paper(
        id="paper", title="Transformer architecture", authors=["Author"],
        publicationYear=2020, journalConference="Journal", doi="", source="arXiv", abstract="",
    )
    evidence = EvidenceRecord(
        claim_id="claim", claim_text="Self-attention links sequence positions.",
        paper_id=paper.id, passage_id="passage", offsets=(0, 41),
    )
    report = ResearchReport(
        executiveSummary="The Transformer uses self-attention.", methodology="", findings=[], conclusion="",
    )
    monkeypatch.setattr(research_graph, "synthesize_report", AsyncMock(return_value=(report, 0.0, [])))
    update = await research_graph.write_report_node({
        "question": "How does self-attention work?", "ranked_papers": [paper],
        "evidence_records": [evidence], "anchor_by_objective": {"obj-1": paper},
    })
    job = ResearchJob()
    job.set_debug(update["debug_info"])
    debug = json.loads(job.debug_json)
    assert debug["evidence_records"][0]["offsets"] == [0, 41]
    assert debug["anchor_by_objective"] == {"obj-1": paper.id}

    published = research_graph.publish_telemetry_node({
        **update, "audit_results": [AuditResult(passed=False)],
    })
    assert published["status"] == "generation_error"
    assert published["report"] is None


def test_benchmark_counts_identifiers_as_aliases_and_flags_failed_audits():
    labels = _gold_labels({
        "expected_arxiv": ["1706.03762"], "expected_dois": ["10.48550/arxiv.1706.03762"],
        "expected_titles": ["Attention Is All You Need"],
    })
    paper = Paper(
        id="s2-record", title="Attention Is All You Need", authors=[], publicationYear=2017,
        journalConference="", doi="", source="Semantic Scholar", abstract="",
    )
    assert list(labels) == ["arxiv:1706.03762"]
    assert _match_gold_key(paper, labels) == "arxiv:1706.03762"
    assert verify_release_gate({"manifest": {"sample": True}, "query_results": [
        {"id": "failed-audit", "v2_metrics": {"audit_passed": False}},
    ]})
    assert validate_research_query("Compare self-correction with external feedback in large language models.") == (True, None)


def test_final_audit_does_not_accept_negation_through_word_overlap(monkeypatch):
    paper = Paper(
        id="paper", title="Attention Is All You Need", authors=["Author"], publicationYear=2017,
        journalConference="", doi="", source="arXiv", abstract="",
    )
    source = "The Transformer uses self-attention mechanisms to relate sequence positions."
    citation = Citation(
        id="evidence", badgeNumber=1, claim=source, status=CitationStatus.VERIFIED, paperId=paper.id,
        paperTitle=paper.title, authors="Author", year=2017, page=1, passage=source, highlightSentence=source,
    )
    report = ResearchReport(
        executiveSummary="The Transformer does not use self-attention mechanisms to relate sequence positions [1].",
        methodology="", findings=[], conclusion="", references=[paper],
    )
    monkeypatch.setattr("backend.services.report_validator.verify_claim_against_premise", lambda *args: {
        "verdict": "contradicted", "reasoning": "The cited passage affirms the claim's negation.",
    })
    audit, _ = audit_final_report(report, [citation])
    assert not audit.passed
    assert audit.contradicted_claims_count == 1


def test_method_cells_are_audited_and_published_integrity_matches_conclusion():
    from backend.services.local_llm_service import _normalize_third_person_claim

    paper = Paper(
        id="react", title="ReAct", authors=["Shunyu Yao"], publicationYear=2023,
        journalConference="ICLR", doi="", source="arXiv", abstract="",
    )
    source = "The authors combine model actions and observations (e.g. interactive decision making)."
    citation = Citation(
        id="c1", badgeNumber=1, claim=source, status=CitationStatus.VERIFIED, paperId=paper.id,
        paperTitle=paper.title, authors="Shunyu Yao", year=2023, page=9, passage=source,
        highlightSentence=source, evidence_id="ev-1",
    )
    claim = _normalize_third_person_claim(source, citation)
    assert claim == source
    row = MethodComparisonRow(
        method="ReAct", mechanism=f"{claim.rstrip('.')} [1]", citation_id="[1]", evidence_ids=["ev-1"],
        reported_result="ReAct achieved 99.9% accuracy on GSM8K [1]", external_tools="ReAct calls a calculator",
    )
    report = ResearchReport(
        executiveSummary="Research coverage is limited.", methodology="Protocol", findings=[],
        conclusion="Citation integrity: 3/4 (75.0%).", references=[paper], method_comparison=[row],
    )
    before, failed = audit_final_report(report, [citation])
    assert before.audited_claims_count == 3
    assert {item["field"] for item in failed} == {"reported_result", "external_tools"}
    report, _ = repair_final_report(report, failed, [citation], final_strip=True)
    after, failures = audit_final_report(report, [citation])
    assert not failures
    assert after.passed and after.integrity_display == "1/1 (100.0%)"
    result = research_graph.publish_telemetry_node({"report": report, "audit_results": [after]})
    published = result["report"]
    assert published is not None and published.audit_frozen
    assert published.integrity_display in published.conclusion
    assert "75.0%" not in published.conclusion
    assert published.method_comparison[0].reported_result == "Not established"
    assert published.method_comparison[0].mechanism == row.mechanism


def test_comparison_retrieval_prioritizes_each_objective_within_paper_budget(monkeypatch):
    from backend.services.query_planner import fallback_query_planner
    from backend.services.ranker import rank_papers

    monkeypatch.setattr("backend.services.ranker.get_reranker", lambda: type("Reranker", (), {
        "predict": lambda self, pairs, **kwargs: [2.0] * len(pairs),
    })())
    question = (
        "Compare ReAct (Reasoning + Acting), chain-of-thought prompting, and tool-augmented language models "
        "across reported benchmarks with attention to performance and failure modes."
    )
    plan = fallback_query_planner(question)
    assert len(plan["objectives"]) == 3
    assert any(query.startswith("Toolformer") for query in plan["queries"][:3])

    def make_paper(index, title, cites):
        return Paper(
            id=f"source-{index}", title=title, authors=[], publicationYear=2023,
            journalConference="", doi="", source="arXiv", citationCount=cites,
            abstract="We present results for the method on several public language reasoning benchmarks.",
        )

    papers = [
        make_paper(0, "ReAct: Synergizing Reasoning and Acting in Language Models", 15000),
        make_paper(1, "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", 40000),
        make_paper(2, "Toolformer: Language Models Can Teach Themselves to Use Tools", 50),
    ] + [make_paper(i, f"ReAct and Chain-of-Thought Prompting on benchmark {i}", 10000) for i in range(3, 15)]
    ranked = rank_papers(question, papers, depth=ResearchDepth.QUICK, objectives=plan["objectives"])
    assert len(ranked) == settings.DEPTH_COUNTS["Quick"]
    assert any(paper.title.startswith("Toolformer") for paper in ranked)
