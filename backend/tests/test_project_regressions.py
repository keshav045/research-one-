import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.models.database import ResearchJob
from backend.models.schemas import AuditResult, Citation, CitationStatus, EvidenceRecord, Paper, ResearchReport
from backend.security import rate_limiter, validate_research_query
from backend.services import research_graph
from backend.services.paper_retrieval import S2RateLimiter, get_source_status, retrieval_session, set_source_status
from backend.services.report_validator import audit_final_report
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
