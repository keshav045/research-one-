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
    assert plan["objectives"][2]["label"] == "Tool-augmented language models"


def test_comparison_keeps_body_evidence_when_global_search_favors_one_paper(monkeypatch):
    import numpy as np

    from backend.models.schemas import EntailmentVerdict
    from backend.services.evidence import extract_and_verify_evidence_with_records
    from backend.services.pdf_extractor import _extract_passages_with_diagnostics
    from backend.services.query_planner import fallback_query_planner
    from backend.services.ranker import select_anchors_by_objective
    from backend.services.vector_store import VectorStore

    question = "Compare ReAct, chain-of-thought prompting, and tool-augmented language models."
    objectives = fallback_query_planner(question)["objectives"]
    evidence_texts = [
        "ReAct alternates between reasoning and actions to incorporate observations during a task.",
        "Chain-of-thought prompts include intermediate reasoning steps before the model produces an answer.",
        "Toolformer learns when to invoke an external calculator and how to incorporate its output.",
    ]
    papers = []
    for idx, (obj, claim) in enumerate(zip(objectives, evidence_texts), 1):
        page = (
            f"3.1 Experimental Setup We analyzed three standard configurations under the same task conditions.\n{claim}\n"
            "4 Acknowledgments\nThe authors thank the reviewers for feedback on the experimental setup and manuscript."
        )
        monkeypatch.setattr("backend.services.pdf_extractor._extract_raw_pages", lambda *args: ([page], 1, [], None))
        passages, _ = _extract_passages_with_diagnostics(f"paper-{idx}", b"fixture")
        assert any(claim in p.text and p.section == "Experimental Setup" for p in passages)
        assert all("3.1 Experimental Setup" not in p.text for p in passages)
        papers.append(Paper(
            id=f"paper-{idx}", title=obj["title_guesses"][0], authors=[], publicationYear=2023,
            journalConference="", doi="", source="arXiv", abstract=claim, passages=passages,
        ))

    monkeypatch.setattr("backend.services.vector_store.embed_texts", lambda texts: np.ones((len(texts), 2), dtype=np.float32))
    monkeypatch.setattr("backend.services.evidence.get_reranker", lambda: None)
    store = VectorStore()
    store.build(papers, question=question)
    assert len(store.records) == 3
    scoped_queries = []
    nli_pairs = []

    def search(query, top_k, paper_id=None, **kwargs):
        scoped_queries.append(paper_id)
        return [(record, 0.9) for record in store.records if record.paper_id == (paper_id or "paper-2")][:top_k]

    def verify(pairs):
        nli_pairs.extend(pairs)
        return [(EntailmentVerdict.ENTAILS, 0.99, "sentence found in the source") for _ in pairs]

    monkeypatch.setattr(store, "search_hybrid", search)
    monkeypatch.setattr("backend.services.evidence._evaluate_batch_pairs", verify)
    anchors, _ = select_anchors_by_objective(papers, objectives)
    _, citations, _, _, records, coverage = extract_and_verify_evidence_with_records(
        question, [obj["sub_question"] for obj in objectives], papers, store,
        objectives=objectives, anchor_by_objective=anchors,
    )
    assert not nli_pairs
    assert records and all(record.nli_label == "exact_source" for record in records)
    assert set(scoped_queries) >= {paper.id for paper in papers}
    assert {c.objective_id: c.paperId for c in citations} == {oid: paper.id for oid, paper in anchors.items()}
    assert all(item.status == "COVERED" for item in coverage.values())
    _, retry_citations, _, _, _, retry_coverage = extract_and_verify_evidence_with_records(
        question, [obj["sub_question"] for obj in objectives], papers, store,
        objectives=objectives, anchor_by_objective=anchors, focus_dimensions={"obj-2": ["failure_modes"]},
        prior_evidence=records,
    )
    assert {c.objective_id for c in retry_citations} == {"obj-1", "obj-2", "obj-3"}
    assert {(c.claim, c.evidence_id) for c in citations} <= {(c.claim, c.evidence_id) for c in retry_citations}
    assert all(item.status == "COVERED" for item in retry_coverage.values())


def test_method_comparison_prefers_benchmark_result_and_labels_ablation_as_setup():
    from backend.services.local_llm_service import build_method_comparison

    paper = Paper(
        id="cot", title="Chain-of-Thought Prompting", authors=["Jason Wei"], publicationYear=2022,
        journalConference="", doi="", source="arXiv", abstract="",
    )
    statements = [
        "Chain-of-thought prompting improves reasoning performance across multiple tasks.",
        "We test an alternative configuration where the reasoning trace is generated after the final answer.",
        "The method reaches within 2% of the state of the art on AQuA and ASDiv.",
    ]
    citations = [Citation(
        id=f"c{idx}", badgeNumber=1, claim=text, status=CitationStatus.VERIFIED,
        paperId=paper.id, paperTitle=paper.title, authors="Jason Wei", year=2022,
        page=4, passage=text, highlightSentence=text, objective_id="obj-1",
    ) for idx, text in enumerate(statements, 1)]
    rows = build_method_comparison([paper], citations, [], [{"objective_id": "obj-1", "label": "Chain-of-Thought"}], {paper.id: 1})
    assert "within 2%" in rows[0].reported_result
    assert "alternative configuration" in rows[0].experimental_conditions
    assert rows[0].mechanism == "Not established"
    assert rows[0].benchmark == "AQuA [1]; ASDiv [1]"


def test_quote_only_support_requires_the_exact_attributed_quote_and_each_reference(monkeypatch):
    from backend.models.schemas import EntailmentVerdict
    from backend.services.nli_verifier import verify_answer_sentences

    source = "We observe that the model's retrieval sometimes fails in the evaluation [17]."
    paper = Paper(id="a", title="Evidence", authors=["Adams"], publicationYear=2023,
                  journalConference="", doi="", source="arXiv", abstract="")
    second = paper.model_copy(update={"id": "b", "title": "Unrelated bibliography entry"})
    c1 = Citation(id="a", badgeNumber=1, claim=source, status=CitationStatus.VERIFIED, paperId=paper.id,
                  paperTitle=paper.title, authors="Adams", year=2023, page=1, passage=source,
                  highlightSentence=source, support_type="quote", evidence_id="ev-1")
    other = "The model has access to a calculator as part of its design."
    c2 = c1.model_copy(update={"id": "b", "paperId": second.id, "badgeNumber": 2, "evidence_id": "ev-2",
                              "claim": other, "passage": other, "highlightSentence": other})
    literal = f"The study reports, “{source}” [1]."
    unsupported = "The model's retrieval never fails in the evaluation [1]."
    monkeypatch.setattr("backend.services.nli_verifier._evaluate_batch_pairs", lambda pairs: [
        (EntailmentVerdict.NEUTRAL, 0.90, "No semantic support") for _ in pairs
    ])
    verified, _, details, removed = verify_answer_sentences(f"{literal} {unsupported}", [c1, c2])
    assert verified == literal and details[0]["support_type"] == "literal_quote"
    assert removed[0]["sentence"] == unsupported
    report = ResearchReport(executiveSummary=literal, methodology="", findings=[], conclusion="", references=[paper, second])
    audit, _ = audit_final_report(report, [c1, c2])
    assert audit.passed and audit.direct_quotes_count == 1 and audit.semantic_claims_count == 0
    assert audit.citation_links_count == audit.supporting_citation_links_count == 1
    report.executiveSummary = literal.replace("[1].", "[1] [2].")
    audit, _ = audit_final_report(report, [c1, c2])
    assert not audit.passed and audit.resolvable_citation_links_count == 2 and audit.supporting_citation_links_count == 1
    report.executiveSummary = literal.replace("” [1].", "” and the method always succeeds [1].")
    audit, _ = audit_final_report(report, [c1, c2])
    assert not audit.passed and audit.direct_quotes_count == 0


def test_numeric_audit_rejects_values_moved_between_benchmarks_and_metrics():
    from backend.services.nli_verifier import check_numerical_assertion, extract_structured_evidence_fields

    source = "The model gets 80% accuracy on GSM8K, while it gets 90% F1 on MMLU compared with baseline A."
    assert check_numerical_assertion("The model gets 80% accuracy on GSM8K.", source)[0] == "passed"
    for changed in (
        "The model gets 90% accuracy on GSM8K.",
        "The model gets 80% F1 on GSM8K.",
        "The model gets 90% F1 on MMLU compared with baseline B.",
    ):
        assert check_numerical_assertion(changed, source)[0] == "failed"
    values = extract_structured_evidence_fields("Figure 4 presents 80% accuracy on GSM8K.")
    assert values["value"] == "80"
    assert extract_structured_evidence_fields("See Table 2 for experimental results.")["value"] is None


def test_incomplete_dimension_retries_existing_corpus_and_is_recomputed_after_audit():
    from backend.models.schemas import DimensionCoverage, ObjectiveCoverage
    from backend.services.report_validator import freeze_audited_report

    coverage = ObjectiveCoverage(
        objective_id="obj-1", label="First method", evidence_ids=["ev-1", "ev-2"], verified_claims_count=2,
        dimensions={"mechanism": DimensionCoverage(status="supported", supporting_evidence_ids=["ev-1"]),
                    "failure_modes": DimensionCoverage(status="partial", partial_evidence_ids=["ev-2"])},
    )
    state = {"objectives": [{"objective_id": "obj-1"}, {"objective_id": "obj-2"}],
             "coverage_by_objective": {"obj-1": coverage}, "verified": [1, 2, 3], "vector_store": object(), "max_retries": 2}
    assert research_graph.route_after_verify(state) == "retry_existing_evidence"
    assert research_graph.route_after_verify({**state, "local_evidence_retry_done": True}) == "rewrite_query"
    assert research_graph.route_after_verify({**state, "run_budget": {"started": 0}}) == "write_report"
    assert research_graph.route_after_rewrite({"sub_queries": []}) == "write_report"

    report = ResearchReport(executiveSummary="Research coverage is limited.", methodology="", findings=[], conclusion="",
                            objective_coverage={"obj-1": coverage})
    audit = AuditResult(published_evidence_ids=["ev-1"], integrity_display="1/1 (100.0%)",
                        supported_claims_count=1, audited_claims_count=1)
    freeze_audited_report(report, audit)
    row = report.objective_coverage["obj-1"]
    assert row.published_claims_count == 1 and row.dimensions["failure_modes"].status == "missing"
    assert "0 of 1 required objectives" in report.research_coverage and "1 of 2 required dimensions" in report.research_coverage
    assert report.audit_snapshot.integrity_display == report.integrity_display
