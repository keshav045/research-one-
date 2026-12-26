"""Regression tests for Quick mode, portable exports and the demo interface."""

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from backend.config import settings
from backend.models.schemas import Paper, PaperPassage, ResearchDepth, ResearchSource
from backend.services import embeddings, paper_retrieval as search, pdf_extractor as pdf
from streamlit_app import _EXAMPLE, _export_json, load_exported_investigation


def paper(title="Attention Is All You Need"):
    return Paper(id="test", title=title, publicationYear=2017, authors=["Author"],
                 abstract="An abstract describing the Transformer architecture.",
                 journalConference="", source="arXiv", doi="", pdfUrl="https://example.org/source.pdf")


def test_unknown_year_and_versioned_arxiv_source_do_not_invent_metadata():
    doc = search._parse_arxiv_xml("""
        <feed xmlns="http://www.w3.org/2005/Atom"><entry>
        <id>https://arxiv.org/abs/1706.03762v7</id><title>Example</title>
        </entry></feed>
    """)[0]
    assert not doc.publicationYear
    assert doc.pdfUrl.endswith("1706.03762v7")
    assert doc.doi == "10.48550/arXiv.1706.03762"
    assert not search._parse_openalex_work({"title": "Example"}).publicationYear


@pytest.mark.asyncio
@pytest.mark.parametrize("depth,expected_calls", [(ResearchDepth.QUICK, 1), (ResearchDepth.STANDARD, 2)])
async def test_exact_paper_stops_only_the_quick_search(monkeypatch, depth, expected_calls):
    calls = []

    async def fetch(expr, limit):
        calls.append(expr)
        return [paper()]

    monkeypatch.setattr(search, "_fetch_arxiv_query", fetch)
    with search.retrieval_session():
        await search.retrieve_papers(
            "What is the Transformer architecture introduced in Attention Is All You Need?",
            depth, [ResearchSource.ARXIV], custom_queries=["transformer network"],
            title_guesses=["Attention Is All You Need"], question_type="factual_lookup",
        )
    assert len(calls) == expected_calls


@pytest.mark.asyncio
async def test_openalex_concurrency_and_partial_timeout(monkeypatch):
    started = asyncio.Event()

    async def fetch(query, limit):
        if query == "second":
            await started.wait()
        if query == "third":
            started.set()
        if query == "slow":
            await asyncio.Event().wait()
        return [paper(query)]

    monkeypatch.setattr(search, "extract_distinctive_term", lambda _: None)
    monkeypatch.setattr(search, "_fetch_openalex_query", fetch)
    monkeypatch.setattr(settings, "QUICK_SEARCH_SECONDS", 0.2)
    monkeypatch.setattr(settings, "MAX_CONCURRENT_REQUESTS", 6)
    with search.retrieval_session():
        results = await search.retrieve_papers(
            "How do transformers work?", ResearchDepth.QUICK, [ResearchSource.OPENALEX],
            custom_queries=["first", "second", "third", "slow"],
        )
        assert [p.title for p in results] == ["first", "second", "third"]
        assert search.get_source_status()["OpenAlex"] == "PARTIAL"
        assert search.get_provider_telemetry()["OpenAlex"]["timeouts"] == 1
        assert "timed out" in search.get_and_clear_retrieval_errors()[0]


@pytest.mark.asyncio
async def test_pdf_timeout_keeps_only_real_abstracts(monkeypatch):
    async def stalled(_):
        await asyncio.Event().wait()

    monkeypatch.setattr(pdf, "resolve_paper_pdf_urls", stalled)
    docs, records = await pdf.extract_passages_with_telemetry(
        [paper(), paper().model_copy(update={"id": "empty", "abstract": ""})], timeout_per_paper=0.05,
    )
    assert records[0].error_code == records[1].error_code == "pdf_timeout"
    assert records[0].status == "abstract_only" and docs[0].passages[0].page == 0
    assert docs[1].passages == [] and records[1].evidence_source == "none"


def test_parse_cache_isolated_by_document_paper_and_settings(monkeypatch):
    calls = []

    def parse(paper_id, data, document_hash):
        calls.append(paper_id)
        return [PaperPassage(id="p", paper_id=paper_id, page=1, text="original", section="Methods")], {}

    monkeypatch.setattr(pdf, "_extract_passages_with_diagnostics", parse)
    monkeypatch.setattr(settings, "DISABLE_CACHE", False)
    monkeypatch.setattr(pdf, "_parsed_pdfs", type(pdf._parsed_pdfs)())
    pdf._parse_document("one", b"doc", "hash")[0][0].text = "edited"
    assert pdf._parse_document("one", b"doc", "hash")[0][0].text == "original"
    pdf._parse_document("two", b"doc", "hash")
    pdf._parse_document("one", b"new", "new-hash")
    monkeypatch.setattr(settings, "MAX_PDF_PAGES", settings.MAX_PDF_PAGES + 1)
    pdf._parse_document("one", b"doc", "hash")
    assert calls == ["one", "two", "one", "one"]


def test_query_cache_tracks_backend_and_max_length(monkeypatch):
    calls = []

    def embed(texts, **kwargs):
        calls.append(texts[0])
        return np.array([[len(calls)]])

    monkeypatch.setattr(embeddings, "embed_texts", embed)
    monkeypatch.setattr(embeddings, "_active_model_name", "BAAI/bge-small-en-v1.5")
    monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "local")
    embeddings.clear_query_cache()
    try:
        for length in (8, 8, 16):
            embeddings.embed_query("sample", length)
        monkeypatch.setattr(settings, "OPENAI_API_KEY", "test-only")
        monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "openai")
        embeddings.embed_query("sample", 16)
        assert len(calls) == 3
        assert calls[0].startswith("Represent this") and calls[-1] == "sample"
    finally:
        embeddings.clear_query_cache()


def test_portable_export_keeps_audit_but_drops_internal_data():
    inv = load_exported_investigation({
        "question": _EXAMPLE, "debug": {"example": "internal-only"}, "failure_reason": "internal-only",
        "report": {"executiveSummary": "Summary", "methodology": "", "conclusion": "", "findings": [],
                   "audit_snapshot": {"passed": True, "supported_claims_count": 1},
                   "references": [paper().model_copy(update={"fullText": "internal-only"}).model_dump()]},
    })
    raw = _export_json(inv)
    assert "internal-only" not in raw
    assert load_exported_investigation(raw).report.audit_snapshot.supported_claims_count == 1
    assert "debug" not in json.loads(raw)


def test_demo_opens_example_and_clears_without_loading_shared_history(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RESEARCHLENS_DEMO", "1")
    monkeypatch.setenv("RESEARCHLENS_SHARED_HISTORY", "1")
    monkeypatch.setenv("RESEARCHLENS_DIAGNOSTICS", "1")
    monkeypatch.setenv("STREAMLIT_PASSWORD", "")
    monkeypatch.setenv("APP_PASSWORD", "")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "streamlit_app.py"), default_timeout=30)
    app.secrets = {"RESEARCHLENS_DEMO": "1"}
    app.run()
    assert not app.exception and not app.selectbox
    next(b for b in app.button if b.label == "Open sample report").click().run()
    assert not app.exception and app.metric
    assert not app.get("download_button")
    assert "Diagnostics" not in app.radio(key="result_view").options
    app.radio(key="result_view").set_value("Export").run()
    assert not app.exception and app.get("download_button")
    for choice in ("HTML", "Markdown", "JSON"):
        next(r for r in app.radio if r.label == "File format").set_value(choice).run()
        assert not app.exception and app.get("download_button") and not app.error
    next(b for b in app.button if b.label == "Clear").click().run()
    assert not app.text_area[0].value and not app.metric
