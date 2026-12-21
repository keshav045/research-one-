"""
Benchmark & Publication Verification Runner (Milestones 1 - 4)
==============================================================
Runs ResearchLens's real LangGraph workflow against fixed local paper/passage snapshots
(dev_suite_12.json or heldout_suite_24.json) without touching production prompts/retries
with held-out keys. Also forces Publication Path A (clean audit) vs Path B (exhausted repairs)
and grades exports using evaluation.agent_eval.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import offline_evaluation, settings
from backend.models.schemas import (
    AcquisitionRecord,
    AuditResult,
    Citation,
    CitationStatus,
    Paper,
    ReportParagraph,
    ReportSection,
    ResearchDepth,
    ResearchInvestigation,
    ResearchReport,
    ResearchSource,
)
from backend.services.pdf_extractor import PaperPassage
from backend.services.pdf_report import build_pdf_report
from backend.services.research_graph import build_research_graph
from evaluation.agent_eval import score_investigation
from streamlit_app import build_html_report, build_markdown_report


def _build_papers_from_case(case: Dict[str, Any]) -> List[Paper]:
    papers: List[Paper] = []
    for raw_p in case.get("papers", []):
        passages = [
            PaperPassage(
                id=ps["id"],
                page=int(ps.get("page", 1)),
                section=ps.get("section", ""),
                text=ps["text"],
                paper_id=raw_p["id"],
                document_hash=raw_p.get("version") or f"doc-{raw_p['id']}",
            )
            for ps in (raw_p.get("passages") or [])
        ]
        is_abs = bool(raw_p.get("is_abstract_only", False))
        p = Paper(
            id=raw_p["id"],
            canonical_id=raw_p["id"],
            title=raw_p["title"],
            authors=raw_p.get("authors") or ["Unknown Author"],
            publicationYear=int(raw_p.get("publicationYear", 2024)),
            journalConference=raw_p.get("journalConference", "arXiv"),
            doi=raw_p.get("doi", ""),
            source=raw_p.get("source", "arXiv"),
            abstract=raw_p.get("abstract", ""),
            citationCount=int(raw_p.get("citationCount", 120)),
            version=raw_p.get("version"),
            document_hash=raw_p.get("version") or f"doc-{raw_p['id']}",
            is_abstract_only=is_abs,
            pdf_status=raw_p.get("pdf_status") or ("FETCH_FAILED" if is_abs else "PARSED"),
            passages=passages,
            fullText="\n\n".join(ps.text for ps in passages) if passages else None,
        )
        papers.append(p)
    return papers


async def _run_case(case: Dict[str, Any], use_offline_llm: bool = True) -> Dict[str, Any]:
    case_papers = _build_papers_from_case(case)

    async def fake_retrieve(*args, **kwargs):
        return [p.model_copy(deep=True) for p in case_papers]

    async def fake_extract_with_telemetry(
        ranked: List[Paper], max_workers: int = 4, timeout_per_paper: float = 0,
    ):
        by_id = {p.id: p for p in case_papers}
        out_papers: List[Paper] = []
        acq: List[AcquisitionRecord] = []
        for rp in ranked:
            src_p = by_id.get(rp.id) or by_id.get(getattr(rp, "canonical_id", "") or "")
            p_copy = rp.model_copy(deep=True)
            if src_p:
                p_copy.passages = [ps.model_copy(deep=True) for ps in (src_p.passages or [])]
                p_copy.is_abstract_only = src_p.is_abstract_only
                p_copy.pdf_status = src_p.pdf_status
                p_copy.fullText = src_p.fullText
                p_copy.version = src_p.version
                p_copy.document_hash = src_p.document_hash
            if p_copy.is_abstract_only and not p_copy.passages and p_copy.abstract:
                p_copy.passages = [
                    PaperPassage(
                        id=f"{p_copy.id}-abs",
                        page=0,
                        section="Abstract",
                        text=p_copy.abstract,
                        paper_id=p_copy.id,
                    )
                ]
            out_papers.append(p_copy)
            st = "abstract_only" if p_copy.is_abstract_only else ("full_text" if p_copy.passages else "failed")
            acq.append(
                AcquisitionRecord(
                    paper_id=p_copy.canonical_id or p_copy.id,
                    doi=p_copy.doi or "",
                    version=p_copy.version or "",
                    provider=p_copy.source or "",
                    status=st,
                    document_hash=p_copy.document_hash or "",
                    evidence_source=st,
                )
            )
        return out_papers, acq

    async def fake_enrich(papers: List[Paper], *args, **kwargs):
        return papers

    graph = build_research_graph()
    state_in = {
        "question": case["question"],
        "depth": case.get("depth", "Quick"),
        "sources": ["arXiv", "Semantic Scholar", "OpenAlex"],
        "max_retries": 1,
        "retries": 0,
        "debug_info": {"benchmark_case_id": case["id"]},
    }

    tok = offline_evaluation.set(use_offline_llm)
    t0 = time.monotonic()
    try:
        with (
            patch("backend.services.research_graph.retrieve_papers", fake_retrieve),
            patch("backend.services.research_graph.extract_passages_with_telemetry", fake_extract_with_telemetry),
            patch("backend.services.research_graph.enrich_papers_with_s2", fake_enrich),
            patch("backend.services.research_graph.enrich_papers_with_openalex", fake_enrich),
        ):
            res = await graph.ainvoke(state_in)
    finally:
        offline_evaluation.reset(tok)
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    rep = res.get("report")
    cites = list(res.get("citations") or [])
    verified = [c for c in cites if c.status == CitationStatus.VERIFIED]
    partial = [c for c in cites if c.status == CitationStatus.PARTIALLY_SUPPORTED]
    now_iso = datetime.now(timezone.utc).isoformat()
    inv = ResearchInvestigation(
        id=case["id"],
        question=case["question"],
        depth=ResearchDepth.QUICK,
        sources=[ResearchSource.ARXIV],
        status=res.get("status", "completed"),
        papersAnalyzed=len(res.get("ranked_papers") or []),
        totalPapers=len(res.get("ranked_papers") or []),
        evidenceItems=len(cites),
        verifiedClaims=len(verified),
        partiallySupportedClaims=len(partial),
        unsupportedClaims=max(0, len(cites) - len(verified) - len(partial)),
        contradictedClaims=0,
        citationCoverage=round((len(verified) / len(cites) * 100.0), 1) if cites else 0.0,
        papers_discovered=len(case_papers),
        unique_papers=len(case_papers),
        relevant_papers=len(res.get("ranked_papers") or []),
        full_text_papers=sum(r.status == "full_text" for r in res.get("acquisition_records") or []),
        passages_total=res.get("passages_total", 0),
        report=rep,
        createdAt=now_iso,
        updatedAt=now_iso,
        failure_reason=res.get("failure_reason"),
        debug=res.get("debug_info") or {},
    )

    export_bundle = None
    if rep is not None:
        pdf_b = build_pdf_report(inv)
        export_bundle = {
            "pdf_bytes": pdf_b,
            "markdown": build_markdown_report(inv),
            "html": build_html_report(inv),
            "json": json.dumps(inv.model_dump()),
        }
    else:
        export_bundle = {
            "pdf_bytes": build_pdf_report(inv),
            "markdown": build_markdown_report(inv),
            "html": build_html_report(inv),
            "json": json.dumps(inv.model_dump()),
        }

    grade = score_investigation(inv, case, export_bundle=export_bundle)
    return {
        "case_id": case["id"],
        "family": case["family"],
        "elapsed_ms": elapsed_ms,
        "status": inv.status,
        "failure_reason": inv.failure_reason,
        "grade": grade,
        "investigation": inv.model_dump(),
        "stage_stats": res.get("stage_stats") or [],
        "pdf_len": len(export_bundle["pdf_bytes"]) if export_bundle else 0,
    }


async def force_publication_paths(out_dir: Path) -> Dict[str, Any]:
    """Force both Clean Audit -> Publication and Exhausted Repairs -> Publication and inspect exported PDF."""
    import pymupdf as fitz

    graph = build_research_graph()
    p = Paper(
        id="pub-p1",
        title="Synthetic Benchmark Paper",
        authors=["Alice Doe"],
        publicationYear=2025,
        journalConference="ACL",
        doi="10.5555/pub1",
        source="arXiv",
        abstract="Method A scored 81% on test split (Table 2).",
        passages=[PaperPassage(id="pub-ps1", page=2, section="Table 2", text="Method A scored 81% on test split (Table 2).", paper_id="pub-p1")],
    )
    good_cite = Citation(
        id="c-good",
        badgeNumber=1,
        claim="Method A scored 81% on test split.",
        status=CitationStatus.VERIFIED,
        paperId="pub-p1",
        paperTitle=p.title,
        authors="Alice Doe",
        year=2025,
        page=2,
        passage="Method A scored 81% on test split (Table 2).",
        highlightSentence="Method A scored 81% on test split (Table 2).",
    )
    bad_cite = Citation(
        id="c-bad",
        badgeNumber=1,
        claim="Method A scored 99% everywhere with no failures.",
        status=CitationStatus.VERIFIED,
        paperId="pub-p1",
        paperTitle=p.title,
        authors="Alice Doe",
        year=2025,
        page=2,
        passage="Method A scored 81% on test split (Table 2).",
        highlightSentence="Method A scored 81% on test split (Table 2).",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    for label, mode in [("clean_audit", "clean"), ("exhausted_repair", "exhausted")]:
        state: Dict[str, Any] = {
            "question": "What score did Method A achieve on test split?",
            "depth": "Quick",
            "sources": ["arXiv"],
            "ranked_papers": [p],
            "citations": [good_cite] if mode == "clean" else [bad_cite],
            "verified": [good_cite] if mode == "clean" else [bad_cite],
            "status": "completed",
            "repair_count": 0 if mode == "clean" else 2,
            "max_repairs": 2,
            "run_budget": {"started": time.time(), "monotonic_started": time.monotonic()},
            "stage_stats": [{"name": "evidence_verification", "started_at": datetime.now(timezone.utc).isoformat(), "duration_ms": 10}],
            "debug_info": {},
        }
        rep = ResearchReport(
            original_question=state["question"],
            executiveSummary="Method A scored 81% on test split [1]." if mode == "clean" else "Method A scored 99% everywhere [1].",
            methodology="Benchmark fixture.",
            findings=[
                ReportSection(
                    sectionTitle="Findings",
                    paragraphs=[
                        ReportParagraph(
                            text="Method A scored 81% on test split [1]." if mode == "clean" else "Method A scored 99% everywhere [1].",
                            citations=[good_cite if mode == "clean" else bad_cite],
                        )
                    ],
                )
            ],
            references=[p],
            cited_references=[p],
            conclusion="Citation integrity checked.",
        )
        state["report"] = rep
        # Run final_audit_node + route_after_audit + publish_telemetry_node directly via compiled sub-calls
        from backend.services.research_graph import final_audit_node, publish_telemetry_node

        # For exhausted test, simulate final_audit with repair_count already at max_repairs and unresolved unrepairable contradiction
        if mode == "exhausted":
            # Prevent final_strip from deleting the only claim or simulate post-strip 0 supported claims / failed audit
            with patch("backend.services.research_graph.repair_final_report", lambda **kw: (kw["report"], ["attempted repair but mismatch persisted"])):
                audit_delta = await final_audit_node(state)
        else:
            audit_delta = await final_audit_node(state)
        state.update(audit_delta)
        pub_delta = publish_telemetry_node(state)
        state.update(pub_delta)

        inv = ResearchInvestigation(
            id=f"pub-{mode}",
            question=state["question"],
            depth=ResearchDepth.QUICK,
            sources=[ResearchSource.ARXIV],
            status=state.get("status", "completed"),
            papersAnalyzed=1,
            evidenceItems=1,
            report=state.get("report"),
            createdAt=datetime.now(timezone.utc).isoformat(),
            updatedAt=datetime.now(timezone.utc).isoformat(),
            failure_reason=state.get("failure_reason"),
            debug=state.get("debug_info") or {},
        )
        pdf_bytes = build_pdf_report(inv)
        pdf_path = out_dir / f"publication_{mode}.pdf"
        pdf_path.write_bytes(pdf_bytes)
        pdf_text = ""
        if pdf_bytes:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            pdf_text = "\n".join(pg.get_text() for pg in doc)
            doc.close()

        results[mode] = {
            "status": inv.status,
            "failure_reason": inv.failure_reason,
            "has_report": inv.report is not None,
            "pdf_bytes": len(pdf_bytes),
            "pdf_path": str(pdf_path),
            "pdf_text_preview": pdf_text[:600],
            "identifies_path_in_pdf": any(
                k in pdf_text.lower() for k in ("publication path", "clean audit", "exhausted", "repair")
            ),
        }
    return results


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--out", default="evaluation/baseline_m1/results.json")
    parser.add_argument("--pub-dir", default="evaluation/baseline_m1/pub_pdfs")
    parser.add_argument("--live-llm", action="store_true")
    parser.add_argument("--check-publication", action="store_true")
    args = parser.parse_args()

    suite_path = ROOT_DIR / ("evaluation/dev_suite_12.json" if args.suite == "dev" else "evaluation/heldout_suite_24.json")
    cases = json.loads(suite_path.read_text(encoding="utf-8"))

    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pub_results = None
    if args.check_publication:
        pub_results = await force_publication_paths(ROOT_DIR / args.pub_dir)
        print("=== PUBLICATION PATHS ===")
        for k, v in pub_results.items():
            print(f"[{k}] status={v['status']} has_report={v['has_report']} pdf_bytes={v['pdf_bytes']} identifies_path={v['identifies_path_in_pdf']}")

    case_results = []
    for c in cases:
        res = await _run_case(c, use_offline_llm=not args.live_llm)
        case_results.append(res)
        g = res["grade"]
        print(
            f"{res['case_id']:10s} | {res['family']:21s} | status={res['status']:23s} | "
            f"score={g['score_10']:4.2f}/10 ({g['score_100']:5.1f}) | qual={g['qualified']} | "
            f"dims={g['dimensions']} | disq={g['disqualified_reasons']}"
        )

    scores_10 = [r["grade"]["score_10"] for r in case_results]
    mean_10 = sum(scores_10) / len(scores_10) if scores_10 else 0.0
    qual_count = sum(1 for r in case_results if r["grade"]["qualified"])
    disq_count = sum(1 for r in case_results if r["grade"]["disqualified_reasons"])
    lowest = min(case_results, key=lambda r: r["grade"]["score_10"]) if case_results else None

    by_family: Dict[str, Dict[str, Any]] = {}
    for r in case_results:
        fam = r["family"]
        b = by_family.setdefault(fam, {"scores": [], "qualified": 0, "total": 0})
        b["scores"].append(r["grade"]["score_10"])
        b["total"] += 1
        if r["grade"]["qualified"]:
            b["qualified"] += 1
    for fam, b in by_family.items():
        b["mean_10"] = round(sum(b["scores"]) / b["total"], 3)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "total_cases": len(case_results),
        "mean_score_10": round(mean_10, 3),
        "qualified_count": qual_count,
        "critical_disqualifier_count": disq_count,
        "lowest_case": {"id": lowest["case_id"], "score_10": lowest["grade"]["score_10"]} if lowest else None,
        "family_summary": by_family,
        "config_snapshot": {
            "LLM_PROVIDER": settings.LLM_PROVIDER,
            "OPENAI_MODEL": settings.OPENAI_MODEL,
            "FAST_QUERY_PLANNER": settings.FAST_QUERY_PLANNER,
            "NLI_MODEL": settings.NLI_MODEL,
            "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
            "RERANK_MODEL": settings.RERANK_MODEL,
            "MAX_PASSAGES_PER_PAPER": settings.MAX_PASSAGES_PER_PAPER,
            "offline_llm": not args.live_llm,
        },
        "publication_paths": pub_results,
        "cases": case_results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSUMMARY ({args.suite}): mean={mean_10:.3f}/10 | qualified={qual_count}/{len(case_results)} | critical_disq={disq_count}")


if __name__ == "__main__":
    asyncio.run(main())
